! SPDX-License-Identifier: MIT
!> Floating Debye layer of the cross-flow and moving field-line models.
!! With constant ion density the Cauchy transform of the electron VDF
!! follows the same characteristics as f. Match both parts of its boundary
!! value on each incident orbit. Moving contacts may instead use the linear
!! exterior with accelerating cold ions and a prescribed entrance field.
module sheath_model_valley
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use sheath_model_constants, only: dp, i32, pi, eps0, qe, electron_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE, &
      SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_reservoir, only: fixed_reservoir_input, validate_connection_wind
  use sheath_model_mirror, only: magnetic_mirror
  use sheath_model_crossflow_emission, only: crossflow_emission, crossflow_secondaries, crossflow_reflection, &
      impact_flux
  use sheath_model_similarity, only: excludes_minimum
  use sheath_model_ions, only: ion_density_ratio, polytropic_ion_density_ratio, polytropic_ion_action, &
      polytropic_ion_interval_mean, polytropic_ion_edge_correction
  use sheath_model_quadrature, only: gauss_legendre_unit, dawson
  use sheath_model_numerics, only: solve_guarded_linear_system, solve_one_extra_row
  implicit none
  private
  public :: dark_action, resample_dark_layer
  public :: inner_layer, crossflow_secondaries, solve_crossflow_layer, similarity_drop_lower_bound
  ! Shared internally with the projected steady sheath.
  public :: valley_model, fit_valley, incident, panels, crossflow_reflection
  ! Shared internally with the linear exterior, whose outgoing half includes the reflected wind.
  public :: reflected_wind, reflection_breaks, fed_breaks, merged
  ! Shared internally with the exterior of the nonlinear edge condition.
  public :: emitted_vdf
  ! Shared internally with the layers whose wall sends electrons back.
  public :: set_reflection, sent_back, shifted_speed, panel_values, turned_breaks, turned_electrons

  !> Floating Debye layer, voltages relative to the unperturbed wind.
  !! exterior is the edge condition the layer was solved with, 'nonlinear'
  !! or 'linear' (solve_crossflow_layer).
  !! branch is 'A' (the lowest potential is a minimum inside the layer, at
  !! minimum_height_m), 'C' (the potential rises from the wall:
  !! minimum_height_m is zero, minimum_potential_v equals wall_potential_v
  !! and the full emitted flux escapes) or 'B' (the potential falls from the
  !! wall to the edge: minimum_potential_v equals edge_potential_v and
  !! minimum_height_m is the last z_m). The minimum belongs to the inner
  !! layer, so it can be above the undisturbed wind. escaping_flux_m2_s is
  !! the emitted flux that crosses it.
  !! In branch B the exterior returns the slowest of the escaping emitted
  !! electrons to the edge. returned_flux_m2_s is their flux and
  !! returned_speed_mps the inward speed at the edge below which the
  !! incident electrons are these; both are zero in the other branches. The
  !! wall current vanishes with the wind flux plus returned_flux_m2_s
  !! entering and escaping_flux_m2_s leaving.
  !! With a reflecting wall (crossflow_reflection) reflected_flux_m2_s is the wind electron flux the wall
  !! sends back. It crosses the minimum outward at the speeds it came in with, and is counted with the wind
  !! in electron_density_m3 and not in emitted_electron_density_m3 or escaping_flux_m2_s. The wall current
  !! vanishes with the wind flux less reflected_flux_m2_s absorbed. Emitted electrons that turn before the
  !! minimum are sent back as well; that is in emitted_electron_density_m3 only. Where the layer moves over the
  !! surface the speeds are not the same, and over one that it approaches these electrons can pass the minimum
  !! then: they count as sent back.
  !! Speeds are positive inward. The nodes and weights integrate over speed
  !! at the edge; wind_inward_speed_mps is the speed in the unperturbed wind
  !! of the orbit that enters at each node (with the linear exterior, to
  !! first order in the edge perturbation). It is NaN at the nodes of
  !! returned emitted electrons, and negative where the orbit left the wind
  !! moving outward and was overtaken by the disturbance.
  !! ion_density_change is the largest |n_i/n_0 - 1| the steady ion
  !! law would give at these voltages, a check on assuming n_i constant.
  !! The grid covers the wall to within 1.e-4 of the edge-to-minimum
  !! voltage span (within 1.e-3 of the wall-to-edge span in branch B, where
  !! the approach to the edge is algebraic). E is positive outward.
  !! similarity_minimum_excluded tests, for branch A with the nonlinear
  !! exterior, the additional hypothesis of a smooth constant-density
  !! exterior depending only on z/t. True rules out matching at an interior
  !! global minimum under these assumptions. False gives no conclusion and
  !! is also returned where the test is not made. This test is numerical
  !! and specific to this candidate. It does not apply to finite Debye length.
  type :: inner_layer
    character(len=9) :: exterior = ''
    character(len=1) :: branch = ''
    real(dp) :: edge_potential_v, minimum_potential_v, wall_potential_v, minimum_height_m
    real(dp) :: escaping_flux_m2_s, ion_density_change
    ! Gross secondary source along the field before recapture, and its ratio to absorbed wind flux.
    real(dp) :: secondary_flux_m2_s = 0.0_dp, secondary_yield = 0.0_dp
    real(dp) :: returned_flux_m2_s = 0.0_dp, returned_speed_mps = 0.0_dp
    real(dp) :: reflected_flux_m2_s = 0.0_dp
    real(dp), allocatable :: inward_speed_mps(:), speed_weights_mps(:), inward_vdf_s_m4(:), wind_inward_speed_mps(:)
    logical :: similarity_minimum_excluded = .false.
    real(dp), allocatable :: z_m(:), potential_v(:), electric_field_v_m(:)
    real(dp), allocatable :: electron_density_m3(:), emitted_electron_density_m3(:)
  end type inner_layer

  type :: valley_model
    integer :: order
    logical :: linear_exterior, line_contact = .false.
    logical :: reduced_wind = .false.
    real(dp) :: start_a, start_b
    real(dp), allocatable :: start_shift(:)
    ! Nodes and weights of the nearby layer that start_shift belongs to (follow); not allocated for the shift of
    ! predict_contact, whose panels coincide with those of m.
    real(dp), allocatable :: start_speed(:), start_weight(:)
    ! (cs_cold / ion entry speed)^2 inside an accelerating layer, zero for frozen ions.
    real(dp) :: ion_response = 0
    ! Polytropic ion temperature ratio T_i_edge / Te and polytropic index gamma >= 1.
    real(dp) :: ion_tau = 0, ion_gamma = 1
    ! Field energy at the incoming edge in units n0*Te, including the factor 1/2.
    real(dp) :: edge_energy = 0
    real(dp), allocatable :: inner(:)
    real(dp) :: n0, v0, temp, drift, far_stress
    real(dp), allocatable :: fraction(:), mean(:), sigma(:), tail(:)
    type(crossflow_emission) :: source
    type(crossflow_reflection) :: reflection
    ! Speed at which the layer moves outward over the reflecting surface, that of approach_ev in the units of v0.
    real(dp) :: climb = 0
    ! Used by the layer that is solved together with its exterior (sheath_model_joint_layer) only.
    type(magnetic_mirror) :: mirror
  end type valley_model

  type :: trial
    ! a = wall minus minimum, b^2/2 = edge minus minimum.
    real(dp) :: a, b, edge, wind_stress
    ! q and flux hold the emitted nodes first (primary of them) and then the wind electrons the wall
    ! reflects, on the nodes of reflected_nodes: out is their edge speed, wu its product with the weight,
    ! panel the incident panel above b of each and lift the reflected fraction times the Lagrange weights
    ! on the nodes of that panel. The nodes of fed_nodes follow. head is the number of nodes before the panel
    ! that begins at rest at the minimum, and span the speed there at its end (zero without such a panel).
    integer :: primary = 0, head = 0
    real(dp) :: span = 0
    real(dp), allocatable :: u(:), w(:), initial(:), f(:), q(:), flux(:), wind(:), out(:), wu(:), lift(:, :)
    integer, allocatable :: panel(:)
  end type trial

  !> A distribution on the Gauss nodes of the panels between edges, for its interpolation (value_at).
  type :: panel_values
    real(dp), allocatable :: edges(:), f(:), node(:), bary(:)
  end type panel_values

  ! Shares of the electrons after several returns from the wall are followed down to this.
  real(dp), parameter :: negligible = 1.e-10_dp
  integer, parameter :: intervals = 128, predictor_order = 6
  ! Quadrature orders of the two grids that must agree. The second one is that of the returned layer.
  integer, parameter :: grid_orders(2) = [12, 16]

  ! The dark C solution is independent of density when expressed in
  ! local units. Save the Poisson integral on the entire Simpson grid,
  ! including odd nodes. A different entrance field changes the width.
  type :: dark_action
    private
    logical :: valid = .false.
    real(dp) :: drop(0:2*intervals), rise(0:2*intervals)
  end type
  real(dp), parameter :: inner(*) = [0.0_dp, 0.0001_dp, 0.003_dp, 0.04_dp, 0.2_dp, 0.6_dp, 1.0_dp]
  ! The linear exterior resolves the integrable logarithm at the change of origin.
  real(dp), parameter :: linear_inner(*) = [inner(:size(inner) - 1), 0.92_dp, 0.99_dp, 0.999_dp, 0.9999_dp, &
      0.99999_dp, 0.999999_dp, 1.0_dp]
  ! Starts (scale of the incident speed shift, a, b) of the two branches: an inner valley, then a wall minimum.
  real(dp), parameter :: starts(3, 4) = reshape([0.3_dp, 0.25_dp, 0.4_dp, 0.1_dp, 0.4_dp, 0.5_dp, &
      0.15_dp, 0.0_dp, 1.35_dp, 0.05_dp, 0.0_dp, 0.55_dp], [3, 4])
  ! Last starts of the inner valley, for a valley that nearly merges into the edge (cold wind, small b).
  real(dp), parameter :: shallow_starts(3, 2) = reshape([0.1_dp, 1.5_dp, 0.03_dp, 0.1_dp, 1.5_dp, 0.003_dp], [3, 2])
  ! Edge-to-valley speeds b tried from the marginal layer, and the limit c of the returned electrons that stands
  ! for none in it.
  real(dp), parameter :: marginal_drops(*) = [0.05_dp, 0.02_dp, 0.008_dp, 0.003_dp]
  real(dp), parameter :: marginal_limit = 1.e-6_dp
  ! The marginal layer stands for an unresolved shallow valley up to this excess of the phase-space density
  ! ratio. Its wind map then folds below a speed of the order of the valley speed b, which stays under
  ! marginal_fold.
  real(dp), parameter :: marginal_ratio = 2.5e-3_dp, marginal_fold = 2.e-2_dp
  ! Below this excess the starts from the marginal layer are the only further ones tried.
  real(dp), parameter :: marginal_seeded = 0.05_dp

  !> Grids of the layer with returned emitted electrons (branch B): wind speeds above the limit c (s = u - c),
  !! returned speeds x = u/c and outgoing emitted speeds q, with the principal-value matrices on s and x. gram is
  !! transpose(hw) times hw, from which the normal equations of the wind are assembled.
  type :: returned_model
    real(dp), allocatable :: s_edges(:), s(:), ws(:), hw(:, :), hwt(:, :), gram(:, :), x_edges(:), x(:), wx(:), hx(:, :)
    real(dp), allocatable :: q_edges(:), q(:), wq(:)
  end type returned_model

  !> One evaluation of the branch B equations: the band (c, p), a = wall minus edge, the distributions on the
  !! three grids and the residuals.
  type :: returned_state
    logical :: finite = .false.
    real(dp) :: c, a, p(5), neutrality, current, edge
    real(dp), allocatable :: u(:), shift(:), fw(:), df(:), dr(:), t(:), wt(:), fb(:), g(:), wind(:)
    real(dp), allocatable :: re(:), pv(:), left(:), q(:), wq(:)
  end type returned_state

contains

  !> Necessary edge-to-exterior drop in V. The potential depends only
  !! on z/t and the incident orbits lead directly to the initial wind.
  !! Both velocity axes are positive inward. Test two, three or four
  !! well-separated pairs using the separation, fraction or cross ratio.
  !! Hold the edge speeds fixed. Allow independent absolute errors in
  !! the corresponding wind speeds. A zero bound gives no exclusion.
  subroutine similarity_drop_lower_bound(inward_speed_mps, wind_inward_speed_mps, wind_speed_error_mps, &
      drop_v, status, message, electron_mass_kg)
    real(dp), intent(in) :: inward_speed_mps(:), wind_inward_speed_mps(:), wind_speed_error_mps
    real(dp), intent(out) :: drop_v
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: electron_mass_kg
    real(dp) :: me, err, target, du(3), r(4), lo, hi, x
    integer :: n, j
    drop_v = 0.0_dp
    status = SHEATH_INVALID_ARGUMENT
    me = electron_mass
    if (present(electron_mass_kg)) me = electron_mass_kg
    message = 'Require finite nonnegative wind speed error and positive electron mass.'
    if (.not. ieee_is_finite(wind_speed_error_mps) .or. .not. ieee_is_finite(me)) return
    if (wind_speed_error_mps < 0 .or. me <= 0) return
    message = 'Supply two to four increasing pairs of finite velocities with positive edge speeds.'
    n = size(inward_speed_mps)
    if (n < 2 .or. n > 4 .or. size(wind_inward_speed_mps) /= n) return
    associate (u => inward_speed_mps, w => wind_inward_speed_mps)
      if (.not. all(ieee_is_finite(u)) .or. .not. all(ieee_is_finite(w))) return
      if (u(1) <= 0 .or. any(u(2:) <= u(:n - 1)) .or. any(w(2:) <= w(:n - 1))) return
      status = SHEATH_OK
      message = ''
      err = wind_speed_error_mps + 16*epsilon(me)*max(u(n), abs(w(1)), abs(w(n)))
      target = comparison(w(2:) - w(:n - 1), err)
      du(:n - 1) = u(2:) - u(:n - 1)
      if (target <= comparison(du(:n - 1), 0.0_dp)) return
      ! For any lower voltage phi_b, r^2 = (z/t+u)^2 - 2e(phi-phi_b)/m.
      ! The comparison at the edge increases with the trial drop. Use
      ! the slowest kinetic energy as unit, rationalizing root differences.
      lo = 0.0_dp
      hi = 1.0_dp
      do j = 1, 52
        x = 0.5_dp*(lo + hi)
        r(:n) = u*sqrt(1 - x*(u(1)/u)**2)
        if (target > comparison(du(:n - 1)*((u(2:) + u(:n - 1))/(r(2:n) + r(:n - 1))), 0.0_dp)) then
          lo = x
        else
          hi = x
        end if
      end do
      drop_v = 0.5_dp*(me/qe)*u(1)*u(1)*lo
    end associate
  end subroutine similarity_drop_lower_bound

  pure real(dp) function comparison(d, error)
    !! The minimum cross ratio occurs for the shifts (+,-,+,-) times
    !! the uncertainty, leaving both denominators unchanged.
    real(dp), intent(in) :: d(:), error
    comparison = max(0.0_dp, d(1) - 2*error)
    if (size(d) >= 2) comparison = comparison/(d(1) + d(2))
    if (size(d) == 3) comparison = comparison*(max(0.0_dp, d(3) - 2*error)/(d(2) + d(3)))
  end function comparison

  !> Zero-current inner layer of the cross-flow model. Assumes
  !! normal or negligible B, constant ion density, a quasineutral exterior
  !! and a locally stationary Debye layer, and integrates Poisson through
  !! the layer. exterior selects the condition on the electrons that enter
  !! at the sheath edge. 'nonlinear' (default): each incident orbit leads
  !! back to the unperturbed wind and carries both f and its Cauchy
  !! transform; no geometry, elapsed time or outer potential enters, and a
  !! root that would need incident orbits returning from the exterior is
  !! rejected. 'linear': the steady linear response of the exterior without
  !! incoming modes, on which solve_crossflow_sphere and solve_crossflow_disk
  !! build their exterior. A root cannot establish existence of the
  !! exterior profile or its stability.
  !! start is a layer of a nearby input, such as the previous step of a
  !! slowly moving sun. Both grids first follow its root (branch A or C,
  !! same exterior) and make every test on the result; when that fails, the
  !! search runs as without start. Another layer only costs that attempt.
  !! reflection makes the wall send back a fraction of the electrons that strike it, wherever they come from, at the
  !! normal energy they arrive with. The layer is then a valley or rises from the wall (branch A or C); the falling
  !! layer (branch B) and the similarity test are not implemented with it.
  subroutine solve_crossflow_layer(input, result, status, message, exterior, secondaries, start, reflection)
    type(fixed_reservoir_input), intent(in) :: input
    type(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    character(len=*), intent(in), optional :: exterior
    type(crossflow_secondaries), intent(in), optional :: secondaries
    type(inner_layer), intent(in), optional :: start
    type(crossflow_reflection), intent(in), optional :: reflection
    type(valley_model) :: m
    logical :: linear
    linear = .false.
    if (present(exterior)) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'exterior must be nonlinear or linear.'
      if (trim(exterior) /= 'nonlinear' .and. trim(exterior) /= 'linear') return
      linear = trim(exterior) == 'linear'
    end if
    call fit_valley(input, linear, m, result, status, message, secondaries, start=start, reflection=reflection)
  end subroutine solve_crossflow_layer

  subroutine fit_valley(input, linear_exterior, m, result, status, message, secondaries, line_mobile_ions, line_field, &
      actions, mobile_ions, start, reflection)
    type(crossflow_secondaries), intent(in), optional :: secondaries
    type(crossflow_reflection), intent(in), optional :: reflection
    type(dark_action), optional, intent(out) :: actions(2)
    logical, intent(in), optional :: line_mobile_ions, mobile_ions
    real(dp), intent(in), optional :: line_field
    type(inner_layer), intent(in), optional :: start
    type(fixed_reservoir_input), intent(in) :: input
    logical, intent(in) :: linear_exterior
    type(valley_model), intent(out) :: m
    type(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(inner_layer) :: coarse
    real(dp), allocatable :: original_tail(:)
    real(dp) :: cutoff, r(3), energy, pressure, ratio(3), field_unit
    integer :: j
    integer(i32) :: first_status
    character(len=len(message)) :: first_message

    call validate_connection_wind(input, status, message)
    if (status /= SHEATH_OK) return
    m%n0 = input%ion_density_m3
    j = lbound(input%electrons, 1) + maxloc(input%electrons%density_m3, dim=1) - 1
    m%temp = input%electrons(j)%temperature_ev
    m%linear_exterior = linear_exterior
    m%line_contact = present(line_mobile_ions)
    if (present(line_mobile_ions)) then
      if (line_mobile_ions) then
        if (.not. linear_exterior .or. input%ion_pressure_factor < 1._dp) then
          status = SHEATH_INVALID_ARGUMENT
          message = 'An accelerating field-line layer requires a linear exterior and polytropic index >= 1.'
          return
        end if
        m%ion_response = qe*m%temp/(input%ion_mass_kg*input%ion_entry_speed_mps**2)
        m%ion_tau = input%ion_temperature_ev/m%temp
        m%ion_gamma = input%ion_pressure_factor
        if (m%ion_tau > 0._dp .and. m%ion_gamma*m%ion_response*m%ion_tau >= 1._dp) then
          status = SHEATH_INVALID_ARGUMENT
          message = 'Polytropic field-line layer requires ion entry speed above the ion thermal sound speed.'
          return
        end if
      end if
    end if
    if (present(mobile_ions)) then
      if (mobile_ions) then
        if (input%ion_temperature_ev /= 0) then
          status = SHEATH_INVALID_ARGUMENT
          message = 'Cold-ion acceleration in the cross-flow layer requires zero ion temperature.'
          return
        end if
        m%ion_response = qe*m%temp/(input%ion_mass_kg*input%ion_entry_speed_mps**2)
      end if
    end if
    if (present(line_field)) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'The imposed field must be a finite magnitude on a moving ion contact.'
      if (.not. ieee_is_finite(line_field)) return
      if (line_field < 0 .or. line_field > sqrt(huge(1._dp))) return
      if (line_field > 0 .and. m%ion_response <= 0) return
      m%edge_energy = 0.5_dp*line_field**2
    end if
    if (linear_exterior) then
      m%inner = linear_inner
    else
      m%inner = inner
    end if
    m%v0 = sqrt(qe*m%temp/input%electron_mass_kg)
    m%drift = input%ion_entry_speed_mps/m%v0
    m%fraction = input%electrons%density_m3/m%n0
    m%mean = input%electrons%drift_mps/m%v0
    m%sigma = sqrt(input%electrons%temperature_ev/m%temp)
    m%far_stress = dot_product(m%fraction, m%mean**2 + m%sigma**2)
    call m%source%initialize(input%emission, input%electron_mass_kg, m%n0*m%v0)
    status = SHEATH_INVALID_ARGUMENT
    if (present(reflection)) then
      message = 'Wall reflection requires increasing energies >= 0 and fractions from 0 to below 1.'
      if (.not. reflection%valid()) return
      call set_reflection(m, reflection)
    end if
    if (present(secondaries)) m%source%law = secondaries
    associate (law => m%source%law)
      message = 'Invalid cross-flow secondary yield, peak energy or temperature.'
      if (.not. law%valid()) return
      if (law%peak_yield > 0) then
        message = 'Cross-flow secondaries need the linear exterior beside binned emission or over a moving surface.'
        if ((m%source%binned .or. law%approach_ev /= 0) .and. .not. linear_exterior) return
        if (law%perpendicular_temperature_ev == 0 .and. all(input%electrons%temperature_ev == m%temp)) then
          law%perpendicular_temperature_ev = m%temp
        end if
      else if (m%source%total <= 0) then
        message = 'A steady layer requires positive emission.'
        ! The experimental field-line limit has no emitted population
        ! after sunset. The linear C equations remain regular there.
        if (.not. m%line_contact .or. .not. linear_exterior .or. m%source%binned) return
        if (m%source%temperature <= 0 .or. m%source%total < 0) return
      end if
    end associate
    cutoff = maxval(m%mean + 8.5_dp*m%sigma)
    m%tail = [0.0003_dp, 0.01_dp, 0.08_dp, 0.25_dp, 0.75_dp, 1.5_dp, 3.0_dp, 5.0_dp, 8.0_dp]
    do while (m%tail(size(m%tail)) < cutoff)
      m%tail = [m%tail, 1.5_dp*m%tail(size(m%tail))]
    end do
    if (m%line_contact .and. m%drift >= 1) original_tail = m%tail
    ! At two thermal speeds the counter-streaming tail becomes small.
    ! Try the projected wall minimum first in this limit. A failed
    ! attempt still gets the full velocity search, with both grids.
    m%reduced_wind = m%line_contact .and. m%drift >= 2
    call resolve_beams(m)
    ! Use the predictor and direct elimination while the drift energy
    ! is below one electron temperature. Near a vanishing reflected
    ! beam the two full solves start independently.
    if (m%line_contact .and. m%drift < sqrt(2._dp)) call predict_contact(m)
    if (present(start) .and. .not. m%line_contact) call follow(m, start)
    call both(.false.)
    if (allocated(m%start_shift)) then
      deallocate (m%start_shift)
      if (allocated(m%start_speed)) deallocate (m%start_speed, m%start_weight)
      if (status /= SHEATH_OK) call both(.false.)
    end if
    if (status /= SHEATH_OK .and. allocated(original_tail)) then
      first_status = status
      first_message = message
      call move_alloc(original_tail, m%tail)
      m%reduced_wind = .not. m%reduced_wind
      call resolve_beams(m)
      call both(.false.)
      if (status /= SHEATH_OK .and. m%reduced_wind) then
        status = first_status
        message = first_message
      end if
    end if
    if (status /= SHEATH_OK .and. .not. linear_exterior .and. .not. m%reflection%active()) then
      ! Next to the transition between A and B neither a valley nor returned electrons are resolved.
      first_status = status
      first_message = message
      call both(.true.)
      if (status /= SHEATH_OK) then
        status = first_status
        message = first_message
      end if
    end if
    if (status /= SHEATH_OK) return
    r = [result%edge_potential_v, result%minimum_potential_v, result%wall_potential_v]
    energy = input%ion_mass_kg*input%ion_entry_speed_mps**2/(2*qe)
    pressure = input%ion_temperature_ev*input%ion_pressure_factor
    ! In the mobile trial the incident speed is prescribed at the edge.
    if (m%ion_response > 0) then
      r = r - r(1)
      do j = 1, 3
        ratio(j) = polytropic_ion_density_ratio(-r(j)/m%temp, m%ion_response, m%ion_tau, m%ion_gamma)
      end do
    else
      do j = 1, 3
        ratio(j) = ion_density_ratio(r(j), energy, pressure)
      end do
    end if
    if (.not. all(ieee_is_finite(ratio))) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'Inner voltages block the assumed ion beam.'
      return
    end if
    result%ion_density_change = maxval(abs(ratio - 1))
    result%similarity_minimum_excluded = coarse%similarity_minimum_excluded .and. result%similarity_minimum_excluded

  contains

    !> Solve at both quadrature orders and require agreement; marginal takes the marginal layer instead. The
    !! two orders run together when built with OpenMP and given more than one thread.
    subroutine both(marginal)
!$    use omp_lib, only: omp_get_max_threads, omp_in_parallel
      logical, intent(in) :: marginal
      type(valley_model) :: models(2)
      type(inner_layer) :: layers(2)
      type(dark_action) :: saved(2)
      integer(i32) :: codes(2)
      character(len=len(message)) :: texts(2)
      integer :: k
      logical :: together
      models = m
      models%order = grid_orders
      ! A small barrier is particularly sensitive to velocity quadrature.
      if (m%reduced_wind) models%order = [20, 24]
      m%order = models(2)%order
      together = .false.
!$    together = omp_get_max_threads() > 1 .and. .not. omp_in_parallel()
      if (together) then
        !$omp parallel do schedule(static, 1)
        do k = 1, 2
          call at_order(models(k), marginal, layers(k), codes(k), texts(k), saved(k))
        end do
        !$omp end parallel do
      else
        call at_order(models(1), marginal, layers(1), codes(1), texts(1), saved(1))
        codes(2) = codes(1)
        texts(2) = texts(1)
        if (codes(1) == SHEATH_OK) call at_order(models(2), marginal, layers(2), codes(2), texts(2), saved(2))
      end if
      k = merge(2, 1, codes(1) == SHEATH_OK)
      status = codes(k)
      message = texts(k)
      if (status /= SHEATH_OK) return
      coarse = layers(1)
      result = layers(2)
      m%source%secondary = models(2)%source%secondary
      call compare_layers()
      ! An A/C transition can be unresolved in height when the wall
      ! and minimum coincide to the absolute voltage tolerance. Keep
      ! the finer layer and test against the next independent grid.
      do while (status /= SHEATH_OK .and. m%line_contact .and. m%order < 24)
        if (max(coarse%wall_potential_v - coarse%minimum_potential_v, &
            result%wall_potential_v - result%minimum_potential_v) > 1.e-5_dp) exit
        models(2)%order = m%order + 4
        saved(1) = saved(2)
        call at_order(models(2), marginal, layers(1), codes(1), texts(1), saved(2))
        if (codes(1) /= SHEATH_OK) return
        m%order = models(2)%order
        m%source%secondary = models(2)%source%secondary
        coarse = result
        result = layers(1)
        status = SHEATH_OK
        message = texts(1)
        call compare_layers()
      end do
      if (present(actions)) actions = saved
    end subroutine both

    subroutine compare_layers()
      field_unit = sqrt(m%temp*qe*m%n0/eps0)
      if (coarse%branch /= result%branch) then
        status = SHEATH_NUMERICAL_FAILURE
        message = 'Inner branch is sensitive to velocity quadrature.'
        return
      end if
      if (.not. (abs(coarse%edge_potential_v - result%edge_potential_v) <= 1.e-5_dp &
          + 5.e-4_dp*abs(result%edge_potential_v) .and. &
          abs(coarse%secondary_yield - result%secondary_yield) <= 1.e-7_dp + 5.e-4_dp*result%secondary_yield .and. &
          agree(coarse%potential_v, result%potential_v, 1.e-5_dp) .and. agree(coarse%z_m, result%z_m, 1.e-5_dp) .and. &
          agree(coarse%electric_field_v_m, result%electric_field_v_m, 5.e-4_dp*field_unit) .and. &
          agree(coarse%electron_density_m3, result%electron_density_m3, 5.e-4_dp*m%n0) .and. &
          agree(coarse%emitted_electron_density_m3, result%emitted_electron_density_m3, 5.e-4_dp*m%n0))) then
        status = SHEATH_NUMERICAL_FAILURE
        message = 'Steady layer is sensitive to velocity quadrature.'
      end if
    end subroutine compare_layers
  end subroutine fit_valley

  !> The layer at the quadrature order of m: the root search, or the marginal layer.
  subroutine at_order(m, marginal, result, status, message, action)
    type(dark_action), intent(out) :: action
    type(valley_model), intent(inout) :: m
    logical, intent(in) :: marginal
    type(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: energy(:), flux(:), comp(:, :), total_comp(:), u_base(:), u_shift(:), y_comp(:)
    real(dp) :: barrier, cut, target, previous, residual, last_residual, candidate_flux, gain, part
    integer :: k, first, j, nc

    ! Close the gross secondary flux separately at each quadrature order. For each
    ! trial solve the full layer, including the two spectra on both sides of the minimum.
    associate (source => m%source, law => m%source%law)
      source%secondary = 0
      if (source%total == 0 .and. .not. m%line_contact) source%secondary = m%drift*min(law%peak_yield, 0.5_dp)
      previous = 0
      last_residual = 0
      do k = 1, 20
        if (m%reduced_wind) then
          call drifting_minimum(m, result, status, message)
        else if (marginal) then
          call marginal_layer(m, result, status, message)
        else
          call solve(m, result, status, message, action)
        end if
        if (status /= SHEATH_OK .or. law%peak_yield == 0) return
        ! Only wind electrons passing the minimum strike the wall. In B the
        ! separate low-speed band returning from outside is not incident wind.
        barrier = result%wall_potential_v - result%minimum_potential_v
        cut = result%edge_potential_v - result%minimum_potential_v
        associate (v => result%inward_speed_mps, w => result%speed_weights_mps, f => result%inward_vdf_s_m4, &
            v_inf => result%wind_inward_speed_mps)
          first = count(v <= max(result%returned_speed_mps, m%v0*sqrt(2*cut/m%temp))) + 1
          energy = max(0.0_dp, 0.5_dp*m%temp*(v(first:)/m%v0)**2 - cut) + barrier
          flux = v(first:)*w(first:)*f(first:)/(m%n0*m%v0)
          ! Electrons the wall reflects release no secondaries.
          if (m%climb /= 0) then
            flux = flux*(1 - m%reflection%at(m%temp*surface_energy(energy/m%temp, -m%climb)))
          else if (m%reflection%active()) then
            flux = flux*(1 - m%reflection%at(energy))
          end if
          if (law%perpendicular_temperature_ev > 0) then
            call impact_flux(law, energy, flux, target)
          else
            nc = size(m%mean)
            if (allocated(comp)) deallocate (comp, total_comp)
            allocate (comp(size(flux), nc), total_comp(size(flux)))
            if (m%linear_exterior) then
              u_base = v(first:)/m%v0
              u_shift = (v_inf(first:) - v(first:))/m%v0
              do j = 1, nc
                y_comp = (u_base - m%mean(j))/m%sigma(j)
                comp(:, j) = max(0.0_dp, m%fraction(j)/m%sigma(j)*exp(-0.5_dp*y_comp**2)*(1.0_dp - y_comp*u_shift/m%sigma(j)))
              end do
            else
              u_base = v_inf(first:)/m%v0
              do j = 1, nc
                y_comp = (u_base - m%mean(j))/m%sigma(j)
                comp(:, j) = m%fraction(j)/m%sigma(j)*exp(-0.5_dp*y_comp**2)
              end do
            end if
            total_comp = sum(comp, dim=2)
            target = 0
            do j = 1, nc
              call impact_flux(law, energy, merge(flux*comp(:, j)/max(total_comp, tiny(1.0_dp)), flux*m%fraction(j), &
                  total_comp > 0), part, perpendicular_ev=m%temp*m%sigma(j)**2)
              target = target + part
            end do
          end if
        end associate
        if (.not. ieee_is_finite(target) .or. sum(flux) <= 0) exit
        residual = target - source%secondary
        if (abs(residual) <= 1.e-9_dp*max(target, tiny(1.0_dp))) then
          result%secondary_flux_m2_s = source%secondary*m%n0*m%v0
          result%secondary_yield = source%secondary/sum(flux)
          return
        end if
        ! First predict the feedback from floating current at fixed barrier.
        ! Then use the secant of the fully recomputed residual.
        gain = target/sum(flux)*exp(-barrier/law%temperature_ev)
        candidate_flux = source%secondary + residual/max(0.5_dp, 1 - gain)
        if (k > 1 .and. residual /= last_residual) then
          candidate_flux = source%secondary - residual*(source%secondary - previous)/(residual - last_residual)
        end if
        if (candidate_flux <= 0 .or. .not. ieee_is_finite(candidate_flux)) candidate_flux = target
        previous = source%secondary
        last_residual = residual
        source%secondary = candidate_flux
      end do
    end associate
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Cross-flow secondary emission did not converge.'
  end subroutine at_order

  pure logical function agree(coarse, fine, atol)
    real(dp), intent(in) :: coarse(:), fine(:), atol
    agree = size(coarse) == size(fine)
    if (agree) agree = all(abs(coarse - fine) <= atol + 5.e-4_dp*abs(fine))
  end function agree

  !> Refine near narrow components such as the strahl. Allow for the
  !! shift between the upstream and edge speeds. Check two quadrature
  !! orders separately, including when the subdivision limit is reached.
  subroutine resolve_beams(m)
    type(valley_model), intent(inout) :: m
    real(dp) :: low, high, refined(5*size(m%tail))
    integer :: i, j, k, n, parts
    n = 0
    low = 0
    do i = 1, size(m%tail)
      high = m%tail(i)
      parts = 1
      if (m%reduced_wind) parts = min(5, ceiling((high - low)/1.5_dp))
      do j = 1, size(m%mean)
        associate (d => m%mean(j), sigma => m%sigma(j))
          if (d + 8.5_dp*sigma > low .and. d - 8.5_dp*sigma - 2 < high) &
              parts = max(parts, ceiling(min(5.0_dp, (high - low)/(3.5_dp*sigma))))
        end associate
      end do
      do k = 1, parts
        n = n + 1
        refined(n) = low + (high - low)*k/parts
      end do
      low = high
    end do
    m%tail = refined(:n)
  end subroutine resolve_beams

  !> Real and imaginary boundary values for the initial Gaussian mixture.
  subroutine incident(m, speed, f, df, re, dr)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: speed(:)
    real(dp), intent(out) :: f(:), df(:)
    real(dp), intent(out), optional :: re(:), dr(:)
    real(dp) :: y(size(speed)), g(size(speed)), r(size(speed))
    integer :: j
    f = 0
    df = 0
    if (present(re)) re = 0
    if (present(dr)) dr = 0
    do j = 1, size(m%mean)
      associate (p => m%fraction(j), sigma => m%sigma(j))
        y = (speed - m%mean(j))/sigma
        g = p/(sigma*sqrt(2*pi))*exp(-0.5_dp*y*y)
        f = f + g
        df = df - y*g/sigma
        if (present(re) .or. present(dr)) then
          r = p/sigma*sqrt(2.0_dp)*dawson(y/sqrt(2.0_dp))
          if (present(re)) re = re + r
          if (present(dr)) dr = dr + (p/sigma - y*r)/sigma
        end if
      end associate
    end do
  end subroutine incident

  subroutine panels(edges, order, u, w)
    real(dp), intent(in) :: edges(:)
    integer, intent(in) :: order
    real(dp), allocatable, intent(out) :: u(:), w(:)
    real(dp) :: x(order), wt(order), h
    integer :: i, k
    allocate (u((size(edges) - 1)*order), w((size(edges) - 1)*order))
    call gauss_legendre_unit(order, x, wt)
    do i = 1, size(edges) - 1
      k = (i - 1)*order
      h = edges(i + 1) - edges(i)
      u(k + 1:k + order) = edges(i) + h*x
      w(k + 1:k + order) = h*wt
    end do
  end subroutine panels

  !> PV integral f(t)/(t-u) over incident t, minus the mirror on [0,b].
  !! Subtract f(u), differentiate the Gauss panel interpolant at the pole,
  !! then integrate the subtracted constant analytically.
  subroutine principal_value(u, w, b, order, h)
    real(dp), intent(in) :: u(:), w(:), b
    integer, intent(in) :: order
    real(dp), intent(out) :: h(:, :)
    real(dp) :: x(order), wt(order), bary(order), last, rows(size(u))
    integer :: i, j, k, l, first
    call gauss_legendre_unit(order, x, wt)
    bary = sqrt(x*(1 - x)*wt)
    bary(2 :: 2) = -bary(2 :: 2)
    last = u(size(u)) + (1 - x(order))*w(size(w))/wt(order)
    rows = 0
    do j = 1, size(u)
      l = 1 + mod(j - 1, order)
      ! Only the panel of the pole needs the interpolant correction.
      first = j - l
      h(:, j) = w(j)
      do k = 1, order
        i = first + k
        h(i, j) = h(i, j) - w(i)*bary(l)/bary(k)
      end do
      h(:j - 1, j) = h(:j - 1, j)/(u(j) - u(:j - 1))
      h(j, j) = 0
      h(j + 1:, j) = h(j + 1:, j)/(u(j) - u(j + 1:))
      if (u(j) < b) h(:, j) = h(:, j) - w(j)/(u + u(j))
      rows = rows + h(:, j)
    end do
    do i = 1, size(u)
      h(i, i) = h(i, i) + log((last - u(i))/(u(i) + b)) - rows(i)
    end do
  end subroutine principal_value

  !> Quadrature in the speed at the minimum. q and flux are independent
  !! of the incident mesh, with a panel boundary at each emitted bin edge.
  subroutine emitted(m, a, q, flux)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a
    real(dp), allocatable, intent(out) :: q(:), flux(:)
    real(dp), parameter :: thermal(*) = [0.0_dp, 0.1_dp, 0.5_dp, 1.5_dp, 3.0_dp, 6.0_dp, 10.0_dp]
    real(dp), parameter :: cuts(*) = [0.006_dp, 0.02_dp, 0.06_dp, 0.15_dp, 0.33_dp, 0.72_dp, 1.5_dp, 3.0_dp]
    real(dp), allocatable :: edges(:)
    integer :: i, j
    if (m%line_contact .and. m%source%silent()) then
      allocate (q(0), flux(0))
      return
    end if
    if (m%source%binned) then
      edges = [0.0_dp, m%source%edge_speeds(m%temp, a, 0._dp)]
      if (m%source%secondary > 0) edges = merged(edges, thermal*sqrt(m%source%law%temperature_ev/m%temp))
      ! Broad bins across the barrier can give a spurious near-zero root.
      ! Resolve q/hypot(q,b) also for small passing speeds and small b.
      do i = 1, size(cuts)
        j = count(edges < cuts(i))
        if (j == size(edges)) exit
        if (edges(j + 1) /= cuts(i)) edges = [edges(:j), cuts(i), edges(j + 1:)]
      end do
      call panels(edges, m%order/2, q, flux)
    else
      edges = thermal*sqrt(m%source%temperature/m%temp)
      if (m%source%secondary > 0) edges = merged(edges, thermal*sqrt(m%source%law%temperature_ev/m%temp))
      call panels(edges, m%order, q, flux)
    end if
    do j = 1, size(q)
      flux(j) = flux(j)*q(j)*m%temp*m%source%differential(m%temp*(a + 0.5_dp*q(j)**2))
    end do
  end subroutine emitted

  !> The PV invariant at each incoming speed, neutrality, zero current and
  !! vanishing field at the minimum. The last condition is a stress balance.
  subroutine evaluate(m, x, wall_minimum, s, r, jac)
    logical, intent(in) :: wall_minimum
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: x(:)
    type(trial), intent(out) :: s
    real(dp), intent(out) :: r(:)
    real(dp), intent(out), optional :: jac(:, :)
    real(dp), allocatable :: h(:, :), df(:), re(:), dr(:), density(:), current(:), stress(:), at_min(:)
    real(dp) :: gain
    integer :: i, j, k, l, n

    n = size(x) - merge(1, 2, wall_minimum)
    s%a = 0
    if (.not. wall_minimum) s%a = exp(x(n + 1))
    s%b = exp(x(size(x)))
    allocate (h(n, n), s%f(n), df(n), re(n), dr(n), s%wind(size(r)))
    call panels([s%b*m%inner, s%b + m%tail], m%order, s%u, s%w)
    s%initial = s%u + x(:n)
    if (m%linear_exterior) then
      ! The incoming perturbation is tangent to the complex Cauchy
      ! transform of the wind. x(:n) is not a finite orbit shift.
      call incident(m, s%u, s%f, df, re, dr)
      s%f = s%f + df*x(:n)
      re = re + dr*x(:n)
    else
      call incident(m, s%initial, s%f, df, re, dr)
    end if
    associate (u => s%u, w => s%w, b => s%b, f => s%f)
      call principal_value(u, w, b, m%order, h)
      density = merge(2*w, w, u < b)
      current = merge(w*u, 0.0_dp, u > b)
      stress = density*u*u
      s%wind_stress = dot_product(stress, f)
      s%wind(:n) = matmul(h, f) + re
      s%wind(n + 1) = dot_product(density, f)
      s%wind(n + 2) = dot_product(current, f) - m%drift
      if (.not. wall_minimum) then
        ! Reflected particles never reach the minimum. Limit the square
        ! root to the transmitted panels, even under vectorization.
        k = count(u <= b) + 1
        allocate (at_min(n))
        at_min(:k - 1) = 0.0_dp
        at_min(k:) = current(k:)*sqrt(u(k:)**2 - b*b)
        s%wind(n + 3) = dot_product(stress - at_min, f)
      end if
      call add_emission(m, s, wall_minimum, r)
      if (present(jac)) then
        do j = 1, n
          jac(:n, j) = h(:, j)*df(j)
          jac(j, j) = jac(j, j) + dr(j)
        end do
        jac(n + 1, :n) = density*df
        jac(n + 2, :n) = current*df
        if (.not. wall_minimum) jac(n + 3, :n) = (stress - at_min)*df/(b*b)
        if (allocated(s%out)) then
          ! The reflected nodes of add_emission are linear in f on the nodes of their incident panel.
          k = count(u <= b)
          do i = 1, size(s%out)
            do l = 1, m%order
              j = k + (s%panel(i) - 1)*m%order + l
              gain = s%wu(i)*s%lift(l, i)*df(j)
              jac(:n, j) = jac(:n, j) - (gain/s%out(i))/(u + s%out(i))
              jac(n + 1, j) = jac(n + 1, j) + gain/s%out(i)
              jac(n + 2, j) = jac(n + 2, j) - gain
              if (.not. wall_minimum) jac(n + 3, j) = jac(n + 3, j) + &
                  gain*(s%out(i) - sqrt(s%out(i)**2 - b*b))/(b*b)
            end do
          end do
        end if
      end if
    end associate
  end subroutine evaluate

  ! Changing only the wall barrier a leaves the grid, wind and principal-value integral unchanged.
  subroutine add_emission(m, s, wall_minimum, r)
    type(valley_model), intent(in) :: m
    type(trial), intent(inout) :: s
    logical, intent(in) :: wall_minimum
    real(dp), intent(out) :: r(:)
    real(dp), allocatable :: v(:), back(:), q(:), weight(:)
    real(dp) :: ion_act
    logical :: ion_ok
    integer :: n, j, k
    n = size(s%u)
    call emitted(m, s%a, s%q, s%flux)
    s%primary = size(s%q)
    if (m%reflection%active()) then
      ! The wall returns part of the transmitted wind: more outgoing nodes, with the speed sqrt(v^2 - b^2) at the
      ! minimum where v is that at the edge. Without a motion of the layer over the surface it is the speed u they
      ! came with, and the wall energy is a + (u^2 - b^2)/2.
      k = count(s%u <= s%b)
      call reflected_nodes(m, s%a, s%b, s%out, s%wu, s%panel, s%lift, s%span)
      allocate (back(size(s%out)))
      do j = 1, size(back)
        n = k + (s%panel(j) - 1)*m%order
        back(j) = s%wu(j)*dot_product(s%lift(:, j), s%f(n + 1:n + m%order))
      end do
      n = size(s%u)
      s%q = [s%q, sqrt(s%out**2 - s%b**2)]
      s%flux = [s%flux, back]
      s%head = s%primary
      if (m%climb < 0) then
        s%head = size(s%q)
        call fed_nodes(m, s%a, q, weight, back, s%span)
        s%q = [s%q, q]
        s%flux = [s%flux, weight*back]
        s%wu = [s%wu, weight]
      end if
    end if
    v = sqrt(s%q**2 + s%b*s%b)
    s%edge = s%wind_stress + dot_product(s%flux, v) - m%far_stress
    r(:n) = s%wind(:n)
    do j = 1, size(v)
      r(:n) = r(:n) - (s%flux(j)/v(j))/(s%u + v(j))
    end do
    r(n + 1) = s%wind(n + 1) + sum(s%flux/v) - 1
    r(n + 2) = s%wind(n + 2) - sum(s%flux)
    ! At a wall minimum a=0 replaces the zero-field stress constraint.
    ! Between edge and minimum include the electric stress at the edge.
    ! The ion term is I(D)/(2*D) where D = b^2/2 and I(D) = integral_0^D r(D') dD'.
    if (.not. wall_minimum) then
      call polytropic_ion_action(0.5_dp*s%b**2, m%ion_response, m%ion_tau, m%ion_gamma, ion_act, ion_ok)
      if (.not. ion_ok) then
        r(n + 3) = ieee_value(0._dp, ieee_quiet_nan)
      else
        r(n + 3) = (s%wind(n + 3) + dot_product(s%flux, v - s%q) - ion_act - m%edge_energy)/(s%b*s%b)
      end if
    end if
  end subroutine add_emission

  !> A low-order estimate is only a starting point. In particular the
  !! coarse barrier, distribution and branch are never returned. Refine
  !! the prediction independently on each full grid, including all
  !! physical checks, and retry the unseeded solves on disagreement.
  subroutine predict_contact(m)
    type(valley_model), intent(inout) :: m
    type(trial) :: seed
    integer :: k
    logical :: found

    m%order = predictor_order
    do k = 1, size(starts, 2)
      if (m%source%total == 0 .and. starts(2, k) > 0) cycle
      call iterate(m, starts(1, k), starts(2, k), starts(3, k), seed, found)
      if (.not. found) cycle
      m%start_a = seed%a
      m%start_b = seed%b
      m%start_shift = seed%initial - seed%u
      return
    end do
  end subroutine

  !> Start both grids from the root of a nearby layer: its barriers and the shift of its incident speeds. The layer
  !! is not used when its grid is not that of a returned A or C layer with the same exterior.
  subroutine follow(m, start)
    type(valley_model), intent(inout) :: m
    type(inner_layer), intent(in) :: start
    integer, parameter :: order = grid_orders(2)
    real(dp) :: x(order), w(order)
    integer :: i, n
    if (start%branch /= 'A' .and. start%branch /= 'C') return
    if (trim(start%exterior) /= trim(merge('linear   ', 'nonlinear', m%linear_exterior))) return
    if (.not. (allocated(start%inward_speed_mps) .and. allocated(start%speed_weights_mps) .and. &
        allocated(start%wind_inward_speed_mps))) return
    n = size(start%inward_speed_mps)
    if (n < order .or. mod(n, order) /= 0) return
    if (size(start%speed_weights_mps) /= n .or. size(start%wind_inward_speed_mps) /= n) return
    if (.not. all(ieee_is_finite(start%wind_inward_speed_mps))) return
    call gauss_legendre_unit(order, x, w)
    do i = 0, n - order, order
      associate (panel => start%speed_weights_mps(i + 1:i + order))
        if (.not. all(abs(panel - w*sum(panel)) <= 1.e-8_dp*sum(panel))) return
      end associate
    end do
    m%start_a = (start%wall_potential_v - start%minimum_potential_v)/m%temp
    m%start_b = sqrt(max(0.0_dp, 2*(start%edge_potential_v - start%minimum_potential_v)/m%temp))
    if (.not. (m%start_a >= 0 .and. m%start_b > 0)) return
    m%start_speed = start%inward_speed_mps/m%v0
    m%start_weight = start%speed_weights_mps/m%v0
    m%start_shift = (start%wind_inward_speed_mps - start%inward_speed_mps)/m%v0
  end subroutine follow

  !> The shift of the followed layer at ascending speeds u, from the polynomial through the Gauss nodes of the panel
  !! that holds each speed. The panels need not be those of the new grid.
  function followed_shift(m, u) result(value)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: u(:)
    integer, parameter :: order = grid_orders(2)
    real(dp) :: value(size(u))
    real(dp) :: x(order), w(order), bary(order), distance(order), upper
    integer :: i, k, last
    call gauss_legendre_unit(order, x, w)
    bary = sqrt(w*x*(1 - x))
    bary(2 :: 2) = -bary(2 :: 2)
    k = 0
    last = size(m%start_speed) - order
    upper = panel_end(k)
    do i = 1, size(u)
      do while (u(i) > upper .and. k < last)
        k = k + order
        upper = panel_end(k)
      end do
      distance = u(i) - m%start_speed(k + 1:k + order)
      if (any(distance == 0)) then
        value(i) = m%start_shift(k + minloc(abs(distance), dim=1))
      else
        value(i) = sum(bary/distance*m%start_shift(k + 1:k + order))/sum(bary/distance)
      end if
    end do

  contains

    pure real(dp) function panel_end(offset)
      integer, intent(in) :: offset
      panel_end = m%start_speed(offset + order) + (1 - x(order))*m%start_weight(offset + order)/w(order)
    end function panel_end
  end function followed_shift

  !> The panels in u/b below the barrier and u-b above it coincide.
  !! Transfer each panel polynomial to the new Gauss nodes separately.
  function refine_shift(coarse, order) result(value)
    real(dp), intent(in) :: coarse(:)
    integer, intent(in) :: order
    integer, parameter :: n = predictor_order
    real(dp) :: value(size(coarse)/n*order)
    real(dp) :: x(n), w(n), t(order), v(order), bary(n), weights(n)
    integer :: i, j, k
    call gauss_legendre_unit(n, x, w)
    call gauss_legendre_unit(order, t, v)
    bary = sqrt(w*x*(1 - x))
    bary(2 :: 2) = -bary(2 :: 2)
    do j = 1, order
      weights = bary/(t(j) - x)
      weights = weights/sum(weights)
      do i = 0, size(coarse)/n - 1
        k = i*n
        value(i*order + j) = dot_product(weights, coarse(k + 1:k + n))
      end do
    end do
  end function

  !> An inner valley (A), a layer rising from the wall (C), or a layer falling to the edge with emitted electrons
  !! returned by the exterior (B). With the nonlinear exterior the marginal layer decides which of A and B to try
  !! first: its valley lies on the edge and nothing returns, and the phase-space density of the slowest emitted
  !! electrons over that of the slowest wind electrons there is above one on the side of A and below one on the
  !! side of B. There is no marginal layer in a warm wind (A) or under weak emission (C). The first root that
  !! passes the physical tests is returned; the first failure is reported when none does. Each of A and C has two
  !! fixed starts, because a narrow drifting component can make the first Newton step ill-conditioned. The
  !! nonlinear equations can also converge to a root with returning incident orbits or not at all from these.
  !! Where a marginal layer exists, a cold wind has brought the valley close to the edge: its incident speeds and
  !! barrier with a small edge-to-valley drop start the next attempts. The root of the linear exterior on the same
  !! grid is also close to the physical one and starts a further attempt. The last starts have a small
  !! edge-to-valley drop and the default profile.
  subroutine solve(m, result, status, message, action)
    type(dark_action), intent(out) :: action
    type(valley_model), intent(in) :: m
    type(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(valley_model) :: linear
    type(returned_model) :: r
    type(returned_state) :: edge
    type(trial) :: s, seed
    type(inner_layer) :: layer
    real(dp) :: found(2, 2*size(starts, 2) + size(shallow_starts, 2) + size(marginal_drops)), seeds(2, size(starts, 2))
    real(dp), allocatable :: y(:)
    real(dp) :: ratio
    integer :: nfound, nseeds, k
    integer(i32) :: code
    character(len=len(message)) :: text
    logical :: converged, rejected, done, marginal, near

    status = SHEATH_NUMERICAL_FAILURE
    message = 'No resolved layer from the edge conditions.'
    rejected = .false.
    nfound = 0
    if (allocated(m%start_shift)) then
      call iterate(m, 0._dp, m%start_a, m%start_b, s, converged, prediction=m%start_shift)
      if (converged) then
        call candidate(m, s, result, status, message, action)
      end if
      return
    end if
    marginal = .false.
    if (.not. m%linear_exterior .and. .not. m%reflection%active()) then
      call returned_setup(m, r)
      call returned_marginal(m, r, ratio, y, edge, marginal)
      if (marginal .and. ratio < 1) then
        call returned_solve(m, r, layer, code, text, y)
        call keep()
        if (code == SHEATH_OK) return
      end if
    end if
    ! So close to the transition the valley is reached from the marginal layer first.
    near = .false.
    if (marginal) near = ratio < 1 + marginal_seeded
    if (near) then
      call seeded(done)
      if (done) return
      ! The marginal layer stands for a valley these starts do not resolve.
      if (ratio < 1 + marginal_ratio) return
    end if
    do k = 1, size(starts, 2)
      ! With zero emission the wall barrier column is identically zero.
      if (m%line_contact .and. m%source%silent() .and. starts(2, k) > 0) cycle
      call iterate(m, starts(1, k), starts(2, k), starts(3, k), s, converged)
      if (.not. converged) cycle
      call accept(done)
      if (done) return
    end do
    if (m%linear_exterior) then
      if (m%line_contact .and. m%source%silent()) return
      call shallow(done)
      return
    end if
    if (near) return
    if (marginal) then
      call seeded(done)
      if (done) return
    end if
    linear = m
    linear%linear_exterior = .true.
    linear%inner = linear_inner
    nseeds = 0
    do k = 1, size(starts, 2)
      call iterate(linear, starts(1, k), starts(2, k), starts(3, k), seed, converged)
      if (.not. converged) cycle
      if (known(seed, seeds, nseeds)) cycle
      call iterate(m, 0.0_dp, seed%a, seed%b, s, converged, seed%u, seed%initial - seed%u)
      if (.not. converged) cycle
      call accept(done)
      if (done) return
    end do
    call shallow(done)
    if (done .or. marginal) return
    if (m%reflection%active()) then
      if (.not. rejected) message = 'No valley or rising layer; the falling layer is not implemented with wall reflection.'
      return
    end if
    ! No marginal layer was found: a falling layer is unlikely, and is the last attempt.
    call returned_solve(m, r, layer, code, text)
    call keep()

  contains

    !> Return a falling layer when it passed, keep the first failure otherwise.
    subroutine keep()
      if (code == SHEATH_OK) then
        result = layer
        status = code
        message = text
      else if (.not. rejected) then
        status = code
        message = text
        rejected = .true.
      end if
    end subroutine keep

    !> Starts from the marginal layer with a small edge-to-valley speed.
    subroutine seeded(done)
      logical, intent(out) :: done
      integer :: j
      real(dp) :: b
      done = .false.
      ! The valley deepens with the ratio: begin with the nearer drops.
      do j = 1, size(marginal_drops)
        b = marginal_drops(merge(j, size(marginal_drops) + 1 - j, ratio > 1.01_dp))
        call iterate(m, 0.0_dp, edge%a + 0.5_dp*b*b, b, s, converged, edge%u, edge%shift)
        if (converged) call accept(done)
        if (converged .and. done) return
      end do
    end subroutine seeded

    subroutine shallow(done)
      logical, intent(out) :: done
      integer :: j
      done = .false.
      do j = 1, size(shallow_starts, 2)
        call iterate(m, shallow_starts(1, j), shallow_starts(2, j), shallow_starts(3, j), s, converged)
        if (converged) call accept(done)
        if (converged .and. done) return
      end do
    end subroutine shallow

    !> Test a converged root once: return it when it passes, keep the first failure otherwise.
    subroutine accept(done)
      logical, intent(out) :: done
      type(inner_layer) :: layer
      character(len=len(message)) :: text
      integer(i32) :: code
      done = .false.
      if (known(s, found, nfound)) return
      call candidate(m, s, layer, code, text, action)
      if (code == SHEATH_OK) then
        result = layer
        status = code
        message = text
        done = .true.
      else if (.not. rejected) then
        status = code
        message = text
        rejected = .true.
      end if
    end subroutine accept
  end subroutine solve

  !> True when the barriers (a, b) of state are already in list; otherwise they are added.
  logical function known(state, list, count)
    type(trial), intent(in) :: state
    real(dp), intent(inout) :: list(:, :)
    integer, intent(inout) :: count
    integer :: j
    known = .true.
    do j = 1, count
      if (abs(state%a - list(1, j)) <= 1.e-9_dp + 1.e-7_dp*abs(list(1, j)) .and. &
          abs(state%b - list(2, j)) <= 1.e-9_dp + 1.e-7_dp*abs(list(2, j))) return
    end do
    known = .false.
    count = count + 1
    list(:, count) = [state%a, state%b]
  end function known

  !> Piecewise linear y(x) at t, held constant outside the ascending x.
  pure function interpolate(x, y, t) result(value)
    real(dp), intent(in) :: x(:), y(:), t(:)
    real(dp) :: value(size(t))
    integer :: i, j, n
    n = size(x)
    j = 1
    do i = 1, size(t)
      if (t(i) <= x(1)) then
        value(i) = y(1)
      else if (t(i) >= x(n)) then
        value(i) = y(n)
      else
        do while (x(j + 1) < t(i))
          j = j + 1
        end do
        do while (x(j) > t(i))
          j = j - 1
        end do
        value(i) = y(j) + (y(j + 1) - y(j))*(t(i) - x(j))/(x(j + 1) - x(j))
      end if
    end do
  end function interpolate

  !> Newton iteration from a start. shift is the scale of the default profile of the incident speed shift; with
  !! seed_u and seed_shift the start is that shift as a function of the node speed instead.
  subroutine iterate(m, shift, a, b, s, converged, seed_u, seed_shift, prediction)
    real(dp), optional, intent(in) :: prediction(:)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: shift, a, b
    type(trial), intent(out) :: s
    logical, intent(out) :: converged
    real(dp), intent(in), optional :: seed_u(:), seed_shift(:)
    type(trial) :: test
    real(dp), allocatable :: x(:), r(:), rp(:), rm(:), jac(:, :), h(:), scale(:), step(:), u(:), w(:), start(:)
    real(dp), allocatable :: normal(:, :), jt(:, :)
    integer :: j, n, iter, k
    logical :: ok, wall_minimum, direct
    real(dp) :: log_minimum, tolerance

    tolerance = 1.e-8_dp
    if (m%line_contact .and. m%order == predictor_order) tolerance = 5.e-5_dp

    ! Angular sweeps resolve valleys shallower than the usual search
    ! window. Retain both independent quadratures and the profile test.
    log_minimum = log(1.e-10_dp)
    wall_minimum = a <= 0
    converged = .false.
    call panels([b*m%inner, b + m%tail], m%order, u, w)
    if (allocated(m%start_speed)) then
      start = followed_shift(m, u)
    else if (present(prediction)) then
      start = refine_shift(prediction, m%order)
    else if (present(seed_u) .and. present(seed_shift)) then
      start = interpolate(seed_u, seed_shift, u)
    else
      start = shift/(u + 0.85_dp)
    end if
    if (wall_minimum) then
      x = [start, log(b)]
    else
      x = [start, log(a), log(b)]
    end if
    n = size(x)
    allocate (r(n + 1), rp(n + 1), rm(n + 1), jac(n + 1, n), h(n), scale(n), step(n))
    direct = m%line_contact .and. m%drift < sqrt(2._dp) .or. allocated(m%start_speed)
    if (.not. direct) allocate (normal(n, n), jt(n, n + 1))
    call evaluate(m, x, wall_minimum, s, r, jac)
    do iter = 1, 24
      if (.not. all(ieee_is_finite(r))) return
      ! A small absolute residual in thermal units can still exceed the
      ! incident current tolerance near grazing incidence. Resolve this
      ! equation relative to the ion plus escaping electron flux.
      if (maxval(abs(r)) < tolerance .and. (m%line_contact .or. &
          abs(r(size(s%u) + 2)) < 1.e-9_dp*(m%drift + sum(s%flux)))) then
        converged = .true.
        return
      end if
      ! Only barrier columns require numerical derivatives.
      if (.not. wall_minimum) then
        test = s
        test%a = exp(x(n - 1) + 1.e-5_dp)
        call add_emission(m, test, wall_minimum, rp)
        test%a = exp(x(n - 1) - 1.e-5_dp)
        call add_emission(m, test, wall_minimum, rm)
        jac(:, n - 1) = (rp - rm)/2.e-5_dp
      end if
      h = 0
      h(n) = 1.e-5_dp
      call evaluate(m, x + h, wall_minimum, test, rp)
      call evaluate(m, x - h, wall_minimum, test, rm)
      jac(:, n) = (rp - rm)/2.e-5_dp
      do j = 1, n
        scale(j) = norm2(jac(:, j))
        if (.not. (scale(j) > 0)) return
        jac(:, j) = jac(:, j)/scale(j)
      end do
      if (direct) then
        call solve_one_extra_row(jac, -r, step, ok)
      else
        ! One redundant continuum constraint. Minimize the discrete residual.
        ! Accumulate the upper triangle down contiguous columns, retaining the order of each dot product.
        jt(:, :) = transpose(jac)
        do j = 1, n
          normal(:j, j) = 0
          do k = 1, n + 1
            normal(:j, j) = normal(:j, j) + jt(:j, k)*jt(j, k)
          end do
          normal(j, :j - 1) = normal(:j - 1, j)
        end do
        call solve_guarded_linear_system(n, normal, -matmul(transpose(jac), r), step, ok)
      end if
      if (.not. ok) return
      step = step/scale
      do k = 1, 16
        h = x + step
        if ((wall_minimum .or. (h(n - 1) > log_minimum .and. h(n - 1) < 3)) .and. h(n) > -6 .and. h(n) < 2) then
          ! The accepted trial also supplies the next iterate's wind Jacobian.
          call evaluate(m, h, wall_minimum, test, rp, jac)
          if (norm2(rp) < norm2(r)) exit
        end if
        step = 0.5_dp*step
      end do
      if (k > 16) return
      x = h
      s = test
      r = rp
    end do
  end subroutine iterate

  !> Least squares by Householder reflections of the scaled Jacobian.
  !! Avoid squaring the condition number in the drifting contact limit.
  subroutine qr_step(a, r, step, ok)
    real(dp), intent(inout) :: a(:, :)
    real(dp), intent(in) :: r(:)
    real(dp), intent(out) :: step(:)
    logical, intent(out) :: ok
    real(dp) :: sign_norm, beta, rhs(size(r)), proj
    integer :: i, j, n
    n = size(step)
    ok = .false.
    rhs = -r
    do i = 1, n
      sign_norm = sign(norm2(a(i:, i)), a(i, i))
      if (.not. ieee_is_finite(sign_norm) .or. abs(sign_norm) <= 1.e-14_dp) return
      a(i, i) = a(i, i) + sign_norm
      beta = 1/(sign_norm*a(i, i))
      do j = i + 1, n
        proj = beta*dot_product(a(i:, i), a(i:, j))
        a(i:, j) = a(i:, j) - proj*a(i:, i)
      end do
      proj = beta*dot_product(a(i:, i), rhs(i:))
      rhs(i:) = rhs(i:) - proj*a(i:, i)
      a(i, i) = -sign_norm
    end do
    do i = n, 1, -1
      step(i) = rhs(i)/a(i, i)
      rhs(:i - 1) = rhs(:i - 1) - step(i)*a(:i - 1, i)
    end do
    ok = all(ieee_is_finite(step))
  end subroutine qr_step

  !> The incoming shift of a linear solution is a Cauchy transform of
  !! the outgoing spectrum, with kernel 1/(u+v). At high drift, fitting
  !! one independent shift per incident node becomes ill-conditioned.
  !! For a wall minimum (C), fix b and project the *linear* shift onto
  !! Chebyshev polynomials of a compactified sqrt(u). The common factor
  !! gives a 1/u tail. Retain every velocity equation and both moments.
  subroutine projected_wind(m, y, r, x, ok)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: y
    real(dp), intent(out) :: r(:), x(:)
    logical, intent(out) :: ok
    integer, parameter :: modes = 22
    real(dp), parameter :: width = 0.06_dp
    type(trial) :: base
    real(dp), allocatable :: basis(:, :), jac(:, :), t(:), block(:, :)
    real(dp) :: coefficients(modes)
    integer :: i, n

    n = size(x) - 1
    allocate (jac(size(r), n + 1), basis(n, modes))
    x(:n) = 0
    x(n + 1) = y
    call evaluate(m, x, .true., base, r, jac)
    t = (sqrt(base%u) - sqrt(width))/(sqrt(base%u) + sqrt(width))
    basis(:, 1) = 1/(base%u + width)
    basis(:, 2) = t*basis(:, 1)
    do i = 3, modes
      basis(:, i) = 2*t*basis(:, i - 1) - basis(:, i - 2)
    end do
    block = matmul(jac(:, :n), basis)
    call qr_step(block, r, coefficients, ok)
    if (.not. ok) return
    x(:n) = matmul(basis, coefficients)
    r = r + matmul(jac(:, :n), x(:n))
  end subroutine projected_wind

  !> Variable projection leaves one nonlinear parameter y = log(b).
  !! Repeat the linear elimination at each displaced y. The initial
  !! guess only sets a scale for the rapidly shrinking reflected beam.
  !! The full incoming residual, Poisson integral, two independent
  !! quadratures and outgoing mode reconstruction still have to pass.
  subroutine drifting_minimum(m, result, status, message)
    type(valley_model), intent(in) :: m
    type(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(trial) :: s
    real(dp), parameter :: delta = 1.e-4_dp
    real(dp), allocatable :: r(:), rp(:), x(:), xp(:), g(:)
    real(dp) :: y, step, best, value
    integer :: n, iter, j
    logical :: ok

    status = SHEATH_NUMERICAL_FAILURE
    message = 'Unresolved drifting contact.'
    n = (size(m%inner) + size(m%tail) - 1)*m%order + 1
    allocate (r(n + 1), rp(n + 1), x(n), xp(n))
    y = max(-34._dp, log(0.55_dp) - 0.375_dp*m%drift**2)
    call projected_wind(m, y, r, x, ok)
    if (.not. ok) return
    best = norm2(r)
    do iter = 1, 20
      if (iter > 1 .and. best < 1.e-11_dp) exit
      call projected_wind(m, y + delta, rp, xp, ok)
      if (.not. ok) return
      g = (rp - r)/delta
      if (dot_product(g, g) <= tiny(1._dp)) exit
      step = -dot_product(r, g)/dot_product(g, g)
      if (.not. ieee_is_finite(step)) return
      if (abs(step) < 1.e-7_dp) exit
      step = max(-1.5_dp, min(1.5_dp, step))
      do j = 1, 6
        if (y + step > -36 .and. y + step < 2) then
          call projected_wind(m, y + step, rp, xp, ok)
          if (.not. ok) return
          value = norm2(rp)
          if (value < best) exit
        end if
        step = step/2
      end do
      if (j > 6) then
        ! A minimum pinned to the search bound does not determine b.
        if (y + 2*step <= -36 .or. y + 2*step >= 2 .or. iter == 1) return
        exit
      end if
      best = value
      y = y + step
      r = rp
      x = xp
    end do
    call evaluate(m, x, .true., s, r)
    if (.not. all(ieee_is_finite(r)) .or. maxval(abs(r)) >= 1.e-8_dp) return
    call candidate(m, s, result, status, message)
  end subroutine drifting_minimum

  subroutine candidate(m, s, result, status, message, action)
    type(dark_action), optional, intent(out) :: action
    type(valley_model), intent(in) :: m
    type(trial), intent(in) :: s
    type(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer :: n
    logical :: ok
    real(dp) :: escaping, low

    n = size(s%u)
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'Negative incident electron distribution at the sheath edge.'
    if (any(s%f < 0)) return
    if (.not. m%linear_exterior) then
      message = 'The incident branch folds or contains returning orbits.'
      if (s%initial(1) <= 0 .or. any(s%initial(2:) <= s%initial(:n - 1))) return
    end if
    escaping = m%source%flux_above(s%a*m%temp)
    if (abs(escaping - sum(s%flux(:s%primary))) > 1.e-7_dp) then
      status = SHEATH_NUMERICAL_FAILURE
      message = 'Unresolved escape flux.'
      return
    end if
    message = 'The inner profile requires a positive Poisson first integral.'
    call inner_profile(m, s, result, ok, action)
    if (.not. ok) return

    low = s%edge - 0.5_dp*s%b**2
    result%edge_potential_v = s%edge*m%temp
    result%minimum_potential_v = low*m%temp
    result%wall_potential_v = (low + s%a)*m%temp
    result%minimum_height_m = result%z_m(merge(intervals + 1, 1, s%a > 0))
    result%escaping_flux_m2_s = escaping*m%n0*m%v0
    result%reflected_flux_m2_s = sum(s%flux(s%primary + 1:))*m%n0*m%v0
    result%inward_speed_mps = s%u*m%v0
    result%speed_weights_mps = s%w*m%v0
    result%inward_vdf_s_m4 = s%f*(m%n0/m%v0)
    result%exterior = merge('linear   ', 'nonlinear', m%linear_exterior)
    result%branch = merge('A', 'C', s%a > 0)
    result%wind_inward_speed_mps = s%initial*m%v0
    result%similarity_minimum_excluded = .false.
    if (.not. m%linear_exterior .and. s%a > 0 .and. .not. allocated(s%out)) result%similarity_minimum_excluded = &
        excludes_minimum(m%fraction, m%mean, m%sigma, m%source, m%temp, s%u, s%w, s%initial, s%f, s%q, s%flux, s%a, s%b)
    message = ''
    status = SHEATH_OK
  end subroutine candidate

  !> Integrate Poisson from the minimum on both sides. h is the speed
  !! gained since the minimum, y=h^2/2. Use h towards the wall, and
  !! h=b*tanh(x) on the other side to resolve both zeros of the field.
  subroutine inner_profile(m, s, result, ok, action)
    type(dark_action), optional, intent(out) :: action
    type(valley_model), intent(in) :: m
    type(trial), intent(in) :: s
    type(inner_layer), intent(inout) :: result
    logical, intent(out) :: ok
    integer, parameter :: n = 2*intervals
    real(dp) :: h(-n:n), y(-n:n), c(0:n), sw(-n:n), ph(-n:n), root(-n:n), field(-n:n), dz(0:n), z(0:n)
    real(dp) :: xmax, top, step, cut, t, span, rise, returned, pressure, drop, length, ion_mean
    logical :: ion_ok
    real(dp) :: x(32), wt(32), node(m%order), w(m%order), bary(m%order), sx(m%order), ws(m%order)
    real(dp), allocatable :: speed(:), current(:), breaks(:)
    real(dp) :: from_edge
    type(panel_values) :: incoming
    integer :: i, j, k, r, first, last
    ok = .false.
    first = merge(-n, 0, s%a > 0)
    last = (n - first)/2
    xmax = acosh(100.0_dp)
    top = sqrt(2*s%a)
    length = sqrt(eps0*m%temp/(qe*m%n0))
    k = count(s%u < s%b) + 1
    speed = sqrt(s%u(k:)**2 - s%b**2)
    current = s%u(k:)*s%w(k:)*s%f(k:)
    call gauss_legendre_unit(size(x), x, wt)
    call gauss_legendre_unit(m%order, node, w)
    bary = [((-1.0_dp)**(j - 1)*sqrt(w(j)*node(j)*(1 - node(j))), j=1, m%order)]
    r = merge(m%order/2, m%order, m%source%binned)
    call gauss_legendre_unit(r, sx(:r), ws(:r))
    if (m%climb /= 0) then
      incoming = panel_values([s%b, s%b + m%tail], s%f(k:), node, bary)
      breaks = turned_breaks(m, s%a)
    end if
    do i = first, n
      t = real(i, dp)/n
      if (i < 0) then
        h(i) = -top*t
      else
        if (first == 0) t = t*t
        h(i) = s%b*tanh(xmax*t)
        c(i) = s%b/cosh(xmax*t)
        dz(i) = xmax*s%b/cosh(xmax*t)**2
      end if
      y(i) = 0.5_dp*h(i)**2
      call passing(h(i), speed, current, sw(i), rise)
      span = sqrt(m%tail(1)*(2*s%b + m%tail(1)))
      j = k + m%order - 1
      call correct_threshold(h(i), speed(:m%order), s%w(k:j)*s%u(k:j), span, s%f(k), sw(i), rise)
      if (allocated(s%out)) then
        ! Over a layer at rest, reflected wind electrons pass every height at the speed of the incoming ones.
        j = s%primary
        call passing(h(i), s%q(j + 1:), s%flux(j + 1:), returned, pressure)
        if (s%span > 0) then
          associate (l => s%head - s%primary)
            call correct_threshold(h(i), s%q(s%head + 1:s%head + m%order), s%wu(l + 1:l + m%order), s%span, &
                s%flux(s%head + 1)/s%wu(l + 1), returned, pressure)
          end associate
        end if
        sw(i) = sw(i) + returned
        rise = rise + pressure
      end if
      call passing(h(i), s%q(:s%primary), s%flux(:s%primary), ph(i), step)
      if (s%primary > 0) then
        span = s%q(1)/sx(1)
        call correct_threshold(h(i), s%q(:r), span*ws(:r)*s%q(:r), span, &
            s%flux(1)/(span*ws(1)*s%q(1)), ph(i), step)
      end if
      ! Integrate the ion density between the minimum and this point.
      ! The same expression covers both sides of a Type A minimum.
      call polytropic_ion_interval_mean(0.5_dp*s%b**2, 0.5_dp*s%b**2 - y(i), m%ion_response, m%ion_tau, &
          m%ion_gamma, ion_mean, ion_ok)
      if (.not. ion_ok) return
      rise = rise + step - ion_mean
      if (i < 0) then
        cut = max(0.0_dp, s%a - y(i))
        if (m%climb /= 0) then
          if (m%source%binned) then
            call turned_electrons(m, s%a, s%b, incoming, breaks, cut, sx(:r), ws(:r), returned, from_edge, pressure)
          else
            call turned_electrons(m, s%a, s%b, incoming, breaks, cut, x, wt, returned, from_edge, pressure)
          end if
          sw(i) = sw(i) + from_edge
        else if (m%source%binned) then
          call returning(m, h(i), cut, s%a, sx(:r), ws(:r), returned, pressure)
        else
          call returning(m, h(i), cut, s%a, x, wt, returned, pressure)
        end if
        ph(i) = ph(i) + returned
        rise = rise + pressure/y(i)
      else
        call reflected(s, m%inner, c(i), x, wt, node, bary, returned, pressure)
        if (returned < 0) return
        sw(i) = sw(i) + returned
        if (first == 0) then
          ! The wall field can be nonzero. Use x = xmax*(i/n)^2
          ! and integrate the stress difference from the neutral edge.
          rise = edge_action(s, k - 1, c(i), pressure, m%ion_response, m%ion_tau, m%ion_gamma)
          drop = 0.5_dp*c(i)**2
          if (present(action) .and. m%source%silent()) then
            action%drop(i) = drop
            action%rise(i) = rise
          end if
          if (m%edge_energy > 0) rise = rise + m%edge_energy/drop**2
          if (.not. (rise > 0 .and. sw(i) >= 0 .and. ph(i) >= 0)) return
          field(i) = -drop*sqrt(2*rise)
          dz(i) = 2*xmax*real(i, dp)/n*tanh(xmax*t)*sqrt(2/rise)
          cycle
        else if (h(i) >= 0.5_dp*s%b) then
          ! Near the edge subtract the neutral state before integration.
          drop = 0.5_dp*c(i)**2
          rise = (edge_action(s, k - 1, c(i), pressure, m%ion_response, m%ion_tau, m%ion_gamma)*drop**2 + &
              m%edge_energy)/y(i)
        else if (i > 0) then
          rise = rise + pressure/y(i)
        end if
      end if
      if (.not. (rise > 0 .and. sw(i) >= 0 .and. ph(i) >= 0)) return
      root(i) = sqrt(rise)
      field(i) = merge(1.0_dp, -1.0_dp, i < 0)*h(i)*root(i)
    end do
    ! On each side the integrand is smooth through h=0. Integrate
    ! outwards from there, then measure all heights from the wall.
    if (first == 0) then
      z(:last) = distance(dz)
    else
      z(intervals:0:-1) = distance(top/root(0:-n:-1))
      z(:intervals) = z(0) - z(:intervals)
      z(intervals:) = z(intervals) + distance(dz(0:n)/root(0:n))
    end if
    if (.not. all(z(1:last) > z(:last - 1))) return
    result%z_m = z(:last)*length
    result%potential_v = (s%edge - 0.5_dp*s%b**2 + y(first:n:2))*m%temp
    result%electric_field_v_m = field(first:n:2)*(m%temp/length)
    result%electron_density_m3 = (sw(first:n:2) + ph(first:n:2))*m%n0
    result%emitted_electron_density_m3 = ph(first:n:2)*m%n0
    if (present(action)) action%valid = first == 0 .and. m%source%silent()
    ok = .true.
  end subroutine inner_profile

  !> At fixed Mach number and zero emission only the constant of the
  !! first integral and the Debye units change. Check positivity and
  !! agreement of the two quadrature orders again before reusing them.
  subroutine resample_dark_layer(actions, temp, density, edge_field, z, field, ok)
    type(dark_action), intent(in) :: actions(2)
    real(dp), intent(in) :: temp, density, edge_field
    real(dp), allocatable, intent(out) :: z(:), field(:)
    logical, intent(out) :: ok
    integer, parameter :: n = 2*intervals
    real(dp), parameter :: xmax = acosh(100._dp)
    real(dp) :: lambda, unit, energy, dz(0:n), f(0:intervals, 2), h(0:intervals, 2), rise(0:n)
    integer :: i, k

    ok = .false.
    if (.not. all(actions%valid)) return
    lambda = sqrt(eps0*temp/(qe*density))
    unit = sqrt(qe*density*temp/eps0)
    energy = .5_dp*(edge_field/unit)**2
    do k = 1, 2
      associate (a => actions(k))
        rise = a%rise + energy/a%drop**2
        if (.not. all(rise > 0)) return
        f(:, k) = -a%drop(0:n:2)*sqrt(2*rise(0:n:2))*(temp/lambda)
        do i = 0, n
          dz(i) = 2*xmax*real(i, dp)/n*tanh(xmax*(real(i, dp)/n)**2)*sqrt(2/rise(i))
        end do
        h(:, k) = distance(dz)*lambda
        if (.not. all(h(1:, k) > h(:intervals - 1, k))) return
      end associate
    end do
    if (.not. agree(h(:, 1), h(:, 2), 1.e-5_dp)) return
    if (.not. agree(f(:, 1), f(:, 2), 5.e-4_dp*unit)) return
    z = h(:, 2)
    field = f(:, 2)
    ok = .true.
  end subroutine resample_dark_layer

  pure function distance(integrand) result(z)
    real(dp), intent(in) :: integrand(0:2*intervals)
    real(dp) :: z(0:intervals)
    integer :: i
    z(0) = 0
    do i = 1, intervals
      z(i) = z(i - 1) + (integrand(2*i - 2) + 4*integrand(2*i - 1) + integrand(2*i))/(6*intervals)
    end do
  end function distance

  !> Each passing flux contributes dJ/v_local to density and
  !! 2*dJ/(v_local+v_min) to the pressure rise divided by y.
  subroutine passing(h, v, flux, density, action)
    real(dp), intent(in) :: h, v(:), flux(:)
    real(dp), intent(out) :: density, action
    real(dp) :: local
    integer :: j
    action = 0
    density = 0
    do j = 1, size(v)
      local = sqrt(h*h + v(j)**2)
      density = density + flux(j)/local
      action = action + 2*flux(j)/(v(j) + local)
    end do
  end subroutine passing

  !> Integrate the constant part of the first panel analytically to
  !! control the square-root singularity at the threshold.
  subroutine correct_threshold(h, v, weights, span, value, density, action)
    real(dp), intent(in) :: h, v(:), weights(:), span, value
    real(dp), intent(inout) :: density, action
    real(dp) :: high, number, press
    call passing(h, v, weights, number, press)
    high = sqrt(h*h + span*span)
    density = density + value*(high - h - number)
    action = action + value*((2.0_dp/3)*(high - h + span**2/(high + span)) - press)
  end subroutine correct_threshold

  !> Wall electrons which turn before the minimum. Split the local
  !! velocity integral at every boundary in the source spectrum. A
  !! reflecting wall returns its share of them each time they come back.
  subroutine returning(m, h, cut, a, x, w, density, pressure)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: h, cut, a, x(:), w(:)
    real(dp), intent(out) :: density, pressure
    real(dp) :: left, right, p, part, edge, energy
    integer :: i, j, n
    density = 0
    pressure = 0
    n = 0
    if (m%source%binned) n = size(m%source%edges)
    left = 0
    do i = 1, n + 1
      if (.not. m%source%binned) then
        right = min(h, 12*sqrt(m%source%tail_temperature()/m%temp))
      else if (i > n) then
        right = h
      else
        edge = m%source%edges(i)/m%temp
        if (edge <= cut .or. edge >= a) cycle
        right = sqrt(2*(edge - cut))
      end if
      do j = 1, size(x)
        p = left + (right - left)*x(j)
        energy = m%temp*(cut + 0.5_dp*p*p)
        part = 2*(right - left)*w(j)*m%temp*m%source%differential(energy)/(1 - m%reflection%at(energy))
        density = density + part
        pressure = pressure + part*p*p
      end do
      left = right
    end do
  end subroutine returning

  !> For reflected wind electrons, integrate in local speed p to avoid
  !! a singular Jacobian. Interpolate at u=sqrt(c^2+p^2) on the original
  !! Gauss panels, reproducing their neutral moments as c approaches zero.
  subroutine reflected(s, breaks, c, x, w, node, bary, density, pressure)
    type(trial), intent(in) :: s
    real(dp), intent(in) :: breaks(:), c, x(:), w(:), node(:), bary(:)
    real(dp), intent(out) :: density, pressure
    real(dp) :: lo, hi, left, width, part, f
    real(dp) :: p(size(x)), u(size(x)), numer(size(x)), denom(size(x)), delta, weight
    integer :: i, j, k, r, hit(size(x))
    density = 0
    pressure = 0
    r = size(node)
    do i = 1, size(breaks) - 1
      lo = breaks(i)*s%b
      hi = breaks(i + 1)*s%b
      if (c >= hi) cycle
      left = sqrt(max(lo*lo - c*c, 0.0_dp))
      width = sqrt(hi*hi - c*c) - left
      ! Evaluate the barycentric interpolant at the entire reflected
      ! panel together. Accumulate in node order. A point at a node
      ! uses the nodal value directly, without dividing by zero.
      p = left + width*x
      u = (sqrt(p*p + c*c) - lo)/(hi - lo)
      numer = 0
      denom = 0
      hit = 0
      do k = 1, r
        !$omp simd private(delta,weight)
        do j = 1, size(x)
          delta = u(j) - node(k)
          if (abs(delta) < 1.e-14_dp) then
            hit(j) = k
            delta = 1
          end if
          weight = bary(k)/delta
          numer(j) = numer(j) + weight*s%f((i - 1)*r + k)
          denom(j) = denom(j) + weight
        end do
      end do
      do j = 1, size(x)
        if (hit(j) > 0) then
          f = s%f((i - 1)*r + hit(j))
        else
          f = numer(j)/denom(j)
        end if
        if (f < -1.e-12_dp) then
          density = -1
          return
        end if
        part = 2*width*w(j)*max(f, 0.0_dp)
        density = density + part
        pressure = pressure + part*p(j)*p(j)
      end do
    end do
  end subroutine reflected

  !> First integral divided by the square of the drop from the edge.
  !! Subtract constant and linear pressure terms before quadrature.
  real(dp) function edge_action(s, n, c, reflected_pressure, chi, tau, gamma) result(value)
    type(trial), intent(in) :: s
    integer, intent(in) :: n
    real(dp), intent(in) :: c, reflected_pressure, chi, tau, gamma
    real(dp) :: y, v
    integer :: j
    y = 0.5_dp*c*c
    value = (reflected_pressure - dot_product(2*s%w(:n)*s%f(:n), s%u(:n)**2 - y))/y**2
    do j = n + 1, size(s%u)
      v = s%u(j)
      value = value - 2*s%w(j)*s%f(j)/(v + sqrt(v*v - c*c))**2
    end do
    do j = 1, size(s%q)
      v = sqrt(s%b**2 + s%q(j)**2)
      value = value - 2*s%flux(j)/v/(v + sqrt(v*v - c*c))**2
    end do
    ! Exact ion correction (D - I(D))/D^2. This form avoids cancellation
    ! of two O(D) terms at the neutral edge.
    if (chi > 0) value = value - polytropic_ion_edge_correction(y, chi, tau, gamma)
  end function edge_action

  !> Ascending union of two ascending lists.
  pure function merged(a, b) result(c)
    real(dp), intent(in) :: a(:), b(:)
    real(dp), allocatable :: c(:)
    real(dp) :: work(size(a) + size(b)), next
    integer :: i, j, n
    i = 1
    j = 1
    n = 0
    do while (i <= size(a) .or. j <= size(b))
      if (j > size(b)) then
        next = a(i)
      else if (i > size(a)) then
        next = b(j)
      else
        next = min(a(i), b(j))
      end if
      if (i <= size(a)) then
        if (a(i) == next) i = i + 1
      end if
      if (j <= size(b)) then
        if (b(j) == next) j = j + 1
      end if
      n = n + 1
      work(n) = next
    end do
    c = work(:n)
  end function merged

  !> Layer falling from the wall to the edge (branch B), with emitted electrons returned by the exterior.
  !! Write the edge distribution over the inward speed x as F(x). Emitted electrons that pass the edge leave with
  !! speed q, F(-q) = g(q). The exterior returns those slower than a limit: for 0 < x < c the incident electrons
  !! are emitted electrons, F(x) = g(q(x)), where q(x) is the speed with which they left. For x > c they come from
  !! the wind, F(x) = M(w(x)). T(x) = PV int F(x')/(x' - x) dx' is carried along exterior orbits like F:
  !!   wind      T(u) = T_wind(w(u))
  !!   returned  T(u) = T(-q(u))
  !! With a neutral edge and zero wall current these determine w(u), q(u), a = wall - edge and c. The
  !! returned-electron equation as u -> 0 is the marginal Bohm condition at the edge, which fixes c.
  !! w(u) and a are solved on the nodes (Newton) for a given c and return map. The map is
  !! q/u = exp(x(p1 + p2 x + p3 x^2 + p4 L + p5 L^2)) with x = u/c and L = 1/(1 + ln(1/(1 - x))): both maps
  !! approach the limit c like 1/ln, which powers of x alone cannot follow. c and p minimize the weighted square of
  !! the returned-electron equation over the band. This is a fit, not a root: its residual is the measure of the
  !! closure, and a candidate is refused when it is not small.
  subroutine returned_solve(m, r, result, status, message, start)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(in) :: r
    type(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: start(:)
    real(dp), parameter :: tolerance = 2.e-3_dp
    type(returned_state) :: e
    real(dp), allocatable :: rho(:)
    logical :: found

    call returned_fit(m, r, e, rho, found, start)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'No layer with returned emitted electrons from the edge conditions.'
    if (.not. found) return
    if (norm2(rho) > tolerance) return
    ! Within 1e-5 of the limit the wind map is not resolved.
    call returned_layer(m, r, e, 1.e-5_dp, .false., result, status, message)
  end subroutine returned_solve

  !> The marginal layer as the result where neither a valley nor returned electrons are resolved. Next to the
  !! transition between A and B the valley lies within a fraction of a millivolt of the edge, or the returned
  !! electrons are slower than 1e-5 of the thermal speed, and either enters the equations below their tolerance.
  !! The marginal layer then stands for the root, as a falling layer without returned electrons: below a ratio of
  !! one when it passes the tests of a falling layer, and above it up to 1 + marginal_ratio, where its wind map
  !! folds below the speed of the unresolved valley. Against resolved A roots its wall potential is within 2e-5 V
  !! and its edge within 1.5 times the edge-to-valley drop, 0.6 mV at the upper end of the range.
  subroutine marginal_layer(m, result, status, message)
    type(valley_model), intent(in) :: m
    type(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(returned_model) :: r
    type(returned_state) :: e
    real(dp), allocatable :: y(:)
    real(dp) :: ratio
    logical :: found
    call returned_setup(m, r)
    call returned_marginal(m, r, ratio, y, e, found)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'No marginal layer at the transition between an inner valley and a falling layer.'
    if (.not. found) return
    if (ratio >= 1 + marginal_ratio) return
    call returned_layer(m, r, e, merge(marginal_fold, 1.e-5_dp, ratio >= 1), .true., result, status, message)
  end subroutine marginal_layer

  !> Layer without returned electrons, the common limit of A and B. ratio is the phase-space density of the
  !! slowest emitted electrons at the edge over that of the slowest wind electrons. It converges within eight
  !! Newton steps where it exists.
  subroutine returned_marginal(m, r, ratio, y, e, found)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(in) :: r
    real(dp), intent(out) :: ratio
    real(dp), allocatable, intent(out) :: y(:)
    type(returned_state), intent(out) :: e
    logical, intent(out) :: found
    real(dp) :: z(6)
    z = 0
    z(1) = log(marginal_limit)
    y = [0.03_dp/(r%s + 0.85_dp), log(2.3_dp)]
    ratio = 0
    call returned_wind(m, r, z, y, e, found, .true.)
    if (found) ratio = emitted_vdf(m, e%a)/e%fw(1)
  end subroutine returned_marginal

  !> Physical tests and result of a falling layer. The wind map must ascend above fold; bare leaves out the nodes
  !! of the returned electrons (the marginal layer, where they carry no flux).
  subroutine returned_layer(m, r, e, fold, bare, result, status, message)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(in) :: r
    type(returned_state), intent(in) :: e
    real(dp), intent(in) :: fold
    logical, intent(in) :: bare
    type(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: initial(:)
    real(dp) :: escaping
    logical :: ok
    integer :: n, first

    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'Negative incident electron distribution at the sheath edge.'
    if (any(e%fw < 0) .or. any(e%fb < 0)) return
    n = size(r%s)
    initial = e%u + e%shift
    first = count(r%s <= fold) + 1
    message = 'The incident branch folds.'
    if (any(initial(first + 1:) <= initial(first:n - 1))) return
    escaping = m%source%flux_above(e%a*m%temp)
    if (abs(escaping - dot_product(e%wq*e%q, e%g)) > 1.e-7_dp) then
      status = SHEATH_NUMERICAL_FAILURE
      message = 'Unresolved escape flux.'
      return
    end if
    message = 'A falling profile requires a positive Poisson first integral.'
    call returned_profile(m, r, e, result, ok)
    if (.not. ok) return

    result%exterior = 'nonlinear'
    result%branch = 'B'
    result%edge_potential_v = e%edge*m%temp
    result%minimum_potential_v = result%edge_potential_v
    result%wall_potential_v = (e%edge + e%a)*m%temp
    result%minimum_height_m = result%z_m(size(result%z_m))
    result%escaping_flux_m2_s = escaping*m%n0*m%v0
    if (bare) then
      result%returned_flux_m2_s = 0
      result%returned_speed_mps = 0
      result%inward_speed_mps = e%u*m%v0
      result%speed_weights_mps = r%ws*m%v0
      ! The wind nodes start at the nominal limit of the returned electrons: the first one takes the speeds
      ! below it, so that the weights cover the incident speeds from zero.
      result%speed_weights_mps(1) = (r%ws(1) + e%c)*m%v0
      result%inward_vdf_s_m4 = e%fw*(m%n0/m%v0)
      result%wind_inward_speed_mps = initial*m%v0
    else
      result%returned_flux_m2_s = dot_product(e%wt*e%t, e%fb)*m%n0*m%v0
      result%returned_speed_mps = e%c*m%v0
      result%inward_speed_mps = [e%t, e%u]*m%v0
      result%speed_weights_mps = [e%wt, r%ws]*m%v0
      result%inward_vdf_s_m4 = [e%fb, e%fw]*(m%n0/m%v0)
      result%wind_inward_speed_mps = [spread(ieee_value(1.0_dp, ieee_quiet_nan), 1, size(e%t)), initial*m%v0]
    end if
    result%similarity_minimum_excluded = .false.
    message = ''
    status = SHEATH_OK
  end subroutine returned_layer

  subroutine returned_setup(m, r)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(out) :: r
    real(dp), parameter :: decades(*) = [1.e-8_dp, 1.e-7_dp, 1.e-6_dp, 1.e-5_dp, 1.e-4_dp]
    real(dp) :: energy
    energy = m%source%energy_scale()
    ! The wind map varies like 1/ln(u - c): grade the panels up to the first ones of the wind grid.
    r%s_edges = merged([0.0_dp, decades, 1.e-3_dp, 3.e-3_dp], m%tail)
    call panels(r%s_edges, m%order, r%s, r%ws)
    allocate (r%hw(size(r%s), size(r%s)))
    call principal_value(r%s, r%ws, 0.0_dp, m%order, r%hw)
    r%gram = matmul(transpose(r%hw), r%hw)
    ! Both orientations enter the normal equations. Store rows contiguously too.
    r%hwt = transpose(r%hw)
    r%x_edges = [0.0_dp, 0.4_dp, 0.8_dp, 0.95_dp, 1 - [1.e-2_dp, 1.e-3_dp, 1.e-4_dp, 1.e-5_dp, 1.e-6_dp, 1.e-7_dp, &
        1.e-8_dp], 1.0_dp]
    call panels(r%x_edges, m%order, r%x, r%wx)
    allocate (r%hx(size(r%x), size(r%x)))
    call principal_value(r%x, r%wx, 0.0_dp, m%order, r%hx)
    r%q_edges = merged([0.0_dp, decades, 1.e-3_dp], [0.1_dp, 0.5_dp, 1.5_dp, 3.0_dp, 6.0_dp, 10.0_dp]*sqrt(energy/m%temp))
    if (m%source%binned) then
      ! Include even a small, high-energy population above the thermal
      ! scale in the principal-value integrals for every trial barrier.
      do while (r%q_edges(size(r%q_edges)) < sqrt(2*m%source%edges(m%source%last + 1)/m%temp))
        r%q_edges = [r%q_edges, 2*r%q_edges(size(r%q_edges))]
      end do
    else
      call panels(r%q_edges, m%order, r%q, r%wq)
    end if
  end subroutine returned_setup

  !> q/u of the return map at x = u/c.
  pure function return_ratio(p, x) result(value)
    real(dp), intent(in) :: p(5), x(:)
    real(dp) :: value(size(x)), inverse(size(x))
    inverse = 0
    where (x < 1) inverse = 1/(1 - log(1 - x))
    value = exp(x*(p(1) + x*(p(2) + x*p(3)) + inverse*(p(4) + inverse*p(5))))
  end function return_ratio

  !> Emitted distribution per unit speed at the edge, for wall energy energy in units of the wind temperature.
  !! The optional derivative is with respect to this dimensionless energy.
  real(dp) function emitted_vdf(m, energy, derivative) result(g)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: energy
    real(dp), intent(out), optional :: derivative
    call m%source%differential_with_slope(m%temp*energy, g, derivative)
    g = m%temp*g
    if (present(derivative)) derivative = m%temp**2*derivative
  end function emitted_vdf

  !> Give the wall of m its reflection.
  subroutine set_reflection(m, reflection)
    type(valley_model), intent(inout) :: m
    type(crossflow_reflection), intent(in) :: reflection
    if (.not. reflection%active()) return
    m%reflection = reflection
    m%climb = sign(sqrt(2*abs(reflection%approach_ev)/m%temp), reflection%approach_ev)
    ! Slower than this the change of the speeds is lost in their last digits.
    if (abs(m%climb) < 1.e-7_dp) m%climb = 0
  end subroutine set_reflection

  !> Energy in the frame of the surface of an electron that leaves the wall with energy in the frame of a layer that moves
  !! outward at the speed climb. That of an electron striking the wall follows with -climb. Units of T_e and v0.
  elemental real(dp) function surface_energy(energy, climb) result(value)
    real(dp), intent(in) :: energy, climb
    value = energy
    if (climb /= 0) value = 0.5_dp*(sqrt(max(0.0_dp, 2*energy)) + climb)**2
  end function surface_energy

  !> Reflected share of the electrons that leave the wall with energy (T_e, in the layer) after they have struck it.
  elemental real(dp) function sent_back(m, energy)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: energy
    sent_back = m%reflection%at(m%temp*surface_energy(energy, m%climb))
  end function sent_back

  !> Speed at the edge of an electron that has the speed v >= b there, after a change of its speed at the wall. Zero
  !! where it does not pass the barrier a then. The change is 2 climb from the electrons that leave to those that
  !! struck, and -2 climb the other way.
  elemental real(dp) function shifted_speed(a, b, v, change) result(u)
    real(dp), intent(in) :: a, b, v, change
    real(dp) :: p
    u = v
    if (change == 0) return
    u = 0
    p = sqrt(2*a + max(0.0_dp, (v - b)*(v + b)))
    if (.not. p + change > 0 .or. (p + change)**2 < 2*a) return
    u = sqrt(v*v + change*(2*p + change))
  end function shifted_speed

  !> Interpolated on the panel that holds u, and zero outside the panels.
  pure real(dp) function value_at(self, u) result(value)
    type(panel_values), intent(in) :: self
    real(dp), intent(in) :: u
    integer :: k, n
    value = 0
    k = count(self%edges <= u)
    if (k < 1 .or. k >= size(self%edges)) return
    n = size(self%node)
    value = dot_product(lagrange(self%node, self%bary, (u - self%edges(k))/(self%edges(k + 1) - self%edges(k))), &
        self%f((k - 1)*n + 1:k*n))
  end function value_at

  !> What a wall under a moving layer sends back at the speed p there, as a distribution at the edge. These electrons
  !! struck the wall at p + 2 climb. Those that pass the barrier a at this speed come from the edge (wind), where
  !! incoming is the incident distribution. The slower ones had turned in the layer: they carry the emission at that
  !! speed, and again what the wall had sent back.
  subroutine returned_by_wall(m, a, b, incoming, p, emission, wind)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a, b, p
    type(panel_values), intent(in) :: incoming
    real(dp), intent(out) :: emission, wind
    real(dp) :: share, speed
    emission = 0
    wind = 0
    share = 1
    speed = p
    do
      share = share*sent_back(m, 0.5_dp*speed**2)
      speed = speed + 2*m%climb
      if (.not. speed > 0 .or. share < negligible) return
      if (speed**2 > 2*a) then
        wind = share*value_at(incoming, sqrt(b*b + speed**2 - 2*a))
        return
      end if
      emission = emission + share*emitted_vdf(m, 0.5_dp*speed**2)
    end do
  end subroutine returned_by_wall

  !> Speeds at the wall, ascending and below that of the barrier a, where the distribution of the electrons that turn in
  !! a moving layer is not smooth: the edges of the source bins and, after up to levels returns, the limit of the
  !! electrons from the edge (a layer that moves outward) or the lowest speed the wall sends back.
  function turned_breaks(m, a) result(speed)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a
    real(dp), allocatable :: speed(:)
    integer, parameter :: levels = 8
    integer :: k
    speed = [(2*abs(m%climb)*k, k=1, levels)]
    if (m%climb > 0) speed = sqrt(2*a) - speed(levels:1:-1)
    if (.not. m%source%binned) speed = merged(speed, [12*sqrt(m%source%tail_temperature()/m%temp)])
    speed = pack(speed, speed > 0 .and. speed < sqrt(2*a))
    if (m%source%binned) speed = merged(speed, pack(m%source%edge_speeds(m%temp, 0.0_dp, 0.0_dp), &
        m%source%edge_speeds(m%temp, 0.0_dp, 0.0_dp) < sqrt(2*a)))
  end function turned_breaks

  !> Density, where a potential energy cut above that of the wall is left, of the electrons from the wall of a moving
  !! layer that turn before the minimum, on the way out and back: those the wall had emitted, and those from the edge that
  !! it holds. pressure is that of both.
  subroutine turned_electrons(m, a, b, incoming, breaks, cut, x, w, emission, wind, pressure)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a, b, breaks(:), cut, x(:), w(:)
    type(panel_values), intent(in) :: incoming
    real(dp), intent(out) :: emission, wind, pressure
    real(dp) :: from, to, p, energy, weight, again, far
    integer :: i, j
    emission = 0
    wind = 0
    pressure = 0
    from = 0
    do i = 1, size(breaks) + 1
      if (i > size(breaks)) then
        to = sqrt(2*max(0.0_dp, a - cut))
      else
        if (breaks(i)**2 <= 2*cut) cycle
        to = sqrt(breaks(i)**2 - 2*cut)
      end if
      do j = 1, size(x)
        p = from + (to - from)*x(j)
        energy = cut + 0.5_dp*p*p
        call returned_by_wall(m, a, b, incoming, sqrt(2*energy), again, far)
        weight = 2*(to - from)*w(j)
        again = again + emitted_vdf(m, energy)
        emission = emission + weight*again
        wind = wind + weight*far
        pressure = pressure + weight*p*p*(again + far)
      end do
      from = to
    end do
  end subroutine turned_electrons

  !> The electrons that a layer moving towards the surface lets pass the barrier only because the wall sent them back
  !! faster than they struck it: Gauss nodes in the speed q at the minimum, with the weight of the flux and the
  !! distribution. None come from the edge. span is the speed at the end of the first panel.
  subroutine fed_nodes(m, a, q, weight, value, span)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a
    real(dp), allocatable, intent(out) :: q(:), weight(:), value(:)
    real(dp), intent(out) :: span
    ! Fractions of the last speed that resolve the slow electrons at the minimum, as in emitted.
    real(dp), parameter :: slow(*) = [0.03_dp, 0.12_dp, 0.3_dp, 0.6_dp]
    type(panel_values) :: none
    real(dp), allocatable :: edges(:)
    real(dp) :: far
    integer :: j
    allocate (q(0), weight(0), value(0))
    span = 0
    if (.not. a > 0) return
    edges = fed_edges(m, a)
    edges = sqrt((edges - edges(1))*(edges + edges(1)))
    edges = merged(edges, slow*edges(size(edges)))
    span = edges(2)
    call panels(edges, m%order, q, weight)
    weight = q*weight
    allocate (none%edges(0))
    deallocate (value)
    allocate (value(size(q)))
    do j = 1, size(q)
      call returned_by_wall(m, a, 0.0_dp, none, sqrt(2*a + q(j)**2), value(j), far)
    end do
  end subroutine fed_nodes

  !> Panels of the speed at the wall for fed_nodes, from the speed of the barrier up to that of the slowest wind electrons
  !! that are sent back.
  function fed_edges(m, a) result(edges)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a
    real(dp), allocatable :: edges(:), start(:), inside(:)
    real(dp) :: low, high
    integer :: k
    low = sqrt(2*a)
    high = low - 2*m%climb
    allocate (start(1), source=0.0_dp)
    if (m%source%binned) start = m%source%edge_speeds(m%temp, 0.0_dp, 0.0_dp)
    if (start(1) > 0) start = [0.0_dp, start]
    allocate (inside(0))
    do k = 1, 64
      if (maxval(m%reflection%fraction)**k < 1.e-4_dp .or. -2*k*m%climb > high) exit
      inside = merged(inside, pack(start - 2*k*m%climb, start - 2*k*m%climb > low .and. start - 2*k*m%climb < high))
    end do
    ! No panel narrower than the last digits of its speeds.
    edges = [low]
    do k = 1, size(inside)
      if (inside(k) - edges(size(edges)) > 1.e-9_dp .and. high - inside(k) > 1.e-9_dp) edges = [edges, inside(k)]
    end do
    edges = [edges, high]
  end function fed_edges

  !> Edge speeds above b, ascending, at which the energy the electrons leave the surface with passes an entry of the
  !! reflection table.
  function reflection_breaks(m, a, b) result(v)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a, b
    real(dp), allocatable :: v(:), energy(:)
    allocate (v(0))
    if (.not. m%reflection%active()) return
    energy = m%reflection%energy_ev/m%temp - a
    if (m%climb /= 0) energy = 0.5_dp*max(0.0_dp, sqrt(2*m%reflection%energy_ev/m%temp) - m%climb)**2 - a
    v = sqrt(b*b + 2*pack(energy, energy > 0))
  end function reflection_breaks

  !> Edge speeds above b, ascending, where the outgoing distribution above a layer that moves towards the surface is not
  !! smooth. It has two steps, with narrow panels on both sides: the slowest wind electrons sent back, and the emitted
  !! electrons that started at rest and pass the minimum after the fewest returns.
  function fed_breaks(m, a, b) result(v)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a, b
    real(dp), allocatable :: v(:), p(:)
    real(dp), parameter :: near(*) = [1.e-6_dp, 1.e-5_dp, 1.e-4_dp, 1.e-3_dp, 0.01_dp, 0.05_dp]
    real(dp) :: step
    integer :: n
    allocate (v(0))
    if (.not. m%climb < 0) return
    step = shifted_speed(a, b, b, -2*m%climb)
    n = size(near)
    v = [step - near(n:1:-1), step, step + near]
    if (a > 0) then
      p = fed_edges(m, a)
      p = p(2:size(p) - 1)
      v = merged(v, sqrt(b*b + (p - sqrt(2*a))*(p + sqrt(2*a))))
      step = -2*m%climb*ceiling(sqrt(2*a)/(-2*m%climb))
      step = sqrt(b*b + max(0.0_dp, (step - sqrt(2*a))*(step + sqrt(2*a))))
      v = merged(v, [step - near(n:1:-1), step, step + near])
    end if
    v = pack(v, v > b)
  end function fed_breaks

  !> Lagrange weights at t in (0, 1) on the Gauss nodes of a unit panel.
  pure function lagrange(node, bary, t) result(p)
    real(dp), intent(in) :: node(:), bary(:), t
    real(dp) :: p(size(node))
    integer :: j
    j = minloc(abs(t - node), dim=1)
    if (t == node(j)) then
      p = 0
      p(j) = 1
    else
      p = bary/(t - node)
      p = p/sum(p)
    end if
  end function lagrange

  !> Quadrature of the wind electrons a reflecting wall sends back: Gauss nodes on the incident panels above
  !! b, each split at the speeds of reflection_breaks, where the reflected fraction is not smooth. out is the
  !! edge speed of each node and wu its product with the weight; panel is the incident panel it lies in and
  !! lift the reflected fraction times the Lagrange weights on the incident nodes of that panel, so that the
  !! reflected flux of the node is wu times the product of lift with the incident distribution there. span
  !! is the speed at the minimum at the end of the first panel.
  subroutine reflected_nodes(m, a, b, out, wu, panel, lift, span)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a, b
    real(dp), allocatable, intent(out) :: out(:), wu(:), lift(:, :)
    integer, allocatable, intent(out) :: panel(:)
    real(dp), intent(out) :: span
    real(dp) :: node(m%order), w(m%order), bary(m%order), left, right, low, high, u
    real(dp), allocatable :: cuts(:)
    integer :: i, j, k, n, parts
    if (m%climb /= 0) then
      call moving_nodes(m, a, b, out, wu, panel, lift, span)
      return
    end if
    call gauss_legendre_unit(m%order, node, w)
    bary = [((-1.0_dp)**(j - 1)*sqrt(w(j)*node(j)*(1 - node(j))), j=1, m%order)]
    cuts = reflection_breaks(m, a, b)
    cuts = pack(cuts, cuts > b .and. cuts < b + m%tail(size(m%tail)))
    n = (size(m%tail) + size(cuts))*m%order
    allocate (out(n), wu(n), panel(n), lift(m%order, n))
    n = 0
    left = b
    do i = 1, size(m%tail)
      right = b + m%tail(i)
      k = count(cuts <= left) + 1
      parts = count(cuts > left .and. cuts < right)
      low = left
      do j = 0, parts
        high = right
        if (j < parts) high = cuts(k + j)
        if (i == 1 .and. j == 0) span = sqrt((high - b)*(high + b))
        out(n + 1:n + m%order) = low + (high - low)*node
        wu(n + 1:n + m%order) = out(n + 1:n + m%order)*(high - low)*w
        panel(n + 1:n + m%order) = i
        n = n + m%order
        low = high
      end do
      left = right
    end do
    out = out(:n)
    wu = wu(:n)
    panel = panel(:n)
    lift = lift(:, :n)
    do j = 1, n
      left = b
      if (panel(j) > 1) left = b + m%tail(panel(j) - 1)
      u = out(j)
      lift(:, j) = m%reflection%at(m%temp*(a + 0.5_dp*(u*u - b*b)))* &
          lagrange(node, bary, (u - left)/(b + m%tail(panel(j)) - left))
    end do
  end subroutine reflected_nodes

  !> reflected_nodes over a surface under which the layer moves. The Gauss nodes are in the speed at the minimum, of the
  !! electrons that leave (a layer that moves outward, where the slowest leave at zero speed) or of those that struck.
  subroutine moving_nodes(m, a, b, out, wu, panel, lift, span)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a, b
    real(dp), allocatable, intent(out) :: out(:), wu(:), lift(:, :)
    integer, allocatable, intent(out) :: panel(:)
    real(dp), intent(out) :: span
    real(dp), parameter :: slow(*) = [0.01_dp, 0.05_dp, 0.15_dp, 0.4_dp]
    real(dp) :: node(m%order), w(m%order), bary(m%order), x, u, p, struck, left
    real(dp), allocatable :: edges(:), breaks(:), q(:), weight(:)
    integer :: i, j
    call gauss_legendre_unit(m%order, node, w)
    bary = [((-1.0_dp)**(j - 1)*sqrt(w(j)*node(j)*(1 - node(j))), j=1, m%order)]
    breaks = reflection_breaks(m, a, b)
    edges = b + m%tail
    if (m%climb > 0) then
      edges = shifted_speed(a, b, edges, -2*m%climb)
    else
      breaks = shifted_speed(a, b, breaks, 2*m%climb)
    end if
    edges = merged(pack(edges, edges > b), pack(breaks, breaks > b .and. breaks < maxval(edges)))
    edges = sqrt((edges - b)*(edges + b))
    if (m%climb > 0) edges = merged(edges, pack(slow, slow < maxval(edges)))
    edges = [0.0_dp, edges]
    edges = pack(edges, [.true., edges(2:) - edges(:size(edges) - 1) > 1.e-9_dp])
    call panels(edges, m%order, q, weight)
    allocate (out(size(q)), wu(size(q)), panel(size(q)), lift(m%order, size(q)))
    do j = 1, size(q)
      x = q(j)
      if (m%climb > 0) then
        p = sqrt(2*a + x*x)
        struck = p + 2*m%climb
        u = sqrt(b*b + x*x + 4*m%climb*(p + m%climb))
        out(j) = sqrt(b*b + x*x)
        wu(j) = x*weight(j)
      else
        ! The electrons leave with their density of speeds at the wall, unchanged, times the new speed there.
        struck = sqrt(2*a + x*x)
        p = struck - 2*m%climb
        u = sqrt(b*b + x*x)
        out(j) = sqrt(b*b + x*x - 4*m%climb*(struck - m%climb))
        wu(j) = x*weight(j)*p/struck
      end if
      i = min(count(b + m%tail <= u) + 1, size(m%tail))
      left = b
      if (i > 1) left = b + m%tail(i - 1)
      panel(j) = i
      lift(:, j) = m%reflection%at(m%temp*0.5_dp*(p + m%climb)**2)*lagrange(node, bary, (u - left)/(b + m%tail(i) - left))
    end do
    span = merge(edges(2), 0.0_dp, m%climb > 0)
  end subroutine moving_nodes

  !> Electrons the wall sends back past the minimum, per unit speed at the edge in thermal units, at the outward edge
  !! speeds v. u and f are the incident nodes of the layer of m and its distribution; a and b its barriers.
  !! f is interpolated on each Gauss panel above b. The result is zero below b and beyond the last panel. Only a layer
  !! that moves towards the surface adds electrons that the wall had emitted.
  function reflected_wind(m, a, b, u, f, v) result(g)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a, b, u(:), f(:), v(:)
    real(dp) :: g(size(v)), node(m%order), w(m%order), bary(m%order), left, t, emission, wind
    type(panel_values) :: incoming
    integer :: i, j, k, panel
    g = 0
    if (.not. m%reflection%active()) return
    call gauss_legendre_unit(m%order, node, w)
    bary = [((-1.0_dp)**(j - 1)*sqrt(w(j)*node(j)*(1 - node(j))), j=1, m%order)]
    if (m%climb /= 0) then
      incoming = panel_values([b, b + m%tail], f(size(u) - size(m%tail)*m%order + 1:), node, bary)
      do i = 1, size(v)
        if (v(i) < b) cycle
        call returned_by_wall(m, a, b, incoming, sqrt(2*a + (v(i) - b)*(v(i) + b)), emission, wind)
        g(i) = emission + wind
      end do
      return
    end if
    do i = 1, size(v)
      if (v(i) < b .or. v(i) > b + m%tail(size(m%tail))) cycle
      panel = min(count(b + m%tail < v(i)) + 1, size(m%tail))
      left = b
      if (panel > 1) left = b + m%tail(panel - 1)
      t = (v(i) - left)/(b + m%tail(panel) - left)
      k = size(u) - (size(m%tail) - panel + 1)*m%order
      g(i) = dot_product(lagrange(node, bary, t), f(k + 1:k + m%order))* &
          m%reflection%at(m%temp*(a + 0.5_dp*(v(i)**2 - b*b)))
    end do
  end function reflected_wind

  !> Residuals for the band z = (ln c, p) and the wind unknowns y = (shifts of the wind speed, ln a).
  subroutine returned_evaluate(m, r, z, y, e)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(in) :: r
    real(dp), intent(in) :: z(6), y(:)
    type(returned_state), intent(out) :: e
    integer :: n, nx, i

    n = size(r%s)
    nx = size(r%x)
    e%c = exp(z(1))
    e%p = z(2:6)
    e%shift = y(:n)
    e%u = e%c + r%s
    allocate (e%fw(n), e%df(n), e%dr(n), e%re(n), e%pv(n), e%fb(nx), e%wind(n))
    if (.not. m%source%binned) then
      e%q = r%q
      e%wq = r%wq
    end if
    call incident(m, e%u + e%shift, e%fw, e%df, e%re, e%dr)
    do i = 1, n
      e%pv(i) = dot_product(r%hwt(:, i), e%fw)
    end do
    e%t = e%c*r%x
    e%wt = e%c*r%wx
    e%left = e%t*return_ratio(e%p, r%x)
    if (.not. (all(e%left > 0) .and. all(e%left < r%q_edges(size(r%q_edges))))) return
    call returned_emission(m, r, exp(y(n + 1)), e)
  end subroutine returned_evaluate

  ! The finite differences in ln a leave the wind, its principal value and the return map unchanged.
  subroutine returned_emission(m, r, a, e)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(in) :: r
    real(dp), intent(in) :: a
    type(returned_state), intent(inout) :: e
    real(dp) :: g0, gc, limit
    integer :: j, k
    e%a = a
    do k = 1, size(r%x)
      e%fb(k) = emitted_vdf(m, e%a + 0.5_dp*e%left(k)**2)
    end do
    ! The outgoing speeds of bin boundaries depend on the trial a.
    ! Move them also in the numerical Jacobian and keep the accepted
    ! rule for the return band, escape flux and inner profile.
    if (m%source%binned) then
      call panels(merged(r%q_edges, m%source%edge_speeds(m%temp, a, 0._dp)), m%order, e%q, e%wq)
    end if
    if (allocated(e%g)) then
      if (size(e%g) /= size(e%q)) deallocate (e%g)
    end if
    if (.not. allocated(e%g)) allocate (e%g(size(e%q)))
    do j = 1, size(e%q)
      e%g(j) = emitted_vdf(m, e%a + 0.5_dp*e%q(j)**2)
    end do
    g0 = emitted_vdf(m, e%a)
    limit = e%c*exp(e%p(1) + e%p(2) + e%p(3))
    gc = emitted_vdf(m, e%a + 0.5_dp*limit**2)

    associate (u => e%u, w => r%ws, t => e%t, wt => e%wt, q => e%q, wq => e%wq, fw => e%fw, fb => e%fb, g => e%g)
      ! Accumulate one quadrature node across all incident speeds, in the original node order.
      e%wind(:) = e%pv + gc*log(r%s/u) - outgoing(r, e, g0, u) + e%re
      do k = 1, size(t)
        e%wind(:) = e%wind + wt(k)*(fb(k) - gc)/(t(k) - u)
      end do
      e%neutrality = dot_product(w, fw) + dot_product(wt, fb) + dot_product(wq, g) - 1
      e%current = dot_product(w*u, fw) + dot_product(wt*t, fb) - m%drift - dot_product(wq*q, g)
      e%edge = dot_product(w*u*u, fw) + dot_product(wt*t*t, fb) + dot_product(wq*q*q, g) - m%far_stress
    end associate
    e%finite = all(ieee_is_finite(e%wind)) .and. &
        all(ieee_is_finite([e%neutrality, e%current, e%edge]))

  end subroutine returned_emission

  !> int g(q)/(q + x) dq over the outgoing emitted electrons.
  function outgoing(r, e, g0, x) result(value)
    type(returned_model), intent(in) :: r
    type(returned_state), intent(in) :: e
    real(dp), intent(in) :: g0, x(:)
    real(dp) :: value(size(x))
    integer :: l
    value = g0*log((r%q_edges(size(r%q_edges)) + x)/x)
    do l = 1, size(e%q)
      value = value + e%wq(l)*(e%g(l) - g0)/(e%q(l) + x)
    end do
  end function outgoing

  !> The band residual is only needed by the outer fit, once the wind has converged.
  subroutine band_residual(m, r, e, band)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(in) :: r
    type(returned_state), intent(in) :: e
    real(dp), intent(out) :: band(:)
    real(dp) :: g0, q_end, u_end, at_t, incoming, value, leaving(size(r%x))
    integer :: i, j, k, n, nx, nq
    n = size(r%s)
    nx = size(r%x)
    nq = size(e%q)
    g0 = emitted_vdf(m, e%a)
    leaving = outgoing(r, e, g0, e%t)
    q_end = r%q_edges(size(r%q_edges))
    u_end = e%c + r%s_edges(size(r%s_edges))
    associate (u => e%u, w => r%ws, t => e%t, wt => e%wt, q => e%q, wq => e%wq, fw => e%fw, fb => e%fb, &
        g => e%g, left => e%left)
      do k = 1, nx
        at_t = dot_product(r%hx(k, :), fb) + fw(1)*log((u_end - t(k))/(e%c*(1 - r%x(k)))) - leaving(k)
        do i = 1, n
          at_t = at_t + w(i)*(fw(i) - fw(1))/(u(i) - t(k))
        end do
        incoming = g0*log((e%c + left(k))/left(k))
        do j = 1, nx
          incoming = incoming + wt(j)*(fb(j) - g0)/(t(j) + left(k))
        end do
        do i = 1, n
          incoming = incoming + w(i)*fw(i)/(u(i) + left(k))
        end do
        value = fb(k)*log((q_end - left(k))/left(k))
        do j = 1, nq
          if (abs(q(j) - left(k)) >= 1.e-13_dp) value = value + wq(j)*(g(j) - fb(k))/(q(j) - left(k))
        end do
        band(k) = (at_t - incoming + value)/(t(k) + left(k))
      end do
    end associate
  end subroutine band_residual

  !> Newton iteration in the wind shifts and ln a for a given band. With stalls, a step that lowers the residual
  !! by less than 2 % ends the iteration: where there is no marginal layer the residual stays of order one.
  subroutine returned_wind(m, r, z, y, e, converged, stalls)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(in) :: r
    real(dp), intent(in) :: z(6)
    real(dp), intent(inout) :: y(:)
    type(returned_state), intent(out) :: e
    logical, intent(out) :: converged
    logical, intent(in), optional :: stalls
    type(returned_state) :: test
    real(dp), allocatable :: res(:), new(:), column(:), normal(:, :), rhs(:), scale(:), step(:), trial(:)
    real(dp), allocatable :: density(:), flux(:)
    integer :: n, iter, j, k
    logical :: ok, stalled

    n = size(r%s)
    converged = .false.
    allocate (normal(n + 1, n + 1), rhs(n + 1), scale(n + 1), step(n + 1))
    call returned_evaluate(m, r, z, y, e)
    if (.not. e%finite) return
    res = [e%wind, e%neutrality, e%current]
    do iter = 1, 40
      if (maxval(abs(res)) < 2.e-9_dp) then
        converged = .true.
        return
      end if
      ! The rows of the Jacobian are hw*df + diag(dr) for the wind nodes, then neutrality and current; its last
      ! column, for ln a, is a difference. Assemble the normal equations from the Gram matrix of hw.
      test = e
      call returned_emission(m, r, exp(y(n + 1) + 1.e-6_dp), test)
      if (.not. test%finite) return
      new = [test%wind, test%neutrality, test%current]
      call returned_emission(m, r, exp(y(n + 1) - 1.e-6_dp), test)
      if (.not. test%finite) return
      column = (new - [test%wind, test%neutrality, test%current])/2.e-6_dp
      density = r%ws*e%df
      flux = density*e%u
      ! solve_positive_system reads only the upper triangle.
      do j = 1, n
        normal(:j, j) = e%df(:j)*r%gram(:j, j)*e%df(j) + e%df(:j)*r%hwt(:j, j)*e%dr(j) + e%dr(:j)*r%hw(:j, j)*e%df(j) &
            + density(:j)*density(j) + flux(:j)*flux(j)
        normal(j, j) = normal(j, j) + e%dr(j)**2
        normal(j, n + 1) = e%df(j)*dot_product(r%hw(:, j), column(:n)) + e%dr(j)*column(j) &
            + density(j)*column(n + 1) + flux(j)*column(n + 2)
        rhs(j) = -(e%df(j)*dot_product(r%hw(:, j), res(:n)) + e%dr(j)*res(j) + density(j)*res(n + 1) &
            + flux(j)*res(n + 2))
      end do
      normal(n + 1, n + 1) = dot_product(column, column)
      rhs(n + 1) = -dot_product(column, res)
      do j = 1, n + 1
        scale(j) = sqrt(normal(j, j))
        if (.not. (scale(j) > 0)) return
      end do
      do j = 1, n + 1
        normal(:j, j) = normal(:j, j)/(scale(:j)*scale(j))
      end do
      call solve_positive_system(normal, rhs/scale, step, ok)
      if (.not. ok) return
      step = step/scale
      do k = 1, 30
        trial = y + step
        if (trial(n + 1) > -3 .and. trial(n + 1) < 4) then
          call returned_evaluate(m, r, z, trial, test)
          if (test%finite) then
            new = [test%wind, test%neutrality, test%current]
            if (norm2(new) < norm2(res)) exit
          end if
        end if
        step = 0.5_dp*step
      end do
      if (k > 30) return
      stalled = .false.
      if (present(stalls)) stalled = stalls .and. norm2(new) > 0.98_dp*norm2(res)
      y = trial
      res = new
      e = test
      if (stalled) return
    end do
  end subroutine returned_wind

  !> Solve a x = b for a symmetric positive definite a by Cholesky factorization, working along columns.
  subroutine solve_positive_system(a, b, x, ok)
    real(dp), intent(inout) :: a(:, :)
    real(dp), intent(in) :: b(:)
    real(dp), intent(out) :: x(:)
    logical, intent(out) :: ok
    real(dp) :: pivot, products(size(b))
    integer :: k, j, n
    n = size(b)
    ok = .false.
    x = b
    ! The upper triangle supplies A. Build L in the lower triangle, accumulating all
    ! dot products for one column together in the same order. Then L y = b.
    do j = 1, n
      products(j:) = 0
      do k = 1, j - 1
        products(j:) = products(j:) + a(j:, k)*a(j, k)
      end do
      pivot = a(j, j) - products(j)
      if (.not. (pivot > 1.e-14_dp)) return
      a(j, j) = sqrt(pivot)
      a(j + 1:, j) = (a(j, j + 1:) - products(j + 1:))/a(j, j)
      x(j) = (x(j) - dot_product(a(j, :j - 1), x(:j - 1)))/a(j, j)
    end do
    ! transpose(L) x = y.
    do j = n, 1, -1
      x(j) = x(j)/a(j, j)
      x(:j - 1) = x(:j - 1) - x(j)*a(j, :j - 1)
    end do
    ok = all(ieee_is_finite(x))
  end subroutine solve_positive_system

  !> Weighted residual of the returned-electron equation, with the wind solved from the start.
  subroutine returned_band(m, r, z, start, rho, y, e, ok)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(in) :: r
    real(dp), intent(in) :: z(6), start(:)
    real(dp), allocatable, intent(out) :: rho(:), y(:)
    type(returned_state), intent(out) :: e
    logical, intent(out) :: ok
    ok = .false.
    if (.not. (z(1) > -15 .and. z(1) < 0 .and. all(abs(z(2:)) < 12))) return
    y = start
    call returned_wind(m, r, z, y, e, ok)
    if (.not. ok) return
    allocate (rho(size(r%x)))
    call band_residual(m, r, e, rho)
    rho = sqrt(r%wx)*rho
    ok = all(ieee_is_finite(rho))
  end subroutine returned_band

  !> Levenberg-Marquardt fit of the band from the best mirror band (q = u); start begins the wind unknowns.
  subroutine returned_fit(m, r, e, rho, found, start)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(in) :: r
    type(returned_state), intent(out) :: e
    real(dp), allocatable, intent(out) :: rho(:)
    logical, intent(out) :: found
    real(dp), intent(in), optional :: start(:)
    real(dp), parameter :: widths(*) = [1.e-5_dp, 3.e-5_dp, 1.e-4_dp, 3.e-4_dp, 1.e-3_dp, 3.e-3_dp, 1.e-2_dp, &
        3.e-2_dp, 1.e-1_dp, 3.e-1_dp]
    real(dp), parameter :: drops(*) = [2.3_dp, 1.0_dp, 5.0_dp, 0.4_dp]
    type(returned_state) :: test
    real(dp), allocatable :: y(:), next(:), trial(:), new(:), jac(:, :)
    real(dp) :: z(6), zt(6), h(6), scale(6), step(6), previous(6), normal(6, 6), damped(6, 6), gradient(6)
    real(dp) :: damping, cost, rate
    integer :: i, j, k, iter
    logical :: ok, have, repeated

    found = .false.
    have = present(start)
    if (have) next = start
    do i = 1, size(widths)
      zt = 0
      zt(1) = log(widths(i))
      ok = .false.
      if (have) call returned_band(m, r, zt, next, trial, new, test, ok)
      do k = 1, size(drops)
        if (ok) exit
        call returned_band(m, r, zt, [0.03_dp/(r%s + 0.85_dp), log(drops(k))], trial, new, test, ok)
      end do
      if (.not. ok) cycle
      next = new
      have = .true.
      if (found) then
        if (dot_product(trial, trial) >= dot_product(rho, rho)) cycle
      end if
      found = .true.
      z = zt
      rho = trial
      y = new
      e = test
    end do
    if (.not. found) return

    allocate (jac(size(rho), 6))
    damping = 1.e-2_dp
    repeated = .false.
    do iter = 1, 60
      do j = 1, 6
        h = 0
        h(j) = 1.e-4_dp
        call returned_band(m, r, z + h, y, trial, new, test, ok)
        if (.not. ok) then
          h(j) = -1.e-4_dp
          call returned_band(m, r, z + h, y, trial, new, test, ok)
        end if
        if (.not. ok) return
        jac(:, j) = (trial - rho)/h(j)
      end do
      do j = 1, 6
        scale(j) = norm2(jac(:, j))
        if (.not. (scale(j) > 0)) return
        jac(:, j) = jac(:, j)/scale(j)
      end do
      normal = matmul(transpose(jac), jac)
      gradient = -matmul(transpose(jac), rho)
      cost = dot_product(rho, rho)
      do
        damped = normal
        do j = 1, 6
          damped(j, j) = damped(j, j) + damping
        end do
        call solve_guarded_linear_system(6, damped, gradient, step, ok)
        if (ok) then
          step = step/scale
          call returned_band(m, r, z + step, y, trial, new, test, ok)
          if (ok) ok = dot_product(trial, trial) < cost
        end if
        if (ok) exit
        damping = 10*damping
        if (damping > 1.e8_dp) return
      end do
      z = z + step
      rho = trial
      y = new
      e = test
      damping = max(0.1_dp*damping, 1.e-6_dp)
      if (maxval(abs(step)) < 1.e-7_dp .or. cost - dot_product(rho, rho) < 1.e-10_dp*cost) exit
      ! The residual does not vanish at the minimum, so these steps converge linearly. When two successive steps
      ! are nearly parallel, sum the geometric series they begin.
      if (repeated) then
        rate = dot_product(step, previous)/dot_product(previous, previous)
        if (rate > 0.2_dp .and. rate < 0.95_dp .and. dot_product(step, previous) > &
            0.9_dp*sqrt(dot_product(step, step)*dot_product(previous, previous))) then
          zt = z + step*rate/(1 - rate)
          call returned_band(m, r, zt, y, trial, new, test, ok)
          if (ok) ok = dot_product(trial, trial) < dot_product(rho, rho)
          if (ok) then
            z = zt
            rho = trial
            y = new
            e = test
            repeated = .false.
            cycle
          end if
        end if
      end if
      previous = step
      repeated = .true.
    end do
  end subroutine returned_fit

  !> Integrate Poisson's first integral from the wall towards the edge. h is the speed gained since the edge,
  !! y = h^2/2. The edge is neutral and its charge has no slope in the potential, so the field vanishes there
  !! faster than y and the approach is algebraic: stop at 1e-3 of the wall-to-edge span, on a grid uniform in ln h.
  !! Nearer the edge the first integral is below the residual of the fit; there it is only required not to be
  !! significantly negative.
  !! The returned electrons are integrated on their own panels, graded towards zero speed as well as towards c.
  subroutine returned_profile(m, r, e, result, ok)
    type(valley_model), intent(in) :: m
    type(returned_model), intent(in) :: r
    type(returned_state), intent(in) :: e
    type(inner_layer), intent(inout) :: result
    logical, intent(out) :: ok
    integer, parameter :: n = 2*intervals
    real(dp) :: h(0:n), action(0:n), wind(0:n), emitted(0:n), end, near, length, x32(32), w32(32)
    real(dp) :: density, value, xh(m%order/2), wh(m%order/2)
    real(dp), allocatable :: x(:), wx(:), t(:), left(:), returned(:)
    integer :: i, k

    ok = .false.
    call gauss_legendre_unit(32, x32, w32)
    call gauss_legendre_unit(m%order/2, xh, wh)
    call panels([0.0_dp, [(2.0_dp**(-k), k=10, 2, -1)], r%x_edges(2:)], m%order, x, wx)
    t = e%c*x
    left = t*return_ratio(e%p, x)
    allocate (returned(size(x)))
    do k = 1, size(x)
      returned(k) = e%c*wx(k)*t(k)*emitted_vdf(m, e%a + 0.5_dp*left(k)**2)
    end do
    end = sqrt(1.e-3_dp)
    do i = 0, n
      h(i) = sqrt(2*e%a)*end**(real(i, dp)/n)
      call moments(h(i), wind(i), emitted(i), action(i))
      if (.not. (action(i) > 0)) return
    end do
    do k = 1, 24
      near = h(n)*10.0_dp**(-0.125_dp*k)
      call moments(near, density, value, length)
      if (0.5_dp*near*near*length < -1.e-9_dp) return
    end do
    length = sqrt(eps0*m%temp/(qe*m%n0))
    result%z_m = distance(-log(end)*h/sqrt(action))*length
    if (.not. all(result%z_m(2:) > result%z_m(:intervals))) return
    result%potential_v = (e%edge + 0.5_dp*h(0:n:2)**2)*m%temp
    result%electric_field_v_m = h(0:n:2)*sqrt(action(0:n:2))*(m%temp/length)
    result%electron_density_m3 = (wind(0:n:2) + emitted(0:n:2))*m%n0
    result%emitted_electron_density_m3 = emitted(0:n:2)*m%n0
    ok = .true.

  contains

    !> Densities of the wind and of the emitted electrons, and the first integral divided by y, at speed gain h.
    subroutine moments(speed, wind_density, emitted_density, first_integral)
      real(dp), intent(in) :: speed
      real(dp), intent(out) :: wind_density, emitted_density, first_integral
      real(dp) :: number, rise, y
      y = 0.5_dp*speed*speed
      call passing(speed, e%u, r%ws*e%u*e%fw, wind_density, first_integral)
      call passing(speed, t, returned, emitted_density, rise)
      first_integral = first_integral + rise
      call passing(speed, e%q, e%wq*e%q*e%g, number, rise)
      emitted_density = emitted_density + number
      first_integral = first_integral + rise
      ! Emitted electrons that turn inside the layer have no pressure at the edge.
      if (m%source%binned) then
        call returning(m, speed, max(0.0_dp, e%a - y), e%a, xh, wh, number, rise)
      else
        call returning(m, speed, max(0.0_dp, e%a - y), e%a, x32, w32, number, rise)
      end if
      if (1 - 2*m%ion_response*y <= 0) then
        first_integral = -1.0_dp
        return
      end if
      emitted_density = emitted_density + number
      first_integral = first_integral + rise/y - 2/(1 + sqrt(1 - 2*m%ion_response*y))
    end subroutine moments
  end subroutine returned_profile

end module sheath_model_valley
