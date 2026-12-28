! SPDX-License-Identifier: MIT
!> Inner layers of the cross-flow model at a prescribed wall potential (port of sheath_model/frozen.py).
!! The exterior is frozen at a zero-current root: the electrons entering at the sheath edge keep that root's
!! distribution in E = K - phi (K the normal energy where the potential is phi), and the exterior stays at that
!! root's edge potential. Only the Debye layer answers the wall, so the wall current is free.
!! Inside, densities are per ion density, energies in eV and speeds in sqrt(2e/m).
module sheath_model_frozen
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, pi, qe, eps0
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_reservoir, only: fixed_reservoir_input, validate_connection_wind, reservoir_speed_unit
  use sheath_model_fixed_emission, only: fixed_emission
  use sheath_model_ions, only: ion_density_ratio
  use sheath_model_quadrature, only: gauss_legendre_unit, brent_root
  use sheath_model_valley, only: inner_layer
  implicit none
  private
  public :: crossflow_wall_state, solve_crossflow_at_wall, edge_inward_table
  ! Shared internally with the matching conditions, which carry the edge table.
  public :: steady_states_from_table

  integer, parameter :: order = 32, top_scan = 64, checks = 32
  real(dp), parameter :: open_end = huge(1.0_dp)/8.0_dp

  !> Inner layer at a prescribed wall potential under a frozen exterior. Voltages are relative to the unperturbed
  !! wind. branch is A (the lowest potential is an interior valley) or C (the potential rises from the wall and
  !! minimum_potential_v equals wall_potential_v).
  !! The layer ends where its field vanishes, at top_potential_v. When the frozen edge would be electron rich the
  !! top is the highest neutral potential below it and top_charge_excess is zero: the exterior has to take up the
  !! remaining step to the frozen edge. Otherwise the top is the frozen edge potential and
  !! top_charge_excess = n_e/n_i - 1 <= 0 is the charge the frozen exterior does not neutralize. Both residuals
  !! vanish at the zero-current root.
  !! wall_field_v_m is positive outward. inward_flux_m2_s is the frozen incoming flux that passes the minimum and
  !! reaches the wall, escaping_flux_m2_s the emitted flux that passes it, and
  !! net_current_a_m2 = e (inward - ion - escaping) the conventional current along the outward normal.
  !! ion_density_change is the largest |n_i/n_0 - 1| the steady ion law would give at the three voltages; the
  !! calculation itself holds n_i fixed.
  type :: crossflow_wall_state
    character(len=1) :: branch = ''
    real(dp) :: wall_potential_v = 0.0_dp, minimum_potential_v = 0.0_dp, top_potential_v = 0.0_dp
    real(dp) :: top_charge_excess = 0.0_dp, wall_field_v_m = 0.0_dp
    real(dp) :: inward_flux_m2_s = 0.0_dp, escaping_flux_m2_s = 0.0_dp, net_current_a_m2 = 0.0_dp
    real(dp) :: ion_density_change = 0.0_dp
  end type crossflow_wall_state

  type :: frozen_model
    real(dp) :: unit = 0.0_dp, edge = 0.0_dp, ion_flux = 0.0_dp, field_unit = 0.0_dp, scale = 0.0_dp
    real(dp) :: ion_energy = 0.0_dp, ion_pressure = 0.0_dp
    real(dp) :: node(order) = 0.0_dp, weight(order) = 0.0_dp
    !> Bin edges [eV] and the constant phase-space density of each bin (flux per energy).
    real(dp), allocatable :: edges(:), rate(:)
    type(fixed_emission) :: emission
  end type frozen_model

contains

  !> Incoming electrons at the sheath edge, binned in E = (m/2e) u^2 - edge [eV] for edge speed u. Each Gauss node of
  !! the edge quadrature owns the speed interval between the cumulative weights (Markov-Stieltjes separation), so
  !! the bins start at minus the edge potential, panel ends such as the barrier over the minimum are bin edges, and
  !! the bins carry the quadrature fluxes of the solve, u f w [m^-2 s^-1]. A bin whose ends are not told apart in
  !! energy (the slowest nodes, graded towards a speed limit) joins the next one, so that the edges ascend
  !! strictly and the total flux is kept.
  pure subroutine edge_inward_table(layer, electron_mass_kg, edges, flux)
    type(inner_layer), intent(in) :: layer
    real(dp), intent(in) :: electron_mass_kg
    real(dp), allocatable, intent(out) :: edges(:), flux(:)
    real(dp) :: bound(0:size(layer%inward_speed_mps)), carried
    integer :: i, k
    bound(0) = 0.0_dp
    do i = 1, size(layer%inward_speed_mps)
      bound(i) = bound(i - 1) + layer%speed_weights_mps(i)
    end do
    edges = 0.5_dp*electron_mass_kg*bound**2/qe - layer%edge_potential_v
    flux = layer%inward_speed_mps*layer%inward_vdf_s_m4*layer%speed_weights_mps
    k = 0
    carried = 0.0_dp
    do i = 1, size(flux)
      carried = carried + flux(i)
      if (edges(i + 1) - edges(k + 1) > 1024*epsilon(1.0_dp)*max(abs(edges(i + 1)), abs(edges(k + 1)))) then
        k = k + 1
        edges(k + 1) = edges(i + 1)
        flux(k) = carried
        carried = 0.0_dp
      end if
    end do
    if (k > 0) flux(k) = flux(k) + carried
    edges = edges(:k + 1)
    flux = flux(:k)
  end subroutine edge_inward_table

  !> Inner layers at a prescribed wall potential [V] with the exterior frozen. layer is the inner layer of the
  !! zero-current root whose exterior is kept (solve_crossflow_layer with either edge condition, or the layer of
  !! solve_crossflow_sphere or solve_crossflow_disk), normally solved for the same input. Its incoming edge
  !! distribution is binned by edge_inward_table and kept fixed in E = K - phi, and the ions keep their far density.
  !! The Poisson first integral is closed inside the layer: zero field at an interior minimum (A) and at the top of
  !! the layer, which is the highest neutral potential at or below the frozen edge, or the frozen edge itself when
  !! the layer is ion rich there. states holds the A states found on a scan of the valley depth, ascending in depth,
  !! followed by the C state; it is empty with SHEATH_NO_PHYSICAL_SOLUTION when there is none. A finite scan can miss
  !! roots. A branch B layer is refused (SHEATH_INVALID_ARGUMENT): the charge at its edge has no slope in the
  !! potential, and freezing the edge does not define the layer at another wall potential. So is a layer whose wall
  !! reflected electrons or emitted secondaries, which the states here do not have. The exterior answers the
  !! changed outflow only over the transit time of the body, so these states describe times much shorter than that;
  !! they are not steady states of the cross-flow model unless the current vanishes.
  subroutine solve_crossflow_at_wall(input, layer, wall_potential_v, states, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    type(inner_layer), intent(in) :: layer
    real(dp), intent(in) :: wall_potential_v
    type(crossflow_wall_state), allocatable, intent(out) :: states(:)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: edges(:), flux(:)
    allocate (states(0))
    status = SHEATH_INVALID_ARGUMENT
    message = 'A frozen exterior needs the inner layer of a solved steady sheath.'
    if (.not. (allocated(layer%inward_speed_mps) .and. allocated(layer%speed_weights_mps) .and. &
        allocated(layer%inward_vdf_s_m4))) return
    if (size(layer%inward_speed_mps) == 0 .or. size(layer%speed_weights_mps) /= size(layer%inward_speed_mps) .or. &
        size(layer%inward_vdf_s_m4) /= size(layer%inward_speed_mps)) return
    if (.not. ieee_is_finite(layer%edge_potential_v) .or. .not. ieee_is_finite(input%electron_mass_kg)) return
    message = 'A frozen exterior needs a zero-current layer of branch A or C.'
    if (layer%branch == 'B') return
    message = 'A frozen exterior needs a layer without wall reflection and secondaries.'
    if (layer%reflected_flux_m2_s > 0 .or. layer%secondary_flux_m2_s > 0) return
    call edge_inward_table(layer, input%electron_mass_kg, edges, flux)
    call steady_states_from_table(input, edges, flux, wall_potential_v, states, status, message)
  end subroutine solve_crossflow_at_wall

  !> solve_crossflow_at_wall for a frozen edge table as edge_inward_table returns it: ascending energy edges [eV]
  !! starting at minus the frozen edge potential, and the incoming number flux of each bin [m^-2 s^-1].
  subroutine steady_states_from_table(input, edges, flux, wall_potential_v, states, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    real(dp), intent(in) :: edges(:), flux(:), wall_potential_v
    type(crossflow_wall_state), allocatable, intent(out) :: states(:)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(frozen_model) :: m
    type(crossflow_wall_state) :: trial
    real(dp), allocatable :: depth(:), value(:), gx(:), gw(:)
    real(dp) :: high, reach, step, lowest, top, wall
    integer :: i, linear
    logical :: ok

    allocate (states(0))
    call validate_connection_wind(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'The prescribed wall potential must be finite.'
    if (.not. ieee_is_finite(wall_potential_v)) return
    message = 'A frozen exterior needs ascending finite energy edges and a nonnegative flux for each bin.'
    if (size(flux) == 0 .or. size(edges) /= size(flux) + 1) return
    if (.not. all(ieee_is_finite(edges)) .or. .not. all(ieee_is_finite(flux)) .or. any(flux < 0.0_dp)) return
    if (.not. all(edges(2:) > edges(:size(flux)))) return

    wall = wall_potential_v
    m%unit = reservoir_speed_unit(input%electron_mass_kg)*input%ion_density_m3
    m%edges = edges
    m%rate = flux/m%unit/(m%edges(2:) - m%edges(:size(flux)))
    m%edge = -edges(1)
    m%ion_flux = input%ion_density_m3*input%ion_entry_speed_mps/m%unit
    m%ion_energy = 0.5_dp*input%ion_mass_kg*input%ion_entry_speed_mps**2/qe
    m%ion_pressure = input%ion_pressure_factor*input%ion_temperature_ev
    m%field_unit = sqrt(2.0_dp*qe*input%ion_density_m3/eps0)
    m%scale = input%electrons(lbound(input%electrons, 1) + maxloc(input%electrons%density_m3, dim=1) - 1)%temperature_ev
    call m%emission%initialize(input%emission, input%electron_mass_kg, m%unit)
    message = 'A steady layer requires positive emission.'
    if (.not. m%emission%total > 0.0_dp) return
    ! The sine map removes the square-root cusp of the densities at the lowest potential.
    allocate (gx(order), gw(order))
    call gauss_legendre_unit(order, gx, gw)
    m%node = sin(0.5_dp*pi*gx)**2
    m%weight = pi*sin(0.5_dp*pi*gx)*cos(0.5_dp*pi*gx)*gw

    ! Interior minima on a scan of their depth below the wall and the frozen edge. Deeper valleys than reach let
    ! out a negligible part of the emission.
    high = min(wall, m%edge)
    call m%emission%barrier(1.0e-4_dp*inward(m, -open_end), reach, ok)
    if (.not. ok) reach = 0.0_dp
    reach = reach + m%scale
    step = m%scale/48.0_dp
    linear = ceiling(reach/step)
    allocate (depth(40 + linear), value(40 + linear))
    do i = 1, 40
      depth(i) = m%scale*10.0_dp**(-5.0_dp + 4.0_dp*real(i - 1, dp)/39.0_dp)
    end do
    do i = 1, linear
      depth(40 + i) = 0.1_dp*m%scale + step*real(i, dp)
    end do
    do i = 1, size(depth)
      value(i) = mean_excess(m, wall, high - depth(i))
    end do
    do i = 1, size(depth) - 1
      if ((value(i) > 0.0_dp) .eqv. (value(i + 1) > 0.0_dp)) cycle
      call brent_root(mean_at, high - depth(i + 1), high - depth(i), 1.0e-13_dp, lowest, ok, value(i + 1), value(i))
      if (.not. ok) cycle
      call layer_top(m, wall, lowest, top, ok)
      ! A sign change across the loss of the top is not a root.
      if (.not. ok) cycle
      if (.not. top > lowest .or. abs(mean_excess(m, wall, lowest)) > 1.0e-7_dp) cycle
      call wall_state(m, 'A', wall, lowest, top, trial, ok)
      if (ok) states = [states, trial]
    end do
    if (wall < m%edge) then
      call layer_top(m, wall, wall, top, ok)
      if (ok) ok = top > wall
      if (ok) call wall_state(m, 'C', wall, wall, top, trial, ok)
      if (ok) states = [states, trial]
    end if
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'No inner layer joins the frozen exterior at this wall potential.'
    if (size(states) == 0) return
    status = SHEATH_OK
    message = ''
  contains
    real(dp) function mean_at(x)
      real(dp), intent(in) :: x
      mean_at = mean_excess(m, wall, x)
    end function mean_at
  end subroutine steady_states_from_table

  !> Density and its potential integral of the incoming electrons with low <= E < high, one direction.
  pure subroutine table(m, psi, low, high, density, integral)
    type(frozen_model), intent(in) :: m
    real(dp), intent(in) :: psi, low, high
    real(dp), intent(out) :: density, integral
    real(dp) :: floor_e, ceiling_e, a, b
    integer :: k
    floor_e = max(low, -psi)
    ceiling_e = max(high, floor_e)
    density = 0.0_dp
    integral = 0.0_dp
    do k = 1, size(m%rate)
      if (m%edges(k + 1) <= floor_e) cycle
      if (m%edges(k) >= ceiling_e) exit
      a = sqrt(max(min(max(m%edges(k), floor_e), ceiling_e) + psi, 0.0_dp))
      b = sqrt(max(min(max(m%edges(k + 1), floor_e), ceiling_e) + psi, 0.0_dp))
      density = density + 2.0_dp*m%rate(k)*(b - a)
      integral = integral + (4.0_dp/3.0_dp)*m%rate(k)*(b**3 - a**3)
    end do
  end subroutine table

  !> Incoming flux with E >= low.
  pure real(dp) function inward(m, low) result(value)
    type(frozen_model), intent(in) :: m
    real(dp), intent(in) :: low
    integer :: n
    n = size(m%rate)
    value = sum(m%rate*(max(m%edges(2:), low) - max(m%edges(:n), low)))
  end function inward

  !> Density of the emitted electrons: those passing lowest, and inside it both ways of the rest.
  pure real(dp) function emitted(m, wall, lowest, psi, inside) result(value)
    type(frozen_model), intent(in) :: m
    real(dp), intent(in) :: wall, lowest, psi
    logical, intent(in) :: inside
    value = m%emission%density(wall, psi, -lowest, open_end)
    if (inside) value = value + 2.0_dp*m%emission%density(wall, psi, -open_end, -lowest)
  end function emitted

  !> n_e/n_i - 1 between the lowest potential and the top.
  pure real(dp) function excess(m, wall, lowest, psi) result(value)
    type(frozen_model), intent(in) :: m
    real(dp), intent(in) :: wall, lowest, psi
    real(dp) :: passing, reflected, unused
    call table(m, psi, -lowest, open_end, passing, unused)
    call table(m, psi, -open_end, -lowest, reflected, unused)
    value = passing + 2.0_dp*reflected + emitted(m, wall, lowest, psi, .false.) - 1.0_dp
  end function excess

  !> Integral of n_e/n_i - 1 from the lowest potential to psi: E^2 in units of 2 e n_i/eps0.
  pure real(dp) function action(m, wall, lowest, psi, inside) result(value)
    type(frozen_model), intent(in) :: m
    real(dp), intent(in) :: wall, lowest, psi
    logical, intent(in) :: inside
    real(dp) :: span, unused, here, base, reflected, source
    integer :: j
    span = psi - lowest
    call table(m, psi, -lowest, open_end, unused, here)
    call table(m, lowest, -lowest, open_end, unused, base)
    value = here - base - span
    if (.not. inside) then
      call table(m, psi, -open_end, -lowest, unused, reflected)
      value = value + 2.0_dp*reflected
    end if
    source = 0.0_dp
    do j = 1, order
      source = source + m%weight(j)*emitted(m, wall, lowest, lowest + span*m%node(j), inside)
    end do
    value = value + span*source
  end function action

  !> Potential where the layer over lowest ends; found is false when it is electron rich throughout.
  subroutine layer_top(m, wall, lowest, top, found)
    type(frozen_model), intent(in) :: m
    real(dp), intent(in) :: wall, lowest
    real(dp), intent(out) :: top
    logical, intent(out) :: found
    real(dp) :: previous, trial, before, now
    integer :: k
    top = m%edge
    found = .true.
    before = excess(m, wall, lowest, m%edge)
    if (before < 0.0_dp) return
    previous = m%edge
    do k = 1, top_scan - 1
      trial = m%edge - (m%edge - lowest)*(real(k, dp)/real(top_scan, dp))**2
      now = excess(m, wall, lowest, trial)
      if (now < 0.0_dp) then
        call brent_root(excess_at, trial, previous, 1.0e-14_dp, top, found, now, before)
        return
      end if
      previous = trial
      before = now
    end do
    found = .false.
  contains
    real(dp) function excess_at(p)
      real(dp), intent(in) :: p
      excess_at = excess(m, wall, lowest, p)
    end function excess_at
  end subroutine layer_top

  !> Mean charge excess between lowest and the top, zero for a field-free top; 1 without a top.
  real(dp) function mean_excess(m, wall, lowest) result(value)
    type(frozen_model), intent(in) :: m
    real(dp), intent(in) :: wall, lowest
    real(dp) :: top
    logical :: found
    value = 1.0_dp
    call layer_top(m, wall, lowest, top, found)
    if (.not. found) return
    if (.not. top > lowest) return
    value = action(m, wall, lowest, top, .false.)/(top - lowest)
  end function mean_excess

  !> Check that both first integrals stay positive and evaluate the wall.
  subroutine wall_state(m, branch, wall, lowest, top, state, ok)
    type(frozen_model), intent(in) :: m
    character(len=1), intent(in) :: branch
    real(dp), intent(in) :: wall, lowest, top
    type(crossflow_wall_state), intent(out) :: state
    logical, intent(out) :: ok
    real(dp) :: t, field, total, ions(3), inner, flux_in, escaping
    integer :: k
    ok = .false.
    if (branch == 'A') then
      if (.not. excess(m, wall, lowest, lowest) > 0.0_dp) return
      do k = 1, checks
        t = real(k, dp)/real(checks + 1, dp)
        if (.not. action(m, wall, lowest, lowest + (top - lowest)*t, .false.) > 0.0_dp) return
        if (.not. action(m, wall, lowest, lowest + (wall - lowest)*t*t, .true.) > 0.0_dp) return
      end do
      inner = action(m, wall, lowest, wall, .true.)
      if (.not. inner > 0.0_dp) return
      field = sqrt(inner)
    else
      ! From the field-free top down to the wall the layer is ion rich on average.
      total = action(m, wall, lowest, top, .false.)
      if (.not. total < 0.0_dp) return
      do k = 1, checks
        t = real(k, dp)/real(checks + 1, dp)
        if (.not. action(m, wall, lowest, lowest + (top - lowest)*t, .false.) > total) return
      end do
      field = -sqrt(-total)
    end if
    ions = [ion_density_ratio(top, m%ion_energy, m%ion_pressure), &
        ion_density_ratio(lowest, m%ion_energy, m%ion_pressure), ion_density_ratio(wall, m%ion_energy, m%ion_pressure)]
    if (.not. all(ieee_is_finite(ions))) return
    escaping = m%emission%flux_above(wall - lowest)
    flux_in = inward(m, -lowest)
    state%branch = branch
    state%wall_potential_v = wall
    state%minimum_potential_v = lowest
    state%top_potential_v = top
    state%top_charge_excess = excess(m, wall, lowest, top)
    state%wall_field_v_m = field*m%field_unit
    state%inward_flux_m2_s = flux_in*m%unit
    state%escaping_flux_m2_s = escaping*m%unit
    state%net_current_a_m2 = qe*m%unit*(flux_in - m%ion_flux - escaping)
    state%ion_density_change = maxval(abs(ions - 1.0_dp))
    ok = .true.
  end subroutine wall_state

end module sheath_model_frozen
