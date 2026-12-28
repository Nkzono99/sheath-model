! SPDX-License-Identifier: MIT
!> Semi-analytic model for a field line convected past a circle at arbitrary IMF
!! cone angle theta_B in [5, 90] deg. X_perp increases along U_perp and Y_para
!! points along +B, both in body radii. Each moving intersection (side = +1 or -1)
!! sees a steady inner layer on the cold-ion simple wave. Advect the outgoing
!! linear spectra from earlier arcs at their launch speeds. After release (X_perp > 1),
!! combine the two asymmetric ion fans and mode histories across the open wake.
!! Also provides simulator-agnostic boundary-export conditions for particle codes.
module sheath_model_advected_modes
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_quiet_nan, ieee_value
  use sheath_model_constants, only: dp, i32, pi, qe, eps0
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE, SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_field_line, only: field_line_input, validate_field_line, validate_oblique_cone, &
      boltzmann, boltzmann_full, polytropic_sound_speed_ratio, polytropic_fan_solve, &
      polytropic_fan_head_x, polytropic_fan_head_y, polytropic_fan_state, polytropic_debye_ratio, gl8_x, gl8_w
  use sheath_model_ions, only: polytropic_ion_density_ratio
  use sheath_model_reservoir, only: fixed_reservoir_input, maxwellian_electrons
  use sheath_model_emission, only: emission_source, binned_emission, maxwellian_emission
  use sheath_model_crossflow_emission, only: crossflow_reflection, crossflow_secondaries, tail_flux
  use sheath_model_mirror, only: magnetic_mirror
  use sheath_model_projected, only: crossflow_sheath, field_line_modes
  use sheath_model_frozen, only: edge_inward_table
  use sheath_model_geometry, only: magnetic_connection, trace_magnetic_connection
  use sheath_model_gyro, only: gyro_escape, maxwellian_gyro_escape
  use sheath_model_valley, only: dark_action, resample_dark_layer
  use sheath_model_sonic_transition, only: sonic_field_polytropic
  use sheath_model_field_line_fan, only: field_line_fan, solve_fan
  implicit none
  private
  public :: field_line_contact, field_line_history, field_line_slice, field_line_profile
  public :: field_line_ion_stream, field_line_boundary_conditions
  public :: solve_field_line_contact, solve_field_line_contacts, prepare_field_line, sample_field_line
  public :: evaluate_field_line_boundary, evaluate_field_line_wake_boundary

  !> Wall fluxes per material area. source is the photo flux and secondary
  !! the secondary flux able to overtake the intersection, before the
  !! potential barrier; escaping counts both beyond it. Potentials
  !! include the simple-wave offset relative to the undisturbed wind.
  type :: field_line_contact
    real(dp) :: x_r, y_r, background_v, density_m3, relative_speed_mps, debye_to_gradient
    character(len=9) :: transition = 'curvature'
    real(dp) :: edge_field_v_m = 0, curvature = 0, layer_height_m, layer_to_curvature
    real(dp) :: wall_v, minimum_v, edge_v, parallel_field_v_m, ion_density_change
    real(dp) :: ion_flux_m2_s, source_flux_m2_s, escaping_flux_m2_s, electron_flux_m2_s
    real(dp) :: cone_angle_deg = 90._dp, solar_elevation_deg = 0._dp, magnetic_tilt_rad = 0._dp
    real(dp) :: ion_temperature_ev = 0._dp
    real(dp) :: secondary_flux_m2_s = 0._dp
    ! With a shadow table the wall, the minimum and the branch are those of the lit part, the fluxes and the
    ! edge are means over the surface, and these are the unlit share and its own edge and wall.
    real(dp) :: shadow_fraction = 0._dp, shadow_edge_v = 0._dp, shadow_wall_v = 0._dp
    integer(i32) :: side = 1_i32
    character :: branch = ''
    logical :: thin = .false., resolved = .false.
  end type

  !> Resolved part of the Debye layer above the moving contact.
  !! Heights and fields are along outward B. The endpoint is just inside
  !! the edge, at a residual drop of 1.e-4 of the edge-to-minimum span.
  type :: field_line_profile
    ! The outer background excludes the separately advected modes.
    type(field_line_fan) :: fan
    real(dp), allocatable :: height_m(:), potential_v(:), field_v_m(:)
    real(dp), allocatable :: ion_density_m3(:), electron_density_m3(:), photo_density_m3(:)
  end type

  !> Normalized speeds u/C in the moving frame (C = U sin(theta_B)). Row 1 transports
  !! mode voltage in V. Row 2 is a separate ballistic photoelectron tracer in units n0.
  type :: ladder
    real(dp), allocatable :: edge(:), slope(:), area(:, :), tail(:, :), moment(:, :)
  end type

  !> What one contact launches. The unlit part of a rough surface has its own speeds; both ladders then
  !! carry their share of the surface in the areas.
  type :: spectrum
    type(ladder) :: lit, unlit
  end type

  type :: dark_reference
    logical :: ready = .false.
    type(field_line_contact) :: zero
    type(field_line_profile) :: layer
    type(dark_action) :: actions(2)
    type(spectrum) :: modes
  end type

  type :: field_line_history
    logical, private :: ready = .false.
    type(field_line_input), private :: wind
    real(dp) :: cone_angle_deg = 90._dp
    real(dp), private :: c_perp = 0._dp, u_para = 0._dp
    type(spectrum), allocatable, private :: modes(:), minus_modes(:)
    real(dp), allocatable, private :: x_r(:), y_r(:)
    type(field_line_contact), allocatable :: contact(:), minus_contact(:)
    integer(i32), allocatable :: code(:), minus_code(:)
    integer :: missed_day = 0, missed_night = 0
    integer :: minus_missed_day = 0, minus_missed_night = 0
    ! Integrated over each half line, including all arcs up to release.
    real(dp) :: launched_column_m2 = 0, missing_source_bound_m2 = 0
    real(dp) :: minus_launched_column_m2 = 0, minus_missing_source_bound_m2 = 0
  end type

  !> Cell-centred background from the tangent rays and a static
  !! Poisson-Boltzmann inversion. The separate mode voltage is the
  !! mean over each cell. The photo tracer is part of the electrons,
  !! never an extra charge in the Poisson solve.
  !! side is +1 or -1 for body half-lines (|X_perp| <= 1) and symmetric
  !! half-wakes, or 0 for full two-sided asymmetric open wakes (X_perp > 1).
  type :: field_line_slice
    real(dp) :: x_r, time_s, y0_r, dy_r, launched_column_m2, missing_source_bound_m2
    real(dp) :: cone_angle_deg = 90._dp
    integer(i32) :: side = 1_i32
    integer :: missed_day, missed_night
    real(dp), allocatable :: y_r(:), ion_density_m3(:), opposite_density_m3(:), electron_density_m3(:)
    real(dp), allocatable :: background_v(:), mode_v(:), photo_density_m3(:), parallel_flux_m2_s(:)
  end type

  !> One cold-ion inflow component exported for simulator boundary coupling.
  !! For a surface contact: normal_speed_mps is positive into the wall,
  !! tangential_speed_mps is along e_z x n in the (U, B) plane, and
  !! parallel_speed_mps is signed along +B in the body frame.
  !! For an open-wake cell: parallel_speed_mps is signed along +B,
  !! normal_speed_mps = |parallel_speed_mps|, tangential_speed_mps = C = U sin(theta_B).
  type :: field_line_ion_stream
    real(dp) :: density_m3 = 0._dp
    real(dp) :: parallel_speed_mps = 0._dp
    real(dp) :: normal_speed_mps = 0._dp
    real(dp) :: tangential_speed_mps = 0._dp
    real(dp) :: entry_potential_v = 0._dp
    real(dp) :: flux_m2_s = 0._dp
    real(dp) :: temperature_ev = 0._dp
  end type

  !> Simulator-agnostic boundary conditions exported from an oblique field-line
  !! contact (1 ion stream) or open-wake cross-section cell (2 ion streams).
  !! All potentials are relative to undisturbed upstream wind (0 V).
  !! All fluxes are per unit material surface area [m^-2 s^-1] (or per unit
  !! flux-tube area for open-wake cells where magnetic_normal_cosine = 1).
  type :: field_line_boundary_conditions
    logical :: valid = .false.
    character(len=1) :: branch = ''
    character(len=9) :: transition = ''
    real(dp) :: cone_angle_deg = 90._dp
    integer(i32) :: side = 1_i32
    real(dp) :: x_r = 0._dp, y_r = 0._dp
    real(dp) :: solar_elevation_deg = 0._dp
    real(dp) :: magnetic_tilt_rad = 0._dp, magnetic_tilt_deg = 0._dp, magnetic_normal_cosine = 1._dp
    real(dp) :: phi_wall_v = 0._dp, phi_min_v = 0._dp, phi_edge_v = 0._dp
    real(dp) :: background_v = 0._dp, plane_field_v_m = 0._dp
    real(dp), allocatable :: electron_inward_energy_edges_ev(:)
    real(dp), allocatable :: electron_inward_flux_m2_s(:)
    real(dp) :: electron_inward_flux_total_m2_s = 0._dp
    real(dp) :: electron_edge_flux_total_m2_s = 0._dp
    integer(i32) :: n_ion_streams = 0_i32
    type(field_line_ion_stream) :: ion_streams(2)
    real(dp) :: zenith_photo_flux_m2_s = 0._dp
    real(dp) :: local_photo_flux_m2_s = 0._dp
    real(dp) :: source_flux_m2_s = 0._dp
    real(dp) :: escaping_flux_m2_s = 0._dp
    logical :: gyro_escape_resolved = .false.
    real(dp) :: geometric_escape_fraction = 1._dp
    real(dp) :: gyro_escape_fraction = 1._dp
    real(dp) :: net_current_a_m2 = 0._dp
  end type

contains

  pure subroutine cone_trig(cone_angle_deg, sin_theta, cos_theta)
    real(dp), intent(in) :: cone_angle_deg
    real(dp), intent(out) :: sin_theta, cos_theta
    real(dp) :: rad
    if (cone_angle_deg == 90._dp) then
      sin_theta = 1._dp
      cos_theta = 0._dp
    else
      rad = cone_angle_deg*(pi/180._dp)
      sin_theta = sin(rad)
      cos_theta = cos(rad)
    end if
  end subroutine cone_trig

  pure real(dp) function contact_sin_alpha(x_r, s, cone_angle_deg, side) result(sin_alpha)
    real(dp), intent(in) :: x_r, s, cone_angle_deg
    integer(i32), intent(in) :: side
    real(dp) :: sin_t, cos_t
    call cone_trig(cone_angle_deg, sin_t, cos_t)
    sin_alpha = -(x_r*sin_t + real(side, dp)*s*cos_t)
  end function contact_sin_alpha

  !> Photoelectron flux faster than z that crosses a point moving at b thermal speeds, per unit flux leaving
  !! the surface at rest. kappa = 0 is the Maxwellian of tail_flux. Otherwise the normal speeds follow
  !! (1 + u**2/(2 kappa))**(-kappa): the part of x = u + b integrates in closed form and the part of -b,
  !! with x = sqrt(2 kappa)/tan(t), is the integral of sin(t)**(2 kappa - 2) up to atan(sqrt(2 kappa)/(z + b)).
  !! That integrand piles up at the upper end as kappa grows, so the panels halve towards it.
  pure elemental real(dp) function photo_tail(kappa, b, z) result(g)
    real(dp), intent(in) :: kappa, b, z
    integer, parameter :: panels = 16
    real(dp) :: x, top, part, low, width
    integer :: i, j
    if (kappa <= 0) then
      g = tail_flux(b, z)
      return
    end if
    x = z + b
    g = (1 + x*x/(2*kappa))**(1 - kappa)
    if (b <= 0) return
    top = atan2(sqrt(2*kappa), x)
    part = 0
    low = 0
    do j = 1, panels
      width = top - low
      if (j < panels) width = width/2
      do i = 1, 8
        part = part + width*gl8_w(i)*sin(low + width*gl8_x(i))**(2*kappa - 2)
      end do
      low = low + width
    end do
    g = max(0._dp, g - b*(kappa - 1)/kappa*sqrt(2*kappa)*part)
  end function

  !> Stretched finite-Debye Poisson background on [Y0, Ymax] for all -1 < X_perp < 1.
  !! Clusters quadratically near Y0 to resolve the sqrt(Y - Y0) tangent slope
  !! and finite Debye screening even in deep night where lambda_D / L_n >= 1.
  subroutine solve_poisson_fan(input, x_r, fan, status, message, cells, cone_angle_deg, side)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x_r
    type(field_line_fan), intent(out) :: fan
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    integer, intent(in), optional :: cells
    real(dp), intent(in), optional :: cone_angle_deg
    integer(i32), intent(in), optional :: side
    integer :: n, i, iter
    integer(i32) :: s_side
    real(dp) :: cs_cold, m_perp, m_out, s, head_r, lambda_0, span_r, frac, h_r, norm, factor
    real(dp) :: cone, cone_rad, c_perp, u_para, tau0, gamma, ln0, r0, sig0, sig_i, depth
    real(dp), allocatable :: y_m(:), ln_ni(:), r_inv(:), ni_norm(:), psi(:), electric(:)
    real(dp), allocatable :: dz(:), vol(:), lower(:), diag(:), upper(:), rhs(:)

    cone = 90._dp
    if (present(cone_angle_deg)) cone = cone_angle_deg
    s_side = 1_i32
    if (present(side)) s_side = side
    call validate_oblique_cone(input, cone, s_side, cone_rad, c_perp, u_para, status, message)
    if (status /= SHEATH_OK) return

    n = 384
    if (present(cells)) n = cells
    cs_cold = sqrt(qe*input%electron_temperature_ev/input%ion_mass_kg)
    tau0 = input%ion_temperature_ev/input%electron_temperature_ev
    gamma = input%ion_polytropic_index
    m_perp = c_perp/cs_cold
    m_out = real(s_side, dp)*u_para/cs_cold
    s = sqrt((1._dp - x_r)*(1._dp + x_r))
    lambda_0 = sqrt(eps0*input%electron_temperature_ev/(qe*input%density_m3))
    call polytropic_fan_solve(-m_perp*x_r/s - m_out, tau0, gamma, ln0, r0, sig0)
    depth = max(0._dp, -ln0)
    if (depth <= 0._dp .or. x_r <= polytropic_fan_head_x(m_perp, m_out, tau0, gamma)) then
      head_r = 0._dp
    else
      head_r = max(0._dp, polytropic_fan_head_y(m_perp, m_out, tau0, gamma, x_r) - s)
    end if
    if (head_r <= 0._dp) then
      allocate (fan%height_m(0:0), fan%potential_v(0:0), fan%field_v_m(0:0), fan%ion_density_m3(0:0), &
          fan%electron_density_m3(0:0), fan%ion_velocity_mps(0:0), fan%tangent_log_density(0:0))
      fan%iterations = 0
      fan%gauss_error = 0._dp
      fan%height_m = 0._dp
      fan%potential_v = 0._dp
      fan%field_v_m = 0._dp
      fan%tangent_log_density = 0._dp
      fan%ion_density_m3 = input%density_m3
      fan%electron_density_m3 = input%density_m3
      fan%ion_velocity_mps = cs_cold*m_out
      status = SHEATH_OK
      message = ''
      return
    end if
    span_r = max(head_r + 24._dp*lambda_0/input%radius_m, 40._dp*lambda_0/input%radius_m)

    allocate (y_m(0:n), ln_ni(0:n), r_inv(0:n), ni_norm(0:n), psi(0:n), electric(0:n))
    allocate (dz(n), vol(0:n), lower(0:n), diag(0:n), upper(0:n), rhs(0:n))
    y_m(0) = 0._dp
    do i = 1, n
      frac = real(i, dp)/real(n, dp)
      h_r = span_r*frac**2/(frac**2 + (1._dp - frac)**2)
      y_m(i) = h_r*input%radius_m
    end do
    do i = 0, n
      call polytropic_fan_state(m_perp, m_out, tau0, gamma, x_r, s + y_m(i)/input%radius_m, ln_ni(i), r_inv(i), sig_i)
      ni_norm(i) = exp(max(-700._dp, ln_ni(i)))
    end do
    dz = (y_m(1:n) - y_m(0:n - 1))/lambda_0
    vol(0) = 0.5_dp*dz(1)
    vol(1:n - 1) = 0.5_dp*(dz(1:n - 1) + dz(2:n))
    vol(n) = 0.5_dp*dz(n)
    psi = max(-25._dp, ln_ni)
    psi(n) = 0._dp

    status = SHEATH_NUMERICAL_FAILURE
    message = 'Stretched finite-Debye fan Poisson solver did not converge.'
    do iter = 1, 100
      lower = 0._dp
      upper = 0._dp
      diag(0) = 1._dp/dz(1) + vol(0)*exp(psi(0))
      upper(0) = -1._dp/dz(1)
      rhs(0) = (psi(1) - psi(0))/dz(1) - vol(0)*(exp(psi(0)) - ni_norm(0))
      do i = 1, n - 1
        lower(i) = -1._dp/dz(i)
        upper(i) = -1._dp/dz(i + 1)
        diag(i) = 1._dp/dz(i) + 1._dp/dz(i + 1) + vol(i)*exp(psi(i))
        rhs(i) = (psi(i + 1) - psi(i))/dz(i + 1) - (psi(i) - psi(i - 1))/dz(i) - &
            vol(i)*(exp(psi(i)) - ni_norm(i))
      end do
      diag(n) = 1._dp
      rhs(n) = -psi(n)

      do i = 1, n
        factor = lower(i)/diag(i - 1)
        diag(i) = diag(i) - factor*upper(i - 1)
        rhs(i) = rhs(i) - factor*rhs(i - 1)
      end do
      rhs(n) = rhs(n)/diag(n)
      do i = n - 1, 0, -1
        rhs(i) = (rhs(i) - upper(i)*rhs(i + 1))/diag(i)
      end do
      if (.not. all(ieee_is_finite(rhs))) return
      norm = maxval(abs(rhs))
      psi = psi + rhs/max(1._dp, 0.5_dp*norm)
      psi(n) = 0._dp
      if (norm < 1.e-11_dp) exit
    end do
    if (norm >= 1.e-11_dp) return

    electric(0) = -(input%electron_temperature_ev/lambda_0)*(psi(1) - psi(0))/dz(1)
    do i = 1, n - 1
      electric(i) = -(input%electron_temperature_ev/lambda_0)*0.5_dp* &
          ((psi(i + 1) - psi(i))/dz(i + 1) + (psi(i) - psi(i - 1))/dz(i))
    end do
    electric(n) = -(input%electron_temperature_ev/lambda_0)*(psi(n) - psi(n - 1))/dz(n)

    ! Zero-based arrays match field_line_fan so node 0 is the layer entrance.
    allocate (fan%height_m(0:n), fan%potential_v(0:n), fan%field_v_m(0:n), fan%ion_density_m3(0:n), &
        fan%electron_density_m3(0:n), fan%ion_velocity_mps(0:n), fan%tangent_log_density(0:n))
    fan%iterations = iter
    fan%gauss_error = norm
    fan%height_m = y_m
    fan%potential_v = input%electron_temperature_ev*psi
    fan%field_v_m = electric
    fan%tangent_log_density = ln_ni
    fan%ion_density_m3 = input%density_m3*ni_norm
    fan%electron_density_m3 = input%density_m3*exp(psi)
    fan%ion_velocity_mps = cs_cold*(m_out + r_inv)
    status = SHEATH_OK
    message = ''
  end subroutine

  subroutine contact_geometry(input, x, p, status, message, transition, outer, cone_angle_deg, side)
    type(field_line_fan), optional, intent(out) :: outer
    type(field_line_fan) :: fan
    character(*), optional, intent(in) :: transition
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x
    type(field_line_contact), intent(out) :: p
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp), optional, intent(in) :: cone_angle_deg
    integer(i32), optional, intent(in) :: side
    real(dp) :: cs_cold, cs_t, w_geom, w_in, s, ln, r_inv, sig_t, lambda_r, sigma, nan, lambda_m, chi
    real(dp) :: cone, cone_rad, c_perp, u_para, sin_alpha, m_perp, m_out, tau0, gamma, ti_t, tau_t, alpha2
    integer(i32) :: s_side
    nan = ieee_value(0._dp, ieee_quiet_nan)
    p%layer_height_m = nan
    p%layer_to_curvature = nan
    p%wall_v = nan
    p%edge_v = nan
    p%minimum_v = nan
    p%parallel_field_v_m = nan
    p%ion_density_change = nan
    p%escaping_flux_m2_s = nan
    p%electron_flux_m2_s = nan
    p%debye_to_gradient = huge(1._dp)
    cone = 90._dp
    if (present(cone_angle_deg)) cone = cone_angle_deg
    s_side = 1_i32
    if (present(side)) s_side = side
    call validate_oblique_cone(input, cone, s_side, cone_rad, c_perp, u_para, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'A moving surface contact requires -1 < X < 1 and supersonic cross flow.'
    cs_cold = sqrt(qe*input%electron_temperature_ev/input%ion_mass_kg)
    tau0 = input%ion_temperature_ev/input%electron_temperature_ev
    gamma = input%ion_polytropic_index
    if (abs(x) >= 1 .or. c_perp <= cs_cold*polytropic_sound_speed_ratio(0._dp, tau0, gamma)) return
    s = sqrt((1 - x)*(1 + x))
    sin_alpha = contact_sin_alpha(x, s, cone, s_side)
    w_geom = -c_perp*x/s
    w_in = w_geom - real(s_side, dp)*u_para
    m_perp = c_perp/cs_cold
    m_out = real(s_side, dp)*u_para/cs_cold
    call polytropic_fan_solve(w_in/cs_cold, tau0, gamma, ln, r_inv, sig_t)
    cs_t = cs_cold*sig_t
    if (input%ion_temperature_ev <= 0._dp) then
      ti_t = 0._dp
    else
      ti_t = input%ion_temperature_ev*exp(max(-700._dp, (gamma - 1._dp)*ln))
    end if
    tau_t = ti_t/input%electron_temperature_ev
    alpha2 = 1._dp + 0.5_dp*gamma*(gamma + 1._dp)*tau_t
    p%cone_angle_deg = cone
    p%side = s_side
    p%x_r = x
    p%y_r = real(s_side, dp)*s
    p%solar_elevation_deg = asin(max(-1._dp, min(1._dp, sin_alpha)))*(180._dp/pi)
    p%magnetic_tilt_rad = acos(max(0._dp, min(1._dp, s)))
    p%ion_temperature_ev = ti_t
    p%background_v = input%electron_temperature_ev*ln
    p%density_m3 = input%density_m3*exp(ln)
    p%relative_speed_mps = max(cs_t, w_in)
    p%ion_flux_m2_s = p%density_m3*p%relative_speed_mps*s
    if (present(transition)) then
      message = 'Expected a curvature, fan, frozen or poisson transition.'
      if (transition /= 'curvature' .and. transition /= 'fan' .and. transition /= 'frozen' .and. &
          transition /= 'poisson') return
      p%transition = transition
    end if
    sigma = sqrt(qe*input%photo_temperature_ev/input%electron_mass_kg)
    p%source_flux_m2_s = s*input%zenith_photo_flux_m2_s*max(0._dp, sin_alpha)* &
        photo_tail(input%photo_kappa, max(0._dp, w_geom/sigma), 0._dp)
    lambda_r = sqrt(eps0*input%electron_temperature_ev/(qe*input%density_m3))/input%radius_m
    if (p%transition == 'poisson') then
      call solve_poisson_fan(input, x, fan, status, message, cone_angle_deg=cone, side=s_side)
      if (status /= SHEATH_OK) return
      p%background_v = fan%potential_v(0)
      p%density_m3 = max(fan%electron_density_m3(0), input%density_m3*1.e-30_dp)
      p%ion_flux_m2_s = p%density_m3*p%relative_speed_mps*s
      p%debye_to_gradient = polytropic_debye_ratio(x, s, m_perp, m_out, tau0, gamma, ln, &
          lambda_r/sqrt(p%density_m3/input%density_m3))
      lambda_m = lambda_r*input%radius_m/sqrt(p%density_m3/input%density_m3)
      chi = (cs_cold/p%relative_speed_mps)**2
      p%curvature = 2*(c_perp/p%relative_speed_mps)**2*lambda_m/(s**3*input%radius_m)
      p%thin = p%debye_to_gradient < 1 .and. alpha2*p%curvature < 1
      p%edge_field_v_m = -sonic_field_polytropic(min(1._dp, p%curvature), chi, tau_t, gamma)* &
          input%electron_temperature_ev/lambda_m
      if (present(outer)) outer = fan
      status = SHEATH_OK
      message = ''
      return
    end if
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'No thin-layer scale separation on the rarefaction fan.'
    if (ln <= log(tiny(1._dp))) return
    p%debye_to_gradient = polytropic_debye_ratio(x, s, m_perp, m_out, tau0, gamma, ln, &
        lambda_r/sqrt(p%density_m3/input%density_m3))
    p%thin = p%debye_to_gradient < 1
    if (.not. p%thin) return
    if (p%transition /= 'frozen') then
      ! Relative change of the speed squared during transit of one
      ! Debye length. The circular intersection accelerates at
      ! C**2/(R*S**3) towards the body. Keep the simple-wave flux.
      lambda_m = lambda_r*input%radius_m/sqrt(p%density_m3/input%density_m3)
      chi = (cs_cold/p%relative_speed_mps)**2
      p%curvature = 2*(c_perp/p%relative_speed_mps)**2*lambda_m/(s**3*input%radius_m)
      p%thin = alpha2*p%curvature < 1
      if (.not. p%thin) return
      if (p%transition == 'fan') then
        call solve_fan(input, x, fan, status, message, cone_angle_deg=cone, side=s_side)
        if (status /= SHEATH_OK) return
        p%edge_field_v_m = fan%field_v_m(0)
        if (present(outer)) outer = fan
      else
        p%edge_field_v_m = -sonic_field_polytropic(p%curvature, chi, tau_t, gamma)*input%electron_temperature_ev/lambda_m
      end if
    end if
    status = SHEATH_OK
    message = ''
  end subroutine

  subroutine check_width(input, p, height_m, status, message)
    type(field_line_input), intent(in) :: input
    type(field_line_contact), intent(inout) :: p
    real(dp), intent(in) :: height_m
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: field_unit
    status = SHEATH_OK
    message = ''
    p%layer_height_m = height_m
    if (p%transition == 'frozen') return
    field_unit = sqrt(qe*p%density_m3*input%electron_temperature_ev/eps0)
    p%layer_to_curvature = p%curvature*(field_unit/input%electron_temperature_ev)*height_m
    p%thin = p%thin .and. p%layer_to_curvature < 1
    if (p%transition == 'poisson') return
    if (.not. p%thin) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'Resolved layer exceeds the local curvature length.'
    end if
  end subroutine

  !> The wind in the frame of a contact, and the photoelectrons that overtake it.
  function contact_wind(input, p, bins) result(v)
    type(field_line_input), intent(in) :: input
    type(field_line_contact), intent(in) :: p
    integer, intent(in) :: bins
    type(fixed_reservoir_input) :: v
    real(dp), allocatable :: z(:), tail(:), flux(:)
    real(dp) :: b, z_top, s, sin_t, cos_t, sin_alpha, w_geom, sigma_ph
    integer :: j
    s = abs(p%y_r)
    call cone_trig(p%cone_angle_deg, sin_t, cos_t)
    sin_alpha = max(0._dp, contact_sin_alpha(p%x_r, s, p%cone_angle_deg, p%side))
    w_geom = -input%speed_mps*sin_t*p%x_r/s
    v%electrons = [maxwellian_electrons(p%density_m3, input%electron_temperature_ev, p%relative_speed_mps)]
    v%ion_density_m3 = p%density_m3
    v%ion_mass_kg = input%ion_mass_kg
    v%electron_mass_kg = input%electron_mass_kg
    v%ion_entry_speed_mps = p%relative_speed_mps
    v%ion_temperature_ev = p%ion_temperature_ev
    v%ion_pressure_factor = input%ion_polytropic_index
    if (p%source_flux_m2_s > epsilon(1._dp)*p%ion_flux_m2_s) then
      sigma_ph = sqrt(qe*input%photo_temperature_ev/input%electron_mass_kg)
      b = max(0._dp, w_geom/sigma_ph)
      if (b <= 0._dp .and. input%photo_kappa <= 0) then
        v%emission = maxwellian_emission(1._dp, input%photo_temperature_ev)
        v%emission = v%emission%with_outward_flux(sin_alpha*input%zenith_photo_flux_m2_s, input%electron_mass_kg)
      else
        if (input%photo_kappa > 0) then
          ! The power-law tail needs bins far beyond the core: quadratic spacing keeps the core resolved.
          z_top = 24
          z = [(z_top*(real(j, dp)/bins)**2, j=0, bins)]
        else
          z_top = min(8._dp, max(0.5_dp, 28._dp/max(1._dp, b)))
          z = [(z_top*j/bins, j=0, bins)]
        end if
        tail = sin_alpha*input%zenith_photo_flux_m2_s*photo_tail(input%photo_kappa, b, z)
        ! The last bin takes what lies beyond it.
        if (input%photo_kappa > 0) tail(bins + 1) = 0
        flux = max(0._dp, tail(:bins) - tail(2:))
        if (sum(flux) > epsilon(1._dp)*p%ion_flux_m2_s/s) then
          v%emission = binned_emission(input%photo_temperature_ev*z**2/2, flux)
        else
          v%emission = maxwellian_emission(0._dp, input%photo_temperature_ev)
        end if
      end if
    else
      v%emission = maxwellian_emission(0._dp, input%photo_temperature_ev)
    end if
  end function contact_wind

  subroutine launch(input, p, bins, o, status, message, actions)
    type(dark_action), optional, intent(out) :: actions(2)
    type(field_line_input), intent(in) :: input
    type(field_line_contact), intent(inout) :: p
    integer, intent(in) :: bins
    type(crossflow_sheath), intent(out) :: o
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(fixed_reservoir_input) :: v
    type(crossflow_secondaries) :: law
    type(crossflow_reflection) :: reflection
    type(magnetic_mirror) :: mirror
    real(dp) :: b_e, d, cut, field_unit, s, sin_t, cos_t, w_geom
    s = abs(p%y_r)
    call cone_trig(p%cone_angle_deg, sin_t, cos_t)
    w_geom = -input%speed_mps*sin_t*p%x_r/s
    d = p%relative_speed_mps
    b_e = d/sqrt(qe*input%electron_temperature_ev/input%electron_mass_kg)
    ! A nonzero but negligible photo tail cannot resolve a floating
    ! voltage when both counter-fluxes are below one ulp of the beam.
    if (tail_flux(b_e, 0._dp) <= sqrt(2*pi)*b_e*epsilon(1._dp) .and. &
        p%source_flux_m2_s <= epsilon(1._dp)*p%ion_flux_m2_s) then
      if (p%transition == 'poisson') then
        call beam_neutral_layer()
        return
      end if
      status = SHEATH_NUMERICAL_FAILURE
      message = 'Unresolvable return current at the leading tangent.'
      return
    end if
    v = contact_wind(input, p, bins)
    field_unit = sqrt(qe*p%density_m3*input%electron_temperature_ev/eps0)
    ! The surface is at rest, the contact climbs the field line at w_geom, and a field line inclined to the
    ! surface takes along the cosine of the emission, as in the photo flux.
    law = input%secondaries
    law%approach_ev = 0.5_dp*input%electron_mass_kg*w_geom*abs(w_geom)/qe
    law%release = s
    reflection = input%reflection
    reflection%approach_ev = law%approach_ev
    mirror = input%mirror
    mirror%temperature_ev = input%photo_temperature_ev
    mirror%kappa = input%photo_kappa
    mirror%approach_ev = max(0._dp, law%approach_ev)
    call field_line_modes(v, o, status, message, p%transition /= 'frozen', -p%edge_field_v_m/field_unit, actions, &
        reflection=reflection, secondaries=law, &
        nonlinear=input%exterior == 'nonlinear' .and. p%solar_elevation_deg > 0, mirror=mirror)
    if (status /= SHEATH_OK) then
      if (p%transition == 'poisson' .and. tail_flux(b_e, 0._dp) <= 1.e-4_dp*sqrt(2*pi)*b_e .and. &
          p%source_flux_m2_s <= 1.e-6_dp*p%ion_flux_m2_s) then
        call beam_neutral_layer()
      end if
      return
    end if
    associate (l => o%layer)
      call check_width(input, p, l%z_m(size(l%z_m)), status, message)
      if (status /= SHEATH_OK) return
      cut = 2*qe*(l%edge_potential_v - l%minimum_potential_v)/input%electron_mass_kg
      p%electron_flux_m2_s = s*(sum(l%inward_speed_mps*l%inward_vdf_s_m4*l%speed_weights_mps, &
          mask=l%inward_speed_mps**2 >= cut) - l%reflected_flux_m2_s)
      p%escaping_flux_m2_s = s*l%escaping_flux_m2_s
      p%secondary_flux_m2_s = s*l%secondary_flux_m2_s*tail_flux(law%outrun()*sqrt(2/law%temperature_ev), 0._dp)
      p%edge_v = p%background_v + l%edge_potential_v
      p%minimum_v = p%background_v + l%minimum_potential_v
      p%wall_v = p%background_v + l%wall_potential_v
      p%parallel_field_v_m = l%electric_field_v_m(1)
      p%ion_density_change = l%ion_density_change
      p%branch = l%branch
      p%resolved = .true.
    end associate
  contains
    subroutine beam_neutral_layer()
      if (allocated(o%outward_speed_mps)) deallocate (o%outward_speed_mps)
      if (allocated(o%outward_weights_mps)) deallocate (o%outward_weights_mps)
      if (allocated(o%outward_vdf_s_m4)) deallocate (o%outward_vdf_s_m4)
      if (allocated(o%mode_voltage_v)) deallocate (o%mode_voltage_v)
      if (allocated(o%layer%z_m)) deallocate (o%layer%z_m)
      if (allocated(o%layer%potential_v)) deallocate (o%layer%potential_v)
      if (allocated(o%layer%electric_field_v_m)) deallocate (o%layer%electric_field_v_m)
      if (allocated(o%layer%electron_density_m3)) deallocate (o%layer%electron_density_m3)
      if (allocated(o%layer%emitted_electron_density_m3)) deallocate (o%layer%emitted_electron_density_m3)
      if (allocated(o%layer%inward_speed_mps)) deallocate (o%layer%inward_speed_mps)
      if (allocated(o%layer%speed_weights_mps)) deallocate (o%layer%speed_weights_mps)
      if (allocated(o%layer%inward_vdf_s_m4)) deallocate (o%layer%inward_vdf_s_m4)
      allocate (o%outward_speed_mps(1), o%outward_weights_mps(1), o%outward_vdf_s_m4(1), o%mode_voltage_v(1))
      o%outward_speed_mps = [sqrt(qe*input%electron_temperature_ev/input%electron_mass_kg)]
      o%outward_weights_mps = 2._dp*o%outward_speed_mps
      o%outward_vdf_s_m4 = [0._dp]
      o%reflected_vdf_s_m4 = [0._dp]
      o%mode_voltage_v = [0._dp]
      allocate (o%layer%z_m(2), o%layer%potential_v(2), o%layer%electric_field_v_m(2), &
          o%layer%electron_density_m3(2), o%layer%emitted_electron_density_m3(2))
      o%layer%z_m = [0._dp, sqrt(eps0*input%electron_temperature_ev/(qe*p%density_m3))]
      o%layer%potential_v = [0._dp, 0._dp]
      o%layer%electric_field_v_m = [0._dp, 0._dp]
      o%layer%electron_density_m3 = [p%density_m3, p%density_m3]
      o%layer%emitted_electron_density_m3 = [0._dp, 0._dp]
      o%layer%edge_potential_v = 0._dp
      o%layer%minimum_potential_v = 0._dp
      o%layer%wall_potential_v = 0._dp
      o%layer%escaping_flux_m2_s = 0._dp
      p%layer_height_m = o%layer%z_m(2)
      p%layer_to_curvature = 0._dp
      p%electron_flux_m2_s = p%ion_flux_m2_s
      p%escaping_flux_m2_s = 0._dp
      p%edge_v = p%background_v
      p%minimum_v = p%background_v
      p%wall_v = p%background_v
      p%parallel_field_v_m = 0._dp
      p%ion_density_change = 0._dp
      p%branch = 'C'
      p%resolved = .true.
      status = SHEATH_OK
      message = ''
    end subroutine beam_neutral_layer
  end subroutine

  !> Floating sheath on the moving intersection (side = +1 upper or -1 lower) at X_perp in (-1,1).
  !! 'curvature' estimates the sonic field. 'fan' obtains a field from the tangent ion response.
  !! 'poisson' solves a stretched finite-Debye Poisson background across the full circle.
  !! 'frozen' holds ion density constant in the inner layer.
  !! cone_angle_deg defaults to 90 deg and side defaults to +1 for exact backward compatibility.
  subroutine solve_field_line_contact(input, x_r, point, status, message, bins, &
      transition, profile, cone_angle_deg, side)
    character(*), optional, intent(in) :: transition
    type(field_line_profile), optional, intent(out) :: profile
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x_r
    type(field_line_contact), intent(out) :: point
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    integer, optional, intent(in) :: bins
    real(dp), optional, intent(in) :: cone_angle_deg
    integer(i32), optional, intent(in) :: side
    integer :: m
    integer(i32) :: s_side
    real(dp) :: cone, cone_rad, c_perp, u_para
    cone = 90._dp
    if (present(cone_angle_deg)) cone = cone_angle_deg
    s_side = 1_i32
    if (present(side)) s_side = side
    call validate_field_line(input, [x_r], status, message)
    if (status /= SHEATH_OK) return
    call validate_oblique_cone(input, cone, s_side, cone_rad, c_perp, u_para, status, message)
    if (status /= SHEATH_OK) return
    m = 32
    if (present(bins)) m = bins
    if (m < 1 .or. m > huge(m)/64) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'Expected a positive, representable emission bin count.'
      return
    end if
    call one(input, x_r, m, transition, point, status, message, profile=profile, cone_angle_deg=cone, side=s_side)
  end subroutine

  subroutine copy_profile(input, point, o, profile)
    type(field_line_input), intent(in) :: input
    type(field_line_contact), intent(in) :: point
    type(crossflow_sheath), intent(in) :: o
    type(field_line_profile), intent(out) :: profile
    real(dp) :: chi, tau_t, gamma
    integer :: j
    associate (l => o%layer)
      profile%height_m = l%z_m
      profile%potential_v = point%background_v + l%potential_v
      profile%field_v_m = l%electric_field_v_m
      profile%electron_density_m3 = l%electron_density_m3
      profile%photo_density_m3 = l%emitted_electron_density_m3
      allocate (profile%ion_density_m3(size(l%z_m)))
      profile%ion_density_m3 = point%density_m3
      if (point%transition /= 'frozen') then
        chi = qe*input%electron_temperature_ev/(input%ion_mass_kg*point%relative_speed_mps**2)
        tau_t = point%ion_temperature_ev/input%electron_temperature_ev
        gamma = input%ion_polytropic_index
        do j = 1, size(l%z_m)
          profile%ion_density_m3(j) = point%density_m3*polytropic_ion_density_ratio( &
              (l%edge_potential_v - l%potential_v(j))/input%electron_temperature_ev, chi, tau_t, gamma)
        end do
      end if
    end associate
  end subroutine

  !> Solve independent positions in input order. A failed layer leaves
  !! its code and no profile. Invalid input fails the entire request.
  subroutine solve_field_line_contacts(input, x_r, points, codes, status, message, bins, transition, profiles, &
      cone_angle_deg, side)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x_r(:)
    type(field_line_contact), intent(out) :: points(:)
    integer(i32), intent(out) :: codes(:), status
    character(*), intent(out) :: message
    integer, optional, intent(in) :: bins
    character(*), optional, intent(in) :: transition
    type(field_line_profile), optional, intent(out) :: profiles(:)
    real(dp), optional, intent(in) :: cone_angle_deg
    integer(i32), optional, intent(in) :: side
    integer :: m
    integer(i32) :: s_side
    real(dp) :: cone, cone_rad, c_perp, u_para
    cone = 90._dp
    if (present(cone_angle_deg)) cone = cone_angle_deg
    s_side = 1_i32
    if (present(side)) s_side = side
    call validate_field_line(input, x_r, status, message)
    if (status /= SHEATH_OK) return
    call validate_oblique_cone(input, cone, s_side, cone_rad, c_perp, u_para, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected one field-line contact, code and optional profile per position.'
    if (size(points) /= size(x_r) .or. size(codes) /= size(x_r)) return
    if (present(profiles)) then
      if (size(profiles) /= size(x_r)) return
    end if
    m = 32
    if (present(bins)) m = bins
    call contacts(input, x_r, m, transition, points, codes, status, message, .false., profiles, &
        cone_angle_deg=cone, side=s_side)
  end subroutine

  !> Dispatch independent contacts and retain input order. Strict
  !! histories report the first failure in angular order, irrespective
  !! of the order in which workers completed their panels.
  subroutine contacts(input, x, bins, transition, points, codes, status, message, strict, profiles, modes, &
      cone_angle_deg, side)
!$  use omp_lib, only: omp_get_max_threads, omp_in_parallel
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x(:)
    integer, intent(in) :: bins
    character(*), optional, intent(in) :: transition
    type(field_line_contact), intent(out) :: points(:)
    integer(i32), intent(out) :: codes(:), status
    character(*), intent(out) :: message
    logical, intent(in) :: strict
    type(field_line_profile), optional, intent(out) :: profiles(:)
    type(spectrum), optional, intent(out) :: modes(:)
    real(dp), optional, intent(in) :: cone_angle_deg
    integer(i32), optional, intent(in) :: side
    type(dark_reference) :: dark
    logical, allocatable :: fatal(:)
    character(256), allocatable :: detail(:)
    integer :: i, workers
    integer(i32) :: s_side
    real(dp) :: cone, sin_t, cos_t, x_term

    cone = 90._dp
    if (present(cone_angle_deg)) cone = cone_angle_deg
    s_side = 1_i32
    if (present(side)) s_side = side
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected a positive, representable emission bin count.'
    if (bins < 1 .or. bins > huge(bins)/64) return
    call cone_trig(cone, sin_t, cos_t)
    x_term = -real(s_side, dp)*cos_t
    ! Dark-side rescaling assumes constant sonic speed and ion temperature ratio across the dark side;
    ! that holds for cold ions (T_i = 0) and isothermal ions (gamma = 1), not for gamma > 1 cooling, and not
    ! for secondaries, whose release follows the slope of the surface.
    if (count(x >= x_term) > 1 .and. input%secondaries%peak_yield <= 0._dp .and. &
        .not. (input%ion_temperature_ev > 0._dp .and. input%ion_polytropic_index > 1._dp)) then
      call prepare_dark(input, bins, transition, dark, cone, s_side)
    end if
    allocate (detail(size(x)), fatal(size(x)))
    workers = 1
!$  if (.not. omp_in_parallel()) workers = min(omp_get_max_threads(), size(x))
    !$omp parallel do schedule(dynamic, 1) if(workers > 1) num_threads(workers) default(none) &
    !$omp& shared(input, x, bins, transition, points, codes, detail, fatal, profiles, modes, dark, cone, s_side)
    do i = 1, size(x)
      fatal(i) = .false.
      if (present(profiles)) then
        call one(input, x(i), bins, transition, points(i), codes(i), detail(i), dark, profiles(i), &
            cone_angle_deg=cone, side=s_side)
      else if (present(modes)) then
        call one(input, x(i), bins, transition, points(i), codes(i), detail(i), dark, mode=modes(i), &
            cone_angle_deg=cone, side=s_side)
        fatal(i) = points(i)%resolved .and. codes(i) /= SHEATH_OK
      else
        call one(input, x(i), bins, transition, points(i), codes(i), detail(i), dark, &
            cone_angle_deg=cone, side=s_side)
      end if
    end do
    !$omp end parallel do
    do i = 1, size(x)
      if (codes(i) == SHEATH_OK) cycle
      if (strict .or. fatal(i) .or. codes(i) == SHEATH_INVALID_ARGUMENT) then
        status = codes(i)
        message = detail(i)
        return
      end if
    end do
    status = SHEATH_OK
    message = ''
    if (any(codes /= SHEATH_OK)) message = 'Some contacts were unresolved. Check individual codes.'
  end subroutine

  subroutine one(input, x, bins, transition, point, status, message, dark, profile, mode, cone_angle_deg, side)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x
    integer, intent(in) :: bins
    character(*), optional, intent(in) :: transition
    type(field_line_contact), intent(out) :: point
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(dark_reference), optional, intent(in) :: dark
    type(field_line_profile), optional, intent(out) :: profile
    type(spectrum), optional, intent(out) :: mode
    real(dp), optional, intent(in) :: cone_angle_deg
    integer(i32), optional, intent(in) :: side
    type(crossflow_sheath) :: o
    type(field_line_fan) :: fan
    logical :: reused
    real(dp) :: cone, sin_t, cos_t, x_term, c_perp, share
    integer(i32) :: s_side

    cone = 90._dp
    if (present(cone_angle_deg)) cone = cone_angle_deg
    s_side = 1_i32
    if (present(side)) s_side = side
    call cone_trig(cone, sin_t, cos_t)
    c_perp = input%speed_mps*sin_t
    x_term = -real(s_side, dp)*cos_t
    call contact_geometry(input, x, point, status, message, transition, fan, cone_angle_deg=cone, side=s_side)
    if (status /= SHEATH_OK) return
    reused = .false.
    if (x >= x_term .and. present(dark)) then
      if (dark%ready) call scale_dark(input, point, dark, reused, status, message, profile)
    end if
    if (status /= SHEATH_OK) return
    if (reused) then
      if (present(mode)) mode = dark%modes
    else
      share = 0
      if (point%solar_elevation_deg > 0 .and. point%source_flux_m2_s > 0) then
        share = input%shadow(90 - point%solar_elevation_deg)
      end if
      if (share > 0) then
        call rough()
      else
        call launch(input, point, bins, o, status, message)
        if (status /= SHEATH_OK) return
        if (present(mode)) call make_spectrum(input, c_perp, o, mode%lit, status, message)
        if (present(profile)) call copy_profile(input, point, o, profile)
      end if
    end if
    if (present(profile)) profile%fan = fan
  contains
    !> A rough surface: its unlit share emits nothing and floats on its own, and the lit share emits all the
    !! photoelectrons. The two launch their modes side by side, which is exact for the linear exterior.
    subroutine rough()
      type(field_line_input) :: part
      type(field_line_contact) :: lit, unlit
      type(crossflow_sheath) :: od
      real(dp) :: edge
      part = input
      part%zenith_photo_flux_m2_s = input%zenith_photo_flux_m2_s/(1 - share)
      lit = point
      lit%source_flux_m2_s = point%source_flux_m2_s/(1 - share)
      call launch(part, lit, bins, o, status, message)
      if (status /= SHEATH_OK) return
      part%zenith_photo_flux_m2_s = 0
      unlit = point
      unlit%source_flux_m2_s = 0
      call launch(part, unlit, bins, od, status, message)
      if (status /= SHEATH_OK) return
      lit%source_flux_m2_s = point%source_flux_m2_s
      point = lit
      point%electron_flux_m2_s = (1 - share)*lit%electron_flux_m2_s + share*unlit%electron_flux_m2_s
      point%escaping_flux_m2_s = (1 - share)*lit%escaping_flux_m2_s + share*unlit%escaping_flux_m2_s
      point%secondary_flux_m2_s = (1 - share)*lit%secondary_flux_m2_s + share*unlit%secondary_flux_m2_s
      point%edge_v = (1 - share)*lit%edge_v + share*unlit%edge_v
      point%shadow_fraction = share
      point%shadow_edge_v = unlit%edge_v
      point%shadow_wall_v = unlit%wall_v
      if (present(profile)) call copy_profile(input, point, o, profile)
      if (.not. present(mode)) return
      call make_spectrum(input, c_perp, o, mode%lit, status, message, 1 - share)
      if (status /= SHEATH_OK) return
      call make_spectrum(input, c_perp, od, mode%unlit, status, message, share)
      if (status /= SHEATH_OK) return
      ! The modes of both parts must add up to the mean of the two edges found from the pressure balance.
      edge = (1 - share)*o%layer%edge_potential_v + share*od%layer%edge_potential_v
      if (abs(mode%lit%tail(1, 1) + mode%unlit%tail(1, 1) - edge) > 1.e-5_dp*input%electron_temperature_ev) then
        status = SHEATH_NUMERICAL_FAILURE
        message = 'The modes of the lit and the unlit surface do not add up to their edge potentials.'
      end if
    end subroutine
  end subroutine

  !> Replace each Gauss weight by a speed interval of the same width
  !! with linear density of the same mass and centroid. This integrates
  !! narrow moving packets instead of sampling discrete delta fronts.
  subroutine make_spectrum(input, c_perp, o, s, status, message, share)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: c_perp
    type(crossflow_sheath), intent(in) :: o
    type(ladder), intent(out) :: s
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    ! Share of the surface that launches this ladder.
    real(dp), optional, intent(in) :: share
    integer :: i, n
    real(dp) :: v, h, cut
    n = size(o%mode_voltage_v)
    allocate (s%edge(0:n), s%slope(n), s%area(2, n), s%tail(2, n + 1), s%moment(2, 0:n))
    s%area(1, :) = o%mode_voltage_v
    cut = 2*qe*(o%layer%edge_potential_v - o%layer%minimum_potential_v)/input%electron_mass_kg
    ! Below cut the outward distribution is the wind the valley turns back; above it, the wind electrons a
    ! reflecting surface sent back are not part of the photoelectron tracer.
    s%area(2, :) = merge(o%outward_weights_mps*(o%outward_vdf_s_m4 - o%reflected_vdf_s_m4)/input%density_m3, 0._dp, &
        o%outward_speed_mps**2 >= cut)
    s%edge(0) = 0
    s%moment(:, 0) = 0
    s%tail(:, n + 1) = 0
    do i = 1, n
      v = o%outward_speed_mps(i)/c_perp
      h = o%outward_weights_mps(i)/c_perp
      s%edge(i) = s%edge(i - 1) + h
      s%slope(i) = 12*((v - s%edge(i - 1))/h - 0.5_dp)
      s%moment(:, i) = s%moment(:, i - 1) + s%area(:, i)*v
      s%tail(:, n + 1 - i) = s%tail(:, n + 2 - i) + s%area(:, n + 1 - i)
    end do
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Velocity reconstruction lost positivity or photoelectron flux.'
    if (.not. all(ieee_is_finite(s%slope)) .or. any(abs(s%slope) > 2)) return
    if (abs(s%moment(2, n) - o%layer%escaping_flux_m2_s/(input%density_m3*c_perp)) > 1.e-7_dp) return
    if (present(share)) then
      s%area = share*s%area
      s%tail = share*s%tail
      s%moment = share*s%moment
    end if
    status = SHEATH_OK
    message = ''
  end subroutine

  !> On the dark side (X_perp >= -side*cos(theta_B)) the relative speed is cs
  !! and the source is zero. The normalized VDF and barrier are then common to
  !! all dark positions on that side. The reference lives only for this batch.
  subroutine prepare_dark(input, bins, transition, dark, cone_angle_deg, side)
    type(field_line_input), intent(in) :: input
    integer, intent(in) :: bins
    character(*), optional, intent(in) :: transition
    type(dark_reference), intent(out) :: dark
    real(dp), intent(in) :: cone_angle_deg
    integer(i32), intent(in) :: side
    type(crossflow_sheath) :: o
    integer(i32) :: status
    character(256) :: message
    real(dp) :: sin_t, cos_t, x_term, c_perp
    call cone_trig(cone_angle_deg, sin_t, cos_t)
    c_perp = input%speed_mps*sin_t
    x_term = -real(side, dp)*cos_t
    call contact_geometry(input, x_term, dark%zero, status, message, transition, &
        cone_angle_deg=cone_angle_deg, side=side)
    if (status /= SHEATH_OK) return
    call launch(input, dark%zero, bins, o, status, message, dark%actions)
    if (status /= SHEATH_OK .or. dark%zero%branch /= 'C') return
    call make_spectrum(input, c_perp, o, dark%modes%lit, status, message)
    if (status /= SHEATH_OK) return
    call copy_profile(input, dark%zero, o, dark%layer)
    dark%ready = .true.
  end subroutine

  subroutine scale_dark(input, p, dark, reused, status, message, profile)
    type(field_line_input), intent(in) :: input
    type(field_line_contact), intent(inout) :: p
    type(dark_reference), intent(in) :: dark
    logical, intent(out) :: reused
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(field_line_profile), optional, intent(out) :: profile
    real(dp), allocatable :: z(:), field(:)
    real(dp) :: factor, delta
    status = SHEATH_OK
    message = ''
    call resample_dark_layer(dark%actions, input%electron_temperature_ev, p%density_m3, p%edge_field_v_m, z, field, reused)
    if (.not. reused) return
    call check_width(input, p, z(size(z)), status, message)
    if (status /= SHEATH_OK) return
    associate (zero => dark%zero)
      factor = p%density_m3/zero%density_m3
      delta = p%background_v - zero%background_v
      p%edge_v = zero%edge_v + delta
      p%wall_v = zero%wall_v + delta
      p%minimum_v = zero%minimum_v + delta
      p%parallel_field_v_m = field(1)
      p%escaping_flux_m2_s = 0
      p%electron_flux_m2_s = (zero%electron_flux_m2_s/abs(zero%y_r))*factor*abs(p%y_r)
      p%ion_density_change = zero%ion_density_change
      p%branch = zero%branch
      p%resolved = .true.
    end associate
    if (.not. present(profile)) return
    call move_alloc(z, profile%height_m)
    call move_alloc(field, profile%field_v_m)
    profile%potential_v = dark%layer%potential_v + delta
    profile%electron_density_m3 = dark%layer%electron_density_m3*factor
    profile%ion_density_m3 = dark%layer%ion_density_m3*factor
    profile%photo_density_m3 = dark%layer%photo_density_m3
  end subroutine

  !> Uniform angular panels on both sides (+1 and -1). Missing launches require an
  !! explicit opt-in on either side. At cone_angle_deg = 90 deg the two sides are
  !! symmetric and the negative side is mirrored directly from the positive side.
  subroutine prepare_field_line(input, panels_per_quadrant, history, status, message, bins, allow_partial, &
      transition, cone_angle_deg)
    character(*), optional, intent(in) :: transition
    type(field_line_input), intent(in) :: input
    integer, intent(in) :: panels_per_quadrant
    type(field_line_history), intent(out) :: history
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    integer, optional, intent(in) :: bins
    logical, optional, intent(in) :: allow_partial
    real(dp), optional, intent(in) :: cone_angle_deg
    real(dp), allocatable :: x(:)
    integer :: i, m, n
    real(dp) :: dt, cone, cone_rad, c_perp, u_para, s_abs
    logical :: partial
    cone = 90._dp
    if (present(cone_angle_deg)) cone = cone_angle_deg
    call validate_field_line(input, [0._dp], status, message)
    if (status /= SHEATH_OK) return
    call validate_oblique_cone(input, cone, 1_i32, cone_rad, c_perp, u_para, status, message)
    if (status /= SHEATH_OK) return
    m = 32
    if (present(bins)) m = bins
    n = panels_per_quadrant
    partial = .false.
    if (present(allow_partial)) partial = allow_partial
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected positive angular and emission bin counts.'
    if (n < 1 .or. n > huge(n)/2 .or. m < 1 .or. m > huge(m)/64) return
    history%wind = input
    history%cone_angle_deg = cone
    history%c_perp = c_perp
    history%u_para = u_para
    allocate (history%modes(2*n), history%contact(2*n), history%code(2*n), history%x_r(0:2*n), history%y_r(0:2*n))
    allocate (history%minus_modes(2*n), history%minus_contact(2*n), history%minus_code(2*n))
    history%x_r = [(sin((i - n)*(pi/2)/n), i=0, 2*n)]
    history%x_r(0) = -1
    history%x_r(2*n) = 1
    history%y_r = sqrt((1 - history%x_r)*(1 + history%x_r))
    x = [(sin((i - n - 0.5_dp)*(pi/2)/n), i=1, 2*n)]
    call contacts(input, x, m, transition, history%contact, history%code, status, message,.not. partial, &
        modes=history%modes, cone_angle_deg=cone, side=1_i32)
    if (status /= SHEATH_OK) return
    if (cone == 90._dp) then
      history%minus_contact = history%contact
      history%minus_contact%side = -1_i32
      history%minus_contact%y_r = -history%contact%y_r
      history%minus_code = history%code
      history%minus_modes = history%modes
    else
      call contacts(input, x, m, transition, history%minus_contact, history%minus_code, status, message,.not. partial, &
          modes=history%minus_modes, cone_angle_deg=cone, side=-1_i32)
      if (status /= SHEATH_OK) return
    end if
    do i = 1, 2*n
      dt = (history%x_r(i) - history%x_r(i - 1))*input%radius_m/c_perp
      associate (p => history%contact(i))
        s_abs = abs(p%y_r)
        if (history%code(i) == SHEATH_OK) then
          history%launched_column_m2 = history%launched_column_m2 + dt*p%escaping_flux_m2_s/s_abs
        else if (p%solar_elevation_deg > 0._dp) then
          history%missed_day = history%missed_day + 1
          history%missing_source_bound_m2 = history%missing_source_bound_m2 + dt*p%source_flux_m2_s/s_abs
        else
          history%missed_night = history%missed_night + 1
        end if
      end associate
      associate (pm => history%minus_contact(i))
        s_abs = abs(pm%y_r)
        if (history%minus_code(i) == SHEATH_OK) then
          history%minus_launched_column_m2 = history%minus_launched_column_m2 + dt*pm%escaping_flux_m2_s/s_abs
        else if (pm%solar_elevation_deg > 0._dp) then
          history%minus_missed_day = history%minus_missed_day + 1
          history%minus_missing_source_bound_m2 = history%minus_missing_source_bound_m2 + dt*pm%source_flux_m2_s/s_abs
        else
          history%minus_missed_night = history%minus_missed_night + 1
        end if
      end associate
    end do
    if (all(history%code /= SHEATH_OK) .and. all(history%minus_code /= SHEATH_OK)) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'No launch panel could be resolved.'
      return
    end if
    status = SHEATH_OK
    message = ''
    history%ready = .true.
    if (history%missed_day > 0 .or. history%missed_night > 0 .or. &
        history%minus_missed_day > 0 .or. history%minus_missed_night > 0) then
      message = 'Partial spectrum. Check contact codes and omissions.'
    end if
  end subroutine

  !> At age a = X_perp - X_launch a front of relative speed u/C contributes
  !! between h=0 and h=a*u/C, where h is measured from the extrapolated
  !! moving contact. Its integral up to H is min(max(H,0), a*u/C).
  !! Use the two spectral primitives to integrate all fronts in a
  !! single forward sweep. sign=+1 turns a source on, -1 turns it off.
  subroutine fronts(s, h0, dy, age, sign, cumulative)
    type(spectrum), intent(in) :: s
    real(dp), intent(in) :: h0, dy, age, sign
    real(dp), intent(inout) :: cumulative(:, 0:)
    call sweep(s%lit, h0, dy, age, sign, cumulative)
    if (allocated(s%unlit%slope)) call sweep(s%unlit, h0, dy, age, sign, cumulative)
  end subroutine

  subroutine sweep(s, h0, dy, age, sign, cumulative)
    type(ladder), intent(in) :: s
    real(dp), intent(in) :: h0, dy, age, sign
    real(dp), intent(inout) :: cumulative(:, 0:)
    integer :: i, j, n, k, last, top
    real(dp) :: h, z, t, d, left, right, inv_width
    if (age <= 0) return
    top = ubound(cumulative, 2)
    if (h0 + dy*top <= 0) return
    n = size(s%slope)
    i = 1
    j = 0
    if (h0 <= 0) j = min(top, floor(-h0/dy) + 1)
    do while (j <= top)
      h = h0 + dy*j
      do while (i <= n)
        if (h < age*s%edge(i)) exit
        i = i + 1
      end do
      if (i > n) then
        do k = j, top
          cumulative(:, k) = cumulative(:, k) + sign*age*s%moment(:, n)
        end do
        return
      end if
      ! All cell faces in this interval use the same two spectral
      ! primitives. Advance a whole run of faces with one reciprocal.
      left = age*s%edge(i - 1)
      right = age*s%edge(i)
      last = top
      if (right < h0 + dy*top) last = min(top, max(j, ceiling((right - h0)/dy) - 1))
      inv_width = 1/(age*(s%edge(i) - s%edge(i - 1)))
      !$omp simd private(h,z,t,d)
      do k = j, last
        h = h0 + dy*k
        z = h - left
        t = z*inv_width
        d = z*t*(0.5_dp + s%slope(i)*(t/6 - 0.25_dp))
        cumulative(:, k) = cumulative(:, k) + sign*(age*s%moment(:, i - 1) + h*s%tail(:, i) - d*s%area(:, i))
      end do
      j = last + 1
    end do
  end subroutine

  !> Evaluate a single cross section in any order without time steps.
  !! For |X_perp| <= 1, samples the requested half-line (side = +1 or -1).
  !! For X_perp > 1 with cone_angle_deg == 90 and no y_min_r, samples the
  !! symmetric half-line (backward-compatible with v0.12.0).
  !! For X_perp > 1 with cone_angle_deg < 90 (or explicit y_min_r), solves
  !! the full two-sided asymmetric wake with both ion fans and both mode histories.
  subroutine sample_field_line(history, x_r, dy_r, cells, result, status, message, wall_coupled, side, y_min_r)
    type(field_line_history), intent(in) :: history
    real(dp), intent(in) :: x_r, dy_r
    integer, intent(in) :: cells
    type(field_line_slice), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    logical, intent(in), optional :: wall_coupled
    integer(i32), intent(in), optional :: side
    real(dp), intent(in), optional :: y_min_r
    type(field_line_fan) :: wall_fan
    real(dp), allocatable :: psi(:), density(:), acc(:, :), acc_minus(:, :), column(:, :)
    real(dp) :: m_perp, m_para, m_out, cs, lambda_r, ln, lp, r_p, r_m, sig_p, sig_m, nu, nl, tau0, gamma
    real(dp) :: xa, xb, ya, yb, rate, h0, h0_m, ymin, s_min, dt, scale, y_m, frac
    real(dp) :: s0, s_out, y_head_plus, y_head_minus, y_mid, s_abs
    integer :: i, j, n, k, kf
    integer(i32) :: s_side
    logical :: ok, coupled, full_wake
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected a prepared field line and a positive grid starting at the wall or axis.'
    if (.not. history%ready) return
    if (.not. all(ieee_is_finite([x_r, dy_r]))) return
    if (present(y_min_r)) then
      if (.not. ieee_is_finite(y_min_r)) return
    end if
    if (x_r < -1 .or. dy_r <= 0 .or. cells < 4 .or. cells > (huge(n) - 1)/2) return
    s_side = 1_i32
    if (present(side)) s_side = side
    full_wake = x_r > 1._dp .and. (history%cone_angle_deg < 90._dp .or. present(y_min_r))
    if (full_wake) then
      if (present(side) .and. s_side /= 0_i32 .and. s_side /= 1_i32 .and. s_side /= -1_i32) then
        message = 'Expected side in {-1, 0, +1} for an open wake slice.'
        return
      end if
    else
      if (s_side /= 1_i32 .and. s_side /= -1_i32) then
        message = 'Expected field-line side to be +1 or -1.'
        return
      end if
    end if
    n = cells
    associate (w => history%wind)
      cs = sqrt(qe*w%electron_temperature_ev/w%ion_mass_kg)
      tau0 = w%ion_temperature_ev/w%electron_temperature_ev
      gamma = w%ion_polytropic_index
      m_perp = history%c_perp/cs
      m_para = history%u_para/cs
      lambda_r = sqrt(eps0*w%electron_temperature_ev/(qe*w%density_m3))/w%radius_m
      result%cone_angle_deg = history%cone_angle_deg
      result%x_r = x_r
      result%dy_r = dy_r
      result%time_s = (1 + x_r)*w%radius_m/history%c_perp
      coupled = .false.
      if (present(wall_coupled)) coupled = wall_coupled

      if (full_wake) then
        result%side = 0_i32
        y_head_plus = polytropic_fan_head_y(m_perp, m_para, tau0, gamma, x_r)
        y_head_minus = -polytropic_fan_head_y(m_perp, -m_para, tau0, gamma, x_r)
        if (present(y_min_r)) then
          result%y0_r = y_min_r
        else
          y_mid = 0.5_dp*(y_head_minus + y_head_plus)
          result%y0_r = y_mid - 0.5_dp*n*dy_r
        end if
        message = 'The outer wake grid must bracket both rarefaction heads.'
        if (result%y0_r >= y_head_minus .or. result%y0_r + n*dy_r <= y_head_plus) return
        result%y_r = [(result%y0_r + dy_r*(j - 0.5_dp), j=1, n)]
        allocate (psi(n), density(n), result%opposite_density_m3(n), result%parallel_flux_m2_s(n))
        do j = 1, n
          call polytropic_fan_state(m_perp, m_para, tau0, gamma, x_r, result%y_r(j), ln, r_p, sig_p)
          call polytropic_fan_state(m_perp, -m_para, tau0, gamma, x_r, -result%y_r(j), lp, r_m, sig_m)
          nu = exp(ln)
          nl = exp(lp)
          density(j) = nu + nl
          result%opposite_density_m3(j) = nl*w%density_m3
          result%parallel_flux_m2_s(j) = w%density_m3*cs*(nu*(m_para + r_p) + nl*(m_para - r_m))
        end do
        psi = 0._dp
        call boltzmann_full(density, lambda_r/dy_r, psi, ok)
        status = SHEATH_NUMERICAL_FAILURE
        message = 'The characteristic background potential did not converge.'
        if (.not. ok) return
        result%ion_density_m3 = w%density_m3*density
        result%electron_density_m3 = w%density_m3*exp(psi)
        result%background_v = w%electron_temperature_ev*psi

        allocate (acc(2, 0:n), acc_minus(2, 0:n), column(2, n))
        acc = 0._dp
        acc_minus = 0._dp
        result%missed_day = 0
        result%missed_night = 0
        result%launched_column_m2 = 0._dp
        result%missing_source_bound_m2 = 0._dp
        ymin = result%y0_r
        s_min = -(result%y0_r + n*dy_r)
        do i = 1, size(history%code)
          xa = history%x_r(i - 1)
          xb = history%x_r(i)
          dt = (xb - xa)*w%radius_m/history%c_perp
          ya = history%y_r(i - 1)
          yb = history%y_r(i)
          rate = -(xa + xb)/(ya + yb)
          associate (p => history%contact(i))
            s_abs = abs(p%y_r)
            if (history%code(i) /= SHEATH_OK) then
              if (p%solar_elevation_deg > 0._dp) then
                result%missed_day = result%missed_day + 1
                result%missing_source_bound_m2 = result%missing_source_bound_m2 + dt*p%source_flux_m2_s/s_abs
              else
                result%missed_night = result%missed_night + 1
              end if
            else
              result%launched_column_m2 = result%launched_column_m2 + dt*p%escaping_flux_m2_s/s_abs
              h0 = ymin - yb - rate*(x_r - xb)
              call fronts(history%modes(i), h0, dy_r, x_r - xa, 1._dp, acc)
              call fronts(history%modes(i), h0, dy_r, x_r - xb, -1._dp, acc)
            end if
          end associate
          associate (pm => history%minus_contact(i))
            s_abs = abs(pm%y_r)
            if (history%minus_code(i) /= SHEATH_OK) then
              if (pm%solar_elevation_deg > 0._dp) then
                result%missed_day = result%missed_day + 1
                result%missing_source_bound_m2 = result%missing_source_bound_m2 + dt*pm%source_flux_m2_s/s_abs
              else
                result%missed_night = result%missed_night + 1
              end if
            else
              result%launched_column_m2 = result%launched_column_m2 + dt*pm%escaping_flux_m2_s/s_abs
              h0_m = s_min - yb - rate*(x_r - xb)
              call fronts(history%minus_modes(i), h0_m, dy_r, x_r - xa, 1._dp, acc_minus)
              call fronts(history%minus_modes(i), h0_m, dy_r, x_r - xb, -1._dp, acc_minus)
            end if
          end associate
        end do
        column = (acc(:, 1:n) - acc(:, 0:n - 1)) + (acc_minus(:, n:1:-1) - acc_minus(:, n - 1:0:-1))
        message = 'The transported spectrum lost positivity or a finite moment.'
        if (.not. all(ieee_is_finite(column))) return
        scale = max(1._dp, result%launched_column_m2/(w%density_m3*w%radius_m))
        if (minval(column(2, :)) < -1.e-11_dp*scale) return
        result%mode_v = column(1, :)/dy_r
        result%photo_density_m3 = w%density_m3*max(column(2, :), 0._dp)/dy_r
      else
        result%side = s_side
        s0 = sqrt(max(0._dp, (1._dp - x_r)*(1._dp + x_r)))
        result%y0_r = real(s_side, dp)*s0
        m_out = real(s_side, dp)*m_para
        if (.not. (coupled .and. abs(x_r) < 1._dp)) then
          message = 'The outer boundary must extend beyond the rarefaction head.'
          if (s0 + n*dy_r <= polytropic_fan_head_y(m_perp, m_out, tau0, gamma, x_r)) return
        end if
        result%y_r = [(result%y0_r + real(s_side, dp)*dy_r*(j - 0.5_dp), j=1, n)]
        allocate (psi(n), density(n), result%opposite_density_m3(n), result%parallel_flux_m2_s(n))
        do j = 1, n
          s_out = s0 + dy_r*(j - 0.5_dp)
          call polytropic_fan_state(m_perp, m_out, tau0, gamma, x_r, s_out, ln, r_p, sig_p)
          lp = 0._dp
          r_m = 0._dp
          nl = 0._dp
          nu = exp(ln)
          if (x_r > 1._dp) then
            call polytropic_fan_state(m_perp, -m_out, tau0, gamma, x_r, -s_out, lp, r_m, sig_m)
            nl = exp(lp)
          end if
          density(j) = nu + nl
          result%opposite_density_m3(j) = nl*w%density_m3
          result%parallel_flux_m2_s(j) = w%density_m3*cs*(nu*(m_para + real(s_side, dp)*r_p) + &
              nl*(m_para - real(s_side, dp)*r_m))
        end do
        psi = 0._dp
        if (coupled .and. abs(x_r) < 1._dp) then
          call solve_poisson_fan(w, x_r, wall_fan, status, message, cells=512, &
              cone_angle_deg=history%cone_angle_deg, side=s_side)
          if (status /= SHEATH_OK) return
          kf = 0
          do j = 1, n
            y_m = dy_r*(j - 0.5_dp)*w%radius_m
            if (y_m >= wall_fan%height_m(ubound(wall_fan%height_m, 1))) then
              psi(j) = 0._dp
            else
              do while (kf < ubound(wall_fan%height_m, 1) - 1 .and. wall_fan%height_m(kf + 1) < y_m)
                kf = kf + 1
              end do
              frac = (y_m - wall_fan%height_m(kf))/max(wall_fan%height_m(kf + 1) - wall_fan%height_m(kf), tiny(1._dp))
              psi(j) = ((1._dp - frac)*wall_fan%potential_v(kf) + frac*wall_fan%potential_v(kf + 1))/w%electron_temperature_ev
            end if
          end do
          ok = .true.
        else
          call boltzmann(density, lambda_r/dy_r, psi, ok)
        end if
        status = SHEATH_NUMERICAL_FAILURE
        message = 'The characteristic background potential did not converge.'
        if (.not. ok) return
        result%ion_density_m3 = w%density_m3*density
        result%electron_density_m3 = w%density_m3*exp(psi)
        result%background_v = w%electron_temperature_ev*psi
        ! For a symmetric open line integrate one launch history on both halves,
        ! then reflect the negative half. While the circle separates them,
        ! the opposite half cannot contribute.
        k = merge(n, 0, x_r > 1._dp)
        ymin = s0 - k*dy_r
        allocate (acc(2, 0:n + k), column(2, n))
        acc = 0._dp
        result%missed_day = 0
        result%missed_night = 0
        result%launched_column_m2 = 0._dp
        result%missing_source_bound_m2 = 0._dp
        do i = 1, size(history%code)
          xa = history%x_r(i - 1)
          if (x_r <= xa) exit
          xb = min(x_r, history%x_r(i))
          dt = (xb - xa)*w%radius_m/history%c_perp
          if (s_side == 1_i32) then
            associate (p => history%contact(i))
              s_abs = abs(p%y_r)
              if (history%code(i) /= SHEATH_OK) then
                if (p%solar_elevation_deg > 0._dp) then
                  result%missed_day = result%missed_day + 1
                  result%missing_source_bound_m2 = result%missing_source_bound_m2 + dt*p%source_flux_m2_s/s_abs
                else
                  result%missed_night = result%missed_night + 1
                end if
                cycle
              end if
              result%launched_column_m2 = result%launched_column_m2 + dt*p%escaping_flux_m2_s/s_abs
            end associate
          else
            associate (p => history%minus_contact(i))
              s_abs = abs(p%y_r)
              if (history%minus_code(i) /= SHEATH_OK) then
                if (p%solar_elevation_deg > 0._dp) then
                  result%missed_day = result%missed_day + 1
                  result%missing_source_bound_m2 = result%missing_source_bound_m2 + dt*p%source_flux_m2_s/s_abs
                else
                  result%missed_night = result%missed_night + 1
                end if
                cycle
              end if
              result%launched_column_m2 = result%launched_column_m2 + dt*p%escaping_flux_m2_s/s_abs
            end associate
          end if
          ya = history%y_r(i - 1)
          yb = merge(s0, history%y_r(i), xb == x_r)
          rate = -(xa + xb)/(ya + yb)
          h0 = ymin - yb - rate*(x_r - xb)
          if (s_side == 1_i32) then
            call fronts(history%modes(i), h0, dy_r, x_r - xa, 1._dp, acc)
            call fronts(history%modes(i), h0, dy_r, x_r - xb, -1._dp, acc)
          else
            call fronts(history%minus_modes(i), h0, dy_r, x_r - xa, 1._dp, acc)
            call fronts(history%minus_modes(i), h0, dy_r, x_r - xb, -1._dp, acc)
          end if
        end do
        column = acc(:, k + 1:k + n) - acc(:, k:k + n - 1)
        if (k > 0) column = column + (acc(:, k:1:-1) - acc(:, k - 1:0:-1))
        message = 'The transported spectrum lost positivity or a finite moment.'
        if (.not. all(ieee_is_finite(column))) return
        scale = max(1._dp, result%launched_column_m2/(w%density_m3*w%radius_m))
        if (minval(column(2, :)) < -1.e-11_dp*scale) return
        result%mode_v = column(1, :)/dy_r
        result%photo_density_m3 = w%density_m3*max(column(2, :), 0._dp)/dy_r
      end if
    end associate
    status = SHEATH_OK
    message = ''
    if (result%missed_day > 0 .or. result%missed_night > 0) message = 'Partial spectrum. See omitted arc counts.'
  end subroutine

  pure real(dp) function table_flux_above(edges, flux, low_ev) result(total)
    real(dp), intent(in) :: edges(:), flux(:), low_ev
    real(dp) :: lo, hi, span
    integer :: i
    total = 0._dp
    do i = 1, size(flux)
      if (edges(i + 1) <= low_ev) cycle
      if (edges(i) >= low_ev) then
        total = total + flux(i)
      else
        lo = edges(i)
        hi = edges(i + 1)
        span = hi - lo
        if (span > 0._dp) total = total + flux(i)*((hi - low_ev)/span)
      end if
    end do
  end function table_flux_above

  !> Export simulator-agnostic boundary conditions at an oblique field-line surface
  !! contact (|X_perp| < 1, side = +1 or -1) for particle-code coupling (Track C).
  !! Returns local potentials (wind 0 V reference), the shifted inward electron
  !! energy-flux table (per material surface area), 1 ion inflow stream in local
  !! (normal, tangential, parallel) coordinates, magnetic tilt psi, and geometric
  !! plus optional maxwellian_gyro_escape photoelectron escape fractions.
  subroutine evaluate_field_line_boundary(input, x_r, boundary, status, message, bins, transition, &
      cone_angle_deg, side, with_gyro)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x_r
    type(field_line_boundary_conditions), intent(out) :: boundary
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    integer, optional, intent(in) :: bins
    character(*), optional, intent(in) :: transition
    real(dp), optional, intent(in) :: cone_angle_deg
    integer(i32), optional, intent(in) :: side
    logical, optional, intent(in) :: with_gyro
    type(field_line_contact) :: p
    type(crossflow_sheath) :: o
    type(magnetic_connection) :: line
    type(emission_source) :: unit_photo
    type(gyro_escape) :: gesc
    real(dp), allocatable :: edges(:), flux(:)
    real(dp) :: cone, cone_rad, c_perp, u_para, sin_t, cos_t, s, sin_alpha, w_geom, sigma_ph
    real(dp) :: v_i_para, v_i_norm, v_i_tang, normal_vec(3), obs_vec(3), wind_vec(3), b_vec(3)
    integer :: m
    integer(i32) :: s_side, g_status
    character(256) :: g_msg
    logical :: do_gyro

    boundary%valid = .false.
    cone = 90._dp
    if (present(cone_angle_deg)) cone = cone_angle_deg
    s_side = 1_i32
    if (present(side)) s_side = side
    do_gyro = .true.
    if (present(with_gyro)) do_gyro = with_gyro
    m = 32
    if (present(bins)) m = bins
    call validate_field_line(input, [x_r], status, message)
    if (status /= SHEATH_OK) return
    call validate_oblique_cone(input, cone, s_side, cone_rad, c_perp, u_para, status, message)
    if (status /= SHEATH_OK) return
    if (m < 1 .or. m > huge(m)/64) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'Expected a positive, representable emission bin count.'
      return
    end if
    if (allocated(input%shadow_fraction) .or. input%mirror%active()) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'The boundary conditions are those of one field line: no shadow table and no mirror.'
      return
    end if
    call contact_geometry(input, x_r, p, status, message, transition, cone_angle_deg=cone, side=s_side)
    if (status /= SHEATH_OK) return
    call launch(input, p, m, o, status, message)
    if (status /= SHEATH_OK) return

    s = abs(p%y_r)
    call cone_trig(cone, sin_t, cos_t)
    sin_alpha = max(0._dp, contact_sin_alpha(x_r, s, cone, s_side))
    w_geom = -c_perp*x_r/s
    sigma_ph = sqrt(qe*input%photo_temperature_ev/input%electron_mass_kg)

    if (allocated(o%layer%inward_speed_mps) .and. size(o%layer%inward_speed_mps) > 0) then
      call edge_inward_table(o%layer, input%electron_mass_kg, edges, flux)
      edges = edges - p%background_v
      flux = s*flux
    else
      allocate (edges(2), flux(1))
      edges = [-p%edge_v, -p%edge_v + max(1._dp, 0.5_dp*input%electron_mass_kg*p%relative_speed_mps**2/qe)]
      flux = [p%electron_flux_m2_s]
    end if

    v_i_para = real(s_side, dp)*(w_geom - p%relative_speed_mps)
    v_i_norm = s*p%relative_speed_mps
    v_i_tang = -real(s_side, dp)*s*c_perp + x_r*v_i_para

    boundary%valid = .true.
    boundary%branch = p%branch
    boundary%transition = p%transition
    boundary%cone_angle_deg = cone
    boundary%side = s_side
    boundary%x_r = p%x_r
    boundary%y_r = p%y_r
    boundary%solar_elevation_deg = p%solar_elevation_deg
    boundary%magnetic_tilt_rad = p%magnetic_tilt_rad
    boundary%magnetic_tilt_deg = p%magnetic_tilt_rad*(180._dp/pi)
    boundary%magnetic_normal_cosine = s
    boundary%phi_wall_v = p%wall_v
    boundary%phi_min_v = p%minimum_v
    boundary%phi_edge_v = p%edge_v
    boundary%background_v = p%background_v
    boundary%plane_field_v_m = p%parallel_field_v_m
    call move_alloc(edges, boundary%electron_inward_energy_edges_ev)
    call move_alloc(flux, boundary%electron_inward_flux_m2_s)
    boundary%electron_edge_flux_total_m2_s = sum(boundary%electron_inward_flux_m2_s)
    boundary%electron_inward_flux_total_m2_s = table_flux_above(boundary%electron_inward_energy_edges_ev, &
        boundary%electron_inward_flux_m2_s, -p%minimum_v)

    boundary%n_ion_streams = 1_i32
    boundary%ion_streams(1) = field_line_ion_stream( &
        density_m3=p%density_m3, &
        parallel_speed_mps=v_i_para, &
        normal_speed_mps=v_i_norm, &
        tangential_speed_mps=v_i_tang, &
        entry_potential_v=p%edge_v, &
        flux_m2_s=p%ion_flux_m2_s, &
        temperature_ev=p%ion_temperature_ev)
    boundary%ion_streams(2) = field_line_ion_stream()

    boundary%zenith_photo_flux_m2_s = input%zenith_photo_flux_m2_s
    boundary%local_photo_flux_m2_s = input%zenith_photo_flux_m2_s*sin_alpha
    boundary%source_flux_m2_s = p%source_flux_m2_s
    boundary%escaping_flux_m2_s = p%escaping_flux_m2_s
    boundary%geometric_escape_fraction = s*photo_tail(input%photo_kappa, max(0._dp, w_geom/sigma_ph), 0._dp)
    boundary%gyro_escape_fraction = boundary%geometric_escape_fraction
    boundary%gyro_escape_resolved = .false.
    ! The gyro escape is that of a Maxwellian.
    if (do_gyro .and. input%photo_kappa <= 0) then
      normal_vec = [x_r*sin_t + real(s_side, dp)*s*cos_t, -x_r*cos_t + real(s_side, dp)*s*sin_t, 0._dp]
      obs_vec = input%radius_m*normal_vec
      wind_vec = [input%speed_mps, 0._dp, 0._dp]
      b_vec = [cos_t, sin_t, 0._dp]
      call trace_magnetic_connection(obs_vec, wind_vec, b_vec, input%radius_m, line, g_status, g_msg)
      if (g_status == SHEATH_OK .and. line%connected) then
        unit_photo = maxwellian_emission(1._dp, input%photo_temperature_ev)
        unit_photo = unit_photo%with_outward_flux(1._dp, input%electron_mass_kg)
        call maxwellian_gyro_escape(line, unit_photo, [0._dp], gesc, g_status, g_msg, &
            potential_drop_v=0._dp, electron_mass_kg=input%electron_mass_kg)
        if (g_status == SHEATH_OK) then
          boundary%gyro_escape_fraction = gesc%outward_flux_m2_s
          boundary%gyro_escape_resolved = .true.
        end if
      end if
    end if
    boundary%net_current_a_m2 = qe*(boundary%electron_inward_flux_total_m2_s - s*o%layer%reflected_flux_m2_s - &
        boundary%ion_streams(1)%flux_m2_s - boundary%escaping_flux_m2_s)
    status = SHEATH_OK
    message = ''
  end subroutine

  !> Export boundary conditions at cell_index of an open-wake field_line_slice (X_perp > 1).
  !! Returns two counter-streaming cold-ion components (from +B and -B reservoirs) and a
  !! binned thermal electron flux table at the local wake potential.
  subroutine evaluate_field_line_wake_boundary(input, slice, cell_index, boundary, status, message, bins)
    type(field_line_input), intent(in) :: input
    type(field_line_slice), intent(in) :: slice
    integer, intent(in) :: cell_index
    type(field_line_boundary_conditions), intent(out) :: boundary
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    integer, optional, intent(in) :: bins
    real(dp) :: cone, cone_rad, c_perp, u_para, cs, m_perp, m_para, y_val, tau0, gamma
    real(dp) :: ln_p, ln_m, r_p, r_m, sig_p, sig_m, n_p, n_m, u_p, u_m, ti_p, ti_m
    real(dp) :: phi_bg, phi_tot, e_field, ne_loc, v_te, gamma_e
    real(dp) :: z_lo, z_hi
    integer :: i, m, n, j1, j2
    boundary%valid = .false.
    m = 32
    if (present(bins)) m = bins
    cone = slice%cone_angle_deg
    call validate_oblique_cone(input, cone, 1_i32, cone_rad, c_perp, u_para, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected an open-wake slice (X_perp > 1), valid cell_index, and positive bin count.'
    if (.not. allocated(slice%y_r) .or. slice%x_r <= 1._dp .or. m < 1) return
    n = size(slice%y_r)
    if (cell_index < 1 .or. cell_index > n) return

    cs = sqrt(qe*input%electron_temperature_ev/input%ion_mass_kg)
    tau0 = input%ion_temperature_ev/input%electron_temperature_ev
    gamma = input%ion_polytropic_index
    m_perp = c_perp/cs
    m_para = u_para/cs
    y_val = slice%y_r(cell_index)
    call polytropic_fan_state(m_perp, m_para, tau0, gamma, slice%x_r, y_val, ln_p, r_p, sig_p)
    call polytropic_fan_state(m_perp, -m_para, tau0, gamma, slice%x_r, -y_val, ln_m, r_m, sig_m)
    n_p = input%density_m3*exp(ln_p)
    n_m = input%density_m3*exp(ln_m)
    u_p = cs*(m_para + r_p)
    u_m = cs*(m_para - r_m)
    if (input%ion_temperature_ev <= 0._dp) then
      ti_p = 0._dp
      ti_m = 0._dp
    else
      ti_p = input%ion_temperature_ev*exp(max(-700._dp, (gamma - 1._dp)*ln_p))
      ti_m = input%ion_temperature_ev*exp(max(-700._dp, (gamma - 1._dp)*ln_m))
    end if
    phi_bg = slice%background_v(cell_index)
    phi_tot = phi_bg + slice%mode_v(cell_index)
    j1 = max(1, cell_index - 1)
    j2 = min(n, cell_index + 1)
    e_field = 0._dp
    if (j2 > j1) then
      e_field = -((slice%background_v(j2) + slice%mode_v(j2)) - (slice%background_v(j1) + slice%mode_v(j1)))/ &
          ((slice%y_r(j2) - slice%y_r(j1))*input%radius_m)
    end if
    ne_loc = slice%electron_density_m3(cell_index)
    v_te = sqrt(qe*input%electron_temperature_ev/input%electron_mass_kg)
    gamma_e = ne_loc*v_te/sqrt(2._dp*pi)

    allocate (boundary%electron_inward_energy_edges_ev(m + 1), boundary%electron_inward_flux_m2_s(m))
    do i = 0, m
      z_lo = 8._dp*real(i, dp)/real(m, dp)
      boundary%electron_inward_energy_edges_ev(i + 1) = -phi_bg + 0.5_dp*input%electron_temperature_ev*z_lo**2
    end do
    do i = 1, m
      z_lo = 8._dp*real(i - 1, dp)/real(m, dp)
      z_hi = 8._dp*real(i, dp)/real(m, dp)
      boundary%electron_inward_flux_m2_s(i) = gamma_e*(exp(-0.5_dp*z_lo**2) - exp(-0.5_dp*z_hi**2))
    end do

    boundary%valid = .true.
    boundary%branch = 'W'
    boundary%transition = 'wake'
    boundary%cone_angle_deg = cone
    boundary%side = slice%side
    boundary%x_r = slice%x_r
    boundary%y_r = y_val
    boundary%solar_elevation_deg = 0._dp
    boundary%magnetic_tilt_rad = 0._dp
    boundary%magnetic_tilt_deg = 0._dp
    boundary%magnetic_normal_cosine = 1._dp
    boundary%phi_wall_v = phi_tot
    boundary%phi_min_v = phi_tot
    boundary%phi_edge_v = phi_bg
    boundary%background_v = phi_bg
    boundary%plane_field_v_m = e_field
    boundary%electron_edge_flux_total_m2_s = sum(boundary%electron_inward_flux_m2_s)
    boundary%electron_inward_flux_total_m2_s = boundary%electron_edge_flux_total_m2_s
    boundary%n_ion_streams = 2_i32
    boundary%ion_streams(1) = field_line_ion_stream( &
        density_m3=n_p, parallel_speed_mps=u_p, normal_speed_mps=abs(u_p), &
        tangential_speed_mps=c_perp, entry_potential_v=phi_bg, flux_m2_s=n_p*abs(u_p), &
        temperature_ev=ti_p)
    boundary%ion_streams(2) = field_line_ion_stream( &
        density_m3=n_m, parallel_speed_mps=u_m, normal_speed_mps=abs(u_m), &
        tangential_speed_mps=c_perp, entry_potential_v=phi_bg, flux_m2_s=n_m*abs(u_m), &
        temperature_ev=ti_m)
    boundary%zenith_photo_flux_m2_s = input%zenith_photo_flux_m2_s
    boundary%local_photo_flux_m2_s = 0._dp
    boundary%source_flux_m2_s = 0._dp
    boundary%escaping_flux_m2_s = 0._dp
    boundary%geometric_escape_fraction = 1._dp
    boundary%gyro_escape_fraction = 1._dp
    boundary%gyro_escape_resolved = .false.
    boundary%net_current_a_m2 = 0._dp
    status = SHEATH_OK
    message = ''
  end subroutine

end module sheath_model_advected_modes
