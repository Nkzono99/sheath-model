! SPDX-License-Identifier: MIT
!> Convection of a field line past an absorbing circle at arbitrary IMF cone angle.
!! The 2D (U, B) plane uses lab solar wind U = U e_x (Sun at -x) and IMF unit vector
!! b = (cos(theta_B), sin(theta_B)) with theta_B in [5, 90] deg.
!! Perpendicular advection is along e_perp = (sin(theta_B), -cos(theta_B)) at speed
!! C = U sin(theta_B), and parallel drift along +b is U_para = U cos(theta_B).
!! Coordinates (X_perp, Y_para) in units of R satisfy r/R = X_perp e_perp + Y_para b,
!! reducing identically to (X, Y) at theta_B = 90 deg.
!! Ions obey a polytropic closure p_i / p_i0 = (n_i / n_0)**gamma (gamma >= 1,
!! ion_temperature_ev >= 0), reducing identically to cold ions at ion_temperature_ev = 0.
module sheath_model_field_line
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, pi, qe, electron_mass, proton_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT
  use sheath_model_crossflow_emission, only: crossflow_reflection, crossflow_secondaries
  use sheath_model_mirror, only: magnetic_mirror
  implicit none
  private
  public :: validate_field_wind, validate_field_line, validate_oblique_cone
  public :: debye_ratio, oblique_debye_ratio, log_density, oblique_log_density
  public :: boltzmann, boltzmann_full, field_line_input, tangent_slope, fan_head_x, fan_head_y
  public :: MIN_CONE_ANGLE_DEG, gl8_x, gl8_w
  public :: polytropic_sound_speed_ratio, polytropic_riemann_invariant, polytropic_fan_solve
  public :: polytropic_fan_head_x, polytropic_fan_head_y, polytropic_fan_state, polytropic_debye_ratio

  real(dp), parameter :: MIN_CONE_ANGLE_DEG = 5.0_dp

  ! 8-point Gauss-Legendre nodes and weights on [0, 1] for gamma -> 1 Riemann invariant.
  real(dp), parameter :: gl8_x(8) = [ &
      0.01985507175123188416_dp, 0.10166676129318663020_dp, &
      0.23723379504183550709_dp, 0.40828267875217509753_dp, &
      0.59171732124782490247_dp, 0.76276620495816449291_dp, &
      0.89833323870681336980_dp, 0.98014492824876811584_dp]
  real(dp), parameter :: gl8_w(8) = [ &
      0.05061426814518812958_dp, 0.11119051722668723527_dp, &
      0.15685332293894364367_dp, 0.18134189168918099148_dp, &
      0.18134189168918099148_dp, 0.15685332293894364367_dp, &
      0.11119051722668723527_dp, 0.05061426814518812958_dp]

  type :: field_line_input
    real(dp) :: radius_m = 0, density_m3 = 0, electron_temperature_ev = 0, speed_mps = 0
    real(dp) :: zenith_photo_flux_m2_s = 0, photo_temperature_ev = 2.2_dp
    real(dp) :: ion_mass_kg = proton_mass, electron_mass_kg = electron_mass
    real(dp) :: ion_temperature_ev = 0.0_dp, ion_polytropic_index = 1.0_dp
    ! Kappa of the photoelectron speeds normal to the surface, (1 + v**2/(2 kappa sigma**2))**(-kappa) with
    ! sigma**2 = e photo_temperature_ev/m. Zero: a Maxwellian at photo_temperature_ev.
    real(dp) :: photo_kappa = 0.0_dp
    ! Fraction of the electrons striking the surface, wherever they come from, that it sends back along the field
    ! with their energy, against that energy, in the frame of the surface. Each contact sets approach_ev from its
    ! own motion. Not allocated: an absorbing surface.
    type(crossflow_reflection) :: reflection
    ! Secondary electrons per absorbed wind electron, lit or not. The impact energy and the emission are those
    ! in the frame of the surface: each contact sets approach_ev and release from its own motion and slope.
    ! A zero perpendicular temperature is that of the wind. Default: none.
    type(crossflow_secondaries) :: secondaries
    ! Fraction of the surface that its roughness leaves unlit, against the solar zenith angle in degrees.
    ! The lit and the unlit part are separate field lines and the lit part emits all the photoelectrons.
    ! Not allocated: a smooth surface.
    real(dp), allocatable :: shadow_zenith_deg(:), shadow_fraction(:)
    ! The exterior of the sunlit contacts: 'linear', its linear response, or 'nonlinear', a potential that depends on
    ! height over elapsed time, with every electron followed along its orbit. The nonlinear one also has layers that
    ! fall from the wall to the edge, where the exterior returns slow electrons. It excludes secondaries.
    character(9) :: exterior = 'linear'
    ! The field at the surface of the sunlit contacts over the field above, if the field lines narrow in between. Set
    ! ratio only: the emission is that of each contact. It takes the nonlinear exterior, and a reflection that does not
    ! depend on the energy. Not allocated: a uniform field.
    type(magnetic_mirror) :: mirror
  contains
    procedure :: shadow
  end type field_line_input

contains

  !> Local ion-acoustic sound speed divided by cold sound speed sqrt(e*Te/m_i):
  !! sigma(ln_rho) = sqrt(1 + gamma*tau*exp((gamma - 1)*ln_rho)) for ln_rho <= 0.
  pure real(dp) function polytropic_sound_speed_ratio(ln_rho, tau, gamma) result(sigma)
    real(dp), intent(in) :: ln_rho, tau, gamma
    real(dp) :: arg
    if (tau <= 0._dp) then
      sigma = 1._dp
    else if (gamma == 1._dp) then
      sigma = sqrt(1._dp + tau)
    else
      arg = (gamma - 1._dp)*ln_rho
      if (arg < -700._dp) then
        sigma = 1._dp
      else
        sigma = sqrt(1._dp + gamma*tau*exp(arg))
      end if
    end if
  end function polytropic_sound_speed_ratio

  !> Exact Riemann invariant R(ln_rho) = integral_0^{ln_rho} sigma(l) dl <= 0
  !! in units of cold sound speed sqrt(e*Te/m_i). Free of cancellation as gamma -> 1
  !! and free of underflow as ln_rho -> -infinity.
  pure real(dp) function polytropic_riemann_invariant(ln_rho, tau, gamma) result(r_val)
    real(dp), intent(in) :: ln_rho, tau, gamma
    real(dp) :: gm1, s0, s, arg
    if (ln_rho >= 0._dp) then
      r_val = 0._dp
      return
    end if
    if (tau <= 0._dp) then
      r_val = ln_rho
      return
    end if
    if (gamma == 1._dp) then
      r_val = sqrt(1._dp + tau)*ln_rho
      return
    end if
    gm1 = gamma - 1._dp
    arg = gm1*ln_rho
    if (abs(arg) < 1.e-3_dp .or. gm1 < 1.e-4_dp) then
      r_val = ln_rho*sum(gl8_w*sqrt(1._dp + gamma*tau*exp(max(-700._dp, arg*gl8_x))))
    else
      s0 = sqrt(1._dp + gamma*tau)
      s = polytropic_sound_speed_ratio(ln_rho, tau, gamma)
      r_val = ln_rho + (2._dp/gm1)*((s - s0) + log((s0 + 1._dp)/(s + 1._dp)))
    end if
  end function polytropic_riemann_invariant

  !> Solve F(ln_rho) = R(ln_rho) + sigma(ln_rho) = target <= sigma(0) for ln_rho <= 0.
  !! F is strictly increasing and convex with F'(ln_rho) >= 1, guaranteeing convergence.
  pure subroutine polytropic_fan_solve(target, tau, gamma, ln_rho, r_val, sigma)
    real(dp), intent(in) :: target, tau, gamma
    real(dp), intent(out) :: ln_rho, r_val, sigma
    real(dp) :: s0, gm1, delta_inf, lo, hi, f, df, l_next
    integer :: iter

    s0 = polytropic_sound_speed_ratio(0._dp, tau, gamma)
    if (target >= s0) then
      ln_rho = 0._dp
      r_val = 0._dp
      sigma = s0
      return
    end if
    if (tau <= 0._dp) then
      ln_rho = target - 1._dp
      r_val = ln_rho
      sigma = 1._dp
      return
    end if
    if (gamma == 1._dp) then
      sigma = s0
      ln_rho = (target - s0)/s0
      r_val = s0*ln_rho
      return
    end if

    gm1 = gamma - 1._dp
    ! Exact analytic bracket: since F'(l) >= 1 and R(l) - l >= delta_inf,
    ! target - s0 <= ln_rho <= min(0, target - 1 - delta_inf).
    if (gm1 < 1.e-4_dp) then
      ! Near isothermal, use safe padded bracket around isothermal solution.
      lo = min((target - s0)/s0 - 1._dp, target - s0)
      hi = 0._dp
    else
      delta_inf = (2._dp/gm1)*((1._dp - s0) + log((s0 + 1._dp)/2._dp))
      lo = target - s0
      hi = min(0._dp, target - 1._dp - delta_inf)
      if (lo > hi) then
        lo = min(lo, hi) - 1.e-6_dp
        hi = 0._dp
      end if
    end if

    ln_rho = max(lo, min(hi, (target - s0)/s0))
    do iter = 1, 50
      sigma = polytropic_sound_speed_ratio(ln_rho, tau, gamma)
      r_val = polytropic_riemann_invariant(ln_rho, tau, gamma)
      f = r_val + sigma - target
      if (f < 0._dp) then
        lo = ln_rho
      else
        hi = ln_rho
      end if
      if (abs(f) <= 1.e-13_dp*max(1._dp, abs(target)) .or. (hi - lo) <= 1.e-13_dp*max(1._dp, abs(ln_rho))) exit
      df = sigma + 0.5_dp*gm1*(sigma*sigma - 1._dp)/sigma
      l_next = ln_rho - f/df
      if (l_next <= lo .or. l_next >= hi) l_next = 0.5_dp*(lo + hi)
      ln_rho = l_next
    end do
    sigma = polytropic_sound_speed_ratio(ln_rho, tau, gamma)
    r_val = polytropic_riemann_invariant(ln_rho, tau, gamma)
  end subroutine polytropic_fan_solve

  subroutine validate_oblique_cone(input, cone_angle_deg, side, cone_rad, c_perp, u_para, status, message)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: cone_angle_deg
    integer(i32), intent(in) :: side
    real(dp), intent(out) :: cone_rad, c_perp, u_para
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: cs0
    cone_rad = 0.5_dp*pi
    c_perp = 0._dp
    u_para = 0._dp
    call validate_field_wind(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected IMF cone_angle_deg in [5, 90] degrees.'
    if (.not. ieee_is_finite(cone_angle_deg)) return
    if (cone_angle_deg < MIN_CONE_ANGLE_DEG .or. cone_angle_deg > 90._dp) return
    message = 'Expected field-line side to be +1 or -1.'
    if (side /= 1_i32 .and. side /= -1_i32) return
    if (cone_angle_deg == 90._dp) then
      cone_rad = 0.5_dp*pi
      c_perp = input%speed_mps
      u_para = 0._dp
    else
      cone_rad = cone_angle_deg*(pi/180._dp)
      c_perp = input%speed_mps*sin(cone_rad)
      u_para = input%speed_mps*cos(cone_rad)
    end if
    cs0 = sqrt(qe*(input%electron_temperature_ev + input%ion_polytropic_index*input%ion_temperature_ev)/input%ion_mass_kg)
    message = 'Oblique field-line model requires supersonic perpendicular wind (U sin(theta_B) > cs0).'
    if (c_perp <= cs0) return
    status = SHEATH_OK
    message = ''
  end subroutine validate_oblique_cone

  subroutine validate_field_line(input, x_r, status, message)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x_r(:)
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    call validate_field_wind(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected finite field-line contacts strictly between X = -1 and X = 1.'
    if (size(x_r) == 0 .or. .not. all(ieee_is_finite(x_r))) return
    if (any(abs(x_r) >= 1)) return
    status = SHEATH_OK
    message = ''
  end subroutine validate_field_line

  !> Unlit fraction of a rough surface at this solar zenith angle: linear between the table entries, constant
  !! outside them, zero without a table.
  pure real(dp) function shadow(input, zenith_deg) result(share)
    class(field_line_input), intent(in) :: input
    real(dp), intent(in) :: zenith_deg
    integer :: i, n
    share = 0
    if (.not. allocated(input%shadow_fraction)) return
    n = size(input%shadow_fraction)
    associate (z => input%shadow_zenith_deg, f => input%shadow_fraction)
      i = count(z <= zenith_deg)
      if (i < 1) then
        share = f(1)
      else if (i >= n) then
        share = f(n)
      else
        share = f(i) + (f(i + 1) - f(i))*(zenith_deg - z(i))/(z(i + 1) - z(i))
      end if
    end associate
  end function

  subroutine validate_field_wind(input, status, message)
    type(field_line_input), intent(in) :: input
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: positive(7)
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected positive radius, density, temperatures, speed and masses, and nonnegative emission.'
    associate (w => input)
      positive = [w%radius_m, w%density_m3, w%electron_temperature_ev, w%speed_mps, &
          w%photo_temperature_ev, w%ion_mass_kg, w%electron_mass_kg]
      if (.not. all(ieee_is_finite(positive)) .or. any(positive <= 0)) return
      if (.not. ieee_is_finite(w%zenith_photo_flux_m2_s) .or. w%zenith_photo_flux_m2_s < 0) return
      message = 'Expected nonnegative ion_temperature_ev and ion_polytropic_index >= 1.'
      if (.not. ieee_is_finite(w%ion_temperature_ev) .or. w%ion_temperature_ev < 0._dp) return
      if (.not. ieee_is_finite(w%ion_polytropic_index) .or. w%ion_polytropic_index < 1._dp) return
      message = 'Surface reflection requires increasing energies >= 0 and fractions from 0 to below 1.'
      if (.not. w%reflection%valid()) return
      message = 'Invalid secondary yield, peak energy or temperature.'
      if (.not. w%secondaries%valid()) return
      message = 'exterior must be nonlinear or linear.'
      if (w%exterior /= 'nonlinear' .and. w%exterior /= 'linear') return
      message = 'Secondaries require the linear exterior.'
      if (w%exterior == 'nonlinear' .and. w%secondaries%peak_yield > 0) return
      message = 'A mirror requires field ratios of one or more, the nonlinear exterior and a constant surface reflection.'
      if (.not. w%mirror%valid()) return
      if (w%mirror%active()) then
        if (w%exterior /= 'nonlinear') return
        if (allocated(w%reflection%fraction)) then
          if (size(w%reflection%fraction) > 1) return
        end if
      end if
      message = 'Expected photo_kappa = 0 for a Maxwellian or photo_kappa > 2.'
      if (.not. ieee_is_finite(w%photo_kappa) .or. (w%photo_kappa /= 0 .and. w%photo_kappa <= 2)) return
      message = 'A shadow table requires increasing zenith angles within 0 to 90 degrees and fractions in [0, 1).'
      if (allocated(w%shadow_zenith_deg) .neqv. allocated(w%shadow_fraction)) return
      if (allocated(w%shadow_fraction)) then
        if (size(w%shadow_fraction) < 1 .or. size(w%shadow_fraction) /= size(w%shadow_zenith_deg)) return
        if (.not. all(ieee_is_finite(w%shadow_zenith_deg)) .or. .not. all(ieee_is_finite(w%shadow_fraction))) return
        if (any(w%shadow_zenith_deg < 0) .or. any(w%shadow_zenith_deg > 90)) return
        if (any(w%shadow_zenith_deg(2:) <= w%shadow_zenith_deg(:size(w%shadow_fraction) - 1))) return
        if (any(w%shadow_fraction < 0) .or. any(w%shadow_fraction >= 1)) return
      end if
    end associate
    status = SHEATH_OK
    message = ''
  end subroutine validate_field_wind

  !> Tangency X_perp of the rarefaction fan head for outward parallel Mach
  !! m_out = side * M_para and perpendicular Mach m_perp > 1 (cold sound speed units).
  pure real(dp) function fan_head_x(mach_perp, mach_out) result(x_head)
    real(dp), intent(in) :: mach_perp, mach_out
    x_head = polytropic_fan_head_x(mach_perp, mach_out, 0._dp, 1._dp)
  end function fan_head_x

  !> Polytropic generalization of fan_head_x (Mach numbers in cold sound speed units).
  pure real(dp) function polytropic_fan_head_x(mach_perp_cold, mach_out_cold, tau, gamma) result(x_head)
    real(dp), intent(in) :: mach_perp_cold, mach_out_cold, tau, gamma
    real(dp) :: a_head, s0
    s0 = polytropic_sound_speed_ratio(0._dp, tau, gamma)
    a_head = (s0 + mach_out_cold)/mach_perp_cold
    x_head = -a_head/sqrt(1._dp + a_head**2)
  end function polytropic_fan_head_x

  !> Outward coordinate s_out = side * Y_para of the rarefaction fan head at X_perp.
  pure real(dp) function fan_head_y(mach_perp, mach_out, x) result(s_head)
    real(dp), intent(in) :: mach_perp, mach_out, x
    s_head = polytropic_fan_head_y(mach_perp, mach_out, 0._dp, 1._dp, x)
  end function fan_head_y

  !> Polytropic generalization of fan_head_y (Mach numbers in cold sound speed units).
  pure real(dp) function polytropic_fan_head_y(mach_perp_cold, mach_out_cold, tau, gamma, x) result(s_head)
    real(dp), intent(in) :: mach_perp_cold, mach_out_cold, tau, gamma, x
    real(dp) :: a_head, s0
    s0 = polytropic_sound_speed_ratio(0._dp, tau, gamma)
    a_head = (s0 + mach_out_cold)/mach_perp_cold
    s_head = sqrt(1._dp + a_head**2) + a_head*x
  end function polytropic_fan_head_y

  !> Estimate the local Debye length relative to the distance to the
  !! characteristic one e-fold denser, using the cold simple wave.
  pure real(dp) function debye_ratio(x, s, mach, local_lambda_r) result(ratio)
    real(dp), intent(in) :: x, s, mach, local_lambda_r
    ratio = oblique_debye_ratio(x, s, mach, 0._dp, local_lambda_r)
  end function debye_ratio

  !> Oblique generalization of debye_ratio for perpendicular Mach mach_perp
  !! and outward parallel Mach mach_out = side * M_para.
  pure real(dp) function oblique_debye_ratio(x, s, mach_perp, mach_out, local_lambda_r) result(ratio)
    real(dp), intent(in) :: x, s, mach_perp, mach_out, local_lambda_r
    ratio = polytropic_debye_ratio(x, s, mach_perp, mach_out, 0._dp, 1._dp, 0._dp, local_lambda_r)
  end function oblique_debye_ratio

  !> Polytropic generalization of oblique_debye_ratio. Uses the local slope
  !! delta_a = F'(ln_rho) / mach_perp_cold for a one e-fold density increase.
  pure real(dp) function polytropic_debye_ratio(x, s, mach_perp_cold, mach_out_cold, tau, gamma, &
      ln_rho, local_lambda_r) result(ratio)
    real(dp), intent(in) :: x, s, mach_perp_cold, mach_out_cold, tau, gamma, ln_rho, local_lambda_r
    real(dp) :: length, sig, fp, da
    length = 1._dp
    if (x > polytropic_fan_head_x(mach_perp_cold, mach_out_cold, tau, gamma)) then
      sig = polytropic_sound_speed_ratio(ln_rho, tau, gamma)
      fp = sig + 0.5_dp*(gamma - 1._dp)*(sig*sig - 1._dp)/sig
      da = fp/mach_perp_cold
      ! Y(a_wall + da) - Y(a_wall), avoiding cancellation.
      length = (s*da)**2/(sqrt(1._dp + (da - x/s)**2) + 1._dp/s - x*da)
    end if
    ratio = local_lambda_r/length
  end function polytropic_debye_ratio

  !> An outgoing characteristic tangent to Y = sqrt(1-X**2) has
  !! Y = a X + sqrt(1+a**2). The invariant from upstream gives
  !! u_parallel/cs = ln(n/n0) = M a - 1 (Hutchinson 2008, Eq. 5).
  pure real(dp) function log_density(mach, x, y) result(value)
    real(dp), intent(in) :: mach, x, y
    value = oblique_log_density(mach, 0._dp, x, y)
  end function log_density

  !> Oblique tangent-characteristic simple wave log(n/n0) on the side whose
  !! outward coordinate is s_out = side * Y_para and outward upstream Mach is
  !! mach_out = side * M_para. Reduces identically to log_density at mach_out = 0.
  pure real(dp) function oblique_log_density(mach_perp, mach_out, x, s_out) result(value)
    real(dp), intent(in) :: mach_perp, mach_out, x, s_out
    real(dp) :: r_val, sig
    call polytropic_fan_state(mach_perp, mach_out, 0._dp, 1._dp, x, s_out, value, r_val, sig)
  end function oblique_log_density

  !> Polytropic tangent-characteristic simple wave state (ln_rho, R(ln_rho), sigma(ln_rho))
  !! on the side whose outward coordinate is s_out = side * Y_para and outward upstream Mach
  !! is mach_out_cold = side * U_para / cs_cold.
  pure subroutine polytropic_fan_state(mach_perp_cold, mach_out_cold, tau, gamma, x, s_out, ln_rho, r_val, sigma)
    real(dp), intent(in) :: mach_perp_cold, mach_out_cold, tau, gamma, x, s_out
    real(dp), intent(out) :: ln_rho, r_val, sigma
    real(dp) :: target
    sigma = polytropic_sound_speed_ratio(0._dp, tau, gamma)
    ln_rho = 0._dp
    r_val = 0._dp
    if (x <= polytropic_fan_head_x(mach_perp_cold, mach_out_cold, tau, gamma)) return
    if (s_out >= polytropic_fan_head_y(mach_perp_cold, mach_out_cold, tau, gamma, x)) return
    target = mach_perp_cold*tangent_slope(x, s_out) - mach_out_cold
    call polytropic_fan_solve(target, tau, gamma, ln_rho, r_val, sigma)
  end subroutine polytropic_fan_state

  !> Tangent from the +Y side, continued through Y=0 only for X>1.
  !! At X=1 the caller must use Y>0. Use the conjugate root where needed.
  pure elemental real(dp) function tangent_slope(x, y) result(slope)
    real(dp), intent(in) :: x, y
    real(dp) :: root
    root = sqrt(max(0.0_dp, (x - 1)*(x + 1) + y*y))
    if (root == 0.0_dp .and. abs(x) < 1.0_dp .and. y > 0.0_dp) then
      slope = -x/y
    else if (x > 1 .and. y < 0) then
      ! Continuation from positive Y across the open axis.
      slope = (x*y - root)/((x - 1)*(x + 1))
    else if (x >= 0) then
      slope = ((y - 1)*(y + 1))/(root + x*y)
    else
      slope = (root - x*y)/((1 - x)*(1 + x))
    end if
  end function tangent_slope

  !> (lambda_D/R)**2 psi'' = exp(psi) - ni/n0. Zero derivative on
  !! the symmetry face, zero potential at the remote face. Newton steps
  !! use the positive definite tridiagonal Jacobian. No density floor.
  subroutine boltzmann(density, ratio, psi, ok)
    real(dp), intent(in) :: density(:), ratio
    real(dp), intent(inout) :: psi(:)
    logical, intent(out) :: ok
    call solve_boltzmann(density, ratio, .true., psi, ok)
  end subroutine boltzmann

  !> Two-sided Dirichlet Poisson-Boltzmann solver: psi = 0 at both outer faces
  !! for asymmetric full-line wake cross sections.
  subroutine boltzmann_full(density, ratio, psi, ok)
    real(dp), intent(in) :: density(:), ratio
    real(dp), intent(inout) :: psi(:)
    logical, intent(out) :: ok
    call solve_boltzmann(density, ratio, .false., psi, ok)
  end subroutine boltzmann_full

  subroutine solve_boltzmann(density, ratio, neumann_left, psi, ok)
    real(dp), intent(in) :: density(:), ratio
    logical, intent(in) :: neumann_left
    real(dp), intent(inout) :: psi(:)
    logical, intent(out) :: ok
    real(dp), allocatable :: diag(:), step(:)
    real(dp) :: b, factor, norm
    integer :: i, k, n
    n = size(psi)
    allocate (diag(n), step(n))
    b = ratio**2
    ok = .false.
    do k = 1, 80
      diag = exp(psi)
      step = density - diag
      diag = diag + 2*b
      if (neumann_left) then
        diag(1) = diag(1) - b
      else
        diag(1) = diag(1) + b
        step(1) = step(1) - 2*b*psi(1)
      end if
      diag(n) = diag(n) + b
      step(1:n - 1) = step(1:n - 1) + b*(psi(2:) - psi(:n - 1))
      step(2:) = step(2:) - b*(psi(2:) - psi(:n - 1))
      step(n) = step(n) - 2*b*psi(n)
      do i = 2, n
        factor = b/diag(i - 1)
        step(i) = step(i) + factor*step(i - 1)
        diag(i) = diag(i) - factor*b
      end do
      step(n) = step(n)/diag(n)
      do i = n - 1, 1, -1
        step(i) = (step(i) + b*step(i + 1))/diag(i)
      end do
      if (.not. all(ieee_is_finite(step))) return
      norm = maxval(abs(step))
      psi = psi + step/max(1.0_dp, norm/2)
      if (norm < 1.e-11_dp) then
        ok = .true.
        return
      end if
    end do
  end subroutine solve_boltzmann
end module sheath_model_field_line
