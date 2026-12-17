! SPDX-License-Identifier: MIT
!> Convection of a field line past an absorbing circle at arbitrary IMF cone angle.
!! The 2D (U, B) plane uses lab solar wind U = U e_x (Sun at -x) and IMF unit vector
!! b = (cos(theta_B), sin(theta_B)) with theta_B in [5, 90] deg.
!! Perpendicular advection is along e_perp = (sin(theta_B), -cos(theta_B)) at speed
!! C = U sin(theta_B), and parallel drift along +b is U_para = U cos(theta_B).
!! Coordinates (X_perp, Y_para) in units of R satisfy r/R = X_perp e_perp + Y_para b,
!! reducing identically to (X, Y) at theta_B = 90 deg.
module sheath_model_field_line
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, pi, qe, electron_mass, proton_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT
  implicit none
  private
  public :: validate_field_wind, validate_field_line, validate_oblique_cone
  public :: debye_ratio, oblique_debye_ratio, log_density, oblique_log_density
  public :: boltzmann, boltzmann_full, field_line_input, tangent_slope, fan_head_x, fan_head_y
  public :: MIN_CONE_ANGLE_DEG

  real(dp), parameter :: MIN_CONE_ANGLE_DEG = 5.0_dp

  type :: field_line_input
    real(dp) :: radius_m = 0, density_m3 = 0, electron_temperature_ev = 0, speed_mps = 0
    real(dp) :: zenith_photo_flux_m2_s = 0, photo_temperature_ev = 2.2_dp
    real(dp) :: ion_mass_kg = proton_mass, electron_mass_kg = electron_mass
  end type field_line_input

contains

  subroutine validate_oblique_cone(input, cone_angle_deg, side, cone_rad, c_perp, u_para, status, message)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: cone_angle_deg
    integer(i32), intent(in) :: side
    real(dp), intent(out) :: cone_rad, c_perp, u_para
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: cs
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
    cs = sqrt(qe*input%electron_temperature_ev/input%ion_mass_kg)
    message = 'Oblique field-line model requires supersonic perpendicular wind (U sin(theta_B) > cs).'
    if (c_perp <= cs) return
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
    end associate
    status = SHEATH_OK
    message = ''
  end subroutine validate_field_wind

  !> Tangency X_perp of the rarefaction fan head for outward parallel Mach
  !! m_out = side * M_para and perpendicular Mach m_perp > 1.
  pure real(dp) function fan_head_x(mach_perp, mach_out) result(x_head)
    real(dp), intent(in) :: mach_perp, mach_out
    real(dp) :: a_head
    a_head = (1._dp + mach_out)/mach_perp
    x_head = -a_head/sqrt(1._dp + a_head**2)
  end function fan_head_x

  !> Outward coordinate s_out = side * Y_para of the rarefaction fan head at X_perp.
  pure real(dp) function fan_head_y(mach_perp, mach_out, x) result(s_head)
    real(dp), intent(in) :: mach_perp, mach_out, x
    real(dp) :: a_head
    a_head = (1._dp + mach_out)/mach_perp
    s_head = sqrt(1._dp + a_head**2) + a_head*x
  end function fan_head_y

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
    real(dp) :: length
    length = 1
    if (x > fan_head_x(mach_perp, mach_out)) then
      ! Y(a_wall + 1/M_perp) - Y(a_wall), avoiding cancellation.
      length = (s/mach_perp)**2/(sqrt(1 + (1/mach_perp - x/s)**2) + 1/s - x/mach_perp)
    end if
    ratio = local_lambda_r/length
  end function oblique_debye_ratio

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
    value = 0._dp
    if (x <= fan_head_x(mach_perp, mach_out)) return
    if (s_out >= fan_head_y(mach_perp, mach_out, x)) return
    value = min(0._dp, mach_perp*tangent_slope(x, s_out) - mach_out - 1._dp)
  end function oblique_log_density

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
