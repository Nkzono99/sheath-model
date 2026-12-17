! SPDX-License-Identifier: MIT
!> Transverse convection of a symmetric field line past an absorbing circle.
!! X = U t / R measured from the centre, Y along B perpendicular to the wind.
!! The two cold ion fans continue independently into the open wake.
module sheath_model_field_line
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, electron_mass, proton_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT
  implicit none
  private
  public :: validate_field_wind, validate_field_line, debye_ratio, log_density, boltzmann
  public :: field_line_input, tangent_slope

  type :: field_line_input
    real(dp) :: radius_m = 0, density_m3 = 0, electron_temperature_ev = 0, speed_mps = 0
    real(dp) :: zenith_photo_flux_m2_s = 0, photo_temperature_ev = 2.2_dp
    real(dp) :: ion_mass_kg = proton_mass, electron_mass_kg = electron_mass
  end type field_line_input

contains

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

  !> Estimate the local Debye length relative to the distance to the
  !! characteristic one e-fold denser, using the cold simple wave.
  pure real(dp) function debye_ratio(x, s, mach, local_lambda_r) result(ratio)
    real(dp), intent(in) :: x, s, mach, local_lambda_r
    real(dp) :: length
    length = 1
    if (x > -1/sqrt(1 + mach**2)) then
      ! Y(a_wall+1/M)-Y(a_wall), avoiding cancellation.
      length = (s/mach)**2/(sqrt(1 + (1/mach - x/s)**2) + 1/s - x/mach)
    end if
    ratio = local_lambda_r/length
  end function debye_ratio

  !> An outgoing characteristic tangent to Y = sqrt(1-X**2) has
  !! Y = a X + sqrt(1+a**2). The invariant from upstream gives
  !! u_parallel/cs = ln(n/n0) = M a - 1 (Hutchinson 2008, Eq. 5).
  pure real(dp) function log_density(mach, x, y) result(value)
    real(dp), intent(in) :: mach, x, y
    value = 0
    if (x <= -1/sqrt(1 + mach**2)) return
    if (y >= sqrt(1 + 1/mach**2) + x/mach) return
    value = min(0.0_dp, mach*tangent_slope(x, y) - 1)
  end function log_density

  !> Tangent from the +Y side, continued through Y=0 only for X>1.
  !! At X=1 the caller must use Y>0. Use the conjugate root where needed.
  pure elemental real(dp) function tangent_slope(x, y) result(slope)
    real(dp), intent(in) :: x, y
    real(dp) :: root
    root = sqrt(max(0.0_dp, (x - 1)*(x + 1) + y*y))
    if (x > 1 .and. y < 0) then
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
      diag(1) = diag(1) - b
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
  end subroutine boltzmann
end module sheath_model_field_line
