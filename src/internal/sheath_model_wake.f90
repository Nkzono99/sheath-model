! SPDX-License-Identifier: MIT
!> Stationary electron response to a specified open-line ion profile.
!! Use as a control, not a time evolution of the ion fronts.
module sheath_model_wake
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe, eps0, pi
  use sheath_model_field_line, only: field_line_input, validate_field_wind, tangent_slope, &
      polytropic_sound_speed_ratio, polytropic_fan_solve
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  implicit none
  private
  public :: solve_wake_response, wake_ion_fans, wake_continuity_flux, wake_newton_step, wake_stencil

  !> Sources are labelled by reservoir, not by the sign of the velocity.
  !! Both number fluxes are signed along +B, in the body frame.
  type, public :: wake_ion_fan_result
    real(dp), allocatable :: plus_density_m3(:), minus_density_m3(:)
    real(dp), allocatable :: plus_flux_m2_s(:), minus_flux_m2_s(:)
  end type

contains
  !> Two independent cold or polytropic simple waves in the B, U_perp plane.
  !! X measured along U_perp, Y along B. Positive tilt towards +B.
  !! Fluxes obey continuity for each unperturbed simple wave. The two
  !! streams do not respond to each other's field in this approximation.
  subroutine wake_ion_fans(wind, x_r, y_r, tilt_rad, fans, status, message)
    type(field_line_input), intent(in) :: wind
    real(dp), intent(in) :: x_r, y_r(:), tilt_rad
    type(wake_ion_fan_result), intent(out) :: fans
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: cs, mach, cross, along, tau, gamma, ln_p, r_p, sig_p, ln_m, r_m, sig_m
    integer :: j, n
    call validate_field_wind(wind, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Open fans require X > 1 and supersonic perpendicular wind.'
    if (.not. all(ieee_is_finite([x_r, tilt_rad])) .or. size(y_r) == 0 .or. .not. all(ieee_is_finite(y_r))) return
    if (x_r <= 1 .or. abs(tilt_rad) >= pi/2) return
    cs = sqrt(qe*wind%electron_temperature_ev/wind%ion_mass_kg)
    tau = wind%ion_temperature_ev/wind%electron_temperature_ev
    gamma = wind%ion_polytropic_index
    mach = wind%speed_mps/cs
    cross = mach*cos(tilt_rad)
    along = mach*sin(tilt_rad)
    if (cross <= polytropic_sound_speed_ratio(0._dp, tau, gamma)) return
    n = size(y_r)
    allocate (fans%plus_density_m3(n), fans%minus_density_m3(n), fans%plus_flux_m2_s(n), fans%minus_flux_m2_s(n))
    do j = 1, n
      ! Keep the logarithms: u/cs_cold = M_parallel +/- R(ln(n/n0))
      ! remains finite even if exp(ln(n/n0)) underflows at the limb.
      call polytropic_fan_solve(cross*tangent_slope(x_r, y_r(j)) - along, tau, gamma, ln_p, r_p, sig_p)
      call polytropic_fan_solve(cross*tangent_slope(x_r, -y_r(j)) + along, tau, gamma, ln_m, r_m, sig_m)
      fans%plus_density_m3(j) = wind%density_m3*exp(ln_p)
      fans%minus_density_m3(j) = wind%density_m3*exp(ln_m)
      fans%plus_flux_m2_s(j) = fans%plus_density_m3(j)*(cs*(along + r_p))
      fans%minus_flux_m2_s(j) = fans%minus_density_m3(j)*(cs*(along - r_m))
    end do
    status = SHEATH_OK
    message = ''
  end subroutine

  !> Signed face flux averaged between X snapshots on a fixed half-grid.
  !! With no sources after opening, symmetry fixes Gamma(0)=0. Integrate
  !! U*d_X n + d_Y Gamma = 0. R cancels because X and Y use the same scale.
  !! This does not change the velocity moments of the local electron model.
  subroutine wake_continuity_flux(speed_mps, x_r, faces_r, density_m3, flux_m2_s, status, message)
    real(dp), intent(in) :: speed_mps, x_r(:), faces_r(:), density_m3(:, :)
    real(dp), intent(out) :: flux_m2_s(size(faces_r), size(x_r) - 1)
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: scale, column, correction, term, next
    integer :: nx, nf, i, j
    status = SHEATH_INVALID_ARGUMENT
    message = 'Use positive perpendicular speed and increasing open-line positions X >= 1.'
    nx = size(x_r)
    nf = size(faces_r)
    if (nx < 2 .or. .not. ieee_is_finite(speed_mps) .or. .not. all(ieee_is_finite(x_r))) return
    if (speed_mps <= 0 .or. x_r(1) < 1 .or. any(x_r(2:) <= x_r(:nx - 1))) return
    message = 'Use a fixed increasing grid starting at zero and one nonnegative density per cell and position.'
    if (nf < 2 .or. .not. all(ieee_is_finite(faces_r))) return
    if (faces_r(1) /= 0 .or. any(faces_r(2:) <= faces_r(:nf - 1))) return
    if (any(shape(density_m3) /= [nf - 1, nx]) .or. .not. all(ieee_is_finite(density_m3))) return
    if (any(density_m3 < 0)) return
    do j = 1, nx - 1
      scale = -speed_mps/(x_r(j + 1) - x_r(j))
      flux_m2_s(1, j) = 0
      column = 0
      correction = 0
      do i = 1, nf - 1
        term = (faces_r(i + 1) - faces_r(i))*(density_m3(i, j + 1) - density_m3(i, j)) - correction
        next = column + term
        correction = (next - column) - term
        column = next
        flux_m2_s(i + 1, j) = scale*column
      end do
    end do
    status = SHEATH_OK
    message = ''
  end subroutine

  !> Electron density and d(n/n0)/d(e phi/Te). Energy is parallel.
  !! Cutoff is a lowered Maxwellian [exp(-E)-exp(-Ec)]_+, with
  !! E = v**2/2 - psi. Te is its core scale. Both signs are filled.
  pure subroutine response(psi, kappa, cutoff, density, slope)
    real(dp), intent(in) :: psi(:), kappa, cutoff
    real(dp), intent(out) :: density(:), slope(:)
    real(dp) :: z(size(psi)), norm, a
    if (kappa > 0) then
      a = kappa - 1.5_dp
      density = (1 - psi/a)**(-a - 1)
      slope = density*(a + 1)/(a - psi)
    else if (cutoff > 0) then
      z = sqrt(max(0._dp, cutoff + psi))
      norm = erf(sqrt(cutoff)) - 2*sqrt(cutoff/pi)*exp(-cutoff)
      slope = exp(psi)*erf(z)/norm
      density = max(0._dp, slope - 2*z*exp(-cutoff)/(sqrt(pi)*norm))
    else
      density = exp(psi)
      slope = density
    end if
  end subroutine

  !> Nonuniform finite volumes. Outer face(s) at zero potential.
  !! For a half-line, E(0)=0. No local quasineutrality constraint.
  subroutine solve_wake_response(wind, faces_r, ion_m3, symmetric, kappa, cutoff_ev, potential_v, electron_m3, status, message)
    type(field_line_input), intent(in) :: wind
    real(dp), intent(in) :: faces_r(:), ion_m3(:), kappa, cutoff_ev
    logical, intent(in) :: symmetric
    real(dp), intent(out) :: potential_v(size(ion_m3)), electron_m3(size(ion_m3))
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp), allocatable :: h(:), b(:), diag(:), step(:), u(:)
    real(dp) :: te, cutoff, damping, error
    integer :: n, k
    logical :: ok
    call validate_field_wind(wind, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected increasing faces bracketing the axis and nonnegative ion densities.'
    n = size(ion_m3)
    if (n < 2 .or. size(faces_r) /= n + 1) return
    if (.not. all(ieee_is_finite(faces_r)) .or. .not. all(ieee_is_finite(ion_m3))) return
    if (symmetric .and. faces_r(1) /= 0) return
    if (.not. symmetric .and. (faces_r(1) >= 0 .or. faces_r(n + 1) <= 0)) return
    h = faces_r(2:) - faces_r(:n)
    if (any(h <= 0) .or. any(ion_m3 < 0)) return
    message = 'Specify Maxwell, kappa > 1.5 or a positive cutoff energy, exclusively.'
    if (.not. all(ieee_is_finite([kappa, cutoff_ev]))) return
    if (kappa /= 0 .and. (kappa <= 1.5_dp .or. cutoff_ev /= 0)) return
    te = wind%electron_temperature_ev
    cutoff = cutoff_ev/te
    if (cutoff < 0 .or. (cutoff /= 0 .and. cutoff < 1.e-5_dp)) return
    allocate (b(0:n), diag(n), step(n), u(n))
    call wake_stencil(wind, h, symmetric, b)
    u = 0
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Wake response Newton iteration failed.'
    do k = 1, 200
      call response(u, kappa, cutoff, electron_m3, diag)
      call wake_newton_step(h, b, u, ion_m3/wind%density_m3, electron_m3, diag, step, error, ok)
      if (.not. ok) return
      if (maxval(abs(step)/(1 + abs(u))) < 1.e-11_dp) then
        potential_v = u*te
        electron_m3 = electron_m3*wind%density_m3
        status = SHEATH_OK
        message = ''
        return
      end if
      damping = max(1._dp, maxval(step)/2)
      if (kappa > 0) damping = max(damping, maxval(2*step/(kappa - 1.5_dp - u)))
      u = u + step/damping
    end do
  end subroutine

  pure subroutine wake_stencil(wind, h, symmetric, b)
    type(field_line_input), intent(in) :: wind
    real(dp), intent(in) :: h(:)
    logical, intent(in) :: symmetric
    real(dp), intent(out) :: b(0:)
    real(dp) :: r2
    integer :: n
    n = size(h)
    r2 = eps0*wind%electron_temperature_ev/(qe*wind%density_m3*wind%radius_m**2)
    b(1:n - 1) = 2*r2/(h(:n - 1) + h(2:))
    b(0) = merge(0._dp, 2*r2/h(1), symmetric)
    b(n) = 2*r2/h(n)
  end subroutine

  !> Newton step for a cell-local derivative diag and optional dependence
  !! on u(i)-u(1) with derivative k. Solve (T - h*k*e1^T) by two Thomas
  !! solves with one factorisation. Residual is in units of upstream density.
  subroutine wake_newton_step(h, b, u, ions, ne, diag, step, error, ok, k)
    real(dp), intent(in) :: h(:), b(0:), u(:), ions(:), ne(:)
    real(dp), intent(inout) :: diag(:)
    real(dp), intent(out) :: step(:), error
    logical, intent(out) :: ok
    real(dp), intent(in), optional :: k(:)
    real(dp), allocatable :: z(:)
    real(dp) :: factor
    integer :: n, i
    ok = .false.
    n = size(h)
    step = h*(ions - ne) - (b(0:n - 1) + b(1:))*u
    step(2:) = step(2:) + b(1:n - 1)*u(:n - 1)
    step(:n - 1) = step(:n - 1) + b(1:n - 1)*u(2:)
    error = maxval(abs(step/h))
    diag = h*diag + b(0:n - 1) + b(1:)
    if (present(k)) then
      z = h*k
      diag = diag + z
    end if
    do i = 2, n
      if (abs(diag(i - 1)) < tiny(factor)) return
      factor = b(i - 1)/diag(i - 1)
      step(i) = step(i) + factor*step(i - 1)
      if (present(k)) z(i) = z(i) + factor*z(i - 1)
      diag(i) = diag(i) - factor*b(i - 1)
    end do
    if (abs(diag(n)) < tiny(factor)) return
    step(n) = step(n)/diag(n)
    if (present(k)) z(n) = z(n)/diag(n)
    do i = n - 1, 1, -1
      step(i) = (step(i) + b(i)*step(i + 1))/diag(i)
      if (present(k)) z(i) = (z(i) + b(i)*z(i + 1))/diag(i)
    end do
    if (present(k)) then
      if (abs(1 - z(1)) <= epsilon(factor)) return
      step = step + z*(step(1)/(1 - z(1)))
    end if
    ok = all(ieee_is_finite(step))
  end subroutine
end module sheath_model_wake
