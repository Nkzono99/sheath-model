! SPDX-License-Identifier: MIT
!> Local longitudinal perturbations of two equal counterstreaming ion beams.
!! Positive-frequency slow branch only. This linear homogeneous calculation
!! cannot identify nonlinear shocks or supply their amplitude.
module sheath_model_wake_modes
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe, eps0, pi
  use sheath_model_field_line, only: field_line_input, validate_field_wind
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  use sheath_model_quadrature, only: gauss_legendre_unit
  implicit none
  private
  public :: solve_wake_beam_modes, wake_beam_modes

  type :: wake_beam_modes
    real(dp), allocatable :: wavelength_m(:), frequency_rad_s(:), growth_rate_per_s(:), residual(:)
  end type

  integer, parameter :: order = 160
  complex(dp), parameter :: imaginary = (0._dp, 1._dp)

  type :: contour
    complex(dp) :: t(order), weights(order)
  end type

contains

  !> For Im(zeta)>=0, lower the real integration path so that poles
  !! arbitrarily close to the real axis are resolved by the same rule.
  pure subroutine prepare(rule)
    type(contour), intent(out) :: rule
    real(dp) :: x(order), w(order)
    call gauss_legendre_unit(order, x, w)
    rule%t = 18*x - 9 - 1.25_dp*imaginary
    rule%weights = (18/sqrt(pi))*w*rule%t*exp(-rule%t**2)
  end subroutine

  !> A(zeta)=1+zeta Z(zeta) and its derivative. Avoid subtracting
  !! nearly equal numbers in the cold limit. Continue into the lower
  !! half-plane with A(z)=conjg(A(conjg(z)))+2i sqrt(pi) z exp(-z**2).
  pure subroutine response(rule, zeta, a, derivative, ok)
    type(contour), intent(in) :: rule
    complex(dp), intent(in) :: zeta
    complex(dp), intent(out) :: a, derivative
    logical, intent(out) :: ok
    complex(dp) :: z, q, term, pole
    integer :: i
    ok = .false.
    z = cmplx(real(zeta, dp), abs(aimag(zeta)), dp)
    a = 0
    derivative = 0
    if (abs(z) > 9) then
      q = .5_dp/(z*z)
      term = -q
      do i = 1, 14
        a = a + term
        derivative = derivative - (2*i)*term/z
        term = term*(2*i + 1)*q
      end do
    else
      do i = 1, order
        q = 1/(rule%t(i) - z)
        term = rule%weights(i)*q
        a = a + term
        derivative = derivative + term*q
      end do
    end if
    if (aimag(zeta) < 0) then
      if (real(-zeta*zeta, dp) > 600) return
      pole = 2*imaginary*sqrt(pi)*exp(-zeta*zeta)
      a = conjg(a) + pole*zeta
      derivative = conjg(derivative) + pole*(1 - 2*zeta*zeta)
    end if
    ok = .true.
  end subroutine

  !> D = (k lambda_D)**2 epsilon_L. z=omega/(k cs), m=Vbeam/cs,
  !! theta=Ti/Te, mu=me/mi. Each beam contains half the ion density.
  pure subroutine dielectric(rule, k, m, theta, mu, z, value, derivative, ok)
    type(contour), intent(in) :: rule
    real(dp), intent(in) :: k, m, theta, mu
    complex(dp), intent(in) :: z
    complex(dp), intent(out) :: value, derivative
    logical, intent(out) :: ok
    complex(dp) :: a, da, w
    real(dp) :: factor
    integer :: sign_v
    factor = sqrt(mu/2)
    call response(rule, z*factor, a, da, ok)
    if (.not. ok) return
    value = k*k + a
    derivative = factor*da
    do sign_v = -1, 1, 2
      w = z - sign_v*m
      if (theta == 0) then
        if (abs(w) <= epsilon(k)) then
          ok = .false.
          return
        end if
        value = value - .5_dp/w**2
        derivative = derivative + 1/w**3
      else
        factor = 1/sqrt(2*theta)
        call response(rule, w*factor, a, da, ok)
        if (.not. ok) return
        value = value + a/(2*theta)
        derivative = derivative + factor*da/(2*theta)
      end if
    end do
  end subroutine

  !> Complex Newton iteration with residual backtracking. Stay on the
  !! positive, slow side of the beam. No unstable sign is imposed.
  pure subroutine refine(rule, k, m, theta, mu, z, residual, ok)
    type(contour), intent(in) :: rule
    real(dp), intent(in) :: k, m, theta, mu
    complex(dp), intent(inout) :: z
    real(dp), intent(out) :: residual
    logical, intent(out) :: ok
    complex(dp) :: value, derivative, trial, dz, f, df
    integer :: it, j
    call dielectric(rule, k, m, theta, mu, z, value, derivative, ok)
    if (.not. ok) return
    do it = 1, 40
      ok = .false.
      residual = abs(value)/(1 + k*k)
      if (.not. ieee_is_finite(residual)) return
      if (residual < 1.e-11_dp) then
        ! The two roots can merge on the imaginary axis. Once their
        ! real parts vanish there is no unique positive-frequency branch.
        ok = real(z, dp) > sqrt(epsilon(m))*m
        return
      end if
      if (abs(derivative) < tiny(k)) return
      dz = -value/derivative
      do j = 1, 20
        trial = z + dz
        if (real(trial, dp) > 0 .and. real(trial, dp) < m) then
          call dielectric(rule, k, m, theta, mu, trial, f, df, ok)
          if (ok) then
            if (abs(f) < abs(value)) exit
          end if
        end if
        dz = .5_dp*dz
      end do
      ok = .false.
      if (j > 20) return
      z = trial
      value = f
      derivative = df
    end do
  end subroutine

  !> Continue from the exact cold-ion, Boltzmann-electron slow root.
  !! Include electron inertia first, then increase the ion temperature
  !! in small increments relative to the cold beam-mode separation.
  pure subroutine slow_root(rule, k, m, theta, mu, z, residual, ok)
    type(contour), intent(in) :: rule
    real(dp), intent(in) :: k, m, theta, mu
    complex(dp), intent(out) :: z
    real(dp), intent(out) :: residual
    logical, intent(out) :: ok
    real(dp) :: d, temp, next
    integer :: j
    d = 1 + k*k
    z = m*sqrt(1 - 4/(1 + sqrt(1 + 8*d*m*m)))
    do j = 1, 4
      call refine(rule, k, m, 0._dp, mu*(.25_dp*j)**2, z, residual, ok)
      if (.not. ok) return
    end do
    temp = 0
    do while (temp < theta)
      next = min(theta, temp + .02_dp/d + .25_dp*temp)
      if (next <= temp) then
        ok = .false.
        return
      end if
      call refine(rule, k, m, next, mu, z, residual, ok)
      if (.not. ok) return
      temp = next
    end do
  end subroutine

  !> Two equal drifting Maxwellian beams with speeds +/-V and one
  !! nondrifting Maxwellian electron population at the specified Te.
  !! local_density_m3 is the total density of either charge sign.
  subroutine solve_wake_beam_modes(wind, local_density_m3, beam_speed_mps, ion_temperature_ev, k_lambda, &
      result, status, message)
    type(field_line_input), intent(in) :: wind
    real(dp), intent(in) :: local_density_m3, beam_speed_mps, ion_temperature_ev, k_lambda(:)
    type(wake_beam_modes), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(contour) :: rule
    real(dp) :: cs, lambda, theta, mu, m, scale
    integer :: n, i
    complex(dp) :: z
    logical :: ok
    call validate_field_wind(wind, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Specify positive local density, supersonic beam speed and nonnegative parallel ion temperature.'
    if (.not. all(ieee_is_finite([local_density_m3, beam_speed_mps, ion_temperature_ev]))) return
    cs = sqrt(qe*wind%electron_temperature_ev/wind%ion_mass_kg)
    if (local_density_m3 <= 0 .or. beam_speed_mps <= cs .or. ion_temperature_ev < 0) return
    n = size(k_lambda)
    message = 'Use positive, finite k times the local electron Debye length.'
    if (n == 0 .or. .not. all(ieee_is_finite(k_lambda))) return
    if (any(k_lambda <= 0)) return
    m = beam_speed_mps/cs
    theta = ion_temperature_ev/wind%electron_temperature_ev
    mu = wind%electron_mass_kg/wind%ion_mass_kg
    lambda = sqrt(eps0*wind%electron_temperature_ev/(qe*local_density_m3))
    call prepare(rule)
    allocate (result%wavelength_m(n), result%frequency_rad_s(n), result%growth_rate_per_s(n), result%residual(n))
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Unable to continue the positive-frequency slow mode. The branches may have merged.'
    do i = 1, n
      call slow_root(rule, k_lambda(i), m, theta, mu, z, result%residual(i), ok)
      if (.not. ok) return
      scale = cs*k_lambda(i)/lambda
      result%frequency_rad_s(i) = scale*real(z, dp)
      result%growth_rate_per_s(i) = scale*aimag(z)
      result%wavelength_m(i) = 2*pi*lambda/k_lambda(i)
    end do
    status = SHEATH_OK
    message = ''
  end subroutine
end module sheath_model_wake_modes
