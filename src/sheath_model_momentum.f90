! SPDX-License-Identifier: MIT
!> Integrated Vlasov momentum equation for a planar column, uniform ions.
!! In units of inverse plasma frequency, b=e*B/(m*omega_pe), P is the
!! integrated excess electron number flux times e/(eps0*omega_pe).
!! Both P and Phi have units of volts. With F the plane forcing,
!! dPhi/dtau = n.P, dP/dtau = F - n*Phi + b x P.
module sheath_model_momentum
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe, eps0, electron_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  use sheath_model_vectors, only: cross
  implicit none
  private
  public :: column_voltage, reconstruct_column_voltage

  !> Voltage [V] at N+1 times and its mean and contributions on N intervals.
  type :: column_voltage
    real(dp), allocatable :: potential_v(:), mean_potential_v(:)
    real(dp), allocatable :: normal_stress_v(:), magnetic_v(:), inertia_v(:)
    ! Interval mean particle current density integrated from the plane to
    ! undisturbed wind [A/m]. Normal component = -eps0*dPhi/dt.
    real(dp), allocatable :: integrated_current_a_m(:, :)
  end type column_voltage

contains

  ! U=exp(A*h), V=integral_0^1 exp(A*h*s) ds, and W the same integral
  ! with weight (1-s). Scale the skew generator, sum all three series
  ! together, then double the interval. Avoid any inverse of A, which
  ! is singular for a tangential or vanishing magnetic field.
  pure subroutine propagator(n, gyro, h, u, v, w)
    real(dp), intent(in) :: n(3), gyro(3), h
    real(dp), intent(out) :: u(4, 4), v(4, 4), w(4, 4)
    real(dp) :: a(4, 4), term(4, 4)
    integer :: i, k
    u = 0
    do i = 1, 4
      u(i, i) = 1
    end do
    a = 0
    a(1, 2:) = n
    a(2:, 1) = -n
    do i = 2, 4
      a(2:, i) = cross(gyro, u(2:, i))
    end do
    a = a*h
    k = max(0, exponent(maxval(abs(a))) + 3)
    a = scale(a, -k)
    v = u
    w = u/2
    term = u
    do i = 1, 16
      term = matmul(a, term)/i
      u = u + term
      v = v + term/(i + 1)
      w = w + term/((i + 1)*(i + 2))
    end do
    do i = 1, k
      w = w/2 + matmul(v, v)/4
      v = (v + matmul(u, v))/2
      u = matmul(u, u)
    end do
  end subroutine propagator

  !> Reconstruct voltage relative to the wind at a fixed plane. Initially
  !! neutral, current-free and undisturbed. Ions maintain their density
  !! and velocity. Uniform B, only a normal electrostatic perturbation
  !! besides -U x B. No collisions or transverse gradients.
  !!
  !! All vectors are Cartesian in the body frame. For outward unit n,
  !! give N interval means m_e integral v (v.n) [f_local-f_wind] d^3v
  !! in Pa, shape (3,N). Include both directions, all electron origins
  !! and the bulk flow. Supply the normal perturbation at N+1 endpoints
  !! starting at zero. Use trapezoidal means of E and E^2, then integrate
  !! for constant interval forcing. Check the input sampling in step_s.
  subroutine reconstruct_column_voltage(normal, wind_velocity_mps, magnetic_field_t, density_m3, step_s, &
      momentum_flux_excess_pa, normal_field_v_m, result, status, message, electron_mass_kg)
    real(dp), intent(in) :: normal(:), wind_velocity_mps(:), magnetic_field_t(:), density_m3, step_s
    real(dp), intent(in) :: momentum_flux_excess_pa(:, :), normal_field_v_m(:)
    type(column_voltage), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: electron_mass_kg
    real(dp) :: mass, charge, omega, dt, e0, e1, electric
    real(dp) :: gyro(3), drift(3), coupling(3), stress(3), correction(3)
    real(dp) :: u(4, 4), v(4, 4), w(4, 4), impulse(4), state(4), mean(4)
    integer :: i, count
    status = SHEATH_INVALID_ARGUMENT
    message = 'Supply a unit normal and finite Cartesian wind and magnetic field vectors.'
    if (any([size(normal), size(wind_velocity_mps), size(magnetic_field_t)] /= 3)) return
    if (.not. all(ieee_is_finite([normal, wind_velocity_mps, magnetic_field_t]))) return
    if (abs(norm2(normal) - 1) > 1.e-12_dp) return
    mass = electron_mass
    if (present(electron_mass_kg)) mass = electron_mass_kg
    message = 'Electron mass, density and time step must be positive and finite.'
    if (.not. all(ieee_is_finite([mass, density_m3, step_s]))) return
    if (min(mass, density_m3, step_s) <= 0) return
    count = size(momentum_flux_excess_pa, 2)
    message = 'Require N finite momentum flux vectors and N+1 normal fields starting at zero.'
    if (count < 1 .or. size(momentum_flux_excess_pa, 1) /= 3 .or. size(normal_field_v_m) /= count + 1) return
    if (.not. all(ieee_is_finite(momentum_flux_excess_pa)) .or. .not. all(ieee_is_finite(normal_field_v_m))) return
    if (normal_field_v_m(1) /= 0) return

    status = SHEATH_NUMERICAL_FAILURE
    message = 'Plasma frequency or time step out of range.'
    charge = qe*density_m3
    omega = sqrt((charge/eps0)*(qe/mass))
    dt = omega*step_s
    if (.not. ieee_is_finite(dt) .or. dt <= 0) return
    gyro = (qe/mass)*magnetic_field_t/omega
    if (.not. all(ieee_is_finite(gyro*dt))) return
    call propagator(normal, gyro, dt, u, v, w)
    coupling = cross(normal, gyro)
    drift = cross(gyro, wind_velocity_mps)/omega
    allocate (result%potential_v(count + 1), result%mean_potential_v(count), result%normal_stress_v(count), &
        result%magnetic_v(count), result%inertia_v(count), result%integrated_current_a_m(3, count))
    state = 0
    result%potential_v(1) = 0
    message = 'Nonfinite voltage response.'
    do i = 1, count
      e0 = normal_field_v_m(i)
      e1 = normal_field_v_m(i + 1)
      electric = eps0*(e0**2 + e1**2)/4
      stress = (momentum_flux_excess_pa(:, i) - electric*normal)/charge
      ! Integral of n_e-n0 above the plane is eps0*E/e.
      correction = drift*(e0 + e1)/2
      impulse = [0._dp, dt*(stress - correction)]
      mean = matmul(v, state) + matmul(w, impulse)
      state = matmul(u, state) + matmul(v, impulse)
      if (.not. all(ieee_is_finite([mean, state]))) return
      result%potential_v(i + 1) = state(1)
      result%mean_potential_v(i) = mean(1)
      result%normal_stress_v(i) = dot_product(normal, stress)
      result%magnetic_v(i) = dot_product(coupling, mean(2:)) - dot_product(normal, correction)
      result%integrated_current_a_m(:, i) = -eps0*omega*mean(2:)
      result%inertia_v(i) = mean(1) - result%normal_stress_v(i) - result%magnetic_v(i)
    end do
    if (.not. all(ieee_is_finite(result%inertia_v))) return
    if (.not. all(ieee_is_finite(result%integrated_current_a_m))) return
    status = SHEATH_OK
    message = ''
  end subroutine reconstruct_column_voltage
end module sheath_model_momentum
