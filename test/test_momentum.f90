! SPDX-License-Identifier: MIT
program test_momentum
  use sheath_model, only: dp, i32, SHEATH_OK, SHEATH_INVALID_ARGUMENT, column_voltage, reconstruct_column_voltage
  use sheath_model_constants, only: electron_mass, eps0, qe
  implicit none
  type(column_voltage) :: r
  integer(i32) :: status
  character(len=128) :: message
  integer, parameter :: n = 500
  integer :: i, j
  real(dp), parameter :: rho = 8.e6_dp*qe, h = .14_dp
  real(dp), parameter :: bx(6) = [0._dp, 1._dp, 0._dp, -.17_dp, .02_dp, 4._dp]
  real(dp), parameter :: by(6) = [0._dp, 0._dp, 1.8_dp, .32_dp, .005_dp, 9._dp]
  real(dp) :: axis(3), field(3), wind(3), flux(3, n), electric(n + 1)
  real(dp) :: mass, omega, t, a, b, y, z, w, target

  ! Exact step response. There are two natural frequencies for oblique B.
  mass = 1.6_dp*electron_mass
  omega = sqrt(rho*qe/(eps0*mass))
  wind = 0
  axis = [1, 0, 0]
  electric = 0
  flux = 0
  flux(1, :) = 1.8_dp*rho
  do j = 1, size(bx)
    field = [bx(j), by(j), 0._dp]*(mass*omega/qe)
    call reconstruct_column_voltage(axis, wind, field, 8.e6_dp, h/omega, flux, electric, r, status, message, mass)
    if (status /= SHEATH_OK) error stop 'step response'
    a = 1 + bx(j)**2 + by(j)**2
    z = (a + sqrt(a*a - 4*bx(j)**2))/2
    y = bx(j)**2/z
    w = 1
    if (y /= z) w = (1 - y)/(z - y)
    if (size(r%potential_v) /= n + 1 .or. size(r%mean_potential_v) /= n) error stop 'length of voltage history'
    do i = 1, n + 1
      t = h*(i - 1)
      target = 1.8_dp*(1 - w*cos(sqrt(z)*t) - (1 - w)*cos(sqrt(y)*t))
      if (abs(r%potential_v(i) - target) > 5.e-12_dp) error stop 'frequency splitting'
      if (i == 1) cycle
      a = (sin(sqrt(z)*t) - sin(sqrt(z)*(t - h)))/(sqrt(z)*h)
      b = 1
      if (y > 0) b = (sin(sqrt(y)*t) - sin(sqrt(y)*(t - h)))/(sqrt(y)*h)
      target = 1.8_dp*(1 - w*a - (1 - w)*b)
      if (abs(r%mean_potential_v(i - 1) - target) > 5.e-12_dp) error stop 'mean step response'
    end do
  end do

  ! Independent integration of the dimensional ODE, including the
  ! signed motional correction. See tests/test_momentum.py.
  axis = [.36_dp, .8_dp, -.48_dp]
  wind = [-3, 1, 4]*1.e5_dp
  field = [.4_dp, -.1_dp, .5_dp]*1.e-6_dp
  flux(:, 1) = rho*[1._dp, -.6_dp, .4_dp]
  flux(:, 2) = rho*[1.2_dp, 1._dp, .8_dp]
  flux(:, 3) = rho*[1._dp, 0._dp, -.3_dp]
  flux(:, 4) = rho*[-.5_dp, 0._dp, .2_dp]
  electric(:5) = [0._dp, .2_dp, -.1_dp, .7_dp, .4_dp]
  call reconstruct_column_voltage(axis, wind, field, 8.e6_dp, 4.e-6_dp, flux(:, :4), electric(:5), r, status, message)
  if (status /= SHEATH_OK) error stop 'dimensional response'
  if (maxval(abs(r%potential_v - [0._dp, -.0190972562412246_dp, .163453608907535_dp, &
      .469635383160532_dp, .451722417092578_dp])) > 1.e-12_dp) error stop 'voltage at endpoints'
  if (maxval(abs(r%mean_potential_v - [-.00789785744562904_dp, .0412229775021803_dp, &
      .325756940973311_dp, .506781007273966_dp])) > 1.e-12_dp) error stop 'interval voltage'
  if (maxval(abs(matmul(axis, r%integrated_current_a_m) + eps0*(r%potential_v(2:) - r%potential_v(:4))/4.e-6_dp)) &
      > 1.e-18_dp) error stop 'integrated displacement current'
  if (abs(r%magnetic_v(1) - .32407734_dp) > 1.e-8_dp) error stop 'magnetic term'
  if (abs(r%inertia_v(4) - 1.34431743_dp) > 1.e-8_dp) error stop 'inertia'
  if (abs(r%normal_stress_v(3) + .35949209_dp) > 1.e-8_dp) error stop 'normal stress'

  call reconstruct_column_voltage(axis, wind, field, 8.e6_dp, 4.e-6_dp, flux, electric(:5), r, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'inconsistent history length'
  call reconstruct_column_voltage(axis, wind, field, 8.e6_dp, 4.e-6_dp, flux(:2, :), electric, r, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'flux components'
  call reconstruct_column_voltage(axis*2, wind, field, 8.e6_dp, 4.e-6_dp, flux, electric, r, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'require unit normal'
  electric(1) = -.005_dp
  call reconstruct_column_voltage(axis, wind, field, 8.e6_dp, 4.e-6_dp, flux, electric, r, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'initial state'
  print *, 'Magnetized column voltage checks passed.'
end program test_momentum
