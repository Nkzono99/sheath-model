! SPDX-License-Identifier: MIT
program test_exterior
  use sheath_model, only: dp, i32, SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE, &
      planar_exterior, exterior_flight
  use sheath_model_constants, only: qe, pi
  implicit none
  type(planar_exterior) :: ext
  type(exterior_flight) :: r
  integer(i32) :: status
  character(len=128) :: message
  real(dp), parameter :: x(3) = [1._dp, 0._dp, 0._dp], zero(3) = 0, b(3) = [0._dp, 0._dp, 1._dp]
  real(dp), parameter :: tol = 5.e-12_dp
  real(dp) :: phi(5, 4), v(3), dy
  integer :: i

  call ext%trace_electron(x, 0._dp, r, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'Uninitialized field'
  call ext%initialize(x, zero, zero, [1._dp, 2._dp, 4.5_dp], [0._dp, 10._dp], &
      reshape([1._dp, .625_dp, -1.875_dp], [3, 1]), status, message, qe)
  call check()
  call ext%trace_electron([1._dp, 2._dp, -1._dp], 3._dp, r, status, message)
  call check()
  if (.not. r%returned .or. r%reached_top) error stop 'Missed turn above a knot'
  if (abs(r%maximum_height_m - 2.125_dp) > tol) error stop 'Apex'
  if (abs(r%flight_time_s - 11._dp/3) > tol) error stop 'Double passage'
  if (norm2(r%displacement_m - [0._dp, 22._dp/3, -11._dp/3]) > tol) error stop 'Tangential travel'
  if (abs(r%field_work_ev) > tol) error stop 'Static work'

  ! A step in potential reference does not impart kinetic energy.
  call ext%initialize(x, zero, zero, [4._dp, 8._dp], [1._dp, 2._dp, 6._dp], &
      reshape([-7._dp, -7._dp, 17._dp, 13._dp], [2, 2]), status, message, qe)
  call check()
  call ext%trace_electron(x, 1.5_dp, r, status, message)
  call check()
  if (.not. r%returned .or. abs(r%flight_time_s - 1.5_dp - sqrt(2._dp)) > tol) error stop 'Time-dependent return'
  if (abs(r%maximum_height_m - 5) > tol .or. abs(r%field_work_ev - .5_dp) > tol) error stop 'Time-dependent work'
  call ext%trace_electron(x, 2._dp, r, status, message)
  call check()
  if (abs(r%flight_time_s - 2) > tol) error stop 'Launch at a knot'
  call ext%trace_electron(x, 1.5_dp, r, status, message, 3.25_dp)
  call check()
  if (r%returned .or. r%reached_top .or. abs(r%velocity_mps(1) + .25_dp) > tol) error stop 'In flight'
  if (abs(r%flight_time_s - 1.75_dp) > tol) error stop 'Deadline'

  call ext%initialize(x, zero, b, [0._dp, 4._dp], [0._dp, 100._dp], reshape(zero(:2), [2, 1]), status, message, qe)
  call check()
  do i = -1, 1, 2
    dy = real(i, dp)
    call ext%trace_electron([1._dp, dy, -.3_dp], 0._dp, r, status, message)
    call check()
    if (.not. r%returned .or. abs(r%flight_time_s - (1 - dy/2)*pi) > tol) error stop 'First gyration'
    if (abs(r%maximum_height_m - sqrt(2._dp) + dy) > tol) error stop 'Magnetic apex'
    if (norm2(r%velocity_mps - [-1._dp, dy, -.3_dp]) > tol) error stop 'Velocity on return'
    if (abs(r%field_work_ev) + abs(r%convection_work_ev) > tol) error stop 'Magnetic work'
  end do
  call ext%initialize(x, zero, b, [0._dp, .5_dp], [0._dp, 100._dp], reshape(zero(:2), [2, 1]), status, message, qe)
  call check()
  call ext%trace_electron(x, 0._dp, r, status, message)
  call check()
  if (r%returned .or. .not. r%reached_top .or. abs(r%flight_time_s - pi/6) > tol) error stop 'First top crossing'

  ! Oblique field and temporally varying voltages. Independently checked
  ! by Cartesian integration of the Lorentz equation in test_exterior.py.
  phi(:, 1) = [1._dp, .88_dp, .8_dp, .65_dp, .05_dp]
  phi(:, 2) = [-.3_dp, -.1_dp, .05_dp, .01_dp, -.2_dp]
  phi(:, 3) = [1._dp, .8_dp, .6_dp, .2_dp, -1.4_dp]
  phi(:, 4) = 0
  v = [1.4_dp, .5_dp, -.7_dp]
  call ext%initialize(x, [-.3_dp, .65_dp, -.24_dp], [.4_dp, -.8_dp, .6_dp], &
      [2._dp, 2.25_dp, 2.5_dp, 3._dp, 5._dp], [0._dp, .6_dp, 1.4_dp, 4.3_dp, 7._dp], phi, status, message, qe)
  call check()
  call ext%trace_electron(v, .1_dp, r, status, message)
  call check()
  if (.not. r%returned .or. abs(r%flight_time_s - 2.659246503843455_dp) > tol) error stop 'Oblique flight'
  if (abs(r%maximum_height_m - 3.409276187432113_dp) > tol) error stop 'Oblique apex'
  if (norm2(r%displacement_m - [0._dp, 2.601293924000531_dp, 1.432269475488411_dp]) > tol) error stop 'Oblique travel'
  if (abs(r%field_work_ev - .78184448170681_dp) > tol) error stop 'Potential work'
  if (abs(r%convection_work_ev - .189863300106276_dp) > tol) error stop 'Convection'
  if (abs(.5_dp*(dot_product(r%velocity_mps, r%velocity_mps) - dot_product(v, v)) &
      - r%field_work_ev - r%convection_work_ev) > tol) error stop 'Net energy'

  call ext%trace_electron(-x, 0._dp, r, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'Inward launch'
  call ext%initialize(x, zero, zero, [0._dp, 1._dp], [0._dp, 1._dp], phi, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'Profile shape'
  call ext%initialize(x, zero, zero, [0._dp, .5_dp, .8_dp], [0._dp, 2._dp], &
      reshape([1._dp, .5_dp, 2._dp], [3, 1]), status, message, qe)
  call check()
  call ext%trace_electron(x, 0._dp, r, status, message)
  if (status /= SHEATH_NUMERICAL_FAILURE) error stop 'Ambiguous grazing'

contains
  subroutine check()
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'Flight check failed'
    end if
  end subroutine check
end program test_exterior
