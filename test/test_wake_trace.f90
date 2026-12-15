! SPDX-License-Identifier: MIT
program test_wake_trace
  use sheath_model
  use sheath_model_constants, only: pi, qe
  implicit none
  type(field_line_input) :: wind
  type(wake_trace_result) :: r
  real(dp) :: x(3), grid(3, 3), e(3, 3), v(3), vte, maxwell
  character(256) :: message
  integer(i32) :: status
  wind = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp)
  vte = sqrt(qe*wind%electron_temperature_ev/wind%electron_mass_kg)
  v = [-vte, 0._dp, vte]
  x = [-1._dp, 0._dp, 2._dp]
  grid = spread([0._dp, 1._dp, 4._dp], 2, 3)
  grid(:, 2) = grid(:, 2) + 1
  e = 0
  call trace_wake_electrons(wind, x, grid, e, [0._dp], v, r, status, message, max_step_r=10._dp)
  if (status /= SHEATH_OK) error stop 'zero field'
  if (any(r%origin(:, 1) /= [1, 0, -1])) error stop 'absorbing circle'
  maxwell = wind%density_m3*exp(-.5_dp)/(vte*sqrt(2*pi))
  if (abs(r%phase_density_s_m4(1, 1)/maxwell - 1) > 1.e-12_dp) error stop 'phase density'
  if (r%phase_density_s_m4(2, 1) /= 0) error stop 'blocked velocity'
  grid(1, 2) = 0
  call trace_wake_electrons(wind, x, grid, e, [0._dp], v, r, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'missing intersection'
end program
