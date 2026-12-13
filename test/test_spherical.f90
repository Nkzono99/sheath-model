! SPDX-License-Identifier: MIT
program test_spherical
  use sheath_model
  implicit none
  real(dp), parameter :: u(3) = [4.e5_dp, 0.0_dp, -4.e5_dp], b(3) = [0.0_dp, 0.0_dp, 6.e-9_dp]
  type(magnetic_connection) :: line
  type(spherical_response) :: s, rotated
  real(dp) :: r(3), v(3), x(3), t, height
  integer(i32) :: status
  character(len=256) :: message
  integer :: j
  r = [0.2_dp, 0.1_dp, 1.1_dp]
  call trace_magnetic_connection(r, u, b, 1.0_dp, line, status, message)
  call ok()
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message)
  call ok()
  if (abs(s%potential_v + 0.124724428400_dp) > 1.e-9_dp) error stop 'oblique response'
  if (abs(s%edge_potential_v + 0.164026977768_dp) > 1.e-9_dp) error stop 'oblique edge'
  if (abs(s%edge_mismatch_fraction - 0.025383841740_dp) > 1.e-10_dp) error stop 'outgoing change'
  if (abs(maxval(s%source_mismatch_fraction) - 0.025806950800_dp) > 1.e-9_dp) error stop 'ray change'
  if (abs(sum(s%contribution_v) - s%potential_v) > 1.e-13_dp) error stop 'potential integral'
  ! The slowest ray must graze the sphere. Each contributing faster ray
  ! leaves the sphere outward and arrives at the prescribed observer.
  v = u
  v(3) = v(3) + s%minimum_phase_speed_mps
  t = dot_product(r, v)/dot_product(v, v)
  if (abs(norm2(r - t*v) - 1) > 1.e-13_dp) error stop 'tangency'
  if (any(s%phase_speed_mps <= s%minimum_phase_speed_mps)) error stop 'threshold'
  do j = 1, size(s%phase_speed_mps)
    x = s%source_positions_m(:, j)
    v = u
    v(3) = v(3) + s%phase_speed_mps(j)
    if (abs(norm2(x) - 1) > 1.e-12_dp .or. dot_product(x, v) <= 0) error stop 'first crossing'
    t = (r(1) - x(1))/u(1)
    if (t <= 0 .or. norm2(r - x - t*v) > 1.e-12_dp) error stop 'characteristic'
  end do
  call trace_magnetic_connection(cshift(7*r, 1), cshift(u, 1), -cshift(b, 1), 7.0_dp, line, status, message)
  call ok()
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, rotated, status, message)
  call ok()
  if (any(abs(s%contribution_v - rotated%contribution_v) > 1.e-11_dp)) error stop 'rotation'
  if (any(abs(cshift(7*s%source_positions_m, 1, dim=1) - rotated%source_positions_m) > 2.e-11_dp)) &
      error stop 'sphere scaling'
  call linear_spherical_response(line, 3.5_dp, 3.5_dp, s, status, message, outward_center_mps=u(3))
  call ok()
  if (abs(s%edge_potential_v) > 2.e-12_dp .or. sum(abs(s%contribution_v)) > 2.e-12_dp) error stop 'undisturbed wind'
  if (s%edge_mismatch_fraction + maxval(s%source_mismatch_fraction) > 2.e-12_dp) error stop 'no change'
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message, outward_center_mps=0.0_dp)
  call ok()
  if (abs(s%potential_v + 0.066484999558_dp) > 1.e-9_dp) error stop 'body frame'
  if (abs(s%edge_outward_flux_per_density_mps - 176285.307240_dp) > 1.e-5_dp) error stop 'shifted flux'
  if (abs(s%edge_mismatch_fraction - 0.027666224656_dp) > 1.e-10_dp) error stop 'shifted change'
  call linear_spherical_response(line, 3.5_dp, 1.e-8_dp, s, status, message, outward_center_mps=6.e5_dp)
  if (status /= SHEATH_NUMERICAL_FAILURE) error stop 'unresolved source'
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message, outward_center_mps=1.e7_dp)
  if (status /= SHEATH_NUMERICAL_FAILURE) error stop 'speed range'

  height = 2
  r = [0.0_dp, 0.0_dp, 1 + height]
  call trace_magnetic_connection(r, u, b, 1.0_dp, line, status, message)
  call ok()
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message)
  call ok()
  if (abs(s%minimum_phase_speed_mps - u(1)*(1 + sqrt(height*(2 + height)))) > 2.e-8_dp) error stop 'axis tangent'
  if (abs(s%potential_v - 0.053326918210_dp) > 1.e-9_dp) error stop 'exterior sign'
  if (abs(s%edge_outward_flux_per_density_mps - 152301.613437_dp) > 1.e-5_dp) error stop 'outgoing flux'
  call trace_magnetic_connection(r/3, u, b, 1.0_dp, line, status, message)
  call ok()
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message)
  call ok()
  if (abs(s%potential_v + 0.050128237677_dp) > 1.e-9_dp .or. &
      abs(s%potential_v - s%edge_potential_v) > 1.e-9_dp) error stop 'surface limit'
  call linear_spherical_response(line, 3.5_dp, -1.0_dp, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'temperature'
  call trace_magnetic_connection(17*r, u, b, 1.0_dp, line, status, message)
  call ok()
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message)
  call ok()
  if (s%potential_v /= 0 .or. size(s%source_positions_m, dim=2) /= 0) error stop 'distant wind'
  call trace_magnetic_connection(r, -b, b, 1.0_dp, line, status, message)
  call ok()
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'stationary line'
  call trace_magnetic_connection(r, -u, b, 1.0_dp, line, status, message)
  call ok()
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'outflow'
  call trace_magnetic_connection([2.0_dp, 0.0_dp, 1.0_dp], u, b, 1.0_dp, line, status, message)
  call ok()
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'disconnected'
  print *, 'Quasineutral spherical response checks passed.'
contains
  subroutine ok()
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'spherical response'
    end if
  end subroutine ok
end program test_spherical
