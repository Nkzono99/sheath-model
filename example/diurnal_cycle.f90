! SPDX-License-Identifier: MIT
program diurnal_cycle
  use sheath_model
  implicit none
  real(dp), parameter :: hours(*) = [0, 6, 12, 18, 24]*1.0_dp
  type(diurnal_input) :: wind
  type(diurnal_sheath) :: points(size(hours))
  type(diurnal_boundary) :: wall
  integer(i32) :: status
  integer :: j
  character(256) :: message

  wind = diurnal_input(8.7e6_dp, 12.0_dp, 468.e3_dp, 1.58822518786716e13_dp)
  wind%rarefaction_kappa = 4.5_dp
  wind%rarefaction_secondaries%peak_yield = 1.2_dp
  call solve_diurnal_cycle(wind, hours, points, status, message, with_profile=.true.)
  if (status /= SHEATH_OK) error stop message
  do j = 1, size(hours)
    associate (p => points(j))
      wall = p%selected()
      print '(i2,2x,a11,2x,a,2x,f8.3,a)', nint(hours(j)), p%model, p%branch, wall%wall_potential_v, ' V'
      if (p%exterior_status /= SHEATH_OK) error stop 'Exterior unavailable'
      print '(a,es12.4,a,i0,a)', '    Wall electron density ', p%profile%electron_density_m3(1), &
          ' m^-3, ', size(p%exterior_speed_mps), ' exterior knots'
    end associate
  end do
end program diurnal_cycle
