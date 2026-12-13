! SPDX-License-Identifier: MIT
!> Weak-field spherical exterior. Synthetic inputs, one Maxwellian.
!! Compare two Gaussian shapes at the edge and the escaping shape from
!! a thermal emitter. A Debye layer giving these shapes is not guaranteed.
program spherical_exterior
  use sheath_model
  implicit none
  real(dp), parameter :: radius = 1737.4e3_dp
  real(dp), parameter :: wind(3) = [400.e3_dp, 0.0_dp, -400.e3_dp]
  real(dp), parameter :: field(3) = [0.0_dp, 0.0_dp, 6.e-9_dp]
  real(dp), parameter :: height(*) = [0.0_dp, .005_dp, 100.e3_dp/radius, .4_dp, 1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp]
  type(magnetic_connection) :: line
  type(spherical_response) :: moving, fixed, escaping
  real(dp) :: change
  integer(i32) :: status
  integer :: j
  character(len=256) :: message
  print '(a)', 'Height/R   Cutoff [km/s]  Edge [V]   Footprint [V]  Body [V]     Gyro [V]   Max change/n0'
  do j = 1, size(height)
    call trace_magnetic_connection([0.0_dp, 0.0_dp, (1 + height(j))*radius], wind, field, radius, line, status, message)
    if (status /= SHEATH_OK) error stop trim(message)
    call linear_spherical_response(line, 3.5_dp, 2.2_dp, moving, status, message)
    if (status /= SHEATH_OK) error stop trim(message)
    call linear_spherical_response(line, 3.5_dp, 2.2_dp, fixed, status, message, outward_center_mps=0.0_dp)
    if (status /= SHEATH_OK) error stop trim(message)
    call linear_spherical_response(line, 3.5_dp, 2.2_dp, escaping, status, message, gyro_emission=.true.)
    if (status /= SHEATH_OK) error stop trim(message)
    ! The cutoff is the grazing phase speed in the wind frame.
    ! Check the present footprint and all sampled origins.
    change = max(moving%edge_mismatch_fraction, fixed%edge_mismatch_fraction, escaping%edge_mismatch_fraction, &
        maxval(moving%source_mismatch_fraction), maxval(fixed%source_mismatch_fraction), maxval(escaping%source_mismatch_fraction))
    print '(f9.6,1x,f12.3,1x,f11.6,1x,f13.6,2(1x,f12.6),1x,f14.6)', height(j), moving%minimum_phase_speed_mps*1.e-3_dp, &
        moving%edge_potential_v, moving%potential_v, fixed%potential_v, escaping%potential_v, change
  end do
end program spherical_exterior
