! SPDX-License-Identifier: MIT
! Wind SWE/MFI from 1996-07-08 as in wind_connection. Test an illustrative
! change of the perturbation potential at 1 ms above a subsolar plane.
program exterior_flight_example
  use sheath_model, only: dp, i32, planar_exterior, exterior_flight, SHEATH_OK
  implicit none
  type(planar_exterior) :: outer
  type(exterior_flight) :: r
  real(dp), parameter :: normal(3) = [1._dp, 0._dp, 0._dp]
  real(dp), parameter :: z(3) = [81.5_dp, 1000._dp, 3000._dp], times(3) = [0._dp, .001_dp, .0065_dp]
  real(dp), parameter :: b(3) = [-3.09050417_dp, 4.14390516_dp, -2.03074121_dp]*1.e-9_dp
  real(dp), parameter :: u(3) = [-410.39505005_dp, -13.78954220_dp, 2.18496704_dp]*1.e3_dp
  integer, parameter :: speeds(3) = [-1500, -500, 500]
  real(dp) :: tangent(3), phi(3, 2), v(3)
  integer(i32) :: status
  integer :: i, j
  character(len=9) :: event
  character(len=128) :: message

  tangent = b - dot_product(b, normal)*normal
  tangent = tangent/norm2(tangent)
  print '(a)', 'Drop [V]  vt [km/s]  End       Time [ms]  Max z [m]  Lateral [m]  Work [eV]  Conv [eV]'
  do j = 0, 1
    ! One column per time interval. The second may have a 1 V drop.
    phi = 0
    phi(1, 2) = real(j, dp)
    call outer%initialize(normal, u, b, z, times, phi, status, message)
    call check()
    do i = 1, size(speeds)
      v = 1.e3_dp*(500*normal + speeds(i)*tangent)
      call outer%trace_electron(v, 0._dp, r, status, message)
      call check()
      event = 'in flight'
      if (r%returned) event = 'return'
      if (r%reached_top) event = 'top'
      print '(f8.1,i11,2x,a9,f10.4,f11.3,f13.3,2f11.5)', phi(1, 2), speeds(i), event, 1.e3_dp*r%flight_time_s, &
          r%maximum_height_m, norm2(r%displacement_m(2:)), r%field_work_ev, r%convection_work_ev
    end do
  end do

contains

  subroutine check()
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop
    end if
  end subroutine check
end program exterior_flight_example
