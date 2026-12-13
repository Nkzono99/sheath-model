! SPDX-License-Identifier: MIT
!> Prescribed neutral dipole layer. At unit amplitude of each real
!! harmonic, compare voltages to infinity and across the layer itself.
program exterior_charge
  use sheath_model, only: dp, i32, SHEATH_OK, mode_field, planar_charge_mode, spherical_charge_mode
  implicit none
  real(dp), parameter :: sigma = 8.8541878128e-12_dp, radius = 1737.4e3_dp
  real(dp), parameter :: z(*) = [0._dp, 1._dp, 100._dp, 10000._dp], q(*) = [sigma, -sigma, 0._dp, 0._dp]
  integer(i32), parameter :: degree(*) = [0, 1, 3411]
  type(mode_field) :: result
  integer(i32) :: status
  character(len=128) :: message
  character(len=12) :: label
  integer :: i

  print '(a)', 'Mode             Wall [V]      1 m [V]    100 m [V]     10 km [V]    Drop [V]'
  call planar_charge_mode(0._dp, 3._dp, z, q, result, status, message)
  call show('Uniform')
  call planar_charge_mode(2*acos(-1._dp)/3200, 3._dp, z, q, result, status, message)
  call show('Wave 3.2 km')
  do i = 1, size(degree)
    call spherical_charge_mode(radius, degree(i), 3._dp, z, q, result, status, message)
    write (label, '("Degree ",i0)') degree(i)
    call show(label)
  end do

contains

  subroutine show(name)
    character(len=*), intent(in) :: name
    character(len=12) :: title
    real(dp) :: v(size(z))
    if (status /= SHEATH_OK) error stop trim(message)
    title = name
    v = result%potential_v
    where (abs(v) < .5e-6_dp) v = 0
    print '(a,4f13.6,f12.6)', title, v, v(1) - v(2)
  end subroutine show
end program exterior_charge
