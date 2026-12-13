! SPDX-License-Identifier: MIT
program test_modes
  use sheath_model, only: dp, i32, SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION, &
      mode_field, planar_charge_mode, spherical_charge_mode
  use sheath_model_constants, only: eps0
  implicit none
  type(mode_field) :: f, g
  real(dp), parameter :: er = 3.75_dp, r = 1.9_dp, k = .7_dp
  real(dp), parameter :: z(7) = [0._dp, .01_dp, .5_dp, 1.75_dp, 1.88_dp, 3._dp, 4._dp]
  real(dp), parameter :: q(7) = [.36_dp, .17_dp, 0._dp, -.55_dp, .062_dp, -.15_dp, 0._dp]
  real(dp) :: a, b, image, phi, field, high, low, weight
  integer(i32) :: status, degree
  character(len=160) :: message
  integer :: i, j

  ! Mean planar field and the incompatibility of a net free charge.
  call planar_charge_mode(0._dp, er, [0._dp, 1.5_dp, 3._dp], [3, -4, 1]*eps0, f, status, message)
  if (status /= SHEATH_OK) error stop 'planar capacitor'
  call check(f%potential_v, [3._dp, -1.5_dp, 0._dp])
  call check(f%normal_field_v_m, real([3, -1, 0], dp))
  call planar_charge_mode(0._dp, er, [0._dp], [eps0], f, status, message)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION) error stop 'charged infinite plane'
  call spherical_charge_mode(r, 0_i32, er, [0._dp], [eps0], f, status, message)
  if (status /= SHEATH_OK) error stop 'charged sphere'
  call check(f%potential_v, [r])
  call check(f%normal_field_v_m, [1._dp])

  ! Direct Green function with its polarization image.
  call planar_charge_mode(k, er, z, q*eps0, f, status, message)
  if (status /= SHEATH_OK) error stop 'planar mode'
  do i = 1, size(z)
    phi = 0
    field = 0
    do j = 1, size(z)
      a = exp(-k*abs(z(i) - z(j)))
      b = (1 - er)/(1 + er)*exp(-k*(z(i) + z(j)))
      phi = phi + q(j)*(a + b)/(2*k)
      field = field + q(j)*(merge(a, -a, i >= j) + b)/2
    end do
    call check([f%potential_v(i), f%normal_field_v_m(i)], [phi, field])
  end do
  call check(f%exterior_charge_c_m2/eps0, k*f%potential_v - f%normal_field_v_m)
  do degree = 0, 8
    call spherical_charge_mode(r, degree, er, z, q*eps0, g, status, message)
    if (status /= SHEATH_OK) error stop 'spherical mode'
    image = degree*(1 - er)/(1 + degree*(1 + er))
    do i = 1, size(z)
      phi = 0
      field = 0
      do j = 1, size(z)
        high = r + max(z(i), z(j))
        low = r + min(z(i), z(j))
        a = (r/high)*(low/high)**degree
        b = image*(r*r/(high*low))**(degree + 1)
        weight = r*q(j)/(2*degree + 1)
        phi = phi + weight*(a + b)
        field = field + weight*(merge(degree + 1, -degree, i >= j)*a + (degree + 1)*b)/(r + z(i))
      end do
      call check([g%potential_v(i), g%normal_field_v_m(i)], [phi, field])
    end do
    call check(g%exterior_charge_c_m2/eps0, ((degree + 1)/(r + z))*g%potential_v - g%normal_field_v_m)
  end do

  ! A neutral pair. Do not lose the dipole by rounding exp(-k*h) to 1.
  call planar_charge_mode(1.e-19_dp, 3._dp, [0._dp, 1._dp], [eps0, -eps0], f, status, message)
  if (status /= SHEATH_OK) error stop 'long wavelength'
  call check(f%potential_v, [.25_dp, -.75_dp])
  call spherical_charge_mode(1.e19_dp, 0_i32, er, [0._dp, 1._dp], [eps0, -eps0], f, status, message)
  if (status /= SHEATH_OK) error stop 'thin layer'
  call check(f%potential_v, [1._dp, 0._dp])

  call planar_charge_mode(k, er, [1._dp], [eps0], f, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'missing surface'
  call planar_charge_mode(k, er, z, [eps0], f, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'missing charges'
  call spherical_charge_mode(r, -1_i32, er, z, q, f, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'negative degree'
  call spherical_charge_mode(r, 2_i32, 0._dp, z, q, f, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'invalid permittivity'

contains

  subroutine check(actual, expected)
    real(dp), intent(in) :: actual(:), expected(:)
    if (size(actual) /= size(expected)) error stop 'shape'
    if (.not. all(abs(actual - expected) < 5.e-14_dp)) error stop 'mode mismatch'
  end subroutine check

end program test_modes
