! SPDX-License-Identifier: MIT
program test_kinetic_wake
  use sheath_model
  use sheath_model_constants, only: qe, eps0
  implicit none
  type(field_line_input) :: w
  type(kinetic_line_options) :: o
  type(kinetic_line_result) :: r
  type(wake_ion_fan_result) :: fans
  integer(i32) :: status
  integer :: i
  character(256) :: message
  real(dp) :: f(101), a(100), b(100), phi(100), ne(100), ratio, residual(98)
  w = field_line_input(1.e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp)
  f = [(0.02_dp*i, i=0, 100)]
  call wake_ion_fans(w, 3._dp, f(2:) - .01_dp, 0._dp, fans, status, message)
  if (status /= SHEATH_OK) error stop 'cold fans'
  a = fans%plus_density_m3
  b = fans%minus_density_m3
  if (any(b > a)) error stop 'fan orientation'
  call solve_wake_response(w, f, a + b, .true., 0._dp, 0._dp, phi, ne, status, message)
  if (status /= SHEATH_OK .or. phi(1) >= 0) error stop 'wake potential'
  ratio = eps0/(qe*(w%radius_m*.02_dp)**2)
  residual = ratio*(phi(3:) + phi(:98) - 2*phi(2:99)) - ne(2:99) + a(2:99) + b(2:99)
  if (maxval(abs(residual)) > 1.e-8_dp*w%density_m3) error stop 'Gauss'
  if (maxval(abs(ne/w%density_m3 - exp(phi/w%electron_temperature_ev))) > 1.e-10_dp) error stop 'Boltzmann'
  o%half_bins = 32
  o%first_height_r = .025_dp
  o%growth = 1.12_dp
  o%extent_r = 26
  w%radius_m = 1737.4e3_dp
  w%zenith_photo_flux_m2_s = 1.58822518786716e13_dp
  call solve_kinetic_line(w, [-1._dp, 0._dp, 1._dp, 2._dp, 4._dp], r, status, message, o)
  if (status /= SHEATH_OK) then
    print *, message
    error stop 'line'
  end if
  if (max(r%max_inventory_error, r%max_gauss_error, r%max_current_error) > 1.e-9_dp) error stop 'conservation'
  if (any(r%opposite_density_m3(:, :3) /= 0) .or. r%opposite_density_m3(1, 5) <= 0) error stop 'opening'
  if (any(r%opposite_density_m3 > r%ion_density_m3 + 1.e-7_dp)) error stop 'tag'
  if (.not. r%surface(2)%resolved .or. r%surface(3)%present) error stop 'contact'
  if (maxval(abs(sum(r%wind_bins_m3 + r%photo_bins_m3, dim=1) - r%electron_density_m3)) > 1.e-6_dp) error stop 'spectrum'
  if (maxval(r%photo_density_m3(:, 2)) <= 0) error stop 'emission'
  if (any(r%trapped_electron_m3(:, 4:) > r%electron_density_m3(:, 4:) + 1.e-7_dp)) error stop 'bound fraction'
end program
