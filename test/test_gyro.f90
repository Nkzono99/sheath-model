! SPDX-License-Identifier: MIT
program test_gyro
  use sheath_model
  use sheath_model_constants, only: pi, qe, electron_mass
  use sheath_model_quadrature, only: gauss_legendre_unit
  implicit none
  real(dp), parameter :: wind(3) = [4.e5_dp, 0.0_dp, -4.e5_dp], field(3) = [0.0_dp, 0.0_dp, 6.e-9_dp]
  real(dp), parameter :: sigma = sqrt(qe*2.2_dp/electron_mass), flux = 1.e12_dp
  real(dp) :: v(4), r(3), x(90), w(90), speed(90), fraction, integral
  integer(i32) :: status
  integer :: polarity
  type(emission_source) :: source
  type(gyro_escape) :: escape
  type(magnetic_connection) :: line
  type(spherical_response) :: s
  character(len=256) :: message
  source = maxwellian_emission(flux*sqrt(2*pi)/sigma, 2.2_dp)
  v = [0.0_dp, 1.e5_dp, 6.e5_dp, 1.2e6_dp]
  r = [0.0_dp, 0.0_dp, 1.1_dp]
  call trace_magnetic_connection(r, wind, field, 1.0_dp, line, status, message)
  call ok()
  call maxwellian_gyro_escape(line, source, v, escape, status, message, potential_drop_v=0.7_dp)
  call ok()
  if (abs(escape%outward_flux_m2_s/flux - exp(-0.7_dp/2.2_dp)) > 1.e-12_dp) error stop 'parallel escape'
  if (abs(escape%magnetic_return_flux_m2_s/flux) > 1.e-12_dp) error stop 'parallel return'
  if (any(abs(escape%outward_vdf_s_m4 - (escape%outward_flux_m2_s/sigma**2)*exp(-0.5_dp*(v/sigma)**2)) &
      > 1.e-12_dp)) error stop 'parallel phase density'
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message, gyro_emission=.true.)
  call ok()
  if (abs(s%potential_v + 0.153622765_dp) > 1.e-8_dp) error stop 'mixed origins'
  if (abs(s%edge_mismatch_fraction - 0.02159744782_dp) > 1.e-8_dp) error stop 'axial mismatch'

  ! Independent velocity grid and direct flux integral above an oblique plane.
  r = [sqrt(0.75_dp), 0.0_dp, 0.5_dp]
  call gauss_legendre_unit(size(x), x, w)
  speed = 9*sigma*x
  do polarity = -1, 1, 2
    call trace_magnetic_connection(r, [0.0_dp, 4.e5_dp, -4.e5_dp], polarity*field, 1.0_dp, line, status, message)
    call ok()
    if (line%field_polarity /= polarity) error stop 'field polarity'
    call maxwellian_gyro_escape(line, source, speed, escape, status, message, potential_drop_v=1.1_dp)
    call ok()
    integral = 9*sigma*r(3)*dot_product(w*speed, escape%outward_vdf_s_m4)
    if (abs((integral - escape%outward_flux_m2_s)/flux) > 1.e-8_dp) error stop 'velocity integration'
    fraction = merge(0.597759342139_dp, 0.369011058340_dp, polarity > 0)
    if (abs(escape%outward_flux_m2_s/flux - fraction*exp(-0.5_dp)) > 2.e-9_dp) error stop 'angle selectivity'
    if (abs((escape%outward_flux_m2_s + escape%magnetic_return_flux_m2_s + escape%barrier_return_flux_m2_s)/flux &
        - 1) > 1.e-13_dp) error stop 'gyro flux budget'
  end do

  r = [0.2_dp, 0.1_dp, 1.1_dp]
  call trace_magnetic_connection(r, wind, -field, 1.0_dp, line, status, message)
  call ok()
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message, gyro_emission=.true.)
  call ok()
  if (abs(s%potential_v + 0.0290645109_dp) > 1.e-8_dp) error stop 'oblique observer'
  if (abs(s%edge_potential_v - 0.1592895235_dp) > 1.e-8_dp) error stop 'oblique edge'
  if (abs(s%edge_mismatch_fraction - 0.06212937372_dp) > 1.e-8_dp) error stop 'oblique mismatch'
  if (abs(s%edge_outward_flux_per_density_mps - 187846.417245_dp) > 1.e-4_dp) error stop 'escape normalization'
  call linear_spherical_response(line, 3.5_dp, 2.2_dp, s, status, message, 0.0_dp, gyro_emission=.true.)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'two choices for the shape'
  call maxwellian_gyro_escape(line, source, -v, escape, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'negative speeds'
  call maxwellian_gyro_escape(line, source, v, escape, status, message, potential_drop_v=-1.0_dp)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'accelerating layer'
  print *, 'Magnetic escape and surface emission checks passed.'
contains
  subroutine ok()
    if (status /= SHEATH_OK) error stop trim(message)
  end subroutine ok
end program test_gyro
