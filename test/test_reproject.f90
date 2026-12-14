! SPDX-License-Identifier: MIT
program test_reproject
  use sheath_model
  implicit none
  type(fixed_reservoir_input) :: wind
  type(crossflow_sheath) :: disk, sphere, direct, back
  type(crossflow_profile) :: actual, reference
  integer(i32) :: status
  character(256) :: message
  real(dp), parameter :: radius = 2.e6_dp, flow = 2.8e5_dp, mu = .45_dp
  real(dp), parameter :: z(*) = [0._dp, 3._dp, 100._dp, 1.e4_dp, 1.e6_dp]

  call disk%reproject(sphere, status, message, radius, flow, mu)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'reprojection needs a solution'

  wind%ion_density_m3 = 20.e6_dp
  wind%ion_entry_speed_mps = 400.e3_dp
  wind%ion_temperature_ev = 10
  wind%electrons = [maxwellian_electrons(20.e6_dp, 7._dp, 400.e3_dp)]
  wind%emission = maxwellian_emission(1._dp, 2.2_dp)
  wind%emission = wind%emission%with_outward_flux(36.e-6_dp/1.602176634e-19_dp, wind%electron_mass_kg)
  call solve_crossflow_disk(wind, disk, status, message, exterior='nonlinear')
  if (status /= SHEATH_OK) error stop 'initial disk'
  call disk%reproject(sphere, status, message, radius, flow, mu)
  if (status /= SHEATH_OK) error stop 'disk to sphere'
  call solve_crossflow_sphere(wind, direct, status, message, radius, flow, mu, 'nonlinear')
  if (status /= SHEATH_OK) error stop 'direct sphere'
  if (any(sphere%mode_reach_m /= direct%mode_reach_m)) error stop 'sphere reaches'
  if (sphere%potential_integral_vm /= direct%potential_integral_vm) error stop 'sphere integral'
  if (any(sphere%field_bounds_v_m /= direct%field_bounds_v_m)) error stop 'sphere bounds'
  call sphere%profile_at(z, actual, status, message)
  if (status /= SHEATH_OK) error stop 'sphere profile'
  call direct%profile_at(z, reference, status, message)
  if (status /= SHEATH_OK) error stop 'direct profile'
  if (any(actual%potential_v /= reference%potential_v)) error stop 'sphere voltages'

  call sphere%reproject(back, status, message, disk%radius_m, disk%transverse_speed_mps)
  if (status /= SHEATH_OK .or. back%solar_cosine /= 0) error stop 'sphere to disk'
  if (any(back%mode_reach_m /= disk%mode_reach_m)) error stop 'disk reaches'
  call sphere%reproject(back, status, message, radius, flow, 0._dp)
  if (status /= SHEATH_INVALID_ARGUMENT .or. allocated(back%mode_reach_m)) error stop 'invalid cap'
  if (sphere%solar_cosine /= mu .or. disk%solar_cosine /= 0) error stop 'original geometries'
end program test_reproject
