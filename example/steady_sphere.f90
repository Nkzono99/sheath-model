! SPDX-License-Identifier: MIT
!> Cross-flow model over the sunlit lunar sphere with the default geometry: the inner layer
!! (wall, valley, edge) and the composite potential from the wall to the undisturbed solar wind.
program steady_sphere
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp
  type(fixed_reservoir_input) :: wind
  type(crossflow_sheath) :: sheath
  type(crossflow_profile) :: profile
  integer(i32) :: status
  character(len=512) :: message

  ! Neutral, current-free wind: 12 eV electrons drifting at the ion speed, 10 eV ions.
  wind%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, 400e3_dp)]
  wind%ion_density_m3 = 20e6_dp
  wind%ion_entry_speed_mps = 400e3_dp
  wind%ion_temperature_ev = 10.0_dp
  ! 36 uA/m^2 of 2.2 eV half-Maxwellian emission (set the outward flux on the Maxwellian shape).
  wind%emission = maxwellian_emission(1.0_dp, 2.2_dp)
  wind%emission = wind%emission%with_outward_flux(36e-6_dp/qe, me)

  ! Lunar radius, 330.9 km/s transverse drift and the Sun 45 degrees from the zenith unless given.
  call solve_crossflow_sphere(wind, sheath, status, message)
  if (status /= SHEATH_OK) error stop trim(message)
  print '(a,f8.3,a,f8.3,a,f6.2,a,f8.3,a)', 'wall ', sheath%layer%wall_potential_v, ' V, valley ', &
      sheath%layer%minimum_potential_v, ' V at ', sheath%layer%minimum_height_m, ' m, edge ', &
      sheath%layer%edge_potential_v, ' V'

  call sheath%profile_at([0.0_dp, sheath%layer%minimum_height_m, 100.0_dp, 1e5_dp, 1e7_dp], profile, status, message)
  if (status /= SHEATH_OK) error stop trim(message)
  print '(a,5f9.3)', 'potential [V] at 0 m, valley, 100 m, 100 km, 10^4 km:', profile%potential_v
end program steady_sphere
