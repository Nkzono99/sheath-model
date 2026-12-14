! SPDX-License-Identifier: MIT
!> Cross-flow model in a cold wind: the layer falls from the wall to the edge (Type B) and the
!! exterior returns the slowest emitted electrons. Prints the layer, the similarity profile of the
!! exterior from the edge to the wind, and the potential over the sunlit lunar sphere.
program steady_cold_wind
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp
  type(fixed_reservoir_input) :: wind
  type(crossflow_exterior) :: exterior
  type(crossflow_sheath) :: sheath
  type(crossflow_profile) :: profile
  real(dp) :: thermal_speed
  integer(i32) :: status
  integer :: k
  character(len=512) :: message

  ! Neutral, current-free wind: 3.5 eV electrons drifting at the ion speed, 10 eV ions.
  wind%electrons = [maxwellian_electrons(20e6_dp, 3.5_dp, 400e3_dp)]
  wind%ion_density_m3 = 20e6_dp
  wind%ion_entry_speed_mps = 400e3_dp
  wind%ion_temperature_ev = 10.0_dp
  ! 36 uA/m^2 of 2.2 eV half-Maxwellian emission.
  wind%emission = maxwellian_emission(1.0_dp, 2.2_dp)
  wind%emission = wind%emission%with_outward_flux(36e-6_dp/qe, me)

  ! The layer of the nonlinear edge condition and the exterior that follows it.
  call solve_crossflow_exterior(wind, exterior, status, message)
  if (status /= SHEATH_OK) error stop trim(message)
  print '(3a,f8.3,a,f8.3,a,f6.2,a)', 'Type ', exterior%layer%branch, ': wall ', exterior%layer%wall_potential_v, &
      ' V, edge ', exterior%layer%edge_potential_v, ' V, returned ', &
      100*exterior%layer%returned_flux_m2_s/exterior%layer%escaping_flux_m2_s, ' % of the escaping flux'
  thermal_speed = sqrt(qe*3.5_dp/me)
  print '(a,f8.4,a,f5.2,a)', 'lowest exterior potential ', exterior%minimum_potential_v, ' V at ', &
      exterior%minimum_speed_mps/thermal_speed, ' thermal speeds (height over elapsed time)'
  print '(a,es9.2,a,f6.3,a,es9.2)', 'density error ', exterior%density_error, ', pressure error ', &
      1e3_dp*exterior%pressure_error_v, ' mV, edge mismatch ', exterior%edge_mismatch
  print '(a)', 'height/time [thermal speeds], potential [V]:'
  do k = 1, size(exterior%speed_mps), 4
    print '(f8.3,f11.5)', exterior%speed_mps(k)/thermal_speed, exterior%potential_v(k)
  end do

  ! The same layer and exterior over the sunlit lunar sphere (the linear exterior has no layer in this wind).
  call solve_crossflow_sphere(wind, sheath, status, message, exterior='nonlinear')
  if (status /= SHEATH_OK) error stop trim(message)
  call sheath%profile_at([0.0_dp, 100.0_dp, 1e5_dp, 1e6_dp, 1e7_dp, 1e8_dp], profile, status, message)
  if (status /= SHEATH_OK) error stop trim(message)
  print '(a,6f9.4)', 'potential [V] at 0 m, 100 m, 100 km, 10^3 km, 10^4 km, 10^5 km:', profile%potential_v
end program steady_cold_wind
