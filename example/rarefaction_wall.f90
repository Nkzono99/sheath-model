! SPDX-License-Identifier: MIT
!> Rarefaction model on the Moon near and past the terminator: the floating wall, the sheath edge and the
!! head of the ion rarefaction wave at a low sun (with photoelectrons), at the terminator and on the night
!! side, then the sheath above the night-side wall and the same wall held 20 V above its floating potential.
program rarefaction_wall
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  real(dp), parameter :: elevation_deg(4) = [2.0_dp, 0.0_dp, -10.0_dp, -30.0_dp]
  type(rarefaction_input) :: wind
  type(rarefaction_sheath) :: sheath, held
  type(rarefaction_profile) :: profile
  type(emission_source) :: photoelectrons
  real(dp) :: sine
  integer(i32) :: status
  integer :: i
  character(len=512) :: message

  ! Solar wind above the surface: 8.7 cm^-3 of 12 eV electrons without normal drift, cold protons at 468 km/s.
  wind%electrons = [maxwellian_electrons(8.7e6_dp, 12.0_dp)]
  photoelectrons = maxwellian_emission(1.0_dp, 2.2_dp)

  print '(a)', ' elevation  Mach   wall [V]   edge [V]  edge n/n0  ion flux [m^-2 s^-1]  wave head [km/s]'
  do i = 1, size(elevation_deg)
    sine = sin(elevation_deg(i)*pi/180)
    wind%ion_speed_mps = 468e3_dp*sine          ! normal speed toward the wall; negative past the terminator
    if (sine > 0) then                          ! 2.2 eV photoelectrons, 64 cm^-3 at normal incidence
      wind%emission = photoelectrons%with_outward_flux(64e6_dp*sine*sqrt(2*qe*2.2_dp/me)/(2*sqrt(pi)), me)
    else
      wind%emission = emission_source()
    end if
    call solve_rarefaction_sheath(wind, sheath, status, message)
    if (status /= SHEATH_OK) error stop trim(message)
    print '(f8.1,f8.3,2f11.3,f11.5,es16.4,f18.2)', elevation_deg(i), sheath%normal_mach, sheath%wall_potential_v, &
        sheath%edge_potential_v, sheath%edge_density_m3/8.7e6_dp, sheath%ion_flux_m2_s, &
        sheath%wave_speed_mps(size(sheath%wave_speed_mps))/1e3_dp
  end do

  ! The Debye sheath of the last wall (30 degrees past the terminator), from the wall toward the edge.
  call rarefaction_sheath_profile(wind, sheath, profile, status, message, points=5)
  if (status /= SHEATH_OK) error stop trim(message)
  print '(a,f8.1,a)', ' sheath over the night-side wall (edge Debye length ', sheath%edge_debye_length_m, ' m)'
  print '(a,5f11.1)', '   height [m]   ', profile%height_m
  print '(a,5f11.3)', '   potential [V]', profile%potential_v

  ! The same wall held 20 V above its floating potential draws a current; the edge and the wave follow.
  call solve_rarefaction_at_wall(wind, sheath%wall_potential_v + 20, held, status, message)
  if (status /= SHEATH_OK) error stop trim(message)
  print '(a,f9.3,a,f9.3,a,es11.3,a)', ' held at ', held%wall_potential_v, ' V: edge ', held%edge_potential_v, &
      ' V, current ', held%net_current_a_m2, ' A/m^2'

  ! Midnight with 12 eV kinetic temperature, kappa = 4.5 and a 3 eV secondary source.
  wind = rarefaction_input(electrons=[kappa_electrons(8.7e6_dp, 8.0_dp, 4.5_dp)], ion_speed_mps=-468.e3_dp)
  wind%secondaries = rarefaction_secondaries(peak_yield=1.2_dp)
  call solve_rarefaction_sheath(wind, sheath, status, message)
  if (status /= SHEATH_OK) error stop trim(message)
  print '(a,3f10.3)', ' midnight wall, minimum, edge [V]', sheath%wall_potential_v, sheath%minimum_potential_v, &
      sheath%edge_potential_v
  print '(a,2f10.5)', ' emitted and escaping per absorbed electron', sheath%secondary_yield, &
      sheath%escaping_flux_m2_s/sheath%electron_flux_m2_s
end program rarefaction_wall
