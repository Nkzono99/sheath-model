! SPDX-License-Identifier: MIT
program test_rarefaction_night
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  use sheath_model
  use sheath_model_constants, only: pi, qe, eps0, electron_mass
  implicit none
  type(rarefaction_input) :: wind
  type(rarefaction_sheath) :: s, bare, other
  type(rarefaction_profile) :: p
  type(emission_source) :: source
  integer(i32) :: status
  character(len=256) :: message
  real(dp), parameter :: density = 8.7e6_dp, speed = 468.e3_dp
  ! Kappa 4.5 with the kinetic temperature 12 eV: the core temperature is 12 (kappa - 3/2) / kappa.
  real(dp), parameter :: kappa = 4.5_dp, core = 8.0_dp
  real(dp) :: charge, change, gradient, barrier
  integer :: i

  ! Kappa electrons without emission, against an independent quadrature of the same model (terminator,
  ! 30 degrees past it and the midnight point): the tail deepens the wave and the wall.
  wind = night(0.0_dp, 0.0_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  call near(s%wall_potential_v, -73.075802_dp, 2.e-5_dp, 'kappa wall at the terminator')
  call near(s%edge_potential_v, -10.953569_dp, 2.e-5_dp, 'kappa edge at the terminator')
  call near(s%edge_density_m3/density, 0.3442102_dp, 1.e-6_dp, 'kappa edge density at the terminator')
  if (s%minimum_potential_v /= s%wall_potential_v .or. s%secondary_yield /= 0 .or. s%escaping_flux_m2_s /= 0) &
      error stop 'wall without emission'
  wind = night(30.0_dp, 0.0_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  call near(s%wall_potential_v, -398.556857_dp, 1.e-4_dp, 'kappa wall at 30 degrees')
  call near(s%edge_potential_v, -151.062531_dp, 1.e-4_dp, 'kappa edge at 30 degrees')
  wind = night(90.0_dp, 0.0_dp)
  call solve_rarefaction_sheath(wind, bare, status, message)
  call ok()
  call near(bare%wall_potential_v, -940.513454_dp, 2.e-4_dp, 'kappa wall at midnight')
  call near(bare%edge_potential_v, -384.357141_dp, 2.e-4_dp, 'kappa edge at midnight')
  call near(bare%edge_density_m3/density, 5.348118e-5_dp, 1.e-9_dp, 'kappa edge density at midnight')
  if (abs(bare%net_current_a_m2) > 1.e-10_dp*qe*bare%ion_flux_m2_s) error stop 'kappa floating current'

  ! The sheath of the kappa wall obeys the Poisson equation.
  call rarefaction_sheath_profile(wind, bare, p, status, message, points=4001, closest=1.e-2_dp)
  call ok()
  do i = 400, 3600, 400
    gradient = (p%potential_v(i + 1) - p%potential_v(i - 1))/(p%height_m(i + 1) - p%height_m(i - 1))
    if (abs(gradient/(-p%electric_field_v_m(i)) - 1) > 2.e-3_dp) error stop 'field of the kappa profile'
    charge = qe*(p%ion_density_m3(i) - p%electron_density_m3(i))
    change = (p%electric_field_v_m(i + 1)**2 - p%electric_field_v_m(i - 1)**2)/(p%potential_v(i + 1) - p%potential_v(i - 1))
    if (charge <= 0 .or. abs(change/(-2*charge/eps0) - 1) > 2.e-3_dp) error stop 'Poisson equation with kappa electrons'
  end do

  ! Secondaries below the limit: the wall stays the lowest potential and every secondary escapes.
  wind = night(30.0_dp, 1.0_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  call near(s%wall_potential_v, -250.035777_dp, 1.e-4_dp, 'wall with secondaries')
  call near(s%edge_potential_v, -151.445621_dp, 1.e-4_dp, 'edge with secondaries')
  call near(s%secondary_yield, 0.767901_dp, 2.e-6_dp, 'mean yield')
  if (s%minimum_potential_v /= s%wall_potential_v) error stop 'monotone wall with secondaries'
  if (abs(s%emitted_flux_m2_s/(s%secondary_yield*s%electron_flux_m2_s) - 1) > 1.e-12_dp) error stop 'secondary flux'
  if (s%escaping_flux_m2_s /= s%emitted_flux_m2_s) error stop 'escaping secondaries'
  if (abs(s%electron_flux_m2_s/(s%ion_flux_m2_s + s%escaping_flux_m2_s) - 1) > 1.e-10_dp) error stop 'balance with secondaries'
  if (.not. s%wall_field_v_m < 0) error stop 'field at a monotone wall'
  call rarefaction_sheath_profile(wind, s, p, status, message, points=4001, closest=1.e-2_dp)
  call ok()
  do i = 400, 3600, 400
    charge = qe*(p%ion_density_m3(i) - p%electron_density_m3(i))
    change = (p%electric_field_v_m(i + 1)**2 - p%electric_field_v_m(i - 1)**2)/(p%potential_v(i + 1) - p%potential_v(i - 1))
    if (abs(change/(-2*charge/eps0) - 1) > 2.e-3_dp) error stop 'Poisson equation with secondaries'
  end do

  ! A wall held at the floating potential draws no current, and one held above it collects electrons.
  call solve_rarefaction_at_wall(wind, s%wall_potential_v, other, status, message)
  call ok()
  if (abs(other%net_current_a_m2) > 1.e-9_dp*qe*other%ion_flux_m2_s) error stop 'held at the floating potential'
  call near(other%secondary_yield, s%secondary_yield, 1.e-12_dp, 'yield of the held wall')

  ! At midnight the same surface emits more than a monotone sheath carries: a potential minimum with no
  ! field forms in front of the wall. Values of an independent solution of the two conditions.
  wind = night(90.0_dp, 1.2_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  call near(s%minimum_potential_v, -488.81285_dp, 2.e-3_dp, 'potential minimum at midnight')
  call near(s%wall_potential_v, -488.45675_dp, 2.e-3_dp, 'limited wall at midnight')
  call near(s%escaping_flux_m2_s/s%electron_flux_m2_s, 0.88402326_dp, 2.e-6_dp, 'escaping share at midnight')
  call near(s%edge_potential_v, -391.436_dp, 2.e-2_dp, 'edge above the minimum')
  barrier = s%wall_potential_v - s%minimum_potential_v
  if (.not. (barrier > 0 .and. s%wall_potential_v < s%edge_potential_v)) error stop 'order of the limited state'
  if (abs(s%escaping_flux_m2_s/(s%emitted_flux_m2_s*exp(-barrier/3.0_dp)) - 1) > 1.e-10_dp) error stop 'returned secondaries'
  if (abs(s%net_current_a_m2) > 1.e-9_dp*qe*s%ion_flux_m2_s) error stop 'limited floating current'
  if (.not. s%wall_field_v_m > 0) error stop 'field at a limited wall'
  if (.not. (bare%wall_potential_v < s%wall_potential_v)) error stop 'secondaries raise the wall'
  call rarefaction_sheath_profile(wind, s, p, status, message, points=2001, closest=1.e-2_dp)
  call ok()
  if (p%potential_v(1) /= s%minimum_potential_v .or. p%height_m(1) /= 0) error stop 'profile from the minimum'
  if (abs(p%electric_field_v_m(1)) > 1.e-3_dp*abs(p%electric_field_v_m(200))) error stop 'field at the minimum'
  do i = 200, 1800, 200
    charge = qe*(p%ion_density_m3(i) - p%electron_density_m3(i))
    change = (p%electric_field_v_m(i + 1)**2 - p%electric_field_v_m(i - 1)**2)/(p%potential_v(i + 1) - p%potential_v(i - 1))
    if (abs(change/(-2*charge/eps0) - 1) > 2.e-3_dp) error stop 'Poisson equation above the minimum'
  end do

  ! Above the limit the minimum does not depend on the yield: a larger yield only raises the barrier.
  wind = night(90.0_dp, 3.0_dp)
  call solve_rarefaction_sheath(wind, other, status, message)
  call ok()
  call near(other%minimum_potential_v, s%minimum_potential_v, 2.e-3_dp, 'minimum at a larger yield')
  call near(other%wall_potential_v, -485.6952_dp, 5.e-3_dp, 'limited wall at a larger yield')
  if (.not. other%wall_potential_v > s%wall_potential_v) error stop 'barrier at a larger yield'

  ! Maxwellian electrons at the terminator: the mean yield does not depend on the wall potential. A yield
  ! just below the limit leaves the wall the lowest potential, and a larger one reaches the limit.
  wind = rarefaction_input(electrons=[maxwellian_electrons(density, 12.0_dp)])
  wind%secondaries%peak_yield = 3.0_dp
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  call near(s%wall_potential_v, -24.37829156_dp, 1.e-6_dp, 'Maxwellian wall with secondaries')
  call near(s%edge_potential_v, -12.04747586_dp, 1.e-6_dp, 'Maxwellian edge with secondaries')
  call near(s%secondary_yield, 0.83603260_dp, 1.e-7_dp, 'Maxwellian mean yield')
  if (s%minimum_potential_v /= s%wall_potential_v) error stop 'Maxwellian wall below the limit'
  ! With a Maxwellian wind the sheath below the edge does not depend on the ion speed: far past the
  ! terminator the sonic point lies close to the wall, where the sound speed changes fast.
  wind%ion_speed_mps = -speed*sin(75*pi/180)
  call solve_rarefaction_sheath(wind, other, status, message)
  call ok()
  call near(other%wall_potential_v, -184.371588_dp, 1.e-5_dp, 'Maxwellian wall far past the terminator')
  call near(other%wall_potential_v - other%edge_potential_v, s%wall_potential_v - s%edge_potential_v, 1.e-6_dp, &
      'Maxwellian drop far past the terminator')
  if (other%minimum_potential_v /= other%wall_potential_v) error stop 'Maxwellian wall far past the terminator'
  wind%ion_speed_mps = 0.0_dp
  wind%secondaries%peak_yield = 4.0_dp
  call solve_rarefaction_sheath(wind, other, status, message)
  call ok()
  call near(other%minimum_potential_v, -17.894717_dp, 2.e-3_dp, 'Maxwellian potential minimum')
  call near(other%escaping_flux_m2_s/other%electron_flux_m2_s, 0.9029200_dp, 2.e-5_dp, 'Maxwellian escaping share')
  call near(other%wall_potential_v - other%minimum_potential_v, 0.707427_dp, 1.e-4_dp, 'Maxwellian barrier')
  call near(other%secondary_yield, 1.1430358_dp, 1.e-6_dp, 'Maxwellian yield at the limit')
  ! The same wall asked for a monotone potential only.
  call solve_rarefaction_sheath(wind, s, status, message, monotone=.true.)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. index(message, 'potential minimum') == 0) error stop 'monotone only'
  ! A floating potential far below the temperature, where the absorbed flux underflows, keeps its yield.
  wind%secondaries%peak_yield = 1.2_dp
  call solve_rarefaction_at_wall(wind, -3.e4_dp, s, status, message)
  call ok()
  call near(s%secondary_yield, 0.3344130391845603_dp, 1.e-9_dp, 'yield of an underflowing flux')

  ! Near the Maxwellian limit the incident energies occupy a narrow range of E/(s + E).
  ! Reference from direct integration over energy at 12 eV kinetic temperature and a -40 V wall.
  wind = rarefaction_input(electrons=[kappa_electrons(density, 11.982_dp, 1000.0_dp)], ion_speed_mps=1.6e5_dp)
  wind%secondaries%peak_yield = 1.2_dp
  call solve_rarefaction_at_wall(wind, -40.0_dp, s, status, message)
  call ok()
  call near(s%secondary_yield, 0.3352638843703273_dp, 1.e-10_dp, 'yield near the Maxwellian limit')

  ! Photoelectrons at a high sun, which outrun the ions: the same limit with the emission of the input.
  wind = rarefaction_input(electrons=[maxwellian_electrons(density, 12.0_dp)], ion_speed_mps=1.6e5_dp)
  source = maxwellian_emission(1.0_dp, 2.2_dp)
  wind%emission = source%with_outward_flux(5.4e12_dp, electron_mass)
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  barrier = s%wall_potential_v - s%minimum_potential_v
  ! The ions are supersonic, so the edge is the plasma itself; the wall ends near the plasma potential.
  if (.not. (barrier > 0 .and. s%minimum_potential_v < s%edge_potential_v)) error stop 'photoemission limited state'
  call near(s%emitted_flux_m2_s, 5.4e12_dp, 1.e-3_dp, 'emitted photoelectrons')
  if (abs(s%escaping_flux_m2_s/(5.4e12_dp*exp(-barrier/2.2_dp)) - 1) > 1.e-10_dp) error stop 'returned photoelectrons'
  if (abs(s%net_current_a_m2) > 1.e-9_dp*qe*s%ion_flux_m2_s) error stop 'photoemission floating current'

  ! Binned photoelectrons in a twilight rarefaction wave (normal Mach < 1, Type A valley):
  ! agree with the smooth Maxwellian and obey Poisson's equation across both the return layer and the outer sheath.
  block
    real(dp) :: edges(146), bin_flux(145), total_flux
    integer :: k
    edges(1) = 0.0_dp
    do k = 1, 145
      edges(k + 1) = 1.e-3_dp*(2.e5_dp)**(real(k - 1, dp)/144.0_dp)
    end do
    total_flux = (4.5e-6_dp/qe)*sin(2.5_dp*pi/180.0_dp)
    bin_flux = total_flux*(exp(-edges(:145)/2.2_dp) - exp(-edges(2:)/2.2_dp))
    wind = rarefaction_input(electrons=[maxwellian_electrons(5.e6_dp, 10.0_dp)], &
        ion_speed_mps=400.e3_dp*sin(2.5_dp*pi/180.0_dp), ion_temperature_ev=10.0_dp)
    source = maxwellian_emission(1.0_dp, 2.2_dp)
    wind%emission = source%with_outward_flux(total_flux, electron_mass)
    call solve_rarefaction_sheath(wind, other, status, message)
    call ok()
    wind%emission = binned_emission(edges, bin_flux)
    call solve_rarefaction_sheath(wind, s, status, message)
    call ok()
    barrier = s%wall_potential_v - s%minimum_potential_v
    if (.not. (s%normal_mach < 1.0_dp .and. barrier > 0.0_dp)) error stop 'twilight binned limited state'
    call near(s%minimum_potential_v, other%minimum_potential_v, 2.e-3_dp, 'binned twilight minimum')
    call near(s%wall_potential_v, other%wall_potential_v, 3.e-3_dp, 'binned twilight wall')
    call near(s%wall_field_v_m, other%wall_field_v_m, 1.e-3_dp*abs(other%wall_field_v_m), 'binned twilight wall field')
    if (abs(s%net_current_a_m2) > 1.e-9_dp*qe*s%ion_flux_m2_s) error stop 'binned twilight floating current'
    call rarefaction_sheath_profile(wind, s, p, status, message, points=1201, closest=1.e-2_dp, wall_points=400)
    call ok()
    if (size(p%height_m) /= 1601 .or. p%height_m(1) /= 0.0_dp) error stop 'binned inner+outer profile size'
    if (abs(p%potential_v(1) - s%wall_potential_v) > 1.e-12_dp) error stop 'binned profile starts at wall'
    if (abs(p%potential_v(401) - s%minimum_potential_v) > 1.e-12_dp) error stop 'binned profile reaches minimum'
    do i = 50, 350, 75
      charge = qe*(p%ion_density_m3(i) - p%electron_density_m3(i))
      change = (p%electric_field_v_m(i + 1)**2 - p%electric_field_v_m(i - 1)**2)/(p%potential_v(i + 1) - p%potential_v(i - 1))
      if (abs(change/(-2*charge/eps0) - 1) > 1.e-2_dp) error stop 'Poisson equation inside binned return layer'
    end do
    do i = 600, 1400, 200
      charge = qe*(p%ion_density_m3(i) - p%electron_density_m3(i))
      change = (p%electric_field_v_m(i + 1)**2 - p%electric_field_v_m(i - 1)**2)/(p%potential_v(i + 1) - p%potential_v(i - 1))
      if (abs(change/(-2*charge/eps0) - 1) > 3.e-3_dp) error stop 'Poisson equation above binned minimum'
    end do
  end block

  ! Inputs outside the model.
  wind = rarefaction_input(electrons=[kappa_electrons(density, 12.0_dp, 1.4_dp)])
  call solve_rarefaction_sheath(wind, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'kappa without a temperature'
  wind = night(30.0_dp, -1.0_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT .or. .not. ieee_is_nan(s%minimum_potential_v)) error stop 'negative yield'
  wind = night(30.0_dp, 1.0_dp)
  wind%secondaries%temperature_ev = 0.0_dp
  call solve_rarefaction_sheath(wind, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'secondary temperature'
  print '(a)', ' Kappa electrons, secondaries and the space-charge-limited wall checks passed.'

contains

  ! Kappa wind on the night side, past degrees beyond the terminator, with the given peak yield.
  function night(past, peak) result(input)
    real(dp), intent(in) :: past, peak
    type(rarefaction_input) :: input
    input = rarefaction_input(electrons=[kappa_electrons(density, core, kappa)], ion_speed_mps=-speed*sin(past*pi/180))
    input%secondaries%peak_yield = peak
  end function night

  subroutine ok()
    if (status /= SHEATH_OK) then
      print '(a)', trim(message)
      error stop 'rarefaction status'
    end if
  end subroutine ok

  subroutine near(value, reference, tolerance, label)
    real(dp), intent(in) :: value, reference, tolerance
    character(len=*), intent(in) :: label
    print '(1x, a, 2es24.15)', label, value, reference
    if (.not. abs(value - reference) <= tolerance) error stop 'difference from the reference'
  end subroutine near

end program test_rarefaction_night
