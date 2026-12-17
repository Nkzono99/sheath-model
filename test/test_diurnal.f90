! SPDX-License-Identifier: MIT
program test_diurnal
  use sheath_model
  use sheath_model_constants, only: pi, qe, eps0, electron_mass
  implicit none
  type(diurnal_input) :: wind
  type(diurnal_sheath) :: points(5), p
  type(diurnal_boundary) :: b
  integer(i32) :: status
  real(dp) :: charge, gradient, angle
  character(256) :: message
  integer :: i

  wind = diurnal_input(8.7e6_dp, 12.0_dp, 468.e3_dp, 64.e6_dp*sqrt(qe*2.2_dp/(2*pi*electron_mass)))
  wind%rarefaction_kappa = 4.5_dp
  wind%rarefaction_secondaries%peak_yield = 1.2_dp
  call solve_diurnal_cycle(wind, [0, 6, 12, 18, 24]*1.0_dp, points, status, message)
  if (status /= SHEATH_OK) error stop message
  if (points(3)%model /= 'crossflow' .or. points(1)%model /= 'rarefaction') error stop 'day/night selection'
  if (points(2)%photo_flux_m2_s /= 0 .or. points(4)%ion_speed_mps /= 0) error stop 'terminator'
  if (points(1)%rarefaction%wall_potential_v /= points(5)%rarefaction%wall_potential_v) error stop 'periodicity'
  do i = 1, 5
    b = points(i)%selected()
    if (abs(b%net_current_a_m2()) > 1.e-7_dp*qe*b%electron_flux_m2_s) error stop 'floating current'
    if (b%wall_potential_v /= points(i)%estimate%wall_potential_v) error stop 'outside overlap'
  end do

  ! An unsorted cycle without the second midnight. Equal elevations need independent
  ! allocated results. Adjacent but distinct elevations must not share a solution.
  call solve_diurnal_cycle(wind, [21.0_dp, 0.0_dp, 3.0_dp, 3.001_dp, 21.0_dp], points, status, message, &
      latitude_deg=12.0_dp, declination_deg=3.0_dp, with_profile=.true.)
  if (status /= SHEATH_OK) error stop message
  if (points(2)%solar_elevation_deg >= points(1)%solar_elevation_deg) error stop 'sample order'
  if (points(4)%solar_elevation_deg <= points(3)%solar_elevation_deg) error stop 'distinct elevations'
  if (any(points(1)%profile%potential_v /= points(3)%profile%potential_v)) error stop 'morning and evening profiles'
  points(3)%profile%potential_v(1) = 0
  if (points(1)%profile%potential_v(1) == 0) error stop 'profile alias'
  if (any(points(1)%exterior_density_m3 /= points(5)%exterior_density_m3)) error stop 'duplicate exterior'

  call solve_diurnal_sheath(wind, -90.0_dp, p, status, message, with_profile=.true.)
  if (status /= SHEATH_OK) error stop message
  b = p%selected()
  if (abs(b%wall_potential_v + 488.456745_dp) > 1.e-5_dp) error stop 'kinetic temperature'
  if (p%exterior_status /= SHEATH_OK .or. p%exterior_speed_mps(1) /= 0) error stop 'wave'
  associate (q => p%profile)
    if (q%height_m(1) /= 0 .or. q%potential_v(1) /= b%wall_potential_v) error stop 'wall origin'
    if (any(q%height_m(2:) <= q%height_m(:size(q%height_m) - 1))) error stop 'radial ordering'
    if (abs(minval(q%potential_v) - b%minimum_potential_v) > 1.e-9_dp) error stop 'potential minimum'
    if (abs(q%electric_field_v_m(1) - b%wall_field_v_m) > 1.e-10_dp) error stop 'wall field'
    ! Gauss law in the newly resolved return layer.
    i = minloc(q%potential_v, dim=1)/2
    charge = qe*(q%ion_density_m3(i) - q%electron_density_m3(i))
    gradient = (q%electric_field_v_m(i + 1) - q%electric_field_v_m(i - 1))/(q%height_m(i + 1) - q%height_m(i - 1))
    if (charge >= 0 .or. abs(gradient*eps0/charge - 1) > 1.e-3_dp) error stop 'return-layer charge'
  end associate

  ! The linear fallback must solve its own secondary source in the overlap.
  wind%crossflow_secondaries = crossflow_secondaries(1.2_dp)
  angle = asin(sqrt(qe*12/wind%ion_mass_kg)/wind%speed_mps)*180/pi
  call solve_diurnal_sheath(wind, angle, p, status, message, with_profile=.true.)
  if (status /= SHEATH_OK) error stop message
  if (p%crossflow_status /= SHEATH_OK .or. p%rarefaction_status /= SHEATH_OK) error stop 'both candidates'
  b = p%crossflow
  if (b%emitted_flux_m2_s <= p%photo_flux_m2_s) error stop 'secondary source absent'
  if (abs(b%net_current_a_m2()) > 1.e-7_dp*qe*b%electron_flux_m2_s) error stop 'secondary current'
  if (.not. p%linear_exterior) error stop 'expected linear exterior near Mach one'
  if (abs(b%wall_potential_v + 11.38180754_dp) > 1.e-5_dp) error stop 'secondary layer at Mach one'
  wind%crossflow_kappa = .true.
  wind%crossflow_mobile_ions = .true.
  call solve_diurnal_sheath(wind, angle, p, status, message, with_profile=.true.)
  if (status /= SHEATH_OK) error stop message
  if (abs(p%rarefaction%wall_potential_v - p%crossflow%wall_potential_v) >= 2.0_dp) error stop 'kappa secondary gap'
  if (abs(p%rarefaction%wall_field_v_m - p%crossflow%wall_field_v_m) >= 0.15_dp) error stop 'mobile ion wall field gap'
  wind%crossflow_kappa = .false.
  wind%crossflow_mobile_ions = .false.
  wind%crossflow_secondaries%temperature_ev = 0
  call solve_diurnal_sheath(wind, angle, p, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'invalid secondary input'

  ! These warm-ion solutions used to lose the first sonic crossing between search points.
  wind = diurnal_input(5.e6_dp, 10.0_dp, 400.e3_dp, 113180084.814_dp*sqrt(qe*2.2_dp/(2*pi*electron_mass)), &
      ion_temperature_ev=10.0_dp)
  do i = 28, 31
    angle = asin(0.01_dp*i*sqrt(qe*20/wind%ion_mass_kg)/wind%speed_mps)*180/pi
    call solve_diurnal_sheath(wind, angle, p, status, message)
    if (status /= SHEATH_OK) error stop message
    b = p%selected()
    if (p%branch /= 'A' .or. abs(b%net_current_a_m2()) > 1.e-10_dp*qe*b%electron_flux_m2_s) error stop 'warm ions'
  end do

  wind%mach_half_width = -1
  call solve_diurnal_cycle(wind, [1, 8, 3, 4, 5]*1.0_dp, points, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT .or. index(message, 'Local time sample 1:') /= 1) error stop 'first error'
  call solve_diurnal_sheath(wind, 0.0_dp, p, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'invalid width'
end program test_diurnal
