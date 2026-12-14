! SPDX-License-Identifier: MIT
program test_rarefaction
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan, ieee_value, ieee_quiet_nan
  use sheath_model
  use sheath_model_constants, only: pi, qe, eps0, electron_mass, proton_mass
  implicit none
  type(rarefaction_input) :: wind, empty
  type(rarefaction_sheath) :: s, above, dark, held
  type(emission_source) :: source
  real(dp), allocatable :: edges(:), bins(:)
  type(rarefaction_profile) :: p
  integer(i32) :: status
  character(len=256) :: message
  real(dp) :: sound, flux_speed, mach, drop, mass, gain, charge, change, gradient
  real(dp), parameter :: machs(3) = [-4.0_dp, 0.0_dp, 0.6_dp]
  real(dp), allocatable :: c(:)
  integer :: i, k

  ! Ions so heavy that the wall absorbs a negligible part of the electrons: the wave is the isothermal
  ! one, n = n0 exp(-(1 - M)) at the sonic edge, also with the pressure coefficient of warm ions.
  mass = 1.e10_dp*proton_mass
  flux_speed = sqrt(qe*12.0_dp/(2*pi*electron_mass))
  do k = 1, 2
    wind = rarefaction_input(electrons=[maxwellian_electrons(8.7e6_dp, 12.0_dp)], ion_mass_kg=mass)
    if (k == 2) then
      wind%ion_temperature_ev = 8.0_dp
      wind%ion_pressure_factor = 3.0_dp
    end if
    sound = sqrt(qe*(12.0_dp + wind%ion_pressure_factor*wind%ion_temperature_ev)/mass)
    do i = 1, 3
      mach = machs(i)
      wind%ion_speed_mps = mach*sound
      call solve_rarefaction_sheath(wind, s, status, message)
      call ok()
      drop = 1 - mach
      if (abs(s%normal_mach - mach) > 1.e-6_dp) error stop 'normal Mach number'
      if (abs(s%edge_potential_v/(-12*drop) - 1) > 1.e-6_dp) error stop 'isothermal edge potential'
      if (abs(s%edge_density_m3/(8.7e6_dp*exp(-drop)) - 1) > 1.e-6_dp) error stop 'isothermal edge density'
      if (abs(s%edge_speed_mps/sound - 1) > 1.e-6_dp) error stop 'sonic edge'
      if (abs(s%wall_potential_v/(-12*(drop + log(flux_speed/sound))) - 1) > 1.e-6_dp) error stop 'floating wall'
      if (abs(s%wave_speed_mps(size(s%wave_speed_mps))/(sound*drop) - 1) > 1.e-6_dp) error stop 'head of the wave'
      if (abs(s%electron_normalization - 1) > 1.e-6_dp) error stop 'normalization of a deep wall'
    end do
  end do

  ! Two electron temperatures, warm receding protons. Values of the Python implementation.
  wind = rarefaction_input(electrons=[maxwellian_electrons(7.e6_dp, 10.0_dp), maxwellian_electrons(1.7e6_dp, 30.0_dp)], &
      ion_speed_mps=-2.e4_dp, ion_temperature_ev=6.0_dp, ion_pressure_factor=3.0_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  call same(s%normal_mach, -0.3764291900807542_dp, 'mixture Mach number')
  call same(s%wall_potential_v, -77.5142945806535_dp, 'mixture wall')
  call same(s%edge_potential_v, -17.42784909421027_dp, 'mixture edge')
  call same(s%edge_density_m3, 2159212.84466305_dp, 'mixture edge density')
  call same(s%edge_speed_mps, 55326.86084016176_dp, 'mixture edge speed')
  call same(s%ion_flux_m2_s, 119462468580.96239_dp, 'mixture flux')
  call same(s%electron_normalization, 1.0022866305459939_dp, 'mixture normalization')
  call same(s%wall_field_v_m, -1.1816752695485921_dp, 'mixture wall field')
  call same(s%ion_wall_energy_ev, 91.80017103624307_dp, 'mixture wall energy')
  call same(s%edge_debye_length_m, 18.899920558917863_dp, 'mixture Debye length')
  if (size(s%wave_speed_mps) /= 257) error stop 'wave samples'
  call same(s%wave_speed_mps(257), 73130.84247188551_dp, 'mixture head')
  call same(s%wave_speed_mps(129), 34887.78443373453_dp, 'mixture similarity speed')
  call same(s%wave_density_m3(129), 4188806.209239002_dp, 'mixture wave density')
  call same(s%wave_ion_speed_mps(129), 19129.961210581467_dp, 'mixture wave speed')
  if (s%wave_speed_mps(1) /= 0 .or. s%wave_potential_v(257) /= 0) error stop 'ends of the wave'
  if (s%wave_ion_speed_mps(257) /= wind%ion_speed_mps) error stop 'unperturbed end of the wave'
  if (any(s%wave_speed_mps(2:) <= s%wave_speed_mps(:256))) error stop 'ordering of the wave'
  if (abs(s%edge_potential_v - s%wave_potential_v(1)) > 0 .or. s%wave_density_m3(1) /= s%edge_density_m3) &
      error stop 'edge of the wave'
  ! Simple wave: dv = -c dn / n along the returned states, with c = v + similarity speed.
  c = s%wave_ion_speed_mps + s%wave_speed_mps
  gain = sum((c(2:) + c(:256))/2*log(s%wave_density_m3(2:)/s%wave_density_m3(:256)))
  if (abs(gain/(s%edge_speed_mps - wind%ion_speed_mps) - 1) > 1.e-5_dp) error stop 'Riemann invariant'
  call rarefaction_sheath_profile(wind, s, p, status, message, points=50, closest=1.e-2_dp)
  call ok()
  call same(p%height_m(50), 220.11132322176147_dp, 'mixture profile height')
  call same(p%height_m(26), 95.41478114916819_dp, 'mixture profile middle')
  call same(p%potential_v(26), -23.16066967706687_dp, 'mixture profile potential')
  call same(p%electric_field_v_m(26), -0.14408285319043104_dp, 'mixture profile field')

  ! Poisson and E = -d(phi)/dz by centred differences on a fine profile.
  call rarefaction_sheath_profile(wind, s, p, status, message, points=400, closest=1.e-2_dp)
  call ok()
  if (p%height_m(1) /= 0 .or. p%potential_v(1) /= s%wall_potential_v) error stop 'profile at the wall'
  if (p%electric_field_v_m(1) /= s%wall_field_v_m) error stop 'wall field of the profile'
  do i = 2, 399
    gradient = (p%potential_v(i + 1) - p%potential_v(i - 1))/(p%height_m(i + 1) - p%height_m(i - 1))
    if (abs(gradient/(-p%electric_field_v_m(i)) - 1) > 2.e-3_dp) error stop 'field of the profile'
    charge = qe*(p%ion_density_m3(i) - p%electron_density_m3(i))
    change = (p%electric_field_v_m(i + 1)**2 - p%electric_field_v_m(i - 1)**2)/(p%potential_v(i + 1) - p%potential_v(i - 1))
    if (charge <= 0 .or. abs(change/(-2*charge/eps0) - 1) > 2.e-3_dp) error stop 'Poisson equation'
  end do

  ! Protons at rest along the normal, the plasma of the grazing-flow comparison.
  wind = rarefaction_input(electrons=[maxwellian_electrons(5.e6_dp, 10.0_dp)], ion_temperature_ev=10.69_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  call same(s%wall_potential_v, -34.8152536432687_dp, 'grazing wall')
  call same(s%edge_potential_v, -9.898241188027463_dp, 'grazing edge')
  call same(s%ion_flux_m2_s, 81713566640.68771_dp, 'grazing flux')
  call same(s%wave_speed_mps(257), 44468.05697101053_dp, 'grazing head')
  call same(s%ion_wall_energy_ev, 42.818923227476134_dp, 'grazing wall energy')

  ! At or above the sound speed the unperturbed ions enter the sheath directly, and the wall is continuous.
  wind = rarefaction_input(electrons=[maxwellian_electrons(8.7e6_dp, 12.0_dp)], ion_speed_mps=8.e4_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  call same(s%normal_mach, 2.3918633941870895_dp, 'supersonic Mach number')
  call same(s%wall_potential_v, -24.0383667223084_dp, 'supersonic wall')
  call same(s%wall_field_v_m, -1.856907124133565_dp, 'supersonic wall field')
  call same(s%ion_wall_energy_ev, 57.445358449838494_dp, 'supersonic wall energy')
  if (size(s%wave_speed_mps) /= 0 .or. s%edge_potential_v /= 0) error stop 'no wave above the sound speed'
  if (s%edge_density_m3 /= 8.7e6_dp .or. s%ion_flux_m2_s /= 8.7e6_dp*8.e4_dp) error stop 'unperturbed edge'
  sound = wind%ion_speed_mps/s%normal_mach
  do i = 1, 3
    wind%ion_speed_mps = sound
    call solve_rarefaction_sheath(wind, s, status, message)
    call ok()
    sound = sound/s%normal_mach
  end do
  wind%ion_speed_mps = sound*(1 - 1.e-6_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  wind%ion_speed_mps = sound*(1 + 1.e-6_dp)
  call solve_rarefaction_sheath(wind, above, status, message)
  call ok()
  if (size(s%wave_speed_mps) == 0 .or. size(above%wave_speed_mps) /= 0) error stop 'wave at the sound speed'
  if (abs(s%wall_potential_v - above%wall_potential_v) > 1.e-4_dp) error stop 'continuity at the sound speed'

  ! A cold dense and a hot thin component: a rarefaction shock, or no monotone sheath below the first sonic point.
  wind = rarefaction_input(electrons=[maxwellian_electrons(9.e6_dp, 1.0_dp), maxwellian_electrons(1.e6_dp, 100.0_dp)], &
      ion_speed_mps=-3.e4_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. index(message, 'rarefaction shock') == 0) error stop 'steepening wave'
  if (.not. ieee_is_nan(s%wall_potential_v) .or. allocated(s%wave_speed_mps)) error stop 'result after a failure'
  wind%ion_speed_mps = 0
  call solve_rarefaction_sheath(wind, s, status, message)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. index(message, 'not real') == 0) error stop 'second sonic point'

  ! An emitting wall at low sun, against the Python implementation: every emitted electron escapes.
  wind = rarefaction_input(electrons=[maxwellian_electrons(7.e6_dp, 10.0_dp), maxwellian_electrons(1.7e6_dp, 30.0_dp)], &
      ion_speed_mps=1.2e4_dp, ion_temperature_ev=4.0_dp)
  call solve_rarefaction_sheath(wind, dark, status, message)
  call ok()
  source = maxwellian_emission(1.0_dp, 2.2_dp)
  wind%emission = source%with_outward_flux(6.e11_dp, electron_mass)
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  call same(s%wall_potential_v, -29.686856546798577_dp, 'emitting wall')
  call same(s%edge_potential_v, -8.514118850806234_dp, 'emitting edge')
  call same(s%edge_density_m3, 4271879.252202171_dp, 'emitting edge density')
  call same(s%ion_flux_m2_s, 170098156397.05643_dp, 'emitting ion flux')
  call same(s%electron_normalization, 1.0009396988894277_dp, 'emitting normalization')
  call same(s%wall_field_v_m, -0.6900003026499424_dp, 'emitting wall field')
  call same(s%edge_debye_length_m, 12.742802598613249_dp, 'emitting Debye length')
  call same(s%emitted_flux_m2_s, 6.e11_dp, 'emitted flux')
  if (abs(s%electron_flux_m2_s/(s%ion_flux_m2_s + s%emitted_flux_m2_s) - 1) > 1.e-11_dp) error stop 'emitting balance'
  if (abs(s%net_current_a_m2) > 1.e-11_dp*qe*s%emitted_flux_m2_s) error stop 'floating current'
  if (.not. (dark%wall_potential_v < s%wall_potential_v .and. s%wall_potential_v < s%edge_potential_v)) &
      error stop 'emission raises the wall'
  call rarefaction_sheath_profile(wind, s, p, status, message, points=400, closest=1.e-2_dp)
  call ok()
  ! The emitted density has a square-root cusp at the wall, which the differences next to it do not resolve.
  do i = 7, 399
    charge = qe*(p%ion_density_m3(i) - p%electron_density_m3(i))
    change = (p%electric_field_v_m(i + 1)**2 - p%electric_field_v_m(i - 1)**2)/(p%potential_v(i + 1) - p%potential_v(i - 1))
    if (abs(change/(-2*charge/eps0) - 1) > 2.e-3_dp) error stop 'Poisson with emitted electrons'
  end do

  ! The wall held at a potential: the current it draws.
  call solve_rarefaction_at_wall(wind, s%wall_potential_v, held, status, message)
  call ok()
  call same(held%wall_field_v_m, s%wall_field_v_m, 'held at floating: field')
  call same(held%edge_potential_v, s%edge_potential_v, 'held at floating: edge')
  call solve_rarefaction_at_wall(wind, -30.0_dp, held, status, message)
  call ok()
  call same(held%edge_potential_v, -8.520946511388061_dp, 'held edge')
  call same(held%ion_flux_m2_s, 170122749830.3985_dp, 'held ion flux')
  call same(held%net_current_a_m2, -1.94868969823294e-09_dp, 'held current')
  call same(held%wall_field_v_m, -0.6978307123384907_dp, 'held wall field')
  call solve_rarefaction_at_wall(wind, s%wall_potential_v + 3, held, status, message)
  call ok()
  if (.not. held%net_current_a_m2 > 0) error stop 'current above the floating potential'
  call solve_rarefaction_at_wall(wind, 1.0_dp, held, status, message)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION) error stop 'held above the plasma'
  call solve_rarefaction_at_wall(wind, ieee_value(0.0_dp, ieee_quiet_nan), held, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'held at a non-finite potential'

  ! The same emission as bins of flux per normal energy, as a simulator observes it.
  edges = log_energy_edges()
  allocate (bins(size(edges) - 1))
  bins = 6.e11_dp*(exp(-edges(:size(bins))/2.2_dp) - exp(-edges(2:)/2.2_dp))
  call observed_outflow_source(edges, bins, wind%emission, status, message)
  call ok()
  call solve_rarefaction_sheath(wind, above, status, message)
  call ok()
  if (abs(above%wall_potential_v - s%wall_potential_v) > 2.e-3_dp) error stop 'binned emission wall'
  if (abs(above%wall_field_v_m/s%wall_field_v_m - 1) > 2.e-3_dp) error stop 'binned emission field'
  if (abs(above%emitted_flux_m2_s/sum(bins) - 1) > 1.e-12_dp) error stop 'binned emitted flux'
  if (abs(above%electron_flux_m2_s/(above%ion_flux_m2_s + above%emitted_flux_m2_s) - 1) > 1.e-11_dp) &
      error stop 'binned balance'
  ! Rebuilding at the final wall must reproduce the normalization and wave after the floating-wall trials.
  call solve_rarefaction_at_wall(wind, above%wall_potential_v, held, status, message)
  call ok()
  call same(held%electron_normalization, above%electron_normalization, 'binned normalization')
  call same(held%edge_debye_length_m, above%edge_debye_length_m, 'binned screening')
  if (any(held%wave_density_m3 /= above%wave_density_m3)) error stop 'binned wave at the floating wall'
  call rarefaction_sheath_profile(wind, above, p, status, message, points=400, closest=1.e-2_dp)
  call ok()
  call same(p%electric_field_v_m(1), above%wall_field_v_m, 'binned profile at the wall')
  do i = 7, 399
    charge = qe*(p%ion_density_m3(i) - p%electron_density_m3(i))
    change = (p%electric_field_v_m(i + 1)**2 - p%electric_field_v_m(i - 1)**2)/(p%potential_v(i + 1) - p%potential_v(i - 1))
    if (abs(change/(-2*charge/eps0) - 1) > 2.e-3_dp) error stop 'Poisson with binned emission'
  end do

  ! High sun: the photoelectrons outrun the ions, and the wall rises above a potential minimum. No state
  ! has the wall as its lowest potential (the state with the minimum is checked in test_rarefaction_night).
  wind = rarefaction_input(electrons=[maxwellian_electrons(8.7e6_dp, 12.0_dp)], ion_speed_mps=1.6e5_dp)
  wind%emission = source%with_outward_flux(5.4e12_dp, electron_mass)
  call solve_rarefaction_sheath(wind, s, status, message, monotone=.true.)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION) error stop 'strong emission'
  wind%ion_speed_mps = 0
  call solve_rarefaction_sheath(wind, s, status, message, monotone=.true.)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION) error stop 'strong emission behind the wave'

  ! Inputs outside the model.
  wind = rarefaction_input(electrons=[maxwellian_electrons(8.7e6_dp, 12.0_dp, 1.e4_dp)])
  call solve_rarefaction_sheath(wind, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'electron drift'
  wind = rarefaction_input(electrons=[kappa_electrons(8.7e6_dp, 12.0_dp, 1.5_dp)])
  call solve_rarefaction_sheath(wind, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'kappa electrons without a temperature'
  call solve_rarefaction_sheath(empty, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'missing electrons'
  wind = rarefaction_input(electrons=[maxwellian_electrons(8.7e6_dp, 12.0_dp)], ion_temperature_ev=-1.0_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'ion temperature'
  wind = rarefaction_input(electrons=[maxwellian_electrons(8.7e6_dp, 0.01_dp)], ion_speed_mps=4.e5_dp)
  call solve_rarefaction_sheath(wind, s, status, message)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. index(message, 'not below the plasma') == 0) error stop 'fast ions'
  wind = rarefaction_input(electrons=[maxwellian_electrons(8.7e6_dp, 12.0_dp)])
  call solve_rarefaction_sheath(wind, s, status, message)
  call ok()
  call rarefaction_sheath_profile(wind, s, p, status, message, points=1)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'profile points'
  call rarefaction_sheath_profile(wind, s, p, status, message, closest=0.0_dp)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'profile closest'
  print '(a)', ' Ion rarefaction wave and negative wall checks passed.'

contains

  subroutine ok()
    if (status /= SHEATH_OK) then
      print '(a)', trim(message)
      error stop 'rarefaction status'
    end if
  end subroutine ok

  subroutine same(value, reference, label)
    real(dp), intent(in) :: value, reference
    character(len=*), intent(in) :: label
    if (.not. abs(value - reference) <= 1.e-9_dp*abs(reference)) then
      print '(a,2es24.16)', label, value, reference
      error stop 'difference from the Python implementation'
    end if
  end subroutine same

end program test_rarefaction
