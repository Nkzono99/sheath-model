! SPDX-License-Identifier: MIT
program test_rarefaction_matching
  use sheath_model
  use sheath_model_constants, only: pi, qe, electron_mass, proton_mass
  implicit none
  type(fixed_reservoir_input) :: reservoir, other
  type(fixed_reservoir_solver) :: solver, crossflow
  type(fixed_reservoir_matching_iteration) :: iteration, restored, from_wall
  type(fixed_reservoir_matching_conditions) :: plane, updated, again, low, seen
  type(fixed_reservoir_matching_conditions), allocatable :: candidates(:), grid(:)
  type(rarefaction_input) :: wind
  type(rarefaction_sheath) :: direct, held
  type(rarefaction_profile) :: sheath
  type(emission_source) :: source, observed
  type(outer_well_seed) :: seed
  integer(i32) :: status
  character(len=256) :: message
  real(dp), allocatable :: edges(:), bins(:)
  real(dp) :: sine, flux, wall_energy, height
  integer :: unit, selected, target, i

  solver%closure = 'rarefaction'

  ! Night side, 10 degrees past the terminator: the plane faces away from the wind and nothing leaves it.
  ! The reservoir is the neutral, current-free wind of the cross-flow closures; the electron drift is not used.
  reservoir%electrons = [maxwellian_electrons(8.7e6_dp, 12.0_dp, -8.25e4_dp)]
  reservoir%ion_density_m3 = 8.7e6_dp
  reservoir%ion_entry_speed_mps = -8.25e4_dp
  wind = rarefaction_input(electrons=[maxwellian_electrons(8.7e6_dp, 12.0_dp)], ion_speed_mps=-8.25e4_dp)
  call solve_rarefaction_sheath(wind, direct, status, message)
  call ok('direct dark solve')
  call iteration%initialize(reservoir, solver, status, message)
  call ok('dark initialize')
  plane = iteration%conditions()
  if (.not. plane%valid .or. trim(plane%closure) /= 'rarefaction' .or. trim(plane%branch) /= 'C') error stop 'closure and branch'
  call same(plane%plane_potential_v, direct%wall_potential_v, 'dark plane potential')
  call same(plane%plane_field_v_m, direct%wall_field_v_m, 'dark plane field')
  if (.not. (plane%plane_potential_v < -70 .and. plane%plane_field_v_m < 0)) error stop 'dark plane signs'
  call same(plane%ion_inward_flux_m2_s, direct%ion_flux_m2_s, 'dark ion flux')
  call same(plane%electron_inward_flux_m2_s, direct%electron_flux_m2_s, 'dark electron flux')
  call same(plane%electron_inward_flux_m2_s, plane%ion_inward_flux_m2_s, 'dark zero current')
  if (abs(plane%net_current_a_m2) > 1.e-10_dp*qe*plane%ion_inward_flux_m2_s) error stop 'dark net current'
  if (plane%emitted_outward_flux_m2_s /= 0 .or. plane%emitted_escape_flux_m2_s /= 0 .or. &
      plane%emitted_return_flux_m2_s /= 0 .or. plane%emitted_reflected_flux_m2_s /= 0) error stop 'dark emitted fluxes'
  if (size(plane%exterior_inward_flux_m2_s) /= 0 .or. size(plane%replaced_return_flux_m2_s) /= 0) error stop 'dark tables'

  ! Electrons: the scaled wind without drift, reaching a local potential with far energy -phi_loc or more.
  if (size(plane%electrons) /= 1) error stop 'stored electrons'
  call same(plane%electrons(1)%density_m3, direct%electron_normalization*8.7e6_dp, 'scaled electron density')
  if (plane%electrons(1)%drift_mps /= 0 .or. plane%electrons(1)%temperature_ev /= 12) error stop 'stored electron drift'
  if (plane%electron_path_minimum_v /= 0 .or. plane%electron_reflection_potential_v /= 0) error stop 'electron path'
  call same(plane_electron_access_energy_ev(plane, -30.0_dp), 30.0_dp, 'electron access energy')
  if (plane_electron_escape_threshold_ev(plane, plane%plane_potential_v) /= 0) error stop 'escape threshold'
  if (plane_electron_reflection_threshold_ev(plane, plane%plane_potential_v) /= 0) error stop 'reflection threshold'
  call same(plane_electron_inward_flux_m2_s(plane, plane%plane_potential_v, 0.0_dp), plane%electron_inward_flux_m2_s, &
      'electron flux at the plane')
  call same(plane_electron_inward_flux_m2_s(plane, -30.0_dp, 0.0_dp), &
      plane%electrons(1)%density_m3*sqrt(qe*12/(2*pi*electron_mass))*exp(-30.0_dp/12), 'electron flux above the plane')

  ! Ions: the fluid that leaves the edge of the wave at the sound speed.
  call same(plane%ion_entry_potential_v, direct%edge_potential_v, 'ion entry potential')
  call same(plane%ion_reservoir_density_m3*plane%ion_entry_speed_mps, plane%ion_inward_flux_m2_s, 'ion fluid flux')
  wall_energy = proton_mass*plane%ion_entry_speed_mps**2/(2*qe) + plane%ion_entry_potential_v - plane%plane_potential_v
  call same(wall_energy, direct%ion_wall_energy_ev, 'ion energy at the plane')
  if (.not. (plane%ion_entry_potential_v < 0 .and. plane%ion_entry_potential_v > plane%plane_potential_v)) &
      error stop 'ion entry between the plane and the plasma'

  ! The outflow a simulator observes: wind electrons reflected below the plane, as bins of normal energy.
  edges = log_energy_edges()
  allocate (bins(size(edges) - 1))
  bins = 2.e10_dp*(exp(-edges(:size(bins))/12) - exp(-edges(2:)/12))
  call observed_outflow_source(edges, bins, observed, status, message)
  call ok('observed outflow')
  call iteration%update(observed, status, message)
  call ok('update')
  updated = iteration%conditions()
  if (iteration%accepted_solves() /= 2 .or. .not. iteration%relative_change() > 0) error stop 'accepted update'
  if (.not. updated%plane_potential_v > plane%plane_potential_v) error stop 'outflow raises the plane'
  call same(updated%emitted_outward_flux_m2_s, sum(bins), 'observed outward flux')
  call same(updated%emitted_escape_flux_m2_s, sum(bins), 'observed escape flux')
  if (updated%emitted_return_flux_m2_s /= 0) error stop 'nothing returns'
  call same(updated%electron_inward_flux_m2_s, updated%ion_inward_flux_m2_s + updated%emitted_outward_flux_m2_s, &
      'zero current with outflow')
  wind%emission = observed
  call solve_rarefaction_sheath(wind, direct, status, message)
  call ok('direct solve with outflow')
  call same(updated%plane_potential_v, direct%wall_potential_v, 'updated plane potential')

  ! Checkpoint round trip, and a state of another closure.
  open (newunit=unit, status='scratch', form='unformatted', access='stream')
  call iteration%write_state(unit, status, message)
  call ok('write_state')
  rewind (unit)
  call restored%read_state(unit, reservoir, solver, status, message)
  call ok('read_state')
  again = restored%conditions()
  call same(again%plane_potential_v, updated%plane_potential_v, 'restored potential')
  call same(again%plane_field_v_m, updated%plane_field_v_m, 'restored field')
  if (restored%accepted_solves() /= 2) error stop 'restored solves'
  rewind (unit)
  call restored%read_state(unit, reservoir, crossflow, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'state of another closure'
  close (unit)

  ! Candidates at a prescribed plane potential leave the current free.
  other = reservoir
  other%emission = observed
  allocate (grid(0))
  do i = -1, 1
    call matching_states_at(other, solver, updated%plane_potential_v + 2*i, candidates, status, message)
    call ok('matching_states_at')
    if (size(candidates) /= 1) error stop 'one candidate'
    if (trim(candidates(1)%closure) /= 'rarefaction' .or. trim(candidates(1)%branch) /= 'C') error stop 'candidate branch'
    grid = [grid, candidates(1)]
  end do
  call same(grid(2)%plane_field_v_m, updated%plane_field_v_m, 'candidate at the floating potential')
  if (abs(grid(2)%net_current_a_m2) > 1.e-9_dp*qe*updated%ion_inward_flux_m2_s) error stop 'candidate floating current'
  if (.not. (grid(1)%net_current_a_m2 < 0 .and. grid(3)%net_current_a_m2 > 0)) error stop 'candidate current signs'
  if (.not. (abs(grid(1)%plane_field_v_m) > abs(grid(3)%plane_field_v_m))) error stop 'candidate fields'
  call solve_rarefaction_at_wall(wind, updated%plane_potential_v + 2, held, status, message)
  call ok('held wall')
  call same(grid(3)%net_current_a_m2, held%net_current_a_m2, 'candidate current')
  call same(grid(3)%ion_entry_potential_v, held%edge_potential_v, 'candidate ion entry')
  call select_combined_matching_conditions(grid, updated, updated%plane_field_v_m, 1.e-3_dp, 1.e-3_dp, 1.0_dp, 0.0_dp, &
      selected, target, status, message)
  call ok('select_combined_matching_conditions')
  if (selected /= 2 .or. target /= 2) error stop 'combined selection'
  call matching_states_at(other, solver, updated%plane_potential_v, candidates, status, message, seed=seed)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'outer-well seed'
  call matching_states_at(other, solver, updated%plane_potential_v, candidates, status, message, frozen=updated)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'frozen exterior'
  call matching_states_at(other, solver, 1.0_dp, candidates, status, message)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. size(candidates) /= 0) error stop 'candidate above the plasma'

  ! Low sun, 2 degrees: photoelectrons from a surface that the ions reach through the wave.
  sine = sin(2*pi/180)
  flux = 64.e6_dp*sine*sqrt(2*qe*2.2_dp/electron_mass)/(2*sqrt(pi))
  source = maxwellian_emission(1.0_dp, 2.2_dp)
  reservoir%electrons = [maxwellian_electrons(8.7e6_dp, 12.0_dp, 468.e3_dp*sine)]
  reservoir%ion_entry_speed_mps = 468.e3_dp*sine
  reservoir%emission = source%with_outward_flux(flux, electron_mass)
  call iteration%initialize(reservoir, solver, status, message, branch='C')
  call ok('low sun initialize')
  low = iteration%conditions()
  wind = rarefaction_input(electrons=[maxwellian_electrons(8.7e6_dp, 12.0_dp)], ion_speed_mps=468.e3_dp*sine, &
      emission=reservoir%emission)
  call solve_rarefaction_sheath(wind, direct, status, message)
  call ok('direct low sun solve')
  call same(low%plane_potential_v, direct%wall_potential_v, 'low sun surface potential')
  call same(low%emitted_escape_flux_m2_s, flux, 'low sun emitted flux')
  if (.not. (low%plane_potential_v > -25 .and. low%plane_potential_v < -21)) error stop 'low sun surface range'

  ! The same solution seen on a plane inside its Debye sheath: the plane root reproduces the sheath there, and
  ! the plane source holds the photoelectrons and the wind electrons that turn below the plane.
  call rarefaction_sheath_profile(wind, direct, sheath, status, message, points=513, closest=1.e-4_dp)
  call ok('surface sheath')
  height = 10.0_dp
  call from_wall%initialize_from_wall(reservoir, solver, height, status, message)
  call ok('initialize_from_wall')
  seen = from_wall%conditions()
  if (trim(seen%branch) /= 'C') error stop 'plane branch'
  if (.not. (seen%plane_potential_v > low%plane_potential_v + 1 .and. seen%plane_potential_v < low%ion_entry_potential_v)) &
      error stop 'plane inside the sheath'
  i = count(sheath%height_m <= height)
  if (.not. (seen%plane_potential_v >= sheath%potential_v(i) - 1.e-3_dp .and. &
      seen%plane_potential_v <= sheath%potential_v(i + 1) + 1.e-3_dp)) error stop 'plane potential on the surface sheath'
  if (.not. (seen%plane_field_v_m <= sheath%electric_field_v_m(i + 1)*(1 - 2.e-3_dp) .and. &
      seen%plane_field_v_m >= sheath%electric_field_v_m(i)*(1 + 2.e-3_dp))) error stop 'plane field on the surface sheath'
  if (abs(seen%ion_inward_flux_m2_s/low%ion_inward_flux_m2_s - 1) > 1.e-4_dp) error stop 'ion flux through the plane'
  ! The plane source bins the turning electrons, which moves the edge of the wave by millivolts.
  if (abs(seen%ion_entry_potential_v - low%ion_entry_potential_v) > 5.e-3_dp) error stop 'edge seen from the plane'
  if (abs(seen%electrons(1)%density_m3/low%electrons(1)%density_m3 - 1) > 1.e-4_dp) error stop 'normalization at the plane'
  ! Wind electrons that pass the plane and not the surface come back out of it.
  call same(seen%emitted_outward_flux_m2_s - flux, seen%electron_inward_flux_m2_s - low%electron_inward_flux_m2_s, &
      'turning electrons in the plane source', 1.e-4_dp)
  call from_wall%initialize_from_wall(reservoir, solver, 1.e5_dp, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'plane above the sampled sheath'

  ! A thin cell with weak illumination. Compare against the wall solution to first
  ! order in height, independently of the tabulated emission at the matching plane.
  other = reservoir
  sine = sin(3*pi/180)
  other%ion_entry_speed_mps = 405299.88897_dp*sine
  other%ion_temperature_ev = 0.1_dp
  other%electrons = [maxwellian_electrons(8.7e6_dp, 12.0_dp, 0.0_dp)]
  other%emission = maxwellian_emission(64.e6_dp*sine, 2.2_dp)
  call iteration%initialize(other, solver, status, message, branch='C')
  call ok('grazing wall')
  plane = iteration%conditions()
  height = 0.000998_dp
  call from_wall%initialize_from_wall(other, solver, height, status, message)
  call ok('grazing matching plane with default tolerance')
  seen = from_wall%conditions()
  if (abs(seen%plane_potential_v - (plane%plane_potential_v - height*plane%plane_field_v_m)) > 1.e-4_dp) &
      error stop 'grazing plane potential'
  if (abs(seen%net_current_a_m2) > 1.e-9_dp*qe*seen%electron_inward_flux_m2_s) error stop 'grazing current'
  call from_wall%initialize_from_wall(other, solver, height, status, message, potential_tolerance_v=1.e-9_dp)
  if (status /= SHEATH_NUMERICAL_FAILURE) error stop 'strict plane consistency'

  ! Tilted illumination at 2.5 degrees: a potential minimum reflects the low-energy photoelectrons.
  sine = sin(2.5_dp*pi/180)
  other = reservoir
  other%electrons = [maxwellian_electrons(5.e6_dp, 10.0_dp)]
  other%ion_density_m3 = 5.e6_dp
  other%ion_temperature_ev = 10.0_dp
  other%ion_entry_speed_mps = 4.e5_dp*sine
  other%emission = maxwellian_emission(113180084.81417523_dp*sine, 2.2_dp)
  call iteration%initialize(other, solver, status, message, branch='C')
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION) error stop 'no monotone solution at twilight'
  call iteration%initialize(other, solver, status, message)
  call ok('twilight wall')
  plane = iteration%conditions()
  height = 148.492424e-6_dp
  call from_wall%initialize_from_wall(other, solver, height, status, message, initial_order='C A')
  call ok('twilight matching')
  seen = from_wall%conditions()
  if (seen%branch /= 'A' .or. seen%plane_field_v_m <= 0) error stop 'twilight field'
  if (abs(seen%plane_potential_v - (plane%plane_potential_v - height*plane%plane_field_v_m)) > 1.e-6_dp) &
      error stop 'height measured from wall, not minimum'
  wall_energy = seen%plane_potential_v - seen%electron_path_minimum_v
  if (wall_energy <= 0.8_dp .or. wall_energy >= 0.9_dp) error stop 'twilight barrier'
  call same(plane_electron_reflection_threshold_ev(seen, seen%plane_potential_v), wall_energy, 'reflection cutoff')
  call same(seen%emitted_escape_flux_m2_s, seen%emitted_outward_flux_m2_s*exp(-wall_energy/2.2_dp), 'Maxwellian tail')
  call same(seen%emitted_reflected_flux_m2_s + seen%emitted_escape_flux_m2_s, seen%emitted_outward_flux_m2_s, &
      'return plus escape')
  call same(seen%electron_inward_flux_m2_s, seen%ion_inward_flux_m2_s + seen%emitted_escape_flux_m2_s, 'twilight balance')

  ! Inputs and branches outside the closure.
  call iteration%initialize(reservoir, solver, status, message, branch='A')
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION) error stop 'dark branch A'
  call iteration%initialize(reservoir, solver, status, message, initial_order='A C')
  call ok('dark order with A')
  other = reservoir
  other%electrons = [kappa_electrons(8.7e6_dp, 12.0_dp, 1.5_dp)]
  call iteration%initialize(other, solver, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'kappa at 1.5 limit'
  other = reservoir
  other%ion_density_m3 = 8.0e6_dp
  call iteration%initialize(other, solver, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'charged wind'
  ! High sun: the photoelectrons lift the surface above a potential minimum, which belongs to the cross-flow closure.
  sine = sin(30*pi/180)
  other = reservoir
  other%electrons = [maxwellian_electrons(8.7e6_dp, 12.0_dp, 468.e3_dp*sine)]
  other%ion_entry_speed_mps = 468.e3_dp*sine
  other%emission = source%with_outward_flux(flux*sine/sin(2*pi/180), electron_mass)
  call iteration%initialize(other, solver, status, message, branch='C')
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION) error stop 'high sun'

  ! Midnight (-90 deg) with 3D kappa=4.5 (Te_kin=12 eV -> T_core=8 eV), without and with Sternglass SEE (delta_M=1.2).
  block
    type(fixed_reservoir_input) :: midnight
    type(fixed_reservoir_matching_iteration) :: mid_iter, mid_wall, mid_restored
    type(fixed_reservoir_matching_conditions) :: bare_c, see_c, plane_a, plane_c, upd_c, back_c
    type(rarefaction_input) :: mid_wind, obs_wind
    type(rarefaction_sheath) :: bare_ref, see_ref, obs_ref
    type(rarefaction_profile) :: see_prof
    type(emission_source) :: obs_see
    real(dp), allocatable :: e_edges(:), see_bins(:)
    real(dp) :: z_below, z_above, z_min
    integer :: mid_unit, idx_min

    ! 1) Midnight kappa=4.5 without SEE: exact match to solve_rarefaction_sheath (-940.51 V).
    midnight%electrons = [kappa_electrons(8.7e6_dp, 8.0_dp, 4.5_dp, -468.e3_dp)]
    midnight%ion_density_m3 = 8.7e6_dp
    midnight%ion_entry_speed_mps = -468.e3_dp
    midnight%ion_temperature_ev = 0.0_dp
    mid_wind = rarefaction_input(electrons=[kappa_electrons(8.7e6_dp, 8.0_dp, 4.5_dp)], ion_speed_mps=-468.e3_dp)
    call solve_rarefaction_sheath(mid_wind, bare_ref, status, message)
    call ok('direct midnight kappa bare')
    call mid_iter%initialize(midnight, solver, status, message)
    call ok('matching midnight kappa bare')
    bare_c = mid_iter%conditions()
    if (trim(bare_c%branch) /= 'C' .or. bare_c%electrons(1)%kappa /= 4.5_dp) error stop 'midnight bare branch/kappa'
    call same(bare_c%plane_potential_v, bare_ref%wall_potential_v, 'midnight bare wall potential')
    call same(bare_c%ion_entry_potential_v, bare_ref%edge_potential_v, 'midnight bare edge potential')
    call same(bare_c%electron_inward_flux_m2_s, bare_ref%electron_flux_m2_s, 'midnight bare electron flux')
    if (abs(bare_c%plane_potential_v - (-940.513454_dp)) > 1.e-2_dp) error stop 'midnight bare value'
    call mid_wall%initialize_from_wall(midnight, solver, 0.5_dp, status, message)
    call ok('midnight bare initialize_from_wall')
    plane_c = mid_wall%conditions()
    if (trim(plane_c%branch) /= 'C' .or. .not. plane_c%plane_potential_v > bare_c%plane_potential_v) &
        error stop 'midnight bare plane above wall'

    ! 2) Midnight kappa=4.5 with Sternglass SEE (delta_M=1.2, E_M=350 eV, T_see=3 eV): Type A space-charge-limited (-488.46 V).
    midnight%secondaries = rarefaction_secondaries(peak_yield=1.2_dp, peak_energy_ev=350.0_dp, temperature_ev=3.0_dp)
    mid_wind%secondaries = midnight%secondaries
    call solve_rarefaction_sheath(mid_wind, see_ref, status, message)
    call ok('direct midnight kappa SEE')
    call mid_iter%initialize(midnight, solver, status, message)
    call ok('matching midnight kappa SEE')
    see_c = mid_iter%conditions()
    if (trim(see_c%branch) /= 'A' .or. see_c%electrons(1)%kappa /= 4.5_dp) error stop 'midnight SEE branch/kappa'
    call same(see_c%plane_potential_v, see_ref%wall_potential_v, 'midnight SEE wall potential')
    call same(see_c%electron_path_minimum_v, see_ref%minimum_potential_v, 'midnight SEE minimum potential')
    call same(see_c%ion_entry_potential_v, see_ref%edge_potential_v, 'midnight SEE edge potential')
    call same(see_c%electron_inward_flux_m2_s, see_ref%electron_flux_m2_s, 'midnight SEE electron flux')
    call same(see_c%emitted_escape_flux_m2_s, see_ref%escaping_flux_m2_s, 'midnight SEE escape flux')
    if (abs(see_c%plane_potential_v - (-488.45675_dp)) > 1.e-2_dp) error stop 'midnight SEE wall value'
    if (abs((see_c%plane_potential_v - see_c%ion_entry_potential_v) - (-97.02_dp)) > 0.1_dp) &
        error stop 'midnight SEE wall-to-edge drop'

    ! Sample the surface sheath to find z_min, then test initialize_from_wall both below and above z_min.
    call rarefaction_sheath_profile(mid_wind, see_ref, see_prof, status, message, points=513, closest=1.e-4_dp, wall_points=64)
    call ok('midnight SEE profile')
    idx_min = minloc(see_prof%potential_v, dim=1)
    z_min = see_prof%height_m(idx_min)
    z_below = 0.25_dp*z_min
    z_above = 2.0_dp*z_min
    call mid_wall%initialize_from_wall(midnight, solver, z_below, status, message)
    call ok('midnight SEE initialize_from_wall below minimum')
    plane_a = mid_wall%conditions()
    if (trim(plane_a%branch) /= 'A' .or. .not. plane_a%plane_field_v_m > 0.0_dp) error stop 'midnight SEE plane below z_min is A'
    if (abs(plane_a%electron_path_minimum_v - see_ref%minimum_potential_v) > 1.e-3_dp) error stop 'midnight SEE plane keeps minimum'
    call mid_wall%initialize_from_wall(midnight, solver, z_above, status, message, potential_tolerance_v=1.e-2_dp)
    call ok('midnight SEE initialize_from_wall above minimum')
    plane_c = mid_wall%conditions()
    if (trim(plane_c%branch) /= 'C' .or. .not. plane_c%plane_field_v_m < 0.0_dp) error stop 'midnight SEE plane above z_min is C'

    ! update() with observed outflow bins must NOT double-count model secondaries.
    call mid_wall%initialize_from_wall(midnight, solver, z_below, status, message)
    call ok('midnight SEE re-init below minimum')
    e_edges = log_energy_edges()
    see_bins = plane_a%emitted_outward_flux_m2_s*(exp(-e_edges(:size(e_edges) - 1)/3.0_dp) - exp(-e_edges(2:)/3.0_dp))
    call observed_outflow_source(e_edges, see_bins, obs_see, status, message)
    call ok('observed SEE spectrum')
    call mid_wall%update(obs_see, status, message)
    call ok('midnight SEE update from observed bins')
    upd_c = mid_wall%conditions()
    obs_wind = rarefaction_input(electrons=[kappa_electrons(8.7e6_dp, 8.0_dp, 4.5_dp)], ion_speed_mps=-468.e3_dp, &
        emission=obs_see)
    call solve_rarefaction_sheath(obs_wind, obs_ref, status, message)
    call ok('direct solve with observed SEE bins (no model secondaries)')
    call same(upd_c%plane_potential_v, obs_ref%wall_potential_v, 'update does not double-count secondaries')
    if (trim(upd_c%branch) /= 'A') error stop 'updated midnight SEE remains Type A'

    ! Checkpoint round-trip preserves whether plane-level secondaries are active.
    open (newunit=mid_unit, status='scratch', form='unformatted', access='stream')
    call mid_wall%write_state(mid_unit, status, message)
    call ok('midnight SEE write_state after update')
    rewind (mid_unit)
    call mid_restored%read_state(mid_unit, midnight, solver, status, message)
    call ok('midnight SEE read_state after update')
    back_c = mid_restored%conditions()
    call same(back_c%plane_potential_v, upd_c%plane_potential_v, 'restored updated midnight SEE potential')
    close (mid_unit)

    ! Twilight kappa=4.5 (2.5 deg) with photoelectrons: Type A via initialize_from_wall.
    sine = sin(2.5_dp*pi/180.0_dp)
    midnight = reservoir
    midnight%electrons = [kappa_electrons(5.e6_dp, 10.0_dp*(1.0_dp - 1.5_dp/4.5_dp), 4.5_dp, 4.e5_dp*sine)]
    midnight%ion_density_m3 = 5.e6_dp
    midnight%ion_temperature_ev = 10.0_dp
    midnight%ion_entry_speed_mps = 4.e5_dp*sine
    midnight%emission = maxwellian_emission(113180084.81417523_dp*sine, 2.2_dp)
    call mid_wall%initialize_from_wall(midnight, solver, 148.492424e-6_dp, status, message, potential_tolerance_v=1.e-2_dp)
    call ok('twilight kappa initialize_from_wall')
    plane_a = mid_wall%conditions()
    if (trim(plane_a%branch) /= 'A' .or. plane_a%electrons(1)%kappa /= 4.5_dp) error stop 'twilight kappa Type A'
  end block

  print '(a)', ' Rarefaction closure on a matching plane checks passed.'

contains

  subroutine ok(label)
    character(len=*), intent(in) :: label
    if (status /= SHEATH_OK) then
      print '(a)', label//': '//trim(message)
      error stop 'rarefaction matching status'
    end if
  end subroutine ok

  subroutine same(value, reference, label, tolerance)
    real(dp), intent(in) :: value, reference
    character(len=*), intent(in) :: label
    real(dp), intent(in), optional :: tolerance
    real(dp) :: allowed
    allowed = 1.e-9_dp
    if (present(tolerance)) allowed = tolerance
    if (.not. abs(value - reference) <= allowed*abs(reference)) then
      print '(a,2es24.16)', label, value, reference
      error stop 'rarefaction matching value'
    end if
  end subroutine same

end program test_rarefaction_matching
