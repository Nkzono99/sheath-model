! SPDX-License-Identifier: MIT
! Cross-flow closures on a matching plane: conditions against a direct solve of the inner layer, zero current from the
! plane fluxes and the edge table, updates, checkpoints, the linear exterior, the falling layer of a cold wind with
! returned emitted electrons, the plane above the surface, and rejections.
program test_steady_matching
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  type(fixed_reservoir_solver) :: solver
  type(fixed_reservoir_input) :: reservoir
  type(fixed_reservoir_matching_iteration) :: iteration, restored, other
  type(fixed_reservoir_matching_conditions) :: before, after, plane
  type(fixed_reservoir_matching_conditions), allocatable :: candidates(:)
  type(inner_layer) :: direct
  type(emission_source) :: observed
  real(dp), allocatable :: edges(:), flux(:)
  real(dp) :: barrier, phi_at, field_at
  integer(i32) :: status
  integer :: unit, i, node
  character(len=1024) :: message
  character(len=10), parameter :: accesses(2) = ['stream    ', 'sequential']

  reservoir%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, 400e3_dp)]
  reservoir%ion_density_m3 = 20e6_dp
  reservoir%ion_entry_speed_mps = 400e3_dp
  reservoir%ion_temperature_ev = 10.0_dp
  reservoir%emission = maxwellian_flux(36e-6_dp/qe, 2.2_dp)

  ! The default closure is the inner layer of the cross-flow model with the nonlinear edge condition.
  call check(trim(solver%closure) == 'crossflow', 'default closure')
  call iteration%update(reservoir%emission, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'update needs initialization')
  call iteration%initialize(reservoir, solver, status, message)
  call ok('default initialize')
  before = iteration%conditions()
  call solve_crossflow_layer(reservoir, direct, status, message)
  call ok('direct default layer')
  call check(direct%exterior == 'nonlinear', 'direct solve has the nonlinear edge condition')
  call check(trim(before%closure) == 'crossflow' .and. trim(before%branch) == 'A', 'cross-flow A')
  call near(before%plane_potential_v, direct%wall_potential_v, 1e-14_dp, 'wall of the direct solve')
  call near(before%plane_field_v_m, direct%electric_field_v_m(1), 1e-14_dp, 'wall field of the direct solve')
  call near(before%electron_path_minimum_v, direct%minimum_potential_v, 1e-14_dp, 'valley on the path')
  call near(before%emitted_escape_flux_m2_s, direct%escaping_flux_m2_s, 1e-9_dp, 'escape over the valley')
  call check(before%plane_field_v_m > 0.0_dp, 'A field points away from the wall')
  call plane_checks(before, 'default')
  ! An iteration of a nearby reservoir leads to the same conditions, and one that was never solved to the same bits.
  call other%initialize(reservoir, solver, status, message, start=restored)
  call ok('start without a solution')
  plane = other%conditions()
  call near(plane%plane_potential_v, before%plane_potential_v, 0.0_dp, 'start without a solution')
  associate (moved => reservoir)
    moved%ion_entry_speed_mps = 0.999_dp*400e3_dp
    moved%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, moved%ion_entry_speed_mps)]
    call other%initialize(moved, solver, status, message)
    call ok('nearby reservoir')
    moved%ion_entry_speed_mps = 400e3_dp
    moved%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, 400e3_dp)]
  end associate
  call restored%initialize(reservoir, solver, status, message, start=other)
  call ok('initialize from a nearby reservoir')
  plane = restored%conditions()
  call plane_checks(plane, 'followed')
  call check(trim(plane%branch) == 'A' .and. restored%accepted_solves() == 1, 'followed root')
  call near(plane%plane_potential_v, before%plane_potential_v, 1e-7_dp, 'followed plane potential')
  call near(plane%plane_field_v_m, before%plane_field_v_m, 1e-7_dp, 'followed plane field')
  call near(plane%electron_inward_flux_m2_s, before%electron_inward_flux_m2_s, 1e-7_dp, 'followed inward flux')
  ! The deprecated keyword solves the same closure and reports its current name.
  solver%closure = 'steady'
  call other%initialize(reservoir, solver, status, message)
  call ok('deprecated closure keyword')
  plane = other%conditions()
  call check(trim(plane%closure) == 'crossflow', 'deprecated keyword reported as crossflow')
  call near(plane%plane_potential_v, before%plane_potential_v, 0.0_dp, 'deprecated keyword solves the same layer')
  solver%closure = 'crossflow'

  ! The edge table carries the whole incoming distribution; the barrier over the valley is one of its edges.
  edges = before%exterior_inward_energy_edges_ev
  flux = before%exterior_inward_flux_m2_s
  call near(edges(1), -direct%edge_potential_v, 1e-14_dp, 'table starts at the edge')
  call check(all(edges(2:) > edges(:size(edges) - 1)) .and. all(flux >= 0.0_dp), 'ascending, nonnegative table')
  call near(sum(flux*merge(1.0_dp, 0.0_dp, edges(:size(flux)) >= -before%electron_path_minimum_v - 1e-9_dp)), &
      before%electron_inward_flux_m2_s, 1e-9_dp, 'bins over the barrier reach the plane')
  barrier = -before%electron_path_minimum_v
  call check(minval(abs(edges - barrier)) <= 1e-9_dp*abs(barrier), 'barrier is a bin edge')
  call check(plane_electron_inward_flux_m2_s(before, before%electron_path_minimum_v - 0.5_dp, me) < &
      before%electron_inward_flux_m2_s, 'a plane below the valley receives fewer electrons')
  call near(plane_electron_inward_flux_m2_s(before, before%plane_potential_v + 1.0_dp, me), &
      before%electron_inward_flux_m2_s, 1e-14_dp, 'the valley bounds the access above it')

  ! An observed 2 eV outflow with 90% of the flux lowers the wall and is kept.
  edges = log_energy_edges()
  flux = 0.9_dp*36e-6_dp/qe*(exp(-edges(:size(edges) - 1)/2.0_dp) - exp(-edges(2:)/2.0_dp))
  call observed_outflow_source(edges, flux, observed, status, message)
  call ok('observed source')
  call iteration%update(observed, status, message)
  call ok('update')
  after = iteration%conditions()
  call plane_checks(after, 'updated')
  call check(after%plane_potential_v < before%plane_potential_v, 'cooler, weaker source lowers the wall')
  call check(iteration%accepted_solves() == 2, 'accepted update counted')
  call near(iteration%relative_change(), 0.1_dp, 1e-6_dp, 'relative flux change')
  call round_trip(iteration, 'default')

  ! An explicit branch accepts only that root.
  call other%initialize(reservoir, solver, status, message, branch='C')
  call check(status == SHEATH_NO_PHYSICAL_SOLUTION, 'strong emission has no steady C')
  plane = other%conditions()
  call check(.not. plane%valid, 'failed start leaves the iteration uninitialized')
  call other%initialize(reservoir, solver, status, message, branch='B')
  call check(status == SHEATH_NO_PHYSICAL_SOLUTION, 'a warm wind has no steady B')
  ! A prescribed plane potential freezes the exterior of the root (test_frozen): below the root the plane collects
  ! fewer electrons and lets more emission out.
  call matching_states_at(reservoir, solver, 1.0_dp, candidates, status, message)
  call ok('prescribed plane potential')
  call check(size(candidates) == 1, 'one frozen candidate')
  call check(trim(candidates(1)%branch) == 'A' .and. candidates(1)%net_current_a_m2 < 0.0_dp, 'frozen A below the root')

  ! Weak emission: the wall is the lowest potential, every emitted electron escapes, explicit C.
  reservoir%emission = maxwellian_flux(0.4e-6_dp/qe, 2.2_dp)
  call other%initialize(reservoir, solver, status, message, branch='C')
  call ok('C initialize')
  plane = other%conditions()
  call plane_checks(plane, 'C')
  call check(trim(plane%branch) == 'C' .and. plane%plane_potential_v < 0.0_dp .and. plane%plane_field_v_m < 0.0_dp, &
      'C wall and field negative')
  call near(plane%electron_path_minimum_v, plane%plane_potential_v, 1e-14_dp, 'C wall is the path minimum')
  call near(plane%emitted_escape_flux_m2_s, plane%emitted_outward_flux_m2_s, 1e-14_dp, 'C emission escapes')
  call round_trip(other, 'C')

  ! The linear exterior is its own closure, with a root below that of the nonlinear edge condition.
  solver%closure = 'crossflow_linear'
  reservoir%emission = maxwellian_flux(36e-6_dp/qe, 2.2_dp)
  call other%initialize(reservoir, solver, status, message)
  call ok('linear initialize')
  plane = other%conditions()
  call check(trim(plane%closure) == 'crossflow_linear', 'linear closure name')
  call plane_checks(plane, 'linear')
  call solve_crossflow_layer(reservoir, direct, status, message, exterior='linear')
  call ok('direct linear layer')
  call near(plane%plane_potential_v, direct%wall_potential_v, 1e-14_dp, 'linear wall of the direct solve')
  call check(before%plane_potential_v - plane%plane_potential_v > 0.1_dp, 'linear root lies lower')
  call round_trip(other, 'linear')
  call other%initialize(reservoir, solver, status, message, branch='B')
  call check(status == SHEATH_INVALID_ARGUMENT, 'B is not a branch of the linear exterior')

  ! A cold wind: the wall is the highest potential and the exterior returns the slowest emitted electrons (B). They
  ! are the lowest bins of the edge table, so the plane fluxes close the current as in A and C. Values of
  ! sheath_model.solve_crossflow_layer.
  solver%closure = 'crossflow'
  reservoir%electrons = [maxwellian_electrons(20e6_dp, 3.0_dp, 400e3_dp)]
  call other%initialize(reservoir, solver, status, message, branch='B')
  call ok('B initialize')
  plane = other%conditions()
  call plane_checks(plane, 'B')
  call check(trim(plane%closure) == 'crossflow' .and. trim(plane%branch) == 'B', 'steady B')
  call check(abs(plane%plane_potential_v - 9.743734486_dp) < 1e-6_dp, 'B wall')
  call check(abs(plane%electron_path_minimum_v - 0.193602740_dp) < 1e-6_dp, 'B edge is the lowest potential')
  call check(plane%plane_field_v_m > 0.0_dp, 'B field points away from the wall')
  call near(plane%emitted_escape_flux_m2_s, 36e-6_dp/qe*exp(-(plane%plane_potential_v - &
      plane%electron_path_minimum_v)/2.2_dp), 1e-9_dp, 'emission over the wall-to-edge barrier leaves the layer')
  edges = plane%exterior_inward_energy_edges_ev
  flux = plane%exterior_inward_flux_m2_s
  call near(edges(1), -plane%electron_path_minimum_v, 1e-12_dp, 'B table starts at the edge')
  ! Kinetic energy at the edge of the fastest returned electron, 0.5 m c^2 with c = 8.4237362e4 m/s.
  barrier = -plane%electron_path_minimum_v + 0.5_dp*me*8.4237362e4_dp**2/qe
  call check(minval(abs(edges - barrier)) <= 1e-5_dp*abs(barrier), 'the returned limit is a bin edge')
  call near(sum(flux, mask=edges(2:) <= barrier + 2e-8_dp), 2.628023e10_dp, 1e-5_dp, 'returned electrons in the table')
  call matching_states_at(reservoir, solver, 9.0_dp, candidates, status, message, frozen=plane)
  call check(status == SHEATH_INVALID_ARGUMENT .and. size(candidates) == 0, 'a B root is not frozen')
  before = plane
  call other%update(observed, status, message)
  call ok('B update with an observed source')
  plane = other%conditions()
  call plane_checks(plane, 'B updated')
  call check(trim(plane%branch) == 'B' .and. plane%plane_potential_v < before%plane_potential_v, &
      'cooler, weaker source lowers the B wall')
  call round_trip(other, 'B')
  ! A plane inside the falling layer sees the same B, with the edge as the lowest potential on the path.
  call solve_crossflow_layer(reservoir, direct, status, message)
  call ok('direct falling layer')
  node = minloc(abs(direct%z_m - 2.0_dp), dim=1)
  call iteration%initialize_from_wall(reservoir, solver, direct%z_m(node), status, message)
  call ok('initialize_from_wall in a falling layer')
  plane = iteration%conditions()
  call plane_checks(plane, 'plane above a B surface')
  call check(trim(plane%branch) == 'B', 'B seen by the plane')
  call check(abs(plane%plane_potential_v - direct%potential_v(node)) <= 1e-4_dp, 'B plane reproduces the surface potential')
  call check(abs(plane%plane_field_v_m - direct%electric_field_v_m(node)) <= 1e-3_dp*direct%electric_field_v_m(1), &
      'B plane reproduces the surface field')
  call near(plane%electron_path_minimum_v, direct%edge_potential_v, 1e-5_dp, 'B plane keeps the edge')

  ! The two temperatures move the Type B barrier through the measured
  ! energy bins. A fixed panel grid misses part of the escaping flux.
  block
    real(dp), allocatable :: tail(:)
    reservoir%electrons = [maxwellian_electrons(20e6_dp, 3.5_dp, 400e3_dp)]
    call other%initialize(reservoir, solver, status, message)
    call ok('B before the measured spectrum')
    edges = log_energy_edges()
    tail = 36e-6_dp/qe*(0.8_dp*exp(-edges/1.6_dp) + 0.2_dp*exp(-edges/4.0_dp))
    tail(size(tail)) = 0
    flux = tail(:size(tail) - 1) - tail(2:)
    call observed_outflow_source(edges, flux, observed, status, message)
    call ok('two-temperature outflow')
    call other%update(observed, status, message)
    call ok('B with two-temperature outflow')
    plane = other%conditions()
    call plane_checks(plane, 'B with two-temperature outflow')
    call check(plane%branch == 'B' .and. other%accepted_solves() == 2, 'accepted B update')
    call near(plane%plane_potential_v, 10.91937724_dp, 1.e-6_dp, 'B updated plane voltage')
    call round_trip(other, 'B with two-temperature outflow')
  end block

  ! At the transition between A and B neither a valley nor returned electrons are resolved: the root is the layer
  ! without returned electrons, a B whose edge table holds wind electrons only.
  reservoir%electrons = [maxwellian_electrons(20e6_dp, 4.4_dp, 400e3_dp)]
  call other%initialize(reservoir, solver, status, message)
  call ok('initialize at the transition')
  plane = other%conditions()
  call plane_checks(plane, 'B without returned electrons')
  call check(trim(plane%branch) == 'B', 'the layer at the transition is a B')
  call check(abs(plane%plane_potential_v - 8.817105863_dp) < 1e-6_dp, 'wall at the transition')
  call check(abs(plane%electron_path_minimum_v + 0.442532669_dp) < 1e-6_dp, 'edge at the transition')
  reservoir%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, 400e3_dp)]
  solver%closure = 'crossflow_sphere'
  call other%initialize(reservoir, solver, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'unknown closure')

  ! A plane above the surface: below the valley it sees the same A, above it a plane that is the lowest point (C).
  ! The planes sit on nodes of the layer profile.
  solver%closure = 'crossflow'
  call solve_crossflow_layer(reservoir, direct, status, message)
  call ok('direct surface layer')
  do i = 1, 2
    node = minloc(abs(direct%z_m - merge(0.4_dp, 2.0_dp, i == 1)*direct%minimum_height_m), dim=1)
    associate (height => direct%z_m(node))
      call iteration%initialize_from_wall(reservoir, solver, height, status, message)
      call ok('initialize_from_wall')
      plane = iteration%conditions()
      call plane_checks(plane, 'plane above the surface')
      call check(trim(plane%branch) == merge('A', 'C', i == 1), 'branch seen by the plane')
      phi_at = direct%potential_v(node)
      field_at = direct%electric_field_v_m(node)
      call check(abs(plane%plane_potential_v - phi_at) <= 1e-4_dp, 'plane root reproduces the surface potential')
      ! Above the valley the field is small and the binned turning electrons set it to a few 1e-4 of the wall field.
      call check(abs(plane%plane_field_v_m - field_at) <= 1e-3_dp*abs(direct%electric_field_v_m(1)), &
          'plane root reproduces the surface field')
      if (i == 1) call near(plane%electron_path_minimum_v, direct%minimum_potential_v, 1e-6_dp, &
          'plane below the valley keeps it')
      ! Following the surface and the plane root of a nearby reservoir gives the same plane.
      associate (moved => reservoir)
        moved%ion_entry_speed_mps = 0.999_dp*400e3_dp
        moved%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, moved%ion_entry_speed_mps)]
        call other%initialize_from_wall(moved, solver, height, status, message)
        call ok('surface of a nearby reservoir')
        moved%ion_entry_speed_mps = 400e3_dp
        moved%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, 400e3_dp)]
      end associate
      call restored%initialize_from_wall(reservoir, solver, height, status, message, start=other)
      call ok('initialize_from_wall from a nearby reservoir')
      after = restored%conditions()
      call check(after%branch == plane%branch, 'followed surface keeps the branch')
      call near(after%plane_potential_v, plane%plane_potential_v, 1e-6_dp, 'followed surface potential')
      call near(after%electron_inward_flux_m2_s, plane%electron_inward_flux_m2_s, 1e-6_dp, 'followed surface inward flux')
    end associate
  end do
  call iteration%initialize_from_wall(reservoir, solver, 1e5_dp, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'plane outside the inner layer')
  call check_grazing_wind(10.0500893043697_dp, 'C')
  call check_grazing_wind(10.9134_dp, 'A')

  ! Daytime crossflow and crossflow_linear with drifting 3D kappa=4.5 electrons (Te_kin=12 eV -> T_core=8 eV)
  ! and optional surface secondaries.
  block
    type(fixed_reservoir_input) :: kappa_wind
    type(fixed_reservoir_solver) :: cf_solver
    type(fixed_reservoir_matching_iteration) :: cf_iter, cf_wall
    type(fixed_reservoir_matching_conditions) :: cf_c, cf_lin_c, cf_sec_c, cf_plane_c
    type(fixed_reservoir_matching_conditions), allocatable :: cf_cand(:)
    type(diurnal_input) :: d_in
    type(diurnal_sheath) :: d_out
    real(dp) :: pe_flux

    pe_flux = 64.e6_dp*sqrt(2.0_dp*qe*2.2_dp/me)/(2.0_dp*sqrt(pi))
    kappa_wind%electrons = [kappa_electrons(8.7e6_dp, 8.0_dp, 4.5_dp, 468.e3_dp)]
    kappa_wind%ion_density_m3 = 8.7e6_dp
    kappa_wind%ion_entry_speed_mps = 468.e3_dp
    kappa_wind%ion_temperature_ev = 0.0_dp
    kappa_wind%emission = maxwellian_flux(pe_flux, 2.2_dp)
    cf_solver%closure = 'crossflow'
    call cf_iter%initialize(kappa_wind, cf_solver, status, message)
    call ok('crossflow kappa initialize')
    cf_c = cf_iter%conditions()
    call check(cf_c%electrons(1)%kappa == 4.5_dp, 'crossflow kappa metadata kept')
    call plane_checks(cf_c, 'crossflow kappa')

    ! Must match solve_diurnal_sheath with crossflow_kappa=.true. to machine tolerance.
    d_in = diurnal_input(density_m3=8.7e6_dp, electron_temperature_ev=12.0_dp, speed_mps=468.e3_dp, &
        zenith_photo_flux_m2_s=pe_flux, rarefaction_kappa=4.5_dp, crossflow_kappa=.true.)
    call solve_diurnal_sheath(d_in, 90.0_dp, d_out, status, message)
    call ok('diurnal crossflow kappa reference')
    call near(cf_c%plane_potential_v, d_out%crossflow%wall_potential_v, 1.e-11_dp, 'crossflow kappa wall vs diurnal')
    call near(cf_c%electron_path_minimum_v, d_out%crossflow%minimum_potential_v, 1.e-11_dp, 'crossflow kappa min vs diurnal')

    ! crossflow_linear with kappa also solves and closes current.
    cf_solver%closure = 'crossflow_linear'
    call cf_iter%initialize(kappa_wind, cf_solver, status, message)
    call ok('crossflow_linear kappa initialize')
    cf_lin_c = cf_iter%conditions()
    call plane_checks(cf_lin_c, 'crossflow_linear kappa')

    ! Prescribed plane potential with frozen kappa exterior works.
    cf_solver%closure = 'crossflow'
    call matching_states_at(kappa_wind, cf_solver, cf_c%plane_potential_v - 1.0_dp, cf_cand, status, message, frozen=cf_c)
    call ok('crossflow kappa frozen states')
    call check(size(cf_cand) >= 1, 'crossflow kappa has frozen candidate')

    ! Optional secondaries on crossflow input match diurnal crossflow_secondaries and fold into plane source.
    kappa_wind%secondaries = rarefaction_secondaries(peak_yield=1.2_dp, peak_energy_ev=350.0_dp, temperature_ev=3.0_dp)
    call cf_iter%initialize(kappa_wind, cf_solver, status, message)
    call ok('crossflow kappa+SEE initialize')
    cf_sec_c = cf_iter%conditions()
    call plane_checks(cf_sec_c, 'crossflow kappa+SEE')
    call check(cf_sec_c%emitted_outward_flux_m2_s > cf_c%emitted_outward_flux_m2_s, 'crossflow SEE adds emitted flux')
    call cf_wall%initialize_from_wall(kappa_wind, cf_solver, 0.05_dp, status, message, potential_tolerance_v=1.e-2_dp)
    call ok('crossflow kappa+SEE initialize_from_wall')
    cf_plane_c = cf_wall%conditions()
    call plane_checks(cf_plane_c, 'crossflow kappa+SEE plane')
  end block

  print *, 'Steady matching conditions and iteration checks passed.'

contains

  subroutine check_grazing_wind(elevation, branch)
    real(dp), intent(in) :: elevation
    character, intent(in) :: branch
    type(fixed_reservoir_input) :: wind
    type(fixed_reservoir_solver) :: crossflow
    type(fixed_reservoir_matching_iteration) :: match
    type(fixed_reservoir_matching_conditions) :: root
    real(dp) :: mu, electrons, ions
    mu = sin(elevation*pi/180)
    wind%electrons = [maxwellian_electrons(15.e6_dp, 10._dp, 400.e3_dp*mu)]
    wind%ion_density_m3 = 15.e6_dp
    wind%ion_entry_speed_mps = 400.e3_dp*mu
    wind%ion_temperature_ev = 10._dp
    wind%emission = maxwellian_flux(4.5e-6_dp*mu/qe, 2.2_dp)
    call match%initialize_from_wall(wind, crossflow, 148.492424e-6_dp, status, message)
    call ok('grazing inlet')
    root = match%conditions()
    call check(root%branch == branch, 'grazing branch')
    electrons = plane_electron_inward_flux_m2_s(root, root%plane_potential_v, me)
    ions = wind%ion_density_m3*wind%ion_entry_speed_mps
    call near(electrons, ions + root%emitted_escape_flux_m2_s, 2.e-9_dp, 'relative grazing flux balance')
  end subroutine check_grazing_wind

  !> Zero current from the plane fluxes, and plane functions consistent with the stored fluxes.
  subroutine plane_checks(conditions, label)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    character(len=*), intent(in) :: label
    real(dp) :: electron_current
    call check(conditions%valid, label//' valid')
    call check(size(conditions%replaced_return_flux_m2_s) == 0, label//' replaces nothing')
    electron_current = qe*(conditions%electron_inward_flux_m2_s + conditions%emitted_reflected_flux_m2_s &
        - conditions%emitted_outward_flux_m2_s)
    ! The layer's root tolerance: about 1e-8 of the ion current for a binned plane source.
    call check(abs(electron_current - qe*conditions%ion_inward_flux_m2_s) <= 1e-7_dp*qe*conditions%ion_inward_flux_m2_s, &
        label//' zero current from plane fluxes')
    call near(conditions%net_current_a_m2 + qe*conditions%ion_inward_flux_m2_s, electron_current, 1e-12_dp, &
        label//' stored net current')
    call near(plane_electron_inward_flux_m2_s(conditions, conditions%plane_potential_v, me), &
        conditions%electron_inward_flux_m2_s, 1e-14_dp, label//' plane inward flux')
    call near(plane_electron_access_energy_ev(conditions, conditions%plane_potential_v), &
        -min(conditions%plane_potential_v, conditions%electron_path_minimum_v), 1e-14_dp, label//' access')
    call near(plane_electron_reflection_threshold_ev(conditions, conditions%plane_potential_v), &
        plane_electron_escape_threshold_ev(conditions, conditions%plane_potential_v), 1e-14_dp, &
        label//' no replacement window')
    call near(conditions%emitted_reflected_flux_m2_s, conditions%emitted_return_flux_m2_s, 1e-12_dp, &
        label//' every return is a reflection')
  end subroutine plane_checks

  subroutine round_trip(source_iteration, label)
    type(fixed_reservoir_matching_iteration), intent(in) :: source_iteration
    character(len=*), intent(in) :: label
    type(fixed_reservoir_matching_conditions) :: saved, back
    type(fixed_reservoir_solver) :: changed
    integer :: k
    saved = source_iteration%conditions()
    do k = 1, 2
      open (newunit=unit, status='scratch', form='unformatted', access=trim(accesses(k)))
      call source_iteration%write_state(unit, status, message)
      call ok(label//' write_state')
      rewind (unit)
      call restored%read_state(unit, reservoir, solver, status, message)
      call ok(label//' read_state')
      back = restored%conditions()
      call near(back%plane_potential_v, saved%plane_potential_v, 1e-12_dp, label//' restored wall')
      call near(back%electron_inward_flux_m2_s, saved%electron_inward_flux_m2_s, 1e-12_dp, label//' restored inflow')
      call check(trim(back%branch) == trim(saved%branch), label//' restored branch')
      call check(restored%accepted_solves() == source_iteration%accepted_solves(), label//' restored counter')
      rewind (unit)
      changed = solver
      changed%closure = merge('crossflow_linear', 'crossflow       ', trim(solver%closure) == 'crossflow')
      call restored%read_state(unit, reservoir, changed, status, message)
      call check(status == SHEATH_INVALID_ARGUMENT, label//' other closure rejected')
      close (unit)
    end do
  end subroutine round_trip

  type(emission_source) function maxwellian_flux(outward, temperature) result(source)
    real(dp), intent(in) :: outward, temperature
    source = maxwellian_emission(2.0_dp*sqrt(pi)*outward/sqrt(2.0_dp*qe*temperature/me), temperature)
  end function maxwellian_flux

  subroutine ok(label)
    character(len=*), intent(in) :: label
    call check(status == SHEATH_OK, label)
  end subroutine ok

  subroutine check(condition, label)
    logical, intent(in) :: condition
    character(len=*), intent(in) :: label
    if (.not. condition) then
      print *, 'FAIL: ', label, ' ', trim(message)
      error stop 1
    end if
  end subroutine check

  subroutine near(actual, expected, tolerance, label)
    real(dp), intent(in) :: actual, expected, tolerance
    character(len=*), intent(in) :: label
    if (.not. (ieee_is_finite(actual) .and. abs(actual - expected) <= tolerance*max(abs(expected), tiny(1.0_dp)))) then
      print *, 'FAIL: ', label, actual, expected
      error stop 1
    end if
  end subroutine near
end program test_steady_matching
