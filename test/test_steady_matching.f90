! SPDX-License-Identifier: MIT
! Steady sphere and disk closures on a matching plane: conditions against a direct solve, zero current from the plane
! fluxes and the edge table, the default geometry, updates, checkpoints, the plane above the surface, and rejections.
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
  type(steady_sheath) :: direct
  type(emission_source) :: observed
  real(dp), allocatable :: edges(:), flux(:)
  real(dp) :: barrier, phi_at, field_at, lowest
  integer(i32) :: status
  integer :: unit, i
  character(len=1024) :: message
  character(len=10), parameter :: accesses(2) = ['stream    ', 'sequential']

  reservoir%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, 400e3_dp)]
  reservoir%ion_density_m3 = 20e6_dp
  reservoir%ion_entry_speed_mps = 400e3_dp
  reservoir%ion_temperature_ev = 10.0_dp
  reservoir%emission = maxwellian_flux(36e-6_dp/qe, 2.2_dp)

  ! The default closure is the steady sphere with the lunar radius, a 330.9 km/s drift and the Sun at the zenith.
  call check(trim(solver%closure) == 'steady_sphere', 'default closure')
  call near(solver%radius_m, 1737.4e3_dp, 1e-15_dp, 'default radius')
  call near(solver%transverse_speed_mps, 468e3_dp*sqrt(0.5_dp), 1e-15_dp, 'default transverse speed')
  call check(solver%solar_cosine == 1.0_dp, 'default solar cosine')
  call check(solver%radius_m == STEADY_DEFAULT_RADIUS_M .and. &
      solver%transverse_speed_mps == STEADY_DEFAULT_TRANSVERSE_SPEED_MPS .and. &
      solver%solar_cosine == STEADY_DEFAULT_SOLAR_COSINE, 'solver defaults are the public constants')
  call iteration%update(reservoir%emission, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'update needs initialization')
  call iteration%initialize(reservoir, solver, status, message)
  call ok('default initialize')
  before = iteration%conditions()
  call solve_steady_sphere(reservoir, direct, status, message)
  call ok('direct default sphere')
  call check(direct%radius_m == STEADY_DEFAULT_RADIUS_M .and. &
      direct%transverse_speed_mps == STEADY_DEFAULT_TRANSVERSE_SPEED_MPS .and. &
      direct%solar_cosine == STEADY_DEFAULT_SOLAR_COSINE, 'direct solve keeps the default geometry')
  call check(trim(before%closure) == 'steady_sphere' .and. trim(before%branch) == 'A', 'sphere A')
  call near(before%plane_potential_v, direct%layer%wall_potential_v, 1e-14_dp, 'wall of the direct solve')
  call near(before%plane_field_v_m, direct%layer%electric_field_v_m(1), 1e-14_dp, 'wall field of the direct solve')
  call near(before%electron_path_minimum_v, direct%layer%minimum_potential_v, 1e-14_dp, 'valley on the path')
  call near(before%emitted_escape_flux_m2_s, direct%layer%escaping_flux_m2_s, 1e-9_dp, 'escape over the valley')
  call check(before%plane_field_v_m > 0.0_dp, 'A field points away from the wall')
  call plane_checks(before, 'default sphere')

  ! The edge table carries the whole incoming distribution; the barrier over the valley is one of its edges.
  edges = before%exterior_inward_energy_edges_ev
  flux = before%exterior_inward_flux_m2_s
  call near(edges(1), -direct%layer%edge_potential_v, 1e-14_dp, 'table starts at the edge')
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
  call plane_checks(after, 'updated sphere')
  call check(after%plane_potential_v < before%plane_potential_v, 'cooler, weaker source lowers the wall')
  call check(iteration%accepted_solves() == 2, 'accepted update counted')
  call near(iteration%relative_change(), 0.1_dp, 1e-6_dp, 'relative flux change')
  call round_trip(iteration, 'sphere')

  ! An explicit branch accepts only that root; B belongs to no steady closure.
  call other%initialize(reservoir, solver, status, message, branch='C')
  call check(status == SHEATH_NO_PHYSICAL_SOLUTION, 'strong emission has no steady C')
  plane = other%conditions()
  call check(.not. plane%valid, 'failed start leaves the iteration uninitialized')
  call other%initialize(reservoir, solver, status, message, branch='B')
  call check(status == SHEATH_INVALID_ARGUMENT, 'B is not a steady branch')
  call matching_states_at(reservoir, solver, 1.0_dp, candidates, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT .and. size(candidates) == 0, 'no prescribed plane potential')

  ! Weak emission: the wall is the lowest potential, every emitted electron escapes, explicit C.
  solver%transverse_speed_mps = 400e3_dp
  solver%solar_cosine = sqrt(0.5_dp)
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

  ! Disk closure, and a geometry without transverse flow is rejected.
  solver%closure = 'steady_disk'
  reservoir%emission = maxwellian_flux(36e-6_dp/qe, 2.2_dp)
  call other%initialize(reservoir, solver, status, message)
  call ok('disk initialize')
  plane = other%conditions()
  call check(trim(plane%closure) == 'steady_disk', 'disk closure name')
  call plane_checks(plane, 'disk')
  call solve_steady_disk(reservoir, direct, status, message, solver%radius_m, solver%transverse_speed_mps)
  call ok('direct disk')
  call near(plane%plane_potential_v, direct%layer%wall_potential_v, 1e-14_dp, 'disk wall of the direct solve')
  solver%transverse_speed_mps = 0.0_dp
  call other%initialize(reservoir, solver, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'no transverse flow')

  ! A plane above the surface: below the valley it sees the same A, above it a plane that is the lowest point (C).
  solver%closure = 'steady_sphere'
  solver%transverse_speed_mps = 400e3_dp
  call solve_steady_sphere(reservoir, direct, status, message, solver%radius_m, solver%transverse_speed_mps, &
      solver%solar_cosine)
  call ok('direct surface sphere')
  do i = 1, 2
    associate (height => merge(0.4_dp, 2.0_dp, i == 1)*direct%layer%minimum_height_m)
      call iteration%initialize_from_wall(reservoir, solver, height, status, message)
      call ok('initialize_from_wall')
      plane = iteration%conditions()
      call plane_checks(plane, 'plane above the surface')
      call check(trim(plane%branch) == merge('A', 'C', i == 1), 'branch seen by the plane')
      call layer_at(direct, height, phi_at, field_at, lowest)
      call check(abs(plane%plane_potential_v - phi_at) <= 1e-4_dp, 'plane root reproduces the surface potential')
      ! Above the valley the field is small and the binned turning electrons set it to a few 1e-4 of the wall field.
      call check(abs(plane%plane_field_v_m - field_at) <= 1e-3_dp*abs(direct%layer%electric_field_v_m(1)), &
          'plane root reproduces the surface field')
      if (i == 1) call near(plane%electron_path_minimum_v, direct%layer%minimum_potential_v, 1e-6_dp, &
          'plane below the valley keeps it')
    end associate
  end do
  call iteration%initialize_from_wall(reservoir, solver, 1e5_dp, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'plane outside the inner layer')
  print *, 'Steady sphere and disk matching conditions and iteration checks passed.'

contains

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
      changed%closure = 'steady_disk'
      call restored%read_state(unit, reservoir, changed, status, message)
      call check(status == SHEATH_INVALID_ARGUMENT, label//' other closure rejected')
      close (unit)
    end do
  end subroutine round_trip

  !> Potential, field and lowest potential below height on the inner layer of a steady root.
  subroutine layer_at(root, height, phi_at, field_at, lowest)
    type(steady_sheath), intent(in) :: root
    real(dp), intent(in) :: height
    real(dp), intent(out) :: phi_at, field_at, lowest
    type(steady_profile) :: profile
    call root%profile_at([height], profile, status, message)
    call ok('profile at the plane')
    phi_at = profile%potential_v(1)
    field_at = profile%electric_field_v_m(1)
    lowest = min(root%layer%minimum_potential_v, phi_at)
  end subroutine layer_at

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
