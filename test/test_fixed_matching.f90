! SPDX-License-Identifier: MIT
! Fixed-reservoir plane conditions and iteration: zero current from independent flux sums, plane functions,
! continuation from observed sources, state kept on failure and checkpoint round trips.
program test_fixed_matching
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  type(fixed_reservoir_solver) :: solver
  type(fixed_reservoir_input) :: reservoir
  type(fixed_reservoir_matching_iteration) :: iteration, restored, weak
  type(fixed_reservoir_matching_conditions) :: before, after, plane
  type(finite_column_result) :: column
  type(emission_source) :: observed, strong, kept
  real(dp), allocatable :: edges(:), flux(:)
  integer(i32) :: status
  integer :: unit, i
  character(len=1024) :: message
  character(len=10), parameter :: accesses(2) = ['stream    ', 'sequential']

  reservoir%electrons = [maxwellian_electrons(20e6_dp, 4.0_dp, 400e3_dp)]
  reservoir%ion_density_m3 = 20e6_dp
  reservoir%ion_entry_speed_mps = 400e3_dp
  reservoir%ion_temperature_ev = 10.0_dp
  reservoir%emission = maxwellian_flux(36e-6_dp/qe, 2.2_dp)
  edges = log_energy_edges()
  flux = 0.9_dp*36e-6_dp/qe*(exp(-edges(:size(edges) - 1)/2.0_dp) - exp(-edges(2:)/2.0_dp))
  call observed_outflow_source(edges, flux, observed, status, message)
  call ok('observed source')

  ! Finite column: conditions equal a direct solve and carry zero current.
  solver%closure = 'finite_column'
  solver%height_m = 56.5_dp
  solver%column_points = 257
  call iteration%update(observed, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'update needs initialization')
  call iteration%initialize(reservoir, solver, status, message)
  call ok('column initialize')
  before = iteration%conditions()
  call solver%solve_finite_column(reservoir, column, status, message)
  call ok('direct column')
  call check(before%valid .and. trim(before%branch) == column%branch, 'same branch as a direct solve')
  call near(before%plane_potential_v, column%wall_potential_v, 1e-14_dp, 'same wall as a direct solve')
  call near(before%electron_path_minimum_v, column%minimum_potential_v, 1e-14_dp, 'column valley on the path')
  call plane_checks(before, 'column')
  call iteration%update(observed, status, message)
  call ok('column update')
  after = iteration%conditions()
  call plane_checks(after, 'updated column')
  call check(after%plane_potential_v < before%plane_potential_v, 'cooler, weaker source lowers the wall')
  call check(iteration%accepted_solves() == 2, 'accepted update counted')
  call near(iteration%relative_change(), 0.1_dp, 1e-6_dp, 'relative flux change')
  kept = iteration%source()
  call check(kept%is_binned(), 'observed source kept')
  call round_trip(iteration, 'column')

  ! Presheath C with an explicit branch keeps its state when a stronger source has no negative wall.
  solver%closure = 'presheath'
  solver%presheath_order = 48
  solver%far_tau = 10.0_dp
  reservoir%emission = maxwellian_flux(0.3e-6_dp/qe, 2.2_dp)
  call weak%initialize(reservoir, solver, status, message, branch='C')
  call ok('presheath C initialize')
  before = weak%conditions()
  call plane_checks(before, 'C')
  call check(before%plane_potential_v < 0.0_dp .and. before%plane_field_v_m < 0.0_dp, 'C wall and field negative')
  call near(before%emitted_escape_flux_m2_s, before%emitted_outward_flux_m2_s, 1e-14_dp, 'C emission escapes')
  strong = maxwellian_flux(36e-6_dp/qe, 2.2_dp)
  call weak%update(strong, status, message)
  call check(status /= SHEATH_OK, 'explicit C fails for strong emission')
  after = weak%conditions()
  call check(after%plane_potential_v == before%plane_potential_v .and. weak%accepted_solves() == 1, &
      'failed update keeps the accepted state')
  call weak%initialize(reservoir, solver, status, message, branch='B')
  call check(status == SHEATH_INVALID_ARGUMENT, 'B is not a presheath branch')

  ! Presheath auto with an outer valley: replaced electrons return and still close the current.
  solver%presheath_nodes = 33
  reservoir%emission = strong
  call iteration%initialize(reservoir, solver, status, message)
  call ok('presheath initialize')
  before = iteration%conditions()
  call check(trim(before%branch) == 'B_out', 'auto starts with B_out on the B side')
  call plane_checks(before, 'B_out')
  call check(size(before%replaced_return_flux_m2_s) > 0, 'B_out returns replaced electrons')
  call check(before%electron_reflection_potential_v > before%electron_path_minimum_v, 'band above the valley')
  call check(plane_electron_reflection_threshold_ev(before, before%plane_potential_v) < &
      plane_electron_escape_threshold_ev(before, before%plane_potential_v), 'replacement window below escape')
  call near(before%replaced_return_energy_edges_ev(1), -before%electron_reflection_potential_v, 1e-12_dp, &
      'table starts at the band')
  call near(before%replaced_return_energy_edges_ev(size(before%replaced_return_energy_edges_ev)), &
      -before%electron_path_minimum_v, 1e-12_dp, 'table ends at the valley')
  call iteration%update(observed, status, message)
  call ok('presheath update')
  after = iteration%conditions()
  call check(trim(after%branch) == 'B_out', 'update continues B_out')
  call plane_checks(after, 'updated B_out')
  call round_trip(iteration, 'B_out')

  ! Twilight rarefaction matching from a wall above a matching plane, then updated with observed binned outflow
  ! spectra in Type A (valley) and across C <-> A transitions without falling back to the wall Maxwellian.
  block
    type(fixed_reservoir_input) :: twilight
    type(fixed_reservoir_solver) :: rar_solver
    type(fixed_reservoir_matching_iteration) :: rar_iter
    type(fixed_reservoir_matching_conditions) :: c0, c1, c2, c3
    type(emission_source) :: binned_a, binned_c
    real(dp) :: plane_z, total_pe
    real(dp), allocatable :: e_edges(:), f_a(:), f_c(:)

    twilight%electrons = [maxwellian_electrons(5.e6_dp, 10.0_dp, 0.0_dp)]
    twilight%ion_density_m3 = 5.e6_dp
    twilight%ion_entry_speed_mps = 400.e3_dp*sin(2.5_dp*pi/180.0_dp)
    twilight%ion_temperature_ev = 10.0_dp
    total_pe = (4.5e-6_dp/qe)*sin(2.5_dp*pi/180.0_dp)
    twilight%emission = maxwellian_flux(total_pe, 2.2_dp)
    rar_solver%closure = 'rarefaction'
    plane_z = 1.484924e-4_dp
    call rar_iter%initialize_from_wall(twilight, rar_solver, plane_z, status, message)
    call ok('rarefaction initialize_from_wall')
    c0 = rar_iter%conditions()
    call check(trim(c0%branch) == 'A', 'twilight starts in Type A')
    call check(c0%electron_path_minimum_v < c0%plane_potential_v, 'twilight plane sits above outer valley')
    call plane_checks(c0, 'rarefaction wall init')

    e_edges = log_energy_edges()
    f_a = c0%emitted_outward_flux_m2_s*(0.85_dp*(exp(-e_edges(:size(e_edges) - 1)/2.0_dp) - exp(-e_edges(2:)/2.0_dp)) &
        + 0.15_dp*(exp(-e_edges(:size(e_edges) - 1)/4.5_dp) - exp(-e_edges(2:)/4.5_dp)))
    call observed_outflow_source(e_edges, f_a, binned_a, status, message)
    call ok('binned Type A source')
    call rar_iter%update(binned_a, status, message)
    call ok('rarefaction binned Type A update')
    c1 = rar_iter%conditions()
    call check(trim(c1%branch) == 'A', 'binned twilight update stays in Type A')
    call check(c1%electron_path_minimum_v < c1%plane_potential_v, 'binned twilight keeps outer valley')
    call plane_checks(c1, 'rarefaction binned A')
    kept = rar_iter%source()
    call check(kept%is_binned(), 'rarefaction kept binned Type A source')

    f_c = 0.05_dp*f_a
    call observed_outflow_source(e_edges, f_c, binned_c, status, message)
    call ok('binned Type C source')
    call rar_iter%update(binned_c, status, message)
    call ok('rarefaction A -> C transition')
    c2 = rar_iter%conditions()
    call check(trim(c2%branch) == 'C', 'weak binned twilight source switches to Type C')
    call plane_checks(c2, 'rarefaction binned C')

    call rar_iter%update(binned_a, status, message)
    call ok('rarefaction C -> A transition')
    c3 = rar_iter%conditions()
    call check(trim(c3%branch) == 'A', 'restored binned twilight source returns to Type A')
    call near(c3%plane_potential_v, c1%plane_potential_v, 1.e-6_dp, 'C -> A recovers same Type A potential')
    call plane_checks(c3, 'rarefaction binned C -> A')
    reservoir = twilight
    solver = rar_solver
    call round_trip(rar_iter, 'rarefaction binned A')
  end block

  print *, 'Fixed-reservoir matching conditions and iteration checks passed.'

contains

  !> Zero current from the plane fluxes, and plane functions consistent with the stored fluxes.
  subroutine plane_checks(conditions, label)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    character(len=*), intent(in) :: label
    real(dp) :: electron_current
    call check(conditions%valid, label//' valid')
    electron_current = qe*(conditions%electron_inward_flux_m2_s + sum(conditions%replaced_return_flux_m2_s) &
        + conditions%emitted_reflected_flux_m2_s - conditions%emitted_outward_flux_m2_s)
    call check(abs(electron_current - qe*conditions%ion_inward_flux_m2_s) <= 1e-9_dp*qe*conditions%ion_inward_flux_m2_s, &
        label//' zero current from plane fluxes')
    call near(conditions%net_current_a_m2 + qe*conditions%ion_inward_flux_m2_s, electron_current, 1e-12_dp, &
        label//' stored net current')
    call near(plane_electron_inward_flux_m2_s(conditions, conditions%plane_potential_v, me), &
        conditions%electron_inward_flux_m2_s, 1e-14_dp, label//' plane inward flux')
    call near(plane_electron_access_energy_ev(conditions, conditions%plane_potential_v), &
        -min(conditions%plane_potential_v, conditions%electron_path_minimum_v, 0.0_dp), 1e-14_dp, label//' access')
    call check(plane_electron_reflection_threshold_ev(conditions, conditions%plane_potential_v) <= &
        plane_electron_escape_threshold_ev(conditions, conditions%plane_potential_v), label//' reflection threshold')
    call check(conditions%emitted_reflected_flux_m2_s <= conditions%emitted_return_flux_m2_s*(1.0_dp + 1e-12_dp), &
        label//' reflected part of the return')
    call check(plane_ion_access_energy_ev(conditions, conditions%plane_potential_v) == &
        max(conditions%plane_potential_v, 0.0_dp), label//' ion access')
  end subroutine plane_checks

  subroutine round_trip(source_iteration, label)
    type(fixed_reservoir_matching_iteration), intent(in) :: source_iteration
    character(len=*), intent(in) :: label
    type(fixed_reservoir_matching_conditions) :: saved, back
    type(fixed_reservoir_solver) :: other
    saved = source_iteration%conditions()
    do i = 1, 2
      open (newunit=unit, status='scratch', form='unformatted', access=trim(accesses(i)))
      call source_iteration%write_state(unit, status, message)
      call ok(label//' write_state')
      rewind (unit)
      call restored%read_state(unit, reservoir, solver, status, message)
      call ok(label//' read_state')
      back = restored%conditions()
      call near(back%plane_potential_v, saved%plane_potential_v, 1e-9_dp, label//' restored wall')
      call near(back%emitted_escape_flux_m2_s, saved%emitted_escape_flux_m2_s, 1e-9_dp, label//' restored source')
      call check(restored%accepted_solves() == source_iteration%accepted_solves(), label//' restored counter')
      rewind (unit)
      other = solver
      other%closure = merge('presheath    ', 'finite_column', trim(solver%closure) == 'finite_column')
      call restored%read_state(unit, reservoir, other, status, message)
      call check(status == SHEATH_INVALID_ARGUMENT, label//' other closure rejected')
      if (trim(solver%closure) == 'presheath') then
        rewind (unit)
        other = solver
        other%presheath_replacement = 'distance'
        call restored%read_state(unit, reservoir, other, status, message)
        call check(status == SHEATH_INVALID_ARGUMENT, label//' other replacement law rejected')
      end if
      close (unit)
    end do
    ! A state of an earlier version is not read, whatever follows its version number.
    open (newunit=unit, status='scratch', form='unformatted', access='stream')
    write (unit) 3, [(0.0_dp, i=1, 64)]
    rewind (unit)
    call restored%read_state(unit, reservoir, solver, status, message)
    call check(status == SHEATH_INVALID_ARGUMENT .and. index(message, 'supported version') > 0, &
        label//' earlier state version rejected')
    close (unit)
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
end program test_fixed_matching
