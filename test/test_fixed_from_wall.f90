! SPDX-License-Identifier: MIT
! Fixed-reservoir iteration started from the surface solution on a matching plane: the plane root reproduces the
! surface profile at the plane, the plane source carries the electrons crossing it upward, and updates continue.
program test_fixed_from_wall
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  real(dp), parameter :: plane_height = 8.5_dp
  type(fixed_reservoir_input) :: reservoir, plane_input
  type(fixed_reservoir_solver) :: solver, surface_solver
  type(fixed_reservoir_matching_iteration) :: iteration, restored
  type(fixed_reservoir_matching_conditions) :: plane, after
  type(finite_column_result) :: column, direct
  type(presheath_result) :: outer
  type(emission_source) :: source
  integer(i32) :: status
  integer :: unit
  character(len=1024) :: message
  real(dp) :: phi, field, expected

  ! Quasi-1D box: 10 eV electrons drifting 400 km/s toward the surface, 2.2 eV photoemission of 36 uA/m^2.
  reservoir%electrons = [maxwellian_electrons(2e7_dp, 10.0_dp, 4e5_dp)]
  reservoir%ion_density_m3 = 2e7_dp
  reservoir%ion_entry_speed_mps = 4e5_dp
  reservoir%ion_temperature_ev = 10.0_dp
  reservoir%ion_mass_kg = me/0.000544617021778308_dp
  reservoir%electron_mass_kg = me
  reservoir%emission = maxwellian_emission(2.0_dp*sqrt(pi)*36e-6_dp/qe/sqrt(2.0_dp*qe*2.2_dp/me), 2.2_dp)

  ! Finite column 48 m above the plane: the surface valley lies above the plane, which sees branch A.
  solver%closure = 'finite_column'
  solver%height_m = 48.0_dp
  solver%column_points = 257
  call iteration%initialize_from_wall(reservoir, solver, plane_height, status, message)
  call ok('column from the surface')
  plane = iteration%conditions()
  call surface_column(plane_height)
  call check(column%branch == 'A' .and. column%minimum_height_m > plane_height, 'surface valley above the plane')
  call check(trim(plane%branch) == 'A', 'plane sees A')
  call near(plane%plane_potential_v, -2.016_dp, 2e-3_dp, 'plane potential of the box')
  call near(plane%plane_potential_v, phi, 1e-3_dp, 'plane root on the surface profile')
  call near(plane%plane_field_v_m, field, 1e-3_dp, 'plane field on the surface profile')
  call near(plane%electron_path_minimum_v, column%minimum_potential_v, 1e-4_dp, 'surface valley on the plane path')
  source = iteration%source()
  call check(.not. source%is_binned(), 'monotone descent keeps a Maxwellian')
  expected = 36e-6_dp/qe*exp(-(column%wall_potential_v - plane%plane_potential_v)/2.2_dp)
  call near(plane%emitted_outward_flux_m2_s/expected, 1.0_dp, 1e-4_dp, 'surface emission above the descent')
  call zero_current(plane, 'column plane')

  call iteration%update(source, status, message)
  call ok('column update with the plane source')
  after = iteration%conditions()
  call check(trim(after%branch) == 'A' .and. iteration%accepted_solves() == 2, 'update continues A')
  call near(after%plane_potential_v, plane%plane_potential_v, 1e-9_dp, 'update keeps the root')
  call near(iteration%relative_change(), 0.0_dp, 1e-12_dp, 'same source, no change')
  open (newunit=unit, status='scratch', form='unformatted', access='stream')
  call iteration%write_state(unit, status, message)
  call ok('write_state')
  rewind (unit)
  call restored%read_state(unit, reservoir, solver, status, message)
  call ok('read_state')
  close (unit)
  after = restored%conditions()
  call near(after%plane_potential_v, plane%plane_potential_v, 1e-9_dp, 'restored root')

  ! The auto search of the plane problem passes over C, which cannot span the column, to the same A root.
  plane_input = reservoir
  plane_input%emission = source
  call solver%solve_finite_column(plane_input, direct, status, message, branch='C')
  call check(status == SHEATH_NO_PHYSICAL_SOLUTION, 'negative wall cannot span the column')
  call solver%solve_finite_column(plane_input, direct, status, message)
  call ok('auto plane column')
  call check(direct%branch == 'A', 'auto finds A')
  call near(direct%wall_potential_v, plane%plane_potential_v, 1e-12_dp, 'auto finds the plane root')
  call check(direct%monotone_max_height_m < solver%height_m, 'monotone limit below the column height')

  ! Plane above the valley: the plane sees a monotone rise (C); its source adds the far electrons turning below it.
  call iteration%initialize_from_wall(reservoir, solver, 20.0_dp, status, message)
  call ok('column plane above the valley')
  plane = iteration%conditions()
  call surface_column(20.0_dp)
  call check(column%branch == 'A' .and. column%minimum_height_m < 20.0_dp, 'surface valley below the plane')
  call check(trim(plane%branch) == 'C', 'plane sees C')
  call near(plane%plane_potential_v, phi, 1e-3_dp, 'plane root above the valley')
  source = iteration%source()
  call check(source%is_binned(), 'turning far electrons are tabulated')
  expected = column%escaping_flux_m2_s + plane_electron_inward_flux_m2_s(plane, plane%plane_potential_v, me) &
      - plane_electron_inward_flux_m2_s(plane, column%minimum_potential_v, me)
  call near(plane%emitted_outward_flux_m2_s/expected, 1.0_dp, 1e-5_dp, 'escaping and turning electrons')
  call zero_current(plane, 'plane above the valley')
  call iteration%update(source, status, message)
  call ok('update above the valley')
  after = iteration%conditions()
  call near(after%plane_potential_v, plane%plane_potential_v, 1e-9_dp, 'update keeps C')

  call iteration%initialize_from_wall(reservoir, solver, plane_height, status, message, potential_tolerance_v=1e-12_dp)
  call check(status == SHEATH_NUMERICAL_FAILURE, 'inconsistent plane root reported')
  plane = iteration%conditions()
  call check(.not. plane%valid, 'no conditions after a failed start')
  call iteration%update(source, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'failed start leaves the iteration uninitialized')
  call iteration%initialize_from_wall(reservoir, solver, 0.0_dp, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'plane height must be positive')

  ! Presheath: the same plane state as a direct surface solve.
  solver%closure = 'presheath'
  solver%presheath_order = 24
  solver%far_tau = 10.0_dp
  call iteration%initialize_from_wall(reservoir, solver, plane_height, status, message)
  call ok('presheath from the surface')
  plane = iteration%conditions()
  call solver%solve_presheath(reservoir, 'A', outer, status, message)
  call ok('surface presheath')
  call sample(outer%sheath_z_m, outer%sheath_potential_v, outer%sheath_field_v_m, plane_height)
  call check(trim(plane%branch) == 'A', 'presheath plane sees A')
  call near(plane%plane_potential_v, -2.021_dp, 2e-3_dp, 'presheath plane potential of the box')
  call near(plane%plane_potential_v, phi, 1e-3_dp, 'presheath plane root on the surface profile')
  call near(plane%plane_field_v_m, field, 1e-3_dp, 'presheath plane field on the surface profile')
  call zero_current(plane, 'presheath plane')
  source = iteration%source()
  call iteration%update(source, status, message)
  call ok('presheath update with the plane source')
  after = iteration%conditions()
  call near(after%plane_potential_v, plane%plane_potential_v, 1e-9_dp, 'presheath update keeps the root')
  call iteration%initialize_from_wall(reservoir, solver, 1e3_dp, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'plane beyond the collisionless sheath')

  ! Plane 2 m above the surface valley: the plane is the lowest point of its own problem (C), with the
  ! electron-rich layer of the valley inside its sheath. The C edge is the ion-rich-to-neutral point above it.
  call iteration%initialize_from_wall(reservoir, solver, 12.0_dp, status, message)
  call ok('presheath plane just above the valley')
  plane = iteration%conditions()
  call sample(outer%sheath_z_m, outer%sheath_potential_v, outer%sheath_field_v_m, 12.0_dp)
  call check(trim(plane%branch) == 'C', 'presheath plane above the valley sees C')
  call near(plane%plane_potential_v, phi, 1e-3_dp, 'presheath C root on the surface profile')
  call near(plane%plane_field_v_m, field, 2e-3_dp, 'presheath C field on the surface profile')
  call zero_current(plane, 'presheath plane above the valley')

  call continuation('finite_column')
  call continuation('presheath')
  print *, 'Fixed-reservoir start from the surface checks passed.'

contains

  !> A and C are one zero-current family on a negative plane: with 3% less plane emission the valley above the plane
  !! is gone and the plane is the lowest point (C, E(H+) < 0); with the emission restored the update returns to the
  !! same A root. Both closures put the C plane where every emitted electron escapes for zero current.
  subroutine continuation(closure)
    character(len=*), intent(in) :: closure
    type(fixed_reservoir_matching_iteration) :: follow
    type(fixed_reservoir_matching_conditions) :: start, weak, back
    type(fixed_reservoir_matching_conditions), allocatable :: candidates(:)
    type(emission_source) :: plane_source, reduced
    type(fixed_reservoir_solver) :: column_solver
    real(dp) :: density
    solver%closure = closure
    call follow%initialize_from_wall(reservoir, solver, plane_height, status, message)
    call ok(closure//' start for the continuation')
    start = follow%conditions()
    call check(trim(start%branch) == 'A' .and. start%plane_field_v_m > 0.0_dp, closure//' starts on A')
    plane_source = follow%source()
    density = 2.0_dp*sqrt(pi)*start%emitted_outward_flux_m2_s/sqrt(2.0_dp*qe*2.2_dp/me)
    reduced = maxwellian_emission(0.97_dp*density, 2.2_dp)
    call follow%update(reduced, status, message)
    call ok(closure//' update with less emission')
    weak = follow%conditions()
    call check(trim(weak%branch) == 'C' .and. weak%plane_field_v_m < 0.0_dp, closure//' turns into C')
    call zero_current(weak, closure//' C')
    plane_input = reservoir
    plane_input%emission = reduced
    column_solver = solver
    column_solver%closure = 'finite_column'
    call column_solver%solve_finite_column(plane_input, direct, status, message, branch='C')
    call ok(closure//' column C with the same source')
    call near(weak%plane_potential_v, direct%wall_potential_v, 1e-9_dp, closure//' C plane of the escape balance')
    call matching_states_at(plane_input, solver, weak%plane_potential_v + 0.05_dp, candidates, status, message)
    call ok(closure//' states at a prescribed plane potential above the C root')
    call check(any(candidates%branch == 'C'), closure//' C state at the prescribed plane potential')
    if (closure == 'presheath') then
      call solver%solve_presheath(plane_input, 'B_nw', outer, status, message)
      call check(status == SHEATH_NO_PHYSICAL_SOLUTION, 'no monotone outer solution when all emission escapes at 0 V')
    end if
    call follow%update(plane_source, status, message)
    call ok(closure//' update with the emission restored')
    back = follow%conditions()
    call check(trim(back%branch) == 'A', closure//' returns to A')
    call near(back%plane_potential_v, start%plane_potential_v, 1e-9_dp, closure//' returns to the same root')
  end subroutine continuation

  !> Surface column through the plane at height (column above the plane unchanged), sampled at the plane.
  subroutine surface_column(height)
    real(dp), intent(in) :: height
    surface_solver = solver
    surface_solver%height_m = height + solver%height_m
    call surface_solver%solve_finite_column(reservoir, column, status, message)
    call ok('surface column')
    call sample(column%z_m, column%potential_v, column%field_v_m, height)
  end subroutine surface_column

  !> Linear interpolation of a profile at height into phi and field.
  subroutine sample(z, potential, electric, height)
    real(dp), intent(in) :: z(:), potential(:), electric(:), height
    real(dp) :: t
    integer :: i
    i = 1
    do while (z(i + 1) <= height)
      i = i + 1
    end do
    t = (height - z(i))/(z(i + 1) - z(i))
    phi = potential(i) + t*(potential(i + 1) - potential(i))
    field = electric(i) + t*(electric(i + 1) - electric(i))
  end subroutine sample

  !> Zero current from the plane flux sums.
  subroutine zero_current(conditions, label)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    character(len=*), intent(in) :: label
    real(dp) :: electrons
    electrons = conditions%electron_inward_flux_m2_s + sum(conditions%replaced_return_flux_m2_s) &
        + conditions%emitted_reflected_flux_m2_s - conditions%emitted_outward_flux_m2_s
    call check(abs(electrons - conditions%ion_inward_flux_m2_s) <= 1e-9_dp*conditions%ion_inward_flux_m2_s, &
        label//' zero current')
  end subroutine zero_current

  subroutine ok(label)
    character(len=*), intent(in) :: label
    call check(status == SHEATH_OK, label)
  end subroutine ok

  subroutine near(actual, wanted, tolerance, label)
    real(dp), intent(in) :: actual, wanted, tolerance
    character(len=*), intent(in) :: label
    if (abs(actual - wanted) > tolerance) then
      print *, 'FAIL: ', label, actual, wanted
      error stop 1
    end if
  end subroutine near

  subroutine check(condition, label)
    logical, intent(in) :: condition
    character(len=*), intent(in) :: label
    if (.not. condition) then
      print *, 'FAIL: ', label, ' ', trim(message)
      error stop 1
    end if
  end subroutine check

end program test_fixed_from_wall
