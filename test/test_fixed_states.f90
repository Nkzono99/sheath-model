! SPDX-License-Identifier: MIT
! Fixed-reservoir states at a prescribed plane potential (combined matching): the zero-current roots reappear with
! zero current and the same field, the current changes sign across them, the plane fluxes close the stored
! current, and the combined selection targets the zero-current root.
program test_fixed_states
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  type(fixed_reservoir_solver) :: solver
  type(fixed_reservoir_input) :: reservoir
  type(finite_column_result) :: column
  type(finite_column_result), allocatable :: columns(:)
  type(presheath_result) :: root
  type(presheath_result), allocatable :: solutions(:)
  type(fixed_reservoir_matching_conditions), allocatable :: at_phi(:), grid(:)
  type(fixed_reservoir_matching_conditions) :: zero
  type(outer_well_seed) :: seed
  integer(i32) :: status
  integer :: k, selected, target
  character(len=512) :: message

  ! Finite column: tall column with a valley (A) and a short monotone column (B).
  solver%closure = 'finite_column'
  solver%column_points = 257
  reservoir = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
  solver%height_m = 56.5_dp
  call solver%solve_finite_column(reservoir, column, status, message)
  call ok('zero-current column A')
  call column_family(column, 'A')
  solver%height_m = 10.5_dp
  call solver%solve_finite_column(reservoir, column, status, message)
  call ok('zero-current column B')
  call column_family(column, 'B')
  call solver%solve_finite_column_at_wall(reservoir, column%wall_potential_v, columns, status, message)
  call ok('column at the wall')
  call check(abs(columns(1)%current_residual_a_m2) < 1e-9_dp*ion_current() .and. columns(1)%branch == 'B', &
      'B column at the zero-current wall carries no current')

  ! Negative wall (C) for weak emission.
  reservoir = wind(4.0_dp, maxwellian_flux(0.3e-6_dp/qe))
  solver%height_m = 56.5_dp
  call solver%solve_finite_column(reservoir, column, status, message)
  call ok('zero-current column C')
  call column_family(column, 'C')

  ! A narrow emission bin near 1 eV leaves the shallow valley electron poor; deeper valleys are electron rich and
  ! carry turning profiles at W = 0.
  call narrow_bin_valleys()

  ! Combined selection over a potential grid around the column A root.
  reservoir = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
  call solver%solve_finite_column(reservoir, column, status, message)
  call ok('column A for the grid')
  allocate (grid(0))
  do k = -4, 4
    call matching_states_at(reservoir, solver, column%wall_potential_v + 0.05_dp*k, at_phi, status, message)
    call ok('grid candidates')
    if (k <= 2) call check(find(at_phi, 'A') > 0, 'an A candidate below the valley closure')
    if (k == 4) call check(find(at_phi, 'A') == 0 .and. find(at_phi, 'B') > 0, 'the valley closes into B')
    grid = [grid, at_phi]
  end do
  call check(grid(1)%branch == 'A', 'previous state is A')
  call select_combined_matching_conditions(grid, grid(1), column%wall_field_v_m, 0.01_dp, 1e-3_dp, 0.5_dp, 0.0_dp, &
      selected, target, status, message)
  call ok('combined selection')
  call check(at(0) == target, 'target is the zero-current root')
  call check(at(-2) == selected, 'relaxed half way from the previous potential')
  call select_combined_matching_conditions(grid, grid(1), column%wall_field_v_m, 0.01_dp, 1e-3_dp, 1.0_dp, 0.06_dp, &
      selected, target, status, message)
  call check(status == SHEATH_OK .and. at(-3) == selected, 'step cap limits the move to the next potential')
  call matching_states_at(reservoir, solver, column%wall_potential_v, at_phi, status, message, seed=seed)
  call check(status == SHEATH_INVALID_ARGUMENT, 'finite column takes no seed')

  ! Presheath C and B_out (outer valley) at their zero-current walls.
  solver%closure = 'presheath'
  solver%presheath_order = 48
  solver%far_tau = 10.0_dp
  reservoir = wind(4.0_dp, maxwellian_flux(0.3e-6_dp/qe))
  call solver%solve_presheath(reservoir, 'C', root, status, message)
  call ok('zero-current presheath C')
  call presheath_family(root)
  solver%presheath_nodes = 33
  reservoir = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
  seed%minimum_depth_v = 0.14867_dp
  seed%band_above_minimum_v = 0.00536_dp
  seed%minimum_tau = 0.03918_dp
  seed%escaping_flux_m2_s = 3.2016e12_dp
  call solver%solve_presheath(reservoir, 'B_out', root, status, message, seed)
  call ok('zero-current presheath B_out')
  call presheath_family(root)
  call solver%solve_presheath_at_wall(reservoir, root%wall_potential_v + 0.02_dp, solutions, status, message, &
      branch='B_out', seed=root%seed)
  call ok('B_out continued from a seed')
  call check(solutions(1)%current_residual_a_m2 > 0.0_dp, 'B_out current grows with the wall potential')
  call solver%solve_presheath_at_wall(reservoir, root%wall_potential_v, solutions, status, message, branch='B')
  call check(status == SHEATH_INVALID_ARGUMENT, 'B is not a presheath branch')
  call solver%solve_presheath_at_wall(reservoir, -0.02_dp, solutions, status, message, branch='B_out', seed=root%seed)
  call check(status == SHEATH_NO_PHYSICAL_SOLUTION, 'an outer valley needs a positive wall')
  print *, 'Fixed-reservoir prescribed-plane states and combined selection checks passed.'

contains

  !> A narrow emission bin near 1 eV (with and without a dilute 10 keV tail) leaves the shallow valley electron poor
  !! while deeper valleys carry turning profiles; at 4 and 5 m both roots appear, including the one next to the orbit
  !! validity boundary. There the top field reaches zero at a finite charge, so the orbit has a finite longest
  !! height (5.18 m) and 8 m keeps only the shallower root. An absurd negative wall returns (without hanging) with
  !! no profile.
  subroutine narrow_bin_valleys()
    type(fixed_reservoir_input) :: dilute
    type(fixed_reservoir_solver) :: short
    real(dp), parameter :: mp = 1.67262192369e-27_dp
    integer :: j, found, hot, h
    real(dp), parameter :: heights(3) = [4.0_dp, 5.0_dp, 8.0_dp]
    do hot = 0, 1
      dilute%electrons = [maxwellian_electrons(1e6_dp, 4.0_dp)]
      if (hot == 1) dilute%electrons = [dilute%electrons, maxwellian_electrons(20.0_dp, 1e4_dp)]
      dilute%ion_density_m3 = 20e6_dp
      dilute%ion_entry_speed_mps = sqrt(2.0_dp*100.0_dp*qe/mp)
      dilute%emission = binned_emission([0.99_dp, 1.01_dp], [0.9_dp*sqrt(2.0_dp*qe/me)*20e6_dp])
      short%column_points = 257
      do h = 1, size(heights)
        short%height_m = heights(h)
        call short%solve_finite_column_at_wall(dilute, 0.0_dp, columns, status, message)
        call ok('narrow-bin column at 0 V')
        found = 0
        do j = 1, size(columns)
          if (columns(j)%branch /= 'A') cycle
          found = found + 1
          call check(columns(j)%minimum_potential_v < -0.14_dp .and. columns(j)%minimum_potential_v > -1.01_dp, &
              'narrow-bin valley in the electron-rich depth interval')
          call near(columns(j)%z_m(size(columns(j)%z_m)), short%height_m, 1e-6_dp, 'narrow-bin valley spans the height')
        end do
        call check(found == merge(2, 1, heights(h) < 5.17_dp), &
            'electron-poor shallow valley does not hide the deeper turning profiles')
      end do
    end do
    ! Close to the minimum height of the turning orbits the two roots nearly touch (0.2 mV apart). The 129-point
    ! bracketing span stays above 3.2889 m there (minimum 3.28917 m) while the 257-point span dips to 3.28870 m; the
    ! roots below come from an independent evaluation of the 257-point span.
    dilute%electrons = [maxwellian_electrons(1e6_dp, 4.0_dp)]
    short%height_m = 3.2889_dp
    call short%solve_finite_column_at_wall(dilute, 0.0_dp, columns, status, message)
    call ok('near-tangent narrow-bin column')
    call check(size(columns) == 2, 'near-tangent pair of turning roots')
    if (size(columns) == 2) then
      call near(max(columns(1)%minimum_potential_v, columns(2)%minimum_potential_v), -0.993552332546_dp, 1e-9_dp, &
          'near-tangent shallow root')
      call near(min(columns(1)%minimum_potential_v, columns(2)%minimum_potential_v), -0.993794172877_dp, 1e-9_dp, &
          'near-tangent deep root')
    end if
    ! Pairs at positive walls: one straddles the last main-grid samples and a boundary cell, the other sits inside one
    ! coarse cell whose bracket and rescan step over it (depths from an independent 257-point evaluation).
    call near_pair(dilute, short, 0.95_dp, 1.3996_dp, -0.050684182_dp, -0.051388822_dp)
    call near_pair(dilute, short, 0.98_dp, 1.259835_dp, -0.022118884_dp, -0.022232887_dp)
    ! A root between a failed coarse orbit and the next valid one, and a rescan window holding two roots.
    call near_pair(dilute, short, 0.0_dp, 5.17_dp, -0.829437074_dp, -0.999058503_dp)
    ! Above the longest orbit next to the validity boundary only the shallower root remains.
    short%height_m = 12.0_dp
    call short%solve_finite_column_at_wall(dilute, 0.0_dp, columns, status, message)
    call ok('narrow-bin column above the longest boundary orbit')
    call check(count(columns%branch == 'A') == 1, 'one turning root above the longest boundary orbit')
    call near(minval(columns%minimum_potential_v), -0.300597170_dp, 1e-7_dp, 'turning root at 12 m')
    call near_pair(dilute, short, 0.95_dp, 1.40163548_dp, -0.050415100_dp, -0.051632266_dp)
    ! Roots where the 129-point bracketing span does not change sign but the full-resolution span does.
    call near_pair(dilute, short, 0.992_dp, 1.6177_dp, -0.0000203780_dp, -0.0000561419_dp, 1e-4_dp)
    call short%solve_finite_column_at_wall(dilute, -1e17_dp, columns, status, message)
    call check(status /= SHEATH_OK .and. size(columns) == 0, 'absurd negative wall returns no profile')
  end subroutine narrow_bin_valleys

  !> Two turning roots (minimum potentials shallow and deep [V]) at a wall potential and column height.
  subroutine near_pair(dilute, short, wall, height, shallow, deep, tolerance)
    type(fixed_reservoir_input), intent(in) :: dilute
    type(fixed_reservoir_solver), intent(inout) :: short
    real(dp), intent(in) :: wall, height, shallow, deep
    real(dp), intent(in), optional :: tolerance
    real(dp) :: tol
    real(dp) :: a(2)
    integer :: m, count
    tol = 1e-7_dp
    if (present(tolerance)) tol = tolerance
    short%height_m = height
    call short%solve_finite_column_at_wall(dilute, wall, columns, status, message)
    call ok('narrow-bin column at a prescribed wall')
    count = 0
    do m = 1, size(columns)
      if (columns(m)%branch /= 'A' .or. count == 2) cycle
      count = count + 1
      a(count) = columns(m)%minimum_potential_v
    end do
    call check(count == 2, 'two turning roots at a prescribed wall')
    call near(maxval(a), shallow, tol, 'shallow turning root at a prescribed wall')
    call near(minval(a), deep, tol, 'deep turning root at a prescribed wall')
  end subroutine near_pair

  !> At the zero-current wall the branch reappears with zero current and the same field; the current changes sign
  !! across it, and the plane fluxes close the stored current.
  subroutine column_family(zero_root, branch)
    type(finite_column_result), intent(in) :: zero_root
    character(len=1), intent(in) :: branch
    real(dp) :: currents(-1:1)
    integer :: j, m
    do j = -1, 1
      call matching_states_at(reservoir, solver, zero_root%wall_potential_v + 0.02_dp*j, at_phi, status, message)
      call ok(branch//' states')
      m = find(at_phi, branch)
      call check(m > 0, branch//' candidate present')
      call plane_checks(at_phi(m), branch)
      currents(j) = at_phi(m)%net_current_a_m2
      if (j == 0) zero = at_phi(m)
    end do
    call check(abs(currents(0)) < 1e-9_dp*ion_current(), branch//' zero current at the zero-current wall')
    call near(zero%plane_field_v_m, zero_root%wall_field_v_m, 1e-9_dp, branch//' same wall field')
    call near(zero%electron_path_minimum_v, merge(zero_root%minimum_potential_v, 0.0_dp, branch == 'A'), 1e-9_dp, &
        branch//' same valley')
    call check(currents(-1) < 0.0_dp .and. currents(1) > 0.0_dp, branch//' current changes sign across the root')
    call solver%solve_finite_column_at_wall(reservoir, zero_root%wall_potential_v + 0.02_dp, columns, status, message)
    call ok(branch//' columns')
    m = 0
    do j = 1, size(columns)
      if (columns(j)%branch == branch) m = j
    end do
    call near(columns(m)%current_residual_a_m2, currents(1), 1e-9_dp, branch//' column current equals plane current')
    call near(columns(m)%z_m(size(columns(m)%z_m)), solver%height_m, 1e-12_dp, branch//' spans the height')
  end subroutine column_family

  subroutine presheath_family(zero_root)
    type(presheath_result), intent(in) :: zero_root
    integer :: m
    call matching_states_at(reservoir, solver, zero_root%wall_potential_v, at_phi, status, message)
    call ok(trim(zero_root%branch)//' states')
    m = find(at_phi, zero_root%branch)
    call check(m > 0, trim(zero_root%branch)//' candidate present')
    call plane_checks(at_phi(m), trim(zero_root%branch))
    call check(abs(at_phi(m)%net_current_a_m2) < 1e-8_dp*ion_current(), trim(zero_root%branch)//' zero current')
    call near(at_phi(m)%plane_field_v_m, zero_root%wall_field_v_m, 1e-7_dp, trim(zero_root%branch)//' same field')
    if (trim(zero_root%branch) == 'B_out') call near(at_phi(m)%electron_reflection_potential_v, &
        zero_root%band_potential_v, 1e-7_dp, 'B_out same band')
    if (zero_root%has_minimum) call near(min(at_phi(m)%electron_path_minimum_v, at_phi(m)%plane_potential_v), &
        zero_root%minimum_potential_v, 1e-7_dp, trim(zero_root%branch)//' same path minimum')
  end subroutine presheath_family

  !> Index of the A candidate at the grid potential column%wall_potential_v + 0.05 k.
  integer function at(k)
    integer, intent(in) :: k
    integer :: j
    at = 0
    do j = 1, size(grid)
      if (grid(j)%branch == 'A' .and. abs(grid(j)%plane_potential_v - column%wall_potential_v - 0.05_dp*k) < 1e-9_dp) at = j
    end do
  end function at

  integer function find(list, branch)
    type(fixed_reservoir_matching_conditions), intent(in) :: list(:)
    character(len=*), intent(in) :: branch
    integer :: j
    find = 0
    do j = size(list), 1, -1
      if (trim(list(j)%branch) == trim(branch)) find = j
    end do
  end function find

  !> The stored current is the sum of the plane fluxes.
  subroutine plane_checks(conditions, label)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    character(len=*), intent(in) :: label
    real(dp) :: electron_current
    call check(conditions%valid, label//' valid')
    electron_current = qe*(conditions%electron_inward_flux_m2_s + sum(conditions%replaced_return_flux_m2_s) &
        + conditions%emitted_reflected_flux_m2_s - conditions%emitted_outward_flux_m2_s)
    call check(abs(electron_current - qe*conditions%ion_inward_flux_m2_s - conditions%net_current_a_m2) <= &
        1e-12_dp*ion_current(), label//' current from plane fluxes')
  end subroutine plane_checks

  real(dp) function ion_current()
    ion_current = qe*reservoir%ion_density_m3*reservoir%ion_entry_speed_mps
  end function ion_current

  type(fixed_reservoir_input) function wind(temperature, source) result(r)
    real(dp), intent(in) :: temperature
    type(emission_source), intent(in) :: source
    r%electrons = [maxwellian_electrons(20e6_dp, temperature, 400e3_dp)]
    r%ion_density_m3 = 20e6_dp
    r%ion_entry_speed_mps = 400e3_dp
    r%ion_temperature_ev = 10.0_dp
    r%emission = source
  end function wind

  type(emission_source) function maxwellian_flux(outward) result(source)
    real(dp), intent(in) :: outward
    source = maxwellian_emission(2.0_dp*sqrt(pi)*outward/sqrt(2.0_dp*qe*2.2_dp/me), 2.2_dp)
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
end program test_fixed_states
