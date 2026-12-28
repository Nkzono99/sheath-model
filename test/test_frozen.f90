! SPDX-License-Identifier: MIT
! Inner layers at a prescribed wall potential under a frozen steady exterior: the root recovered at its own wall,
! values of the Python implementation, the two ends of the layer, fluxes against the edge table, the candidates of
! matching_states_at with and without a supplied root, and rejections.
program test_frozen
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  type(fixed_reservoir_input) :: wind
  type(fixed_reservoir_solver) :: solver
  type(inner_layer) :: root, linear
  type(inner_layer) :: empty, other
  type(crossflow_wall_state), allocatable :: states(:)
  type(fixed_reservoir_matching_conditions) :: zero
  type(fixed_reservoir_matching_conditions), allocatable :: candidates(:), direct(:)
  type(outer_well_seed) :: seed
  real(dp), allocatable :: edges(:), flux(:)
  real(dp) :: wall, previous, ion_current
  real(dp), parameter :: offsets(7) = [-6.0_dp, -2.0_dp, -0.5_dp, -0.05_dp, 0.05_dp, 0.3_dp, 0.6_dp]
  integer(i32) :: status
  integer :: i
  character(len=1024) :: message

  wind%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, 400e3_dp)]
  wind%ion_density_m3 = 20e6_dp
  wind%ion_entry_speed_mps = 400e3_dp
  wind%ion_temperature_ev = 10.0_dp
  wind%emission = maxwellian_flux(36e-6_dp/qe, 2.2_dp)
  ion_current = qe*wind%ion_density_m3*wind%ion_entry_speed_mps

  call solve_crossflow_layer(wind, root, status, message)
  call ok('root')
  call check(root%exterior == 'nonlinear' .and. root%branch == 'A', 'default layer is nonlinear, A')
  wall = root%wall_potential_v
  call edge_inward_table(root, me, edges, flux)
  call near(edges(1), -root%edge_potential_v, 1e-14_dp, 'table starts at the edge')
  call check(size(edges) == size(flux) + 1 .and. all(edges(2:) > edges(:size(flux))) .and. all(flux >= 0.0_dp), &
      'ascending, nonnegative table')

  ! At its own wall the frozen layer is the root, up to the binning of the edge distribution.
  call solve_crossflow_at_wall(wind, root, wall, states, status, message)
  call ok('root wall')
  call check(size(states) == 1, 'one state at the root wall')
  call check(states(1)%branch == 'A', 'root wall is A')
  call check(abs(states(1)%minimum_potential_v - root%minimum_potential_v) < 1e-3_dp, 'valley of the root')
  call check(abs(states(1)%top_potential_v - root%edge_potential_v) < 1e-3_dp, 'edge of the root')
  call near(states(1)%wall_field_v_m, root%electric_field_v_m(1), 1e-4_dp, 'wall field of the root')
  call near(states(1)%escaping_flux_m2_s, root%escaping_flux_m2_s, 1e-3_dp, 'escape of the root')
  call check(abs(states(1)%net_current_a_m2) < 3e-4_dp*ion_current, 'no current at the root wall')
  call check(abs(states(1)%top_charge_excess) < 3e-4_dp, 'neutral edge at the root wall')

  ! A lowered wall ends below the frozen edge at a neutral top; values of sheath_model.solve_crossflow_at_wall.
  call solve_crossflow_at_wall(wind, root, wall - 2.0_dp, states, status, message)
  call ok('lowered wall')
  call check(size(states) == 1, 'one lowered state')
  call check(states(1)%branch == 'A', 'lowered A')
  call close_to(states(1)%minimum_potential_v, -5.951331944980356_dp, 1e-8_dp, 'lowered valley')
  call close_to(states(1)%top_potential_v, -4.736543411398898_dp, 1e-8_dp, 'lowered top')
  call near(states(1)%wall_field_v_m, 8.041312884207436_dp, 1e-9_dp, 'lowered wall field')
  call near(states(1)%net_current_a_m2, -3.8570924077119605e-07_dp, 1e-7_dp, 'lowered current')
  call check(abs(states(1)%top_charge_excess) < 1e-12_dp, 'lowered top is neutral')
  call check(states(1)%top_potential_v < root%edge_potential_v, 'lowered top is below the frozen edge')

  ! A raised wall keeps the frozen edge, which the layer leaves slightly ion rich.
  call solve_crossflow_at_wall(wind, root, wall + 0.3_dp, states, status, message)
  call ok('raised wall')
  call check(size(states) == 1, 'one raised state')
  call close_to(states(1)%minimum_potential_v, -4.086766595697781_dp, 1e-8_dp, 'raised valley')
  call check(states(1)%top_potential_v == root%edge_potential_v, 'raised top is the frozen edge')
  call near(states(1)%top_charge_excess, -0.006058023056124462_dp, 1e-6_dp, 'raised top excess')
  call near(states(1)%wall_field_v_m, 8.076935678522988_dp, 1e-9_dp, 'raised wall field')
  call near(states(1)%net_current_a_m2, 5.924030046731066e-08_dp, 1e-7_dp, 'raised current')

  ! Fluxes from the table and the source; the current grows with the wall potential.
  previous = -huge(1.0_dp)
  do i = 1, size(offsets)
    call solve_crossflow_at_wall(wind, root, wall + offsets(i), states, status, message)
    call ok('scan')
    call check(size(states) == 1, 'one state on the scan')
    call near(states(1)%inward_flux_m2_s, above(edges, flux, -states(1)%minimum_potential_v), 1e-12_dp, 'inward flux')
    call near(states(1)%escaping_flux_m2_s, 36e-6_dp/qe*exp(-(states(1)%wall_potential_v &
        - states(1)%minimum_potential_v)/2.2_dp), 1e-12_dp, 'escaping flux')
    call check(abs(states(1)%net_current_a_m2 - qe*(states(1)%inward_flux_m2_s - states(1)%escaping_flux_m2_s) &
        + ion_current) < 1e-12_dp*ion_current, 'current from the fluxes')
    call check(states(1)%net_current_a_m2 > previous .and. states(1)%wall_field_v_m > 0.0_dp, 'current rises')
    call check(states(1)%ion_density_change < 0.02_dp, 'ions stay near their far density')
    previous = states(1)%net_current_a_m2
  end do

  ! Above the root the valley merges into the frozen edge: no layer 1.3 V up.
  call solve_crossflow_at_wall(wind, root, wall + 1.3_dp, states, status, message)
  call check(status == SHEATH_NO_PHYSICAL_SOLUTION .and. size(states) == 0, 'no layer above the merged valley')

  ! matching_states_at: the candidate is the frozen layer and carries the root's table, with or without the root.
  call evaluate_matching_conditions(wind, root, zero, status, message)
  call ok('root conditions')
  call matching_states_at(wind, solver, wall - 2.0_dp, candidates, status, message, frozen=zero)
  call ok('candidates from the supplied root')
  call matching_states_at(wind, solver, wall - 2.0_dp, direct, status, message)
  call ok('candidates from a solved root')
  call check(size(candidates) == 1 .and. size(direct) == 1, 'one candidate')
  call check(candidates(1)%valid .and. trim(candidates(1)%closure) == 'crossflow' .and. &
      trim(candidates(1)%branch) == 'A', 'steady A candidate')
  call near(candidates(1)%plane_potential_v, wall - 2.0_dp, 1e-14_dp, 'candidate plane')
  call near(candidates(1)%plane_field_v_m, 8.041312884207436_dp, 1e-9_dp, 'candidate field')
  call close_to(candidates(1)%electron_path_minimum_v, -5.951331944980356_dp, 1e-8_dp, 'candidate valley')
  call near(candidates(1)%net_current_a_m2, -3.8570924077119605e-07_dp, 1e-7_dp, 'candidate current')
  call check(all(candidates(1)%exterior_inward_energy_edges_ev == zero%exterior_inward_energy_edges_ev) .and. &
      all(candidates(1)%exterior_inward_flux_m2_s == zero%exterior_inward_flux_m2_s), 'candidate keeps the table')
  call near(candidates(1)%electron_inward_flux_m2_s, plane_electron_inward_flux_m2_s(candidates(1), wall - 2.0_dp, &
      me), 1e-14_dp, 'candidate inward flux from its table')
  call near(candidates(1)%net_current_a_m2, qe*(candidates(1)%electron_inward_flux_m2_s &
      - candidates(1)%ion_inward_flux_m2_s - candidates(1)%emitted_escape_flux_m2_s), 1e-12_dp, 'candidate balance')
  call near(direct(1)%plane_field_v_m, candidates(1)%plane_field_v_m, 1e-12_dp, 'same field without the root')
  call near(direct(1)%net_current_a_m2, candidates(1)%net_current_a_m2, 1e-10_dp, 'same current without the root')
  call matching_states_at(wind, solver, wall + 1.3_dp, candidates, status, message, frozen=zero)
  call check(status == SHEATH_NO_PHYSICAL_SOLUTION .and. size(candidates) == 0, 'no candidate above the merged valley')

  ! Rejections.
  call matching_states_at(wind, solver, wall, candidates, status, message, seed=seed)
  call check(status == SHEATH_INVALID_ARGUMENT, 'cross-flow closures take no seed')
  solver%closure = 'crossflow_linear'
  call matching_states_at(wind, solver, wall, candidates, status, message, frozen=zero)
  call check(status == SHEATH_INVALID_ARGUMENT, 'root of the other steady closure')
  ! The linear exterior has its own root; its conditions name the closure and can be frozen there.
  call solve_crossflow_layer(wind, linear, status, message, exterior='linear')
  call ok('linear root')
  call check(linear%exterior == 'linear' .and. wall - linear%wall_potential_v > 0.1_dp, 'linear root lies lower')
  call evaluate_matching_conditions(wind, linear, zero, status, message)
  call ok('linear root conditions')
  call check(trim(zero%closure) == 'crossflow_linear', 'linear closure name')
  call matching_states_at(wind, solver, linear%wall_potential_v, candidates, status, message, frozen=zero)
  call ok('candidates of the linear root')
  call check(size(candidates) == 1, 'one linear candidate')
  call check(abs(candidates(1)%net_current_a_m2) < 3e-4_dp*ion_current, 'no current at the linear root wall')
  call solve_crossflow_layer(wind, linear, status, message, exterior='frozen')
  call check(status == SHEATH_INVALID_ARGUMENT, 'unknown edge condition')
  solver%closure = 'presheath'
  call matching_states_at(wind, solver, wall, candidates, status, message, frozen=zero)
  call check(status == SHEATH_INVALID_ARGUMENT, 'presheath freezes no exterior')
  solver%closure = 'crossflow'
  call evaluate_matching_conditions(wind, root, zero, status, message)
  call ok('root conditions again')
  zero%valid = .false.
  call matching_states_at(wind, solver, wall, candidates, status, message, frozen=zero)
  call check(status == SHEATH_INVALID_ARGUMENT, 'invalid root conditions')
  call solve_crossflow_at_wall(wind, root, ieee_value(1.0_dp, ieee_quiet_nan), states, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT .and. size(states) == 0, 'non-finite wall')
  call solve_crossflow_at_wall(wind, empty, wall, states, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT .and. size(states) == 0, 'unsolved layer')
  ! The states and the conditions have no reflected electrons, and the states no secondaries.
  call solve_crossflow_layer(wind, other, status, message, exterior='linear', reflection=crossflow_reflection([0.0_dp], [0.1_dp]))
  call ok('reflecting layer')
  call solve_crossflow_at_wall(wind, other, wall, states, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT .and. size(states) == 0, 'reflecting layer under a frozen exterior')
  call evaluate_matching_conditions(wind, other, zero, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'conditions of a reflecting layer')
  call solve_crossflow_layer(wind, other, status, message, exterior='linear', secondaries=crossflow_secondaries(1.0_dp))
  call ok('layer with secondaries')
  call solve_crossflow_at_wall(wind, other, wall, states, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT .and. size(states) == 0, 'layer with secondaries under a frozen exterior')

  ! Weak emission: the potential rises from the wall, every emitted electron escapes.
  wind%emission = maxwellian_flux(0.4e-6_dp/qe, 2.2_dp)
  call solve_crossflow_layer(wind, root, status, message)
  call ok('C root')
  call check(root%branch == 'C', 'weak emission is C')
  wall = root%wall_potential_v
  call solve_crossflow_at_wall(wind, root, wall - 1.0_dp, states, status, message)
  call ok('lowered C')
  call check(size(states) == 1, 'one lowered C state')
  call check(states(1)%branch == 'C' .and. states(1)%minimum_potential_v == states(1)%wall_potential_v, 'lowered C')
  call close_to(states(1)%top_potential_v, -2.683433030341993_dp, 1e-8_dp, 'lowered C top')
  call near(states(1)%wall_field_v_m, -0.9089454537669517_dp, 1e-9_dp, 'lowered C field')
  call near(states(1)%net_current_a_m2, -1.1458762250082248e-07_dp, 1e-7_dp, 'lowered C current')
  call near(states(1)%escaping_flux_m2_s, 0.4e-6_dp/qe, 1e-12_dp, 'all emission escapes')
  call solve_crossflow_at_wall(wind, root, wall + 2.0_dp, states, status, message)
  call ok('raised C')
  call check(size(states) == 1, 'one raised C state')
  call check(states(1)%branch == 'C' .and. states(1)%top_potential_v == root%edge_potential_v, 'raised C')
  call near(states(1)%top_charge_excess, -0.050627667985383984_dp, 1e-6_dp, 'raised C excess')
  call near(states(1)%wall_field_v_m, -0.6067930248748596_dp, 1e-9_dp, 'raised C field')
  call near(states(1)%net_current_a_m2, 2.5214525900145467e-07_dp, 1e-7_dp, 'raised C current')
  call solve_crossflow_at_wall(wind, root, root%edge_potential_v + 0.5_dp, states, status, message)
  call check(status == SHEATH_NO_PHYSICAL_SOLUTION .and. size(states) == 0, 'a wall above the edge is not the lowest')

  ! Next to the transition between the layers with a valley and with returned electrons, the slowest nodes are
  ! graded towards a speed that the energies do not tell apart: the bins stay distinct and keep the flux.
  wind%emission = maxwellian_flux(36e-6_dp/qe, 2.2_dp)
  call transition_table(4.4_dp, .false.)
  call transition_table(4.348_dp, .true.)

  ! The components of the wind may start at any index.
  block
    type(fixed_reservoir_input) :: shifted
    type(inner_layer) :: warm
    shifted = wind
    deallocate (shifted%electrons)
    allocate (shifted%electrons(0:1))
    shifted%electrons(0) = maxwellian_electrons(14e6_dp, 12.0_dp, 400e3_dp)
    shifted%electrons(1) = maxwellian_electrons(6e6_dp, 9.0_dp, 400e3_dp)
    wind%electrons = [shifted%electrons(0), shifted%electrons(1)]
    call solve_crossflow_layer(wind, warm, status, message)
    call ok('layer of two components')
    call solve_crossflow_at_wall(wind, warm, warm%wall_potential_v - 1.0_dp, states, status, message)
    call ok('two components')
    previous = states(1)%net_current_a_m2
    call solve_crossflow_at_wall(shifted, warm, warm%wall_potential_v - 1.0_dp, states, status, message)
    call ok('two components from index zero')
    call check(size(states) == 1 .and. states(1)%net_current_a_m2 == previous, 'index of the first component')
  end block

  print '(a)', 'Frozen steady exterior at a prescribed wall potential checks passed.'
contains
  !> Table flux above energy, with the partial bin linear in energy.
  pure real(dp) function above(edges, flux, energy) result(total)
    real(dp), intent(in) :: edges(:), flux(:), energy
    integer :: n
    n = size(flux)
    total = sum(flux*(max(edges(2:), energy) - max(edges(:n), energy))/(edges(2:) - edges(:n)))
  end function above

  type(emission_source) function maxwellian_flux(outward, temperature) result(source)
    real(dp), intent(in) :: outward, temperature
    source = maxwellian_emission(2.0_dp*sqrt(pi)*outward/sqrt(2.0_dp*qe*temperature/me), temperature)
  end function maxwellian_flux

  subroutine transition_table(temperature, returned)
    real(dp), intent(in) :: temperature
    logical, intent(in) :: returned
    type(inner_layer) :: layer
    real(dp) :: total
    wind%electrons = [maxwellian_electrons(20e6_dp, temperature, 400e3_dp)]
    call solve_crossflow_layer(wind, layer, status, message)
    call ok('layer next to the transition')
    call check(layer%branch == 'B' .and. (layer%returned_speed_mps > 0.0_dp .eqv. returned), 'kind of the layer')
    call edge_inward_table(layer, me, edges, flux)
    total = sum(layer%inward_speed_mps*layer%inward_vdf_s_m4*layer%speed_weights_mps)
    call check(size(edges) == size(flux) + 1 .and. size(flux) < size(layer%inward_speed_mps), 'joined bins')
    call check(all(edges(2:) - edges(:size(flux)) > 1e-13_dp*abs(layer%edge_potential_v)) .and. all(flux >= 0.0_dp), &
        'distinct bins next to the transition')
    call near(edges(1), -layer%edge_potential_v, 1e-14_dp, 'table next to the transition starts at the edge')
    call near(sum(flux), total, 1e-13_dp, 'flux of the joined bins')
    ! The incident flux less the escaping one is the net flux of the wind.
    call near(total - layer%escaping_flux_m2_s, 20e6_dp*400e3_dp, 1e-6_dp, 'current next to the transition')
  end subroutine transition_table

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

  !> Relative agreement.
  subroutine near(actual, expected, tolerance, label)
    real(dp), intent(in) :: actual, expected, tolerance
    character(len=*), intent(in) :: label
    if (.not. (ieee_is_finite(actual) .and. abs(actual - expected) <= tolerance*max(abs(expected), tiny(1.0_dp)))) then
      print *, 'FAIL: ', label, actual, expected
      error stop 1
    end if
  end subroutine near

  !> Absolute agreement [V].
  subroutine close_to(actual, expected, tolerance, label)
    real(dp), intent(in) :: actual, expected, tolerance
    character(len=*), intent(in) :: label
    if (.not. (ieee_is_finite(actual) .and. abs(actual - expected) <= tolerance)) then
      print *, 'FAIL: ', label, actual, expected
      error stop 1
    end if
  end subroutine close_to
end program test_frozen
