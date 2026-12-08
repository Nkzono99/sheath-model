! SPDX-License-Identifier: MIT
! Fixed-reservoir moments and solvers against independent integrals and the Python implementation.
program test_fixed_reservoir
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model
  use sheath_model_reservoir, only: reservoir_phase, reservoir_inward_flux, reservoir_passing_density
  use sheath_model_fixed_emission, only: fixed_emission
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  type(fixed_reservoir_solver) :: solver
  type(fixed_reservoir_input) :: input
  type(fixed_branch_criterion) :: criterion
  type(finite_column_result) :: column
  type(presheath_result) :: outer
  type(outer_well_seed) :: seed
  integer(i32) :: status
  character(len=512) :: message

  call reservoir_moments()
  call emission_reconstruction()

  ! Branch criterion (Python classify_branch).
  input = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
  call solver%classify_branch(input, criterion, status, message)
  call ok('classify T=4')
  call check(trim(criterion%outcome) == 'B', 'T=4 is on the B side')
  input = wind(5.0_dp, maxwellian_flux(36e-6_dp/qe))
  call solver%classify_branch(input, criterion, status, message)
  call check(trim(criterion%outcome) == 'A', 'T=5 is on the A side')
  call near(criterion%ratio, 1.0694747441807897_dp, 1e-12_dp, 'T=5 ratio')
  call near(criterion%neutral_depth_v, 0.42920943336809414_dp, 1e-12_dp, 'T=5 neutral depth')
  call near(criterion%effective_emission_temperature_ev, 2.2_dp, 1e-12_dp, 'Maxwellian effective temperature')

  ! Finite column (Python solve_finite_column).
  solver%closure = 'finite_column'
  solver%column_points = 513
  solver%height_m = 10.5_dp
  input = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
  call solver%solve_finite_column(input, column, status, message)
  call ok('short column')
  call check(column%branch == 'B' .and. all(column%field_v_m > 0.0_dp), 'short column is B with positive field')
  call near(column%wall_potential_v, 9.194847239780598_dp, 1e-11_dp, 'short column wall potential')
  call near(column%wall_field_v_m, 8.112353703628184_dp, 1e-9_dp, 'short column wall field')
  call near(column%monotone_max_height_m, 14.555374595523812_dp, 1e-8_dp, 'monotone height limit')
  call near(column%z_m(size(column%z_m)), 10.5_dp, 1e-12_dp, 'column top height')
  solver%column_points = 1025
  solver%height_m = 56.5_dp
  call solver%solve_finite_column(input, column, status, message)
  call ok('tall column')
  call check(column%branch == 'A', 'tall column is A')
  call near(column%minimum_potential_v, -0.14868537847851426_dp, 1e-9_dp, 'tall column valley')
  call near(minval(column%potential_v), column%minimum_potential_v, 1e-12_dp, 'valley is the profile minimum')
  call near(column%minimum_height_m, 44.86541396723979_dp, 1e-9_dp, 'tall column valley height')
  call near(column%wall_potential_v, 9.203735044883667_dp, 1e-11_dp, 'tall column wall potential')
  call check(abs(column%potential_v(size(column%potential_v))) < 1e-12_dp .and. &
      column%field_v_m(size(column%field_v_m)) < 0.0_dp, 'tall column top at 0 V with a negative field')
  call solver%solve_finite_column(input, column, status, message, branch='C')
  call check(status == SHEATH_NO_PHYSICAL_SOLUTION, 'strong emission has no negative-wall column')
  solver%height_m = -1.0_dp
  call solver%solve_finite_column(input, column, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'negative height rejected')
  call column_height_limit()

  ! Presheath (Python solve_presheath).
  solver%closure = 'presheath'
  solver%presheath_order = 48
  solver%far_tau = 10.0_dp
  input = wind(5.0_dp, maxwellian_flux(36e-6_dp/qe))
  call solver%solve_presheath(input, 'A', outer, status, message)
  call ok('presheath A')
  call near(outer%minimum_potential_v, -0.4277029965725846_dp, 1e-10_dp, 'A valley')
  call near(outer%wall_potential_v, 8.71427921453527_dp, 1e-11_dp, 'A wall')
  call near(outer%band_potential_v, -0.42473849836507516_dp, 1e-10_dp, 'A band')
  call check(all(outer%outer_potential_v(2:) > outer%outer_potential_v(:size(outer%outer_potential_v) - 1)), &
      'A outer region rises to 0 V')
  input = wind(4.0_dp, maxwellian_flux(0.3e-6_dp/qe))
  call solver%solve_presheath(input, 'C', outer, status, message)
  call ok('presheath C')
  call near(outer%wall_potential_v, -0.9489244751645355_dp, 1e-12_dp, 'C wall')
  call near(outer%band_potential_v, -0.3376902979240259_dp, 1e-10_dp, 'C band')
  call check(all(outer%sheath_field_v_m < 0.0_dp) .and. abs(outer%current_residual_a_m2) < 1e-12_dp, 'C field and current')
  solver%presheath_nodes = 33
  input = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
  seed%minimum_depth_v = 0.14867_dp
  seed%band_above_minimum_v = 0.00536_dp
  seed%minimum_tau = 0.03918_dp
  seed%escaping_flux_m2_s = 3.2016e12_dp
  call solver%solve_presheath(input, 'B_out', outer, status, message, seed)
  call ok('presheath B_out')
  call near(outer%band_potential_v, -0.14331440685409574_dp, 1e-10_dp, 'B_out band')
  call near(outer%minimum_potential_v, -0.1486717683776294_dp, 1e-10_dp, 'B_out valley')
  call near(outer%wall_potential_v, 9.203733481782196_dp, 1e-11_dp, 'B_out wall')
  call check(abs(outer%current_residual_a_m2) < 1e-12_dp .and. outer%outer_neutrality_residual_m3 < 20.0_dp, &
      'B_out residuals')
  call check(all(outer%sheath_z_m(2:) > outer%sheath_z_m(:size(outer%sheath_z_m) - 1)), 'B_out sheath heights')
  call near(outer%sheath_potential_v(1), outer%wall_potential_v, 1e-12_dp, 'B_out sheath starts at the wall')
  call check(size(outer%turning_energy_ev) > 2 .and. all(outer%turning_energy_ev(2:) >= &
      outer%turning_energy_ev(:size(outer%turning_energy_ev) - 1)), 'B_out turning table ascends')
  call solver%solve_presheath(input, 'A', outer, status, message, seed)
  call check(status == SHEATH_INVALID_ARGUMENT, 'only B_out takes a seed')
  solver%presheath_order = 24
  solver%far_tau = 4.0_dp
  input = wind(2.75_dp, maxwellian_flux(36e-6_dp/qe))
  call solver%solve_presheath(input, 'B_nw', outer, status, message)
  call ok('presheath B_nw')
  call check(.not. outer%has_minimum, 'B_nw has no valley')
  call near(outer%wall_potential_v, 9.86141698788762_dp, 1e-11_dp, 'B_nw wall')
  call near(outer%band_potential_v, 0.33037942707081647_dp, 1e-9_dp, 'B_nw band')
  call near(outer%wall_field_v_m, 8.118300756741135_dp, 1e-9_dp, 'B_nw field')
  call check(all(outer%outer_potential_v(2:) < outer%outer_potential_v(:size(outer%outer_potential_v) - 1)) .and. &
      abs(outer%current_residual_a_m2) < 1e-12_dp, 'B_nw outer region falls to 0 V with zero current')
  call solver%solve_presheath(input, 'B_nw', outer, status, message, wall_guess_v=1.0003_dp*outer%wall_potential_v)
  call ok('presheath B_nw from a nearby wall')
  call near(outer%wall_potential_v, 9.86141698788762_dp, 1e-11_dp, 'B_nw wall from a nearby wall')
  call solver%solve_presheath(input, 'B_nw', outer, status, message, wall_guess_v=0.95_dp*9.86141698788762_dp)
  call ok('presheath B_nw from a recentred wall bracket')
  call near(outer%wall_potential_v, 9.86141698788762_dp, 1e-11_dp, 'B_nw wall from a recentred wall bracket')
  input = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
  input%ion_density_m3 = 21e6_dp
  call solver%solve_presheath(input, 'C', outer, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'presheath needs a neutral reservoir')

  call binned_cross_check()
  call grazing_incidence()
  print *, 'Fixed-reservoir moments, branch criterion, finite column and presheath checks passed.'

contains

  !> Inward fluxes and passing densities against direct quadrature of the reduced distributions.
  subroutine reservoir_moments()
    type(reservoir_electrons) :: components(2)
    real(dp) :: speed, flux, density, total, t, x, jac, depth
    integer :: i
    integer, parameter :: n = 400000
    components = [maxwellian_electrons(12e6_dp, 4.0_dp, 400e3_dp), kappa_electrons(8e6_dp, 6.0_dp, 3.0_dp)]
    speed = sqrt(2.0_dp*qe/me)
    depth = 0.7_dp
    flux = 0.0_dp
    density = 0.0_dp
    total = 0.0_dp
    ! Midpoint rule on t in (0, 1) with x = t/(1-t) for the half lines and x = t/(1-t^2) on (-1, 1).
    do i = 1, n
      t = (real(i, dp) - 0.5_dp)/real(n, dp)
      x = t/(1.0_dp - t)
      jac = 1.0_dp/(1.0_dp - t)**2/real(n, dp)
      flux = flux + (sqrt(depth) + x)*reservoir_phase(components, speed, sqrt(depth) + x)*jac
      density = density + reservoir_phase(components, speed, sqrt(depth + x*x))*jac
      t = 2.0_dp*t - 1.0_dp
      x = t/(1.0_dp - t*t)
      total = total + reservoir_phase(components, speed, x)*(1.0_dp + t*t)/(1.0_dp - t*t)**2*2.0_dp/real(n, dp)
    end do
    call near(reservoir_inward_flux(components, speed, depth), flux*speed, 1e-8_dp, 'inward flux above a depth')
    call near(reservoir_passing_density(components, speed, depth), density, 1e-8_dp, 'passing density')
    call near(total, 20e6_dp, 1e-8_dp, 'full-space density of the components')
  end subroutine reservoir_moments

  !> The binned reconstruction keeps bin fluxes and reproduces an exponential spectrum.
  subroutine emission_reconstruction()
    type(fixed_emission) :: e
    type(emission_source) :: source
    real(dp), allocatable :: edges(:), flux(:)
    real(dp), parameter :: energies(5) = [0.5_dp, 2.2_dp, 5.0_dp, 9.14_dp, 30.0_dp]
    real(dp) :: total, integral, k, dk, barrier
    integer :: i, j
    logical :: found
    edges = log_energy_edges()
    flux = 1e13_dp*(exp(-edges(:size(edges) - 1)/2.2_dp) - exp(-edges(2:)/2.2_dp))
    source = binned_emission(edges, flux)
    call e%initialize(source, me, 1.0_dp)
    do i = 1, 5
      k = energies(i)
      call near(e%flux_above(k), 1e13_dp*exp(-k/2.2_dp), 1e-12_dp, 'exponential tail reproduced')
      call near(e%differential(k), 1e13_dp/2.2_dp*exp(-k/2.2_dp), 1e-10_dp, 'exponential spectrum reproduced')
    end do
    call e%barrier(1e13_dp*exp(-9.14_dp/2.2_dp), barrier, found)
    call check(found, 'barrier found')
    call near(barrier, 9.14_dp, 1e-12_dp, 'barrier inverts the tail')
    ! A two-temperature spectrum with an empty interior bin keeps every bin flux.
    flux = 1e13_dp*(0.7_dp*(exp(-edges(:size(edges) - 1)/2.2_dp) - exp(-edges(2:)/2.2_dp)) &
        + 0.3_dp*(exp(-edges(:size(edges) - 1)/8.0_dp) - exp(-edges(2:)/8.0_dp)))
    flux(60) = 0.0_dp
    source = binned_emission(edges, flux)
    call e%initialize(source, me, 1.0_dp)
    do i = 50, 70
      integral = 0.0_dp
      dk = (edges(i + 1) - edges(i))/2000.0_dp
      do j = 1, 2000
        integral = integral + e%differential(edges(i) + (real(j, dp) - 0.5_dp)*dk)*dk
      end do
      total = max(flux(i), 1e-3_dp*flux(50))
      call check(abs(integral - flux(i)) <= 1e-6_dp*total, 'bin flux kept by the reconstruction')
    end do
    call check(e%differential(0.5_dp*(edges(60) + edges(61))) == 0.0_dp, 'empty bin stays empty')
    ! Density of electrons above a far energy against quadrature in speed.
    integral = 0.0_dp
    do j = 1, 200000
      k = (real(j, dp) - 0.5_dp)*1e-4_dp
      integral = integral + e%phase(k*k - 1.0_dp + 3.0_dp)*1e-4_dp
    end do
    call near(e%density(3.0_dp, 1.0_dp, -huge(1.0_dp), huge(1.0_dp)), integral, 1e-7_dp, 'emitted density')
  end subroutine emission_reconstruction

  !> Two-temperature spectrum on the default log grid against the Python solvers (same reconstruction).
  subroutine binned_cross_check()
    real(dp), allocatable :: edges(:), flux(:)
    type(emission_source) :: mix, weak_mix
    type(fixed_reservoir_solver) :: binned
    edges = log_energy_edges()
    flux = 36e-6_dp/qe*(0.95_dp*(exp(-edges(:size(edges) - 1)/2.2_dp) - exp(-edges(2:)/2.2_dp)) &
        + 0.05_dp*(exp(-edges(:size(edges) - 1)/3.0_dp) - exp(-edges(2:)/3.0_dp)))
    mix = binned_emission(edges, flux)
    weak_mix = binned_emission(edges, flux*(0.3_dp/36.0_dp))
    input = wind(4.0_dp, mix)
    call binned%classify_branch(input, criterion, status, message)
    call check(trim(criterion%outcome) == 'B', 'binned T=4 on the B side')
    call near(criterion%neutral_depth_v, 0.12277454815258938_dp, 1e-10_dp, 'binned T=4 neutral depth')
    call near(criterion%emission_barrier_ev, 9.551390809452654_dp, 1e-12_dp, 'binned T=4 barrier')
    call near(criterion%ratio, 0.8701777195761489_dp, 1e-10_dp, 'binned T=4 ratio')
    input = wind(5.0_dp, mix)
    call binned%classify_branch(input, criterion, status, message)
    call check(trim(criterion%outcome) == 'A', 'binned T=5 on the A side')
    call near(criterion%ratio, 1.0448953923807287_dp, 1e-10_dp, 'binned T=5 ratio')

    binned%closure = 'finite_column'
    binned%column_points = 513
    binned%height_m = 56.5_dp
    input = wind(4.0_dp, mix)
    call binned%solve_finite_column(input, column, status, message)
    call ok('binned column')
    call check(column%branch == 'A', 'binned tall column is A')
    call near(column%wall_potential_v, 9.427603327795287_dp, 1e-11_dp, 'binned column wall')
    call near(column%wall_field_v_m, 8.13964484120497_dp, 1e-9_dp, 'binned column field')
    call near(column%minimum_potential_v, -0.11584812555145749_dp, 1e-9_dp, 'binned column valley')

    binned%presheath_order = 48
    binned%presheath_nodes = 33
    binned%far_tau = 10.0_dp
    input = wind(4.0_dp, weak_mix)
    call binned%solve_presheath(input, 'C', outer, status, message)
    call ok('binned C')
    call near(outer%wall_potential_v, -0.9489244751645354_dp, 1e-12_dp, 'binned C wall')
    call near(outer%band_potential_v, -0.3353034795840372_dp, 1e-9_dp, 'binned C band')
    input = wind(5.0_dp, mix)
    call binned%solve_presheath(input, 'A', outer, status, message)
    call ok('binned A')
    call near(outer%wall_potential_v, 8.93623119157608_dp, 1e-11_dp, 'binned A wall')
    call near(outer%minimum_potential_v, -0.3942228794189268_dp, 1e-9_dp, 'binned A valley')
    call near(outer%band_potential_v, -0.39293045242278546_dp, 1e-9_dp, 'binned A band')
    call near(outer%wall_field_v_m, 8.134135314945151_dp, 1e-8_dp, 'binned A field')
    input = wind(4.0_dp, mix)
    seed%minimum_depth_v = 0.1486717683776294_dp
    seed%band_above_minimum_v = 0.0053573615235336545_dp
    seed%minimum_tau = 0.039183881687720676_dp
    seed%escaping_flux_m2_s = 3201590235392.651_dp
    call binned%solve_presheath(input, 'B_out', outer, status, message, seed)
    call ok('binned B_out')
    call near(outer%wall_potential_v, 9.42757881427189_dp, 1e-10_dp, 'binned B_out wall')
    call near(outer%minimum_potential_v, -0.11570430477937535_dp, 1e-8_dp, 'binned B_out valley')
    call near(outer%band_potential_v, -0.10847760721223029_dp, 1e-8_dp, 'binned B_out band')
    call near(outer%wall_field_v_m, 8.139538727692143_dp, 1e-8_dp, 'binned B_out field')
  end subroutine binned_cross_check

  !> Valley above a negative wall at 5 degrees and a neutral edge just below the far potential without drift
  !! (Python values). No monotone column reaches the height at 5 degrees, so the default branch goes on to A.
  subroutine grazing_incidence()
    type(fixed_reservoir_solver) :: low
    type(presheath_result) :: inner

    low%presheath_order = 48
    low%far_tau = 10.0_dp
    low%column_points = 513
    low%height_m = 300.0_dp
    input = grazing(5.0_dp, 1.0_dp)
    low%closure = 'presheath'
    call low%solve_presheath(input, 'A', inner, status, message)
    call ok('grazing presheath A')
    call near(inner%wall_potential_v, -6.529060886104745_dp, 1e-8_dp, 'grazing A wall')
    call near(inner%minimum_potential_v, -7.741688486676227_dp, 1e-8_dp, 'grazing A valley')
    call near(inner%band_potential_v, -3.784183123067673_dp, 1e-8_dp, 'grazing A band')
    low%closure = 'finite_column'
    call low%solve_finite_column(input, column, status, message)
    call ok('grazing column')
    call check(column%branch == 'A', 'grazing column goes on to A')
    call near(column%wall_potential_v, -6.528876468161489_dp, 1e-8_dp, 'grazing column wall')
    call near(column%minimum_potential_v, -7.741457104569878_dp, 1e-8_dp, 'grazing column valley')
    call near(column%monotone_max_height_m, 9.982644990050295_dp, 1e-7_dp, 'grazing monotone height limit')
    call low%solve_finite_column(input, column, status, message, branch='C')
    call check(status == SHEATH_NO_PHYSICAL_SOLUTION, 'grazing column has no monotone negative-wall profile')

    input = grazing(30.0_dp, 0.0_dp)
    low%closure = 'presheath'
    call low%solve_presheath(input, 'A', inner, status, message)
    call ok('no-drift presheath A')
    call near(inner%wall_potential_v, 3.5349735200828727_dp, 1e-8_dp, 'no-drift A wall')
    call near(inner%minimum_potential_v, -1.219263357661364_dp, 1e-8_dp, 'no-drift A valley')
    call near(inner%band_potential_v, -0.1319106472155327_dp, 1e-7_dp, 'no-drift A band')
  end subroutine grazing_incidence

  !> 5 cm^-3, 12 eV wind at 400 km/s and 4.5 uA/m^2 emission, projected on the surface normal.
  type(fixed_reservoir_input) function grazing(elevation_deg, drift_fraction) result(r)
    real(dp), intent(in) :: elevation_deg, drift_fraction
    real(dp) :: normal
    normal = sin(elevation_deg*pi/180.0_dp)
    r%electrons = [maxwellian_electrons(5e6_dp, 12.0_dp, drift_fraction*400e3_dp*normal)]
    r%ion_density_m3 = 5e6_dp
    r%ion_entry_speed_mps = 400e3_dp*normal
    r%emission = maxwellian_flux(4.5e-6_dp*normal/qe)
  end function grazing

  !> Without drift at 30 degrees the top field reaches zero while the top still carries charge: the longest turning
  !! orbit is 49.6 m and no taller column exists. At 20 degrees the field and the charge vanish together below the
  !! top, and that level takes any height (values from Python solve_finite_column).
  subroutine column_height_limit()
    type(fixed_reservoir_solver) :: still
    type(fixed_reservoir_input) :: plasma
    integer :: n
    still%closure = 'finite_column'
    still%column_points = 513
    plasma = still_wind(30.0_dp)
    still%height_m = 48.0_dp
    call still%solve_finite_column(plasma, column, status, message)
    call ok('column below the longest turning orbit')
    n = size(column%z_m)
    call check(column%branch == 'A' .and. column%field_v_m(n) < 0.0_dp, 'column below the longest orbit is A')
    call near(column%wall_potential_v, 1.592639575374162_dp, 1e-9_dp, 'wall below the longest orbit')
    call near(column%z_m(n), 48.0_dp, 1e-9_dp, 'height below the longest orbit')
    still%height_m = 60.0_dp
    call still%solve_finite_column(plasma, column, status, message)
    call check(status == SHEATH_NO_PHYSICAL_SOLUTION, 'no column above the longest turning orbit')
    still%height_m = 1000.0_dp
    call still%solve_finite_column(plasma, column, status, message)
    call check(status == SHEATH_NO_PHYSICAL_SOLUTION, 'no column far above the longest turning orbit')
    plasma = still_wind(20.0_dp)
    call still%solve_finite_column(plasma, column, status, message)
    call ok('column with an extended neutral level')
    n = size(column%z_m)
    call near(column%z_m(n), 1000.0_dp, 1e-9_dp, 'extended column height')
    call check(all(column%z_m(2:) > column%z_m(:n - 1)), 'extended column heights increase')
    call near(column%wall_potential_v, -0.4142427856479105_dp, 1e-7_dp, 'extended column wall')
    call near(column%minimum_potential_v, -1.7442851579105254_dp, 1e-7_dp, 'extended column valley')
    call positive_edge()
  end subroutine column_height_limit

  !> At 30 degrees the neutral edge is positive above a negative valley, and the outer potential falls from it to the
  !! far 0 V; at 39 degrees it reaches 0 V at a finite distance (values from Python solve_presheath).
  subroutine positive_edge()
    type(fixed_reservoir_solver) :: still
    type(presheath_result) :: edge
    integer :: n
    still%closure = 'presheath'
    still%presheath_order = 48
    still%far_tau = 10.0_dp
    call still%solve_presheath(still_wind(30.0_dp), 'A', edge, status, message)
    call ok('presheath A with a positive edge')
    call near(edge%wall_potential_v, 1.595709550423557_dp, 1e-10_dp, 'positive-edge wall')
    call near(edge%minimum_potential_v, -0.789557874795763_dp, 1e-10_dp, 'positive-edge valley')
    call near(edge%band_potential_v, 0.16524374095760486_dp, 1e-10_dp, 'positive edge')
    n = size(edge%outer_potential_v)
    call check(all(edge%outer_potential_v > 0.0_dp) .and. &
        all(edge%outer_potential_v(2:) < edge%outer_potential_v(:n - 1)), 'outer potential falls toward 0 V')
    call near(edge%outer_potential_v(n), 2.7876554440735336e-06_dp, 1e-6_dp, 'outer potential at the far end')
    call still%solve_presheath(still_wind(39.0_dp), 'A', edge, status, message)
    call check(status == SHEATH_NUMERICAL_FAILURE .and. index(message, 'reaches 0 V') > 0, &
        'outer potential reaching 0 V stops the march')
  end subroutine positive_edge

  type(fixed_reservoir_input) function still_wind(elevation_deg) result(r)
    real(dp), intent(in) :: elevation_deg
    real(dp) :: normal
    normal = sin(elevation_deg*pi/180.0_dp)
    r%electrons = [maxwellian_electrons(8.7e6_dp, 12.0_dp)]
    r%ion_density_m3 = 8.7e6_dp
    r%ion_entry_speed_mps = 468e3_dp*normal
    r%emission = maxwellian_emission(64e6_dp*normal, 2.2_dp)
  end function still_wind

  type(emission_source) function maxwellian_flux(flux) result(source)
    real(dp), intent(in) :: flux
    source = maxwellian_emission(2.0_dp*sqrt(pi)*flux/sqrt(2.0_dp*qe*2.2_dp/me), 2.2_dp)
  end function maxwellian_flux

  type(fixed_reservoir_input) function wind(temperature, source) result(r)
    real(dp), intent(in) :: temperature
    type(emission_source), intent(in) :: source
    r%electrons = [maxwellian_electrons(20e6_dp, temperature, 400e3_dp)]
    r%ion_density_m3 = 20e6_dp
    r%ion_entry_speed_mps = 400e3_dp
    r%ion_temperature_ev = 10.0_dp
    r%emission = source
  end function wind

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
end program test_fixed_reservoir
