! SPDX-License-Identifier: MIT
! Fixed-reservoir moments and solvers against independent integrals and the Python implementation.
program test_fixed_reservoir
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model
  use sheath_model_reservoir, only: reservoir_phase, reservoir_inward_flux, reservoir_passing_density
  use sheath_model_fixed_emission, only: fixed_emission
  use sheath_model_fixed_orbits, only: fixed_orbits
  use sheath_model_outer_kinetics, only: outer_returns, profile_returns, segment_exponent
  use sheath_model_presheath_core, only: set_replacement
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
  integer :: peak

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
  ! Slow emission is replaced first, so the outer potential overshoots 0 V before it returns.
  peak = maxloc(outer%outer_potential_v, 1)
  call check(outer%outer_potential_v(1) == outer%band_potential_v .and. outer%outer_potential_v(peak) > 0.02_dp .and. &
      all(outer%outer_potential_v(2:peak) > outer%outer_potential_v(:peak - 1)) .and. &
      abs(outer%outer_potential_v(size(outer%outer_potential_v))) < 1e-3_dp, 'A outer region overshoots 0 V and returns')
  call check(size(outer%replaced_return_energy_ev) == 0, 'no emitted electron turns outside a valley below 0 V')
  ! auto tries A first where the branch criterion gives A.
  call solver%solve_presheath(input, 'auto', outer, status, message)
  call ok('presheath auto (A)')
  call check(trim(outer%branch) == 'A', 'auto solves A first')
  call near(outer%wall_potential_v, 8.71427921453527_dp, 1e-11_dp, 'auto A wall')
  input = wind(4.0_dp, maxwellian_flux(0.3e-6_dp/qe))
  call solver%solve_presheath(input, 'C', outer, status, message)
  call ok('presheath C')
  call near(outer%wall_potential_v, -0.9489244751645355_dp, 1e-12_dp, 'C wall')
  call near(outer%band_potential_v, -0.3376902979240259_dp, 1e-10_dp, 'C band')
  call check(all(outer%sheath_field_v_m < 0.0_dp) .and. abs(outer%current_residual_a_m2) < 1e-12_dp, 'C field and current')
  ! auto tries C first where all of the emission escapes at 0 V.
  call solver%solve_presheath(input, 'auto', outer, status, message)
  call ok('presheath auto (C)')
  call check(trim(outer%branch) == 'C', 'auto solves C first')
  call near(outer%wall_potential_v, -0.9489244751645355_dp, 1e-12_dp, 'auto C wall')
  ! An outer valley whose edge is the fold of the outer neutral curve, continued from a nearby seed.
  input = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
  seed%minimum_depth_v = 0.1487_dp
  seed%band_above_minimum_v = 0.0054_dp
  seed%minimum_tau = 0.0038_dp
  seed%escaping_flux_m2_s = 3201544196060.6504_dp
  call solver%solve_presheath(input, 'B_out', outer, status, message, seed)
  call ok('presheath B_out')
  call near(outer%band_potential_v, -0.1433187975213038_dp, 1e-10_dp, 'B_out band')
  call near(outer%minimum_potential_v, -0.14871031261222087_dp, 1e-10_dp, 'B_out valley')
  call near(outer%wall_potential_v, 9.203733525091017_dp, 1e-11_dp, 'B_out wall')
  call near(outer%seed%minimum_tau, 0.0038404821757204674_dp, 1e-8_dp, 'B_out valley distance')
  call check(abs(outer%current_residual_a_m2) < 1e-12_dp .and. outer%outer_neutrality_residual_m3 < 20.0_dp, &
      'B_out residuals')
  call check(abs(outer%outer_potential_v(size(outer%outer_potential_v))) < 2e-4_dp, 'B_out returns to 0 V')
  call check(all(outer%sheath_z_m(2:) > outer%sheath_z_m(:size(outer%sheath_z_m) - 1)), 'B_out sheath heights')
  call near(outer%sheath_potential_v(1), outer%wall_potential_v, 1e-12_dp, 'B_out sheath starts at the wall')
  call replaced_table('B_out')
  call solver%solve_presheath(input, 'A', outer, status, message, seed)
  call check(status == SHEATH_INVALID_ARGUMENT, 'only B_out takes a seed')
  ! At 2.75 eV the outer potential falls from a positive edge, dips just below 0 V and returns: the edge is regular.
  solver%far_tau = 12.0_dp
  input = wind(2.75_dp, maxwellian_flux(36e-6_dp/qe))
  call solver%solve_presheath(input, 'B_out', outer, status, message)
  call ok('presheath B_out with a regular edge')
  call check(outer%has_minimum .and. outer%seed%minimum_tau == 0.0_dp, 'regular edge has a valley and no seed')
  call near(outer%wall_potential_v, 9.856842775281791_dp, 1e-10_dp, 'regular-edge B_out wall')
  call near(outer%band_potential_v, 0.3063026187837556_dp, 1e-9_dp, 'regular-edge B_out band')
  call near(outer%minimum_potential_v, -0.014328807619697147_dp, 1e-9_dp, 'regular-edge B_out valley')
  call near(outer%minimum_potential_v, minval(outer%outer_potential_v), 0.0_dp, 'regular-edge valley is the outer minimum')
  call near(outer%wall_field_v_m, 8.118374232893014_dp, 1e-9_dp, 'regular-edge B_out field')
  call check(abs(outer%current_residual_a_m2) < 1e-12_dp, 'regular-edge B_out current')
  call replaced_table('regular-edge B_out')
  call solver%solve_presheath(input, 'B_nw', outer, status, message)
  call check(status == SHEATH_NO_PHYSICAL_SOLUTION .and. index(message, 'dips below 0 V') > 0, &
      'no B_nw where the outer potential dips below 0 V')
  input = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
  input%ion_density_m3 = 21e6_dp
  call solver%solve_presheath(input, 'C', outer, status, message)
  call check(status == SHEATH_INVALID_ARGUMENT, 'presheath needs a neutral reservoir')

  call binned_cross_check()
  call grazing_incidence()
  call distance_replacement()
  call scaled_targets()
  call conserving_replacement()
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
    call binned%solve_presheath(input, 'B_out', outer, status, message)
    call ok('binned B_out')
    call near(outer%wall_potential_v, 9.427581807026067_dp, 1e-10_dp, 'binned B_out wall')
    call near(outer%minimum_potential_v, -0.11604150164175568_dp, 1e-8_dp, 'binned B_out valley')
    call near(outer%band_potential_v, -0.10832386131919437_dp, 1e-8_dp, 'binned B_out band')
    call near(outer%wall_field_v_m, 8.139538676761786_dp, 1e-8_dp, 'binned B_out field')
    call replaced_table('binned B_out')
  end subroutine binned_cross_check

  !> Valley above a negative wall at 6 degrees and a neutral edge just below the far potential without drift
  !! (Python values). At 5 degrees the ion flow enters near the sound speed and the outer neutral root vanishes. No
  !! monotone column reaches the height at 5 degrees, so the default branch goes on to A.
  subroutine grazing_incidence()
    type(fixed_reservoir_solver) :: low
    type(presheath_result) :: inner

    low%presheath_order = 48
    low%far_tau = 10.0_dp
    low%column_points = 513
    low%height_m = 300.0_dp
    low%closure = 'presheath'
    input = grazing(6.0_dp, 1.0_dp)
    call low%solve_presheath(input, 'A', inner, status, message)
    call ok('grazing presheath A')
    call near(inner%wall_potential_v, -4.82137215631303_dp, 1e-8_dp, 'grazing A wall')
    call near(inner%minimum_potential_v, -6.1389807479092875_dp, 1e-8_dp, 'grazing A valley')
    call near(inner%band_potential_v, -2.5586796766963973_dp, 1e-8_dp, 'grazing A band')
    input = grazing(5.0_dp, 1.0_dp)
    call low%solve_presheath(input, 'A', inner, status, message)
    call check(status == SHEATH_NO_PHYSICAL_SOLUTION .and. index(message, 'root vanishes') > 0, &
        'near-sonic grazing presheath has no outer root')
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

  !> At 30 degrees the neutral edge is positive above a negative valley. Slow emission is replaced first, so the outer
  !! potential rises past the edge before it falls to the far 0 V; at 39 degrees the valley is just below 0 V. At 60
  !! degrees the valley is positive: emission crossing it turns in the outer region and returns partly replaced, so
  !! the sheath and the outer profile are solved together (values from Python solve_presheath).
  subroutine positive_edge()
    type(fixed_reservoir_solver) :: still
    type(presheath_result) :: edge
    integer :: n
    still%closure = 'presheath'
    still%presheath_order = 48
    still%far_tau = 10.0_dp
    call still%solve_presheath(still_wind(30.0_dp), 'A', edge, status, message)
    call ok('presheath A with a positive edge')
    call check(trim(edge%replacement) == 'time', 'replacement in time by default')
    call near(edge%wall_potential_v, 1.595709550423557_dp, 1e-10_dp, 'positive-edge wall')
    call near(edge%minimum_potential_v, -0.789557874795763_dp, 1e-10_dp, 'positive-edge valley')
    call near(edge%band_potential_v, 0.16524374095760486_dp, 1e-10_dp, 'positive edge')
    n = size(edge%outer_potential_v)
    call check(edge%outer_potential_v(1) == edge%band_potential_v .and. all(edge%outer_potential_v > 0.0_dp) .and. &
        edge%outer_potential_v(n) < 2e-3_dp, 'outer potential stays positive and returns toward 0 V')
    call near(maxval(edge%outer_potential_v), 0.8327632388484917_dp, 1e-6_dp, 'outer potential rises past the edge')
    call check(size(edge%replaced_return_energy_ev) == 0, 'positive edge replaces no returning emission')
    ! Without drift the far current is the ion current; the outer region creates all of it.
    call check(n == 251 .and. size(edge%outer_current_a_m2) == n .and. abs(edge%outer_current_a_m2(1)) < 1e-15_dp, &
        'outer current starts at the zero wall current')
    call near(edge%outer_current_a_m2(60), -6.380424409662037e-08_dp, 1e-10_dp, 'outer current at the hill')
    call near(edge%outer_current_a_m2(n), -3.2570719366110334e-07_dp, 1e-10_dp, 'outer current toward the far value')
    ! The plain laws report their time share and amplitude on every interval as well.
    call check(size(edge%outer_time_share) == n - 1 .and. size(edge%outer_amplitude) == n - 1 .and. &
        all(edge%outer_time_share == 1.0_dp) .and. all(edge%outer_amplitude == 1.0_dp) .and. &
        edge%time_share_coefficient == 0.0_dp, 'time replacement: time share 1 and amplitude 1')
    call still%solve_presheath(still_wind(39.0_dp), 'A', edge, status, message)
    call ok('presheath A with a valley just below 0 V')
    call near(edge%minimum_potential_v, -0.008511470963935418_dp, 1e-8_dp, 'valley just below 0 V')
    call check(abs(edge%outer_potential_v(size(edge%outer_potential_v))) < 2e-3_dp, 'outer potential returns to 0 V')
    call still%solve_presheath(still_wind(60.0_dp), 'A', edge, status, message)
    call ok('presheath A with a positive valley')
    call near(edge%wall_potential_v, 5.624473444978965_dp, 1e-8_dp, 'positive-valley wall')
    call near(edge%minimum_potential_v, 1.5663013941252637_dp, 1e-8_dp, 'positive valley')
    call near(edge%band_potential_v, 2.27488977512202_dp, 1e-8_dp, 'positive-valley edge')
    call check(abs(edge%current_residual_a_m2) < 1e-12_dp .and. size(edge%outer_potential_v) == still%presheath_nodes, &
        'positive valley: zero current on the collocation nodes')
    n = size(edge%replaced_return_energy_ev)
    call near(edge%outer_current_a_m2(6), -1.5376343452244253e-08_dp, 1e-10_dp, 'positive-valley outer current')
    call near(edge%outer_current_a_m2(33), -5.644755818755963e-07_dp, 1e-10_dp, 'positive-valley far current')
    call check(n > 2, 'positive valley returns replaced emission')
    call near(edge%replaced_return_energy_ev(1), -edge%minimum_potential_v, 1e-12_dp, 'returns from the valley')
    call check(edge%replaced_return_energy_ev(n) == 0.0_dp, 'returns up to the far 0 V')
  end subroutine positive_edge

  !> Replacement at a fixed rate per length. With a valley below 0 V the sheath is decoupled and keeps the values of
  !! the replacement in time, while the outer potential falls from the edge; without a valley (B_nw) the returning
  !! emission is replaced over its path length and the solution changes (values from Python solve_presheath).
  subroutine distance_replacement()
    type(fixed_reservoir_solver) :: lengths
    type(presheath_result) :: edge
    lengths%presheath_order = 48
    lengths%far_tau = 10.0_dp
    lengths%presheath_replacement = 'distance'
    call lengths%solve_presheath(still_wind(30.0_dp), 'A', edge, status, message)
    call ok('distance replacement: A with a positive edge')
    call check(trim(edge%replacement) == 'distance', 'result records the distance replacement')
    call near(edge%wall_potential_v, 1.595709550423557_dp, 1e-10_dp, 'distance: decoupled wall')
    call near(edge%minimum_potential_v, -0.789557874795763_dp, 1e-10_dp, 'distance: decoupled valley')
    call near(edge%band_potential_v, 0.16524374095760486_dp, 1e-10_dp, 'distance: decoupled edge')
    call check(all(edge%outer_potential_v(2:) <= edge%outer_potential_v(:size(edge%outer_potential_v) - 1)), &
        'distance: the outer potential falls from the edge')
    call near(edge%outer_current_a_m2(size(edge%outer_current_a_m2)), -3.2615631100382013e-07_dp, 1e-10_dp, &
        'distance: outer current toward the far value')
    call check(all(edge%outer_time_share == 0.0_dp) .and. all(edge%outer_amplitude == 1.0_dp), &
        'distance replacement: time share 0 and amplitude 1')
    call lengths%solve_presheath(still_wind(45.0_dp, 3.0_dp), 'B_nw', edge, status, message)
    call ok('distance replacement: B_nw')
    call near(edge%wall_potential_v, 6.9429242403632205_dp, 1e-8_dp, 'distance: B_nw wall')
    call near(edge%band_potential_v, 2.4769086190124825_dp, 1e-8_dp, 'distance: B_nw edge')
    lengths%presheath_replacement = 'length'
    call lengths%solve_presheath(still_wind(45.0_dp, 3.0_dp), 'B_nw', edge, status, message)
    call check(status == SHEATH_INVALID_ARGUMENT, 'an unknown replacement law is rejected')
  end subroutine distance_replacement

  !> A share between the laws weights their exponents on a crossed segment and on one with a turning point. The
  !! profile with amplitudes follows every orbit by sweeps over the segments: with amplitude 1 on a profile with a
  !! positive edge, a valley below 0 V and a hill above it (orbits from the wall, reflected in the sheath, turning on
  !! either side and closed between two turning points) it has the moments of the profile without amplitudes. An
  !! amplitude scales what the outward electrons relax to, not the incoming far ones.
  subroutine scaled_targets()
    type(fixed_orbits) :: orbits
    type(outer_returns) :: plain, scaled, halved
    real(dp), parameter :: energy(3) = [0.5_dp, -0.2_dp, -2.0_dp]
    real(dp), parameter :: tau(6) = [0.0_dp, 0.1_dp, 0.3_dp, 0.7_dp, 1.5_dp, 3.0_dp]
    real(dp), parameter :: potential(6) = [0.3_dp, 0.1_dp, -0.2_dp, -0.05_dp, 0.1_dp, 0.02_dp]
    real(dp), parameter :: sample(7) = [-0.29_dp, -0.15_dp, -0.04_dp, 0.03_dp, 0.12_dp, 0.25_dp, 1.0_dp]
    character(len=10), parameter :: laws(3) = [character(len=10) :: 'time', 'distance', 'conserving']
    real(dp), allocatable :: plain_flux(:), scaled_flux(:)
    real(dp) :: clock, length(3), time(3), outward, inward, emitted, target
    integer :: i, k
    clock = sqrt(12.0_dp)
    length = segment_exponent(energy, 0.0_dp, 1.0_dp, 0.3_dp, clock, 0.0_dp)
    time = segment_exponent(energy, 0.0_dp, 1.0_dp, 0.3_dp, clock, 1.0_dp)
    call near(length(1), 0.3_dp, 1e-15_dp, 'length of a crossed segment')
    call near(length(2), 0.3_dp*0.8_dp, 1e-15_dp, 'length from a turning point')
    call near(time(1), 2.0_dp*clock*0.3_dp/(sqrt(0.5_dp) + sqrt(1.5_dp)), 1e-15_dp, 'time on a crossed segment')
    call near(time(2), 2.0_dp*clock*0.3_dp*sqrt(0.8_dp), 1e-15_dp, 'time from a turning point')
    call check(length(3) == 0.0_dp .and. time(3) == 0.0_dp, 'an inaccessible segment contributes nothing')
    do i = 1, 3
      call near(segment_exponent(energy(i), 0.0_dp, 1.0_dp, 0.3_dp, clock, 0.25_dp), 0.75_dp*length(i) + 0.25_dp*time(i), &
          1e-15_dp, 'a time share weights the two exponents')
    end do
    input = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
    do i = 1, size(laws)
      call orbits%initialize(input, 48)
      call set_replacement(orbits, laws(i), status, message)
      call ok('replacement law '//trim(laws(i)))
      call profile_returns(orbits, tau, potential, 1.0_dp, 5.0_dp, 0.3_dp, plain)
      call profile_returns(orbits, tau, potential, 1.0_dp, 5.0_dp, 0.3_dp, scaled, [(1.0_dp, k=1, size(tau) - 1)])
      do k = 1, size(tau)
        call near(scaled%node_density(orbits, k), plain%node_density(orbits, k), 1e-12_dp, &
            trim(laws(i))//': density with amplitude 1')
      end do
      call plain%node_fluxes(orbits, plain_flux)
      call scaled%node_fluxes(orbits, scaled_flux)
      call within(scaled_flux, plain_flux, 1e-13_dp, trim(laws(i))//': node fluxes with amplitude 1')
      call check(abs(scaled%wall_flux(orbits) - plain%wall_flux(orbits)) < 1e-13_dp, &
          trim(laws(i))//': wall flux with amplitude 1')
      do k = 1, size(sample)
        call near(scaled%edge_return(orbits, sample(k)), plain%edge_return(orbits, sample(k)), 1e-12_dp, &
            trim(laws(i))//': edge return with amplitude 1')
      end do
    end do
    ! Above 0 V the conserving rate is that of the distance law: the exponent of the interval is its length.
    call profile_returns(orbits, tau(:2), [0.3_dp, 0.2_dp], 1.0_dp, 5.0_dp, 0.3_dp, halved, [0.5_dp])
    call halved%legs(orbits, 1.0_dp, 2, outward, inward)
    emitted = orbits%photo(1.0_dp, 5.0_dp)
    target = orbits%wind(1.0_dp, -1)
    call check(abs(outward - (0.5_dp*target + (emitted - 0.5_dp*target)*exp(-0.1_dp))) < 1e-14_dp, &
        'an amplitude scales the target of the outward electrons')
    call check(abs(inward - orbits%wind(1.0_dp, 1)) < 1e-14_dp, 'the incoming far electrons keep their far target')
  end subroutine scaled_targets

  !> Replacement that creates no net electrons at any height: the time share follows the local potential and the
  !! targets of the outward and bound electrons carry an amplitude on every interval between outer nodes, set by the
  !! same electron flux at every node (values from Python solve_presheath with replacement="conserving", nodes=17,
  !! order=48 and far_tau=10).
  subroutine conserving_replacement()
    type(fixed_reservoir_solver) :: keeping, lengths
    type(presheath_result) :: kept, plain
    type(presheath_result), allocatable :: prescribed(:)
    real(dp), parameter :: a_potential(17) = [ &
        -1.9123852168859656_dp, -1.8996050651116108_dp, -1.8248091259374468_dp, &
        -1.6706632351611956_dp, -1.4541359277629025_dp, -1.2006216020779408_dp, &
        -0.9356879532014447_dp, -0.6832732536516203_dp, -0.4632277400566902_dp, &
        -0.28842847341487493_dp, -0.16295829282764338_dp, -0.08247435749806521_dp, &
        -0.036909050376530576_dp, -0.014427071700408212_dp, -0.004871836204300505_dp, &
        -0.0014082217115434412_dp, -0.00034589763971415205_dp]
    real(dp), parameter :: a_amplitude(16) = [ &
        1.0008994307388992_dp, 1.0008305486778266_dp, 1.0006599037375312_dp, &
        1.0004377451093283_dp, 1.000228901286718_dp, 1.000070957304286_dp, &
        0.9999763828277005_dp, 0.999938162758098_dp, 0.9999378085120773_dp, &
        0.9999548705364921_dp, 0.9999740957842506_dp, 0.9999880250462386_dp, &
        0.9999955631189674_dp, 0.9999986988924621_dp, 0.9999997021473308_dp, &
        0.9999999474082062_dp]
    real(dp), parameter :: nw_potential(17) = [ &
        0.3301397582579319_dp, 0.3293874306880086_dp, 0.32413240350013955_dp, &
        0.3099846909348292_dp, 0.2830422122396438_dp, 0.24097820883326307_dp, &
        0.18551064074963583_dp, 0.1252709666989293_dp, 0.07325381832347266_dp, &
        0.037436970381106424_dp, 0.01695134964770663_dp, 0.00681586437097875_dp, &
        0.0024069637290428034_dp, 0.0007323707523533688_dp, 0.0001878082504673099_dp, &
        3.97174860345645e-05_dp, 6.78900705519406e-06_dp]
    real(dp), parameter :: nw_amplitude(16) = [ &
        0.968854642036252_dp, 0.9691786150354766_dp, 0.9702354912993123_dp, &
        0.972517757814478_dp, 0.9764514434722997_dp, 0.9821089483481981_dp, &
        0.9886737871168472_dp, 0.994400289583348_dp, 0.9979271807325227_dp, &
        0.9994294939643542_dp, 0.9998821608664179_dp, 0.9999817423033927_dp, &
        0.9999979164251658_dp, 0.9999998302273997_dp, 0.9999999904811595_dp, &
        0.9999999996482657_dp]
    real(dp), parameter :: fold_potential(33) = [ &
        -0.14332069810964979_dp, -0.14342310232455174_dp, -0.14372058037229823_dp, &
        -0.14418518544194034_dp, -0.14477434673208053_dp, -0.1454362682538622_dp, &
        -0.14611635788353103_dp, -0.1467637638688929_dp, -0.14733709186459806_dp, &
        -0.14780850993688813_dp, -0.14816570101402876_dp, -0.14841145333964229_dp, &
        -0.1485610390787995_dp, -0.14863786458631528_dp, -0.14866813235190204_dp, &
        -0.14867539549142736_dp, -0.14867588978291416_dp, -0.14706301161371105_dp, &
        -0.13730245729180268_dp, -0.11952743061296588_dp, -0.0973982667241894_dp, &
        -0.07459247577029297_dp, -0.053831348008970846_dp, -0.03666029193407603_dp, &
        -0.0235759948747276_dp, -0.014320863494296742_dp, -0.008217355963830974_dp, &
        -0.004454461244460733_dp, -0.0022815615669982644_dp, -0.0011045105030444322_dp, &
        -0.000505577757579842_dp, -0.00021893296783610943_dp, -8.974246808385839e-05_dp]
    real(dp), parameter :: fold_amplitude(32) = [ &
        0.9995341131562722_dp, 0.9995539010388593_dp, 0.9995915958963878_dp, &
        0.9996437047509769_dp, 0.9997055860154614_dp, 0.9997720424418554_dp, &
        0.9998379477674469_dp, 0.9998988180631243_dp, 0.9999512566608437_dp, &
        0.9999932262625099_dp, 1.0000241262608036_dp, 1.0000446791865287_dp, &
        1.0000566693761206_dp, 1.0000623143194332_dp, 1.0000648229731612_dp, &
        1.0000682775941816_dp, 1.0001463432424393_dp, 1.0001101885035637_dp, &
        1.0000493247480888_dp, 1.0000075608930412_dp, 0.9999840265694045_dp, &
        0.9999755866582147_dp, 0.9999768843880215_dp, 0.9999825156753204_dp, &
        0.9999886900864071_dp, 0.9999935658496597_dp, 0.9999967359128199_dp, &
        0.9999985118958554_dp, 0.9999993873416639_dp, 0.9999997714260416_dp, &
        0.9999999225048596_dp, 0.999999976065585_dp]
    real(dp), parameter :: c_potential(17) = [ &
        -0.33769029792402644_dp, -0.336295518908496_dp, -0.3282057908989582_dp, &
        -0.3098838439909671_dp, -0.28053325762379844_dp, -0.241755371172676_dp, &
        -0.19697130073229285_dp, -0.15062243822100888_dp, -0.10722204291587319_dp, &
        -0.07040639949401663_dp, -0.04222174494510891_dp, -0.02288273092985546_dp, &
        -0.011091767273698133_dp, -0.004761935654699148_dp, -0.0017954565028525014_dp, &
        -0.0005905117365605207_dp, -0.0001685888652409894_dp]
    real(dp), parameter :: c_amplitude(16) = [ &
        1.0006305330516259_dp, 1.0004724375875418_dp, 1.0004233229340844_dp, &
        1.000314041195582_dp, 1.0001851257457497_dp, 1.0000661536789073_dp, &
        0.9999796755614866_dp, 0.9999352252839488_dp, 0.999927478815188_dp, &
        0.9999419302353822_dp, 0.9999631971288616_dp, 0.9999810842404143_dp, &
        0.9999921065794097_dp, 0.999997344524265_dp, 0.9999992857284925_dp, &
        0.999999846853897_dp]
    real(dp) :: ion, b(16)
    integer :: n, k

    keeping%presheath_nodes = 17
    keeping%presheath_order = 48
    keeping%far_tau = 10.0_dp
    keeping%presheath_replacement = 'conserving'
    lengths = keeping
    lengths%presheath_replacement = 'distance'

    ! A at 60 degrees with electrons drifting at the ion speed. The valley is below 0 V and so is the edge, so the
    ! sheath does not see the outer region: wall, valley and edge are those of any replacement law. The time share
    ! takes nearly all of the current of the distance law; the amplitudes remove the rest.
    input = flowing(60.0_dp)
    ion = qe*input%ion_density_m3*input%ion_entry_speed_mps
    call keeping%solve_presheath(input, 'A', kept, status, message)
    call ok('conserving A')
    call check(trim(kept%replacement) == 'conserving', 'result records the conserving replacement')
    call near(kept%wall_potential_v, 1.1296130246884064_dp, 1e-9_dp, 'conserving A wall')
    call near(kept%minimum_potential_v, -2.7623346624615177_dp, 1e-9_dp, 'conserving A valley')
    call near(kept%band_potential_v, -1.9123852168859656_dp, 1e-9_dp, 'conserving A edge')
    call near(kept%time_share_coefficient, 0.04492494004000998_dp, 1e-9_dp, 'conserving A kappa')
    n = size(kept%outer_potential_v)
    call within(kept%outer_tau, [(10.0_dp*(real(k, dp)/16.0_dp)**3, k=0, 16)], 1e-14_dp, 'conserving A outer nodes')
    call within(kept%outer_potential_v, a_potential, 1e-9_dp, 'conserving A outer potential')
    call within(kept%outer_amplitude, a_amplitude, 1e-8_dp, 'conserving A amplitudes')
    b = kept%time_share_coefficient*sqrt(-0.5_dp*(kept%outer_potential_v(2:) + kept%outer_potential_v(:n - 1)))
    call within(kept%outer_time_share, b/(1.0_dp + b), 1e-13_dp, 'conserving A time share')
    call near(kept%outer_time_share(1), 0.05840025367147214_dp, 1e-8_dp, 'conserving A time share at the edge')
    call check(maxval(abs(kept%outer_current_a_m2)) < 1e-9_dp*ion, 'conserving A carries the ion flux at every node')
    call check(all(kept%outer_potential_v(2:) > kept%outer_potential_v(:n - 1)) .and. kept%outer_potential_v(n) < 0.0_dp, &
        'conserving A outer potential rises to the far 0 V')
    call lengths%solve_presheath(input, 'A', plain, status, message)
    call ok('distance A with drifting electrons')
    call near(kept%wall_potential_v, plain%wall_potential_v, 1e-12_dp, 'conserving A: decoupled wall')
    call near(kept%minimum_potential_v, plain%minimum_potential_v, 1e-12_dp, 'conserving A: decoupled valley')
    call near(kept%band_potential_v, plain%band_potential_v, 1e-12_dp, 'conserving A: decoupled edge')
    call check(maxval(abs(plain%outer_current_a_m2)) > 5e-3_dp*ion, 'the distance law changes the current')

    ! B_nw at 2.75 eV: the outer potential stays above 0 V, so the rate is that of the distance law and the
    ! amplitudes carry all of the conservation. Filling the bound band (-band <= E < 0) adds electrons, and the
    ! amplitudes below 1 take them from what the outward and bound electrons are replaced by.
    input = wind(2.75_dp, maxwellian_flux(36e-6_dp/qe))
    ion = qe*input%ion_density_m3*input%ion_entry_speed_mps
    call keeping%solve_presheath(input, 'B_nw', kept, status, message)
    call ok('conserving B_nw')
    call near(kept%wall_potential_v, 9.861649091607527_dp, 1e-9_dp, 'conserving B_nw wall')
    call near(kept%band_potential_v, 0.3301397582579319_dp, 1e-9_dp, 'conserving B_nw edge')
    call near(kept%time_share_coefficient, 0.22282881658622006_dp, 1e-9_dp, 'conserving B_nw kappa')
    call within(kept%outer_potential_v, nw_potential, 1e-9_dp, 'conserving B_nw outer potential')
    call within(kept%outer_amplitude, nw_amplitude, 1e-8_dp, 'conserving B_nw amplitudes')
    call check(all(kept%outer_time_share == 0.0_dp), 'conserving B_nw: the rate of the distance law above 0 V')
    call check(all(kept%outer_amplitude <= 1.0_dp + 1e-9_dp) .and. &
        all(kept%outer_amplitude(2:) - kept%outer_amplitude(:15) > -1e-9_dp), 'conserving B_nw amplitudes rise to 1')
    call check(maxval(abs(kept%outer_current_a_m2)) < 1e-9_dp*ion .and. abs(kept%current_residual_a_m2) < 1e-9_dp*ion, &
        'conserving B_nw carries the ion flux at every node')
    call check(all(kept%outer_potential_v(2:) < kept%outer_potential_v(:16)) .and. kept%outer_potential_v(17) > 0.0_dp, &
        'conserving B_nw outer potential falls to the far 0 V')

    ! B_out with a fold edge at 4 eV: the turning region between the edge and the valley is solved with its
    ! amplitudes, then the profile beyond the valley on nodes - 1 more nodes.
    input = wind(4.0_dp, maxwellian_flux(36e-6_dp/qe))
    ion = qe*input%ion_density_m3*input%ion_entry_speed_mps
    call keeping%solve_presheath(input, 'B_out', kept, status, message)
    call ok('conserving B_out')
    call near(kept%wall_potential_v, 9.20373342840833_dp, 1e-9_dp, 'conserving B_out wall')
    call near(kept%band_potential_v, -0.14332069810964979_dp, 1e-8_dp, 'conserving B_out edge')
    call near(kept%minimum_potential_v, -0.14867588978291416_dp, 1e-8_dp, 'conserving B_out valley')
    call near(kept%time_share_coefficient, 0.14390417732658387_dp, 1e-9_dp, 'conserving B_out kappa')
    call check(size(kept%outer_tau) == 33 .and. kept%minimum_potential_v == kept%outer_potential_v(17), &
        'conserving B_out: nodes - 1 more nodes beyond the valley')
    call within(kept%outer_potential_v, fold_potential, 1e-9_dp, 'conserving B_out outer potential')
    call within(kept%outer_amplitude, fold_amplitude, 1e-8_dp, 'conserving B_out amplitudes')
    call check(maxval(abs(kept%outer_current_a_m2)) < 1e-9_dp*ion .and. abs(kept%current_residual_a_m2) < 1e-9_dp*ion, &
        'conserving B_out carries the ion flux at every node')
    call near(kept%seed%minimum_depth_v, -kept%minimum_potential_v, 1e-12_dp, 'conserving B_out seed depth')
    call near(kept%seed%minimum_tau, 0.02618145779863574_dp, 1e-8_dp, 'conserving B_out valley distance')

    ! C: the wall is the lowest potential and the outer profile rises from the edge as for A; auto tries C first.
    input = wind(4.0_dp, maxwellian_flux(0.3e-6_dp/qe))
    ion = qe*input%ion_density_m3*input%ion_entry_speed_mps
    call keeping%solve_presheath(input, 'auto', kept, status, message)
    call ok('conserving auto (C)')
    call check(trim(kept%branch) == 'C', 'conserving auto solves C first')
    call near(kept%wall_potential_v, -0.9489244751645355_dp, 1e-12_dp, 'conserving C wall')
    call near(kept%band_potential_v, -0.33769029792402644_dp, 1e-10_dp, 'conserving C edge')
    call within(kept%outer_potential_v, c_potential, 1e-9_dp, 'conserving C outer potential')
    call within(kept%outer_amplitude, c_amplitude, 1e-8_dp, 'conserving C amplitudes')
    call check(maxval(abs(kept%outer_current_a_m2)) < 1e-9_dp*ion, 'conserving C carries the ion flux at every node')

    ! Electrons without drift bring no net flux from far away, so no height can carry the ion flux.
    call keeping%solve_presheath(still_wind(30.0_dp), 'A', kept, status, message)
    call check(status == SHEATH_INVALID_ARGUMENT .and. index(message, 'without current') > 0, &
        'conserving needs a far reservoir without current')
    ! A prescribed wall leaves the wall current free, which the far reservoir does not carry.
    call keeping%solve_presheath_at_wall(input, -0.9_dp, prescribed, status, message)
    call check(status == SHEATH_INVALID_ARGUMENT .and. size(prescribed) == 0, &
        'conserving is not solved at a prescribed wall')
  end subroutine conserving_replacement

  !> still_wind with the electrons drifting at the ion speed, so that the far reservoir carries no current.
  type(fixed_reservoir_input) function flowing(elevation_deg) result(r)
    real(dp), intent(in) :: elevation_deg
    r = still_wind(elevation_deg)
    r%electrons(1)%drift_mps = r%ion_entry_speed_mps
  end function flowing

  type(fixed_reservoir_input) function still_wind(elevation_deg, temperature_ev) result(r)
    real(dp), intent(in) :: elevation_deg
    real(dp), intent(in), optional :: temperature_ev
    real(dp) :: normal, temperature
    normal = sin(elevation_deg*pi/180.0_dp)
    temperature = 12.0_dp
    if (present(temperature_ev)) temperature = temperature_ev
    r%electrons = [maxwellian_electrons(8.7e6_dp, temperature)]
    r%ion_density_m3 = 8.7e6_dp
    r%ion_entry_speed_mps = 468e3_dp*normal
    r%emission = maxwellian_emission(64e6_dp*normal, 2.2_dp)
  end function still_wind

  type(emission_source) function maxwellian_flux(flux) result(source)
    real(dp), intent(in) :: flux
    source = maxwellian_emission(2.0_dp*sqrt(pi)*flux/sqrt(2.0_dp*qe*2.2_dp/me), 2.2_dp)
  end function maxwellian_flux

  !> The table spans the emission that turns in the outer region, from -band to -min(valley, outer potentials, 0);
  !! its bins carry the number flux of the differential table between their energies.
  subroutine replaced_table(label)
    character(len=*), intent(in) :: label
    real(dp) :: trapezoid
    integer :: n
    n = size(outer%replaced_return_energy_ev)
    call check(n > 2 .and. size(outer%replaced_return_flux_m2_s_ev) == n .and. &
        size(outer%replaced_return_bin_flux_m2_s) == n - 1, label//' replaced-return table')
    if (n <= 2) return
    call near(outer%replaced_return_energy_ev(1), -outer%band_potential_v, 1e-12_dp, label//' table starts at the band')
    call near(outer%replaced_return_energy_ev(n), -min(outer%minimum_potential_v, minval(outer%outer_potential_v), &
        0.0_dp), 1e-12_dp, label//' table ends at the lowest outer potential')
    call check(all(outer%replaced_return_energy_ev(2:) > outer%replaced_return_energy_ev(:n - 1)) .and. &
        all(outer%replaced_return_flux_m2_s_ev > 0.0_dp) .and. all(outer%replaced_return_bin_flux_m2_s > 0.0_dp), &
        label//' table ascends with positive fluxes')
    ! The bins integrate the return law exactly; the trapezoid over the table points errs by about 1e-4 next to the
    ! square-root kinks where an orbit starts to turn at a node.
    trapezoid = sum(0.5_dp*(outer%replaced_return_flux_m2_s_ev(2:) + outer%replaced_return_flux_m2_s_ev(:n - 1)) &
        *(outer%replaced_return_energy_ev(2:) - outer%replaced_return_energy_ev(:n - 1)))
    call near(sum(outer%replaced_return_bin_flux_m2_s), trapezoid, 1e-3_dp, label//' bins hold the table flux')
  end subroutine replaced_table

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

  !> Arrays of the same size that differ by at most tolerance (absolute) in every element.
  subroutine within(actual, expected, tolerance, label)
    real(dp), intent(in) :: actual(:), expected(:), tolerance
    character(len=*), intent(in) :: label
    if (size(actual) /= size(expected)) then
      print *, 'FAIL: ', label, size(actual), size(expected)
      error stop 1
    end if
    if (.not. (all(ieee_is_finite(actual)) .and. all(abs(actual - expected) <= tolerance))) then
      print *, 'FAIL: ', label, maxval(abs(actual - expected))
      error stop 1
    end if
  end subroutine within
end program test_fixed_reservoir
