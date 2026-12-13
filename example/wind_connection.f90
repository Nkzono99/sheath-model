! SPDX-License-Identifier: MIT
!> Wind 3DP ECHSFITS 1996-07-08 07:04:59.799 UTC (doi:10.48322/rgf7-3h67),
!! SWE H1 07:05:08.755 and mean MFI H0 BGSE over 96 s, NASA SPDF.
!! Hypothetical dayside site. See examples/wind_connection.py for assumptions.
!! fpm run --profile release --example wind_connection
!! For two spectral controls, append -- uv or -- uv-tail from the repository root.
!! To resolve electron origins append e.g. -- uv-tail --track-emission.
!! For steady columns use -- uv-tail --sphere or -- uv-tail --disk. Append 19960523
!! to select Wind 3DP at 07:52:00.508, SWE H1 at 07:52:29.154, MFI H0 over 96 s.
!! For the oblique-field example use -- uv-tail --oblique [age [samples_per_cell [cells_per_debye]]].
!! The default age of 32 is short. For the gyro return study use 1250.
program wind_connection
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, radius = 1737400.0_dp
  type(fixed_reservoir_input) :: wind
  type(lambertian_spectrum) :: full
  type(connection_options) :: opt
  type(connection_result) :: s
  type(high_mach_valley) :: valley
  type(energy_barriers) :: ref
  type(magnetic_connection) :: line
  type(ballistic_source) :: source
  type(electron_crossing) :: hit
  type(sheath_transit) :: flight
  type(electron_projection) :: projection
  real(dp) :: field(3), velocity(3), site(3), density(3), temperature(3), transverse(3), drift(3)
  real(dp), parameter :: speeds(2) = [400.e3_dp, 1500.e3_dp]
  real(dp) :: height, offset, phase, lower, width
  integer(i32) :: status
  character(len=256) :: message
  character(len=32) :: model, tracking, day
  integer :: i

  call get_command_argument(1, model)
  call get_command_argument(2, tracking)
  day = '19960708'
  if (tracking == '--disk' .or. tracking == '--sphere') then
    if (command_argument_count() > 3) error stop 'expected --disk or --sphere [19960708 or 19960523]'
    if (command_argument_count() == 3) call get_command_argument(3, day)
  end if
  select case (day)
  case ('19960708')
    field = [-3.09050417_dp, 4.14390516_dp, -2.03074121_dp]*1.e-9_dp
    velocity = [-410.39505005_dp, -13.78954220_dp, 2.18496704_dp]*1.e3_dp
    width = 45.9249649e3_dp
    density = [9.0868578_dp, 0.38888136_dp, 0.07664637_dp]*1.e6_dp
    temperature = [11.48214149_dp, 60.19538498_dp, 9.43764305_dp]
    transverse = [11.51082134_dp, 51.91386032_dp, 39.30410767_dp]
    drift = [-74.13669586_dp, 728.50848389_dp, 4104.77978516_dp]*1.e3_dp
  case ('19960523')
    field = [-3.60543776_dp, 4.31069946_dp, 1.86634791_dp]*1.e-9_dp
    velocity = [-413.84552002_dp, 12.64038467_dp, -24.74787140_dp]*1.e3_dp
    width = 35.60767746e3_dp
    density = [8.90407372_dp, 0.36137709_dp, 0.01899385_dp]*1.e6_dp
    temperature = [11.10277653_dp, 53.48958969_dp, 11.78088188_dp]
    transverse = [10.96285629_dp, 51.70684814_dp, 23.63033676_dp]
    drift = [-47.50699234_dp, 235.38391113_dp, 5191.04003906_dp]*1.e3_dp
  case default
    error stop 'expected 19960708 or 19960523'
  end select
  site = -field/norm2(field)
  call trace_magnetic_connection((radius + 100.e3_dp)*site, velocity, field, radius, line, status, message)
  call ok()
  if (.not. line%connected) error stop 'missed the surface'

  ! Remove the ion-frame mean drift (-7.93 km/s in July, -25.78 in May).
  drift = drift - dot_product(density, drift)/sum(density)
  allocate (wind%electrons(3))
  do i = 1, 3
    call line%project_electrons(density(i), temperature(i), transverse(i), projection, status, message, drift(i))
    call ok()
    wind%electrons(i) = projection%normal
  end do
  wind%ion_density_m3 = sum(density)
  wind%ion_entry_speed_mps = line%normal_inflow_mps
  wind%ion_temperature_ev = wind%ion_mass_kg*width**2/(2*qe)
  if (tracking == '--oblique') then
    call oblique()
    stop
  end if
  if (tracking /= '' .and. tracking /= '--track-emission' .and. tracking /= '--disk' .and. tracking /= '--sphere') &
      error stop 'expected --sphere, --disk, --track-emission or --oblique'
  select case (model)
  case ('', 'maxwellian')
    ! Independent emission assumption (doi:10.1016/j.pss.2013.07.008).
    wind%emission = maxwellian_emission(1.0_dp, 1.47_dp)
    wind%emission = wind%emission%with_outward_flux(4.5e-6_dp*site(1)/qe, wind%electron_mass_kg)
  case ('uv', 'uv-tail')
    full = solar_spectrum(model == 'uv-tail', site(1))
    wind%emission = lambertian_emission(full%total_energy_edges_ev, full%bin_flux_m2_s)
  case default
    error stop 'choose maxwellian, uv or uv-tail'
  end select
  if (tracking == '--disk' .or. tracking == '--sphere') then
    call projected(tracking == '--sphere')
    stop
  end if
  print '(a,f12.6)', 'Sun angle from normal [deg]     ', acos(line%normal(1))*180/acos(-1.0_dp)
  print '(a,f12.6)', 'Line contact age [s]            ', line%age_s
  ! A bound above n_i rules out a neutral distant end for a floating
  ! steady plane, even if only the incoming half of the wind is imposed.
  call steady_density_lower_bound(wind, lower, status, message)
  call ok()
  print '(a,f12.6)', 'Steady far n_e lower bound [cm-3] ', lower*1.e-6_dp
  print '(a,f12.6)', 'Required far n_i [cm-3]           ', wind%ion_density_m3*1.e-6_dp
  ! Test all profiles up to a voltage ceiling, now allowing reflected ions.
  block
    type(kinetic_wind_input) :: ions
    type(ion_reflection_bound) :: test
    ions%electrons = wind%electrons
    ions%ion_temperature_ev = wind%ion_temperature_ev
    ions%emission = wind%emission
    call steady_ion_reflection_bound(ions, 50.0_dp, test, status, message)
    call ok()
    print '(a,f12.6)', 'M<=50 V, max reflected n_i [cm-3] ', test%reflected_ion_upper_m3*1.e-6_dp
    print '(a,f12.6)', 'M<=50 V, n_e-n_i bound [cm-3]     ', test%excess_lower_m3*1.e-6_dp
  end block
  ! An estimate for a separated inner minimum and uniform ion density.
  ! Neither constraint is needed for the time evolution.
  call estimate_high_mach_valley(wind, valley, status, message)
  if (status == SHEATH_OK) then
    print '(a,f12.6)', 'High Mach edge vs wind [V]      ', valley%edge_potential_v
    print '(a,f12.6)', 'High Mach wall vs wind [V]      ', valley%wall_potential_v
    print '(a,f12.6)', 'High Mach wall vs edge [V]      ', valley%wall_potential_v - valley%edge_potential_v
    print '(a,f12.6)', 'High Mach minimum height [m]    ', valley%minimum_height_m
    print '(a,f12.6)', 'High Mach wall field [V/m]      ', valley%electric_field_v_m(1)
    print '(a,f12.6)', 'Ion density change estimate [%] ', 100*valley%ion_density_change
    ! Conditional test for an exterior depending on z/t. Use separated
    ! incident velocities and allow 1.e-5 thermal speeds of uncertainty.
    block
      real(dp), parameter :: targets(4, 2) = reshape([.07_dp, .10_dp, .15_dp, .23_dp, &
          .001_dp, .01_dp, .04_dp, .15_dp], [4, 2])
      real(dp) :: v0, drop, bound
      integer :: j(4), k
      v0 = sqrt(qe*temperature(1)/wind%electron_mass_kg)
      drop = 0
      do k = 1, 2
        do i = 1, 4
          j(i) = 1 + count(valley%inward_speed_mps < targets(i, k)*v0)
        end do
        if (any(j > size(valley%inward_speed_mps))) error stop 'missing sample velocity'
        call similarity_drop_lower_bound(valley%inward_speed_mps(j), valley%wind_inward_speed_mps(j), &
            1.e-5_dp*v0, bound, status, message, electron_mass_kg=wind%electron_mass_kg)
        call ok()
        drop = max(drop, bound)
      end do
      print '(a,f12.6)', 'Min. similarity drop [mV]       ', 1.e3_dp*drop
      ! Below both endpoints a global minimum must occur in the interior.
      if (drop > max(0._dp, valley%edge_potential_v) .and. valley%similarity_minimum_excluded) then
        print '(a)', 'Smooth constant-density similarity exterior excluded for this inner candidate.'
      else
        print '(a)', 'Similarity exterior tests inconclusive.'
      end if
    end block
  else
    print '(a)', 'High Mach inner valley unresolved'
  end if

  opt = connection_options(velocity_cells=768, outer_step_debye=4.0_dp, track_emission=tracking /= '')
  call solve_connection(wind, 100.0_dp, s, status, message, opt)
  call ok()
  print '(a,es12.5)', 'Column mean time [s]            ', s%mean_time_s
  print '(a,f12.6)', 'Reference Debye length [m]      ', s%debye_length_m
  print '(a,f12.6)', 'Wall relative to wind [V]       ', s%wall_potential_v
  print '(a,f12.6)', 'Wall temporal deviation [V]     ', s%potential_std_v(1)
  print '(a,f12.6)', 'Profile minimum [V]             ', s%minimum_potential_v
  ! Full-run energy balance, relative to all injected normal kinetic energy.
  print '(a,f12.6)', 'Electron residual/emission [%]  ', 100*s%electron_energy%residual_j_m2/s%emission_energy_j_m2
  height = 10*s%debye_length_m
  call s%barriers_at(height, -1, ref, status, message)
  call ok()
  print '(a,f12.6)', 'At 10 lengths vs wind [V]       ', ref%height_potential_v
  print '(a,f12.6)', 'Wall vs 10 lengths [V]          ', ref%wall_relative_v
  i = minloc(abs(s%z_m - height), dim=1)
  print '(a,f12.6)', 'Relative std at nearest face [V]', s%wall_relative_std_v(i)
  print '(a,f12.6)', 'Electron wall to 10 lengths [eV]', ref%wall_to_height_ev
  print '(a,f12.6)', 'Electron 10 lengths to wall [eV]', ref%height_to_wall_ev
  print '(a,f12.6)', 'Electron 10 lengths to wind [eV]', ref%height_to_wind_ev
  call s%barriers_at(height, 1, ref, status, message)
  call ok()
  print '(a,f12.6)', 'Proton 10 lengths to wall [eV]  ', ref%height_to_wall_ev
  if (opt%track_emission) then
    block
      real(dp) :: flux, escape, returned, inward
      ! The inward moment at height need not reach the wall.
      call emitted_fluxes(wind%emission, wind%electron_mass_kg, 0.0_dp, flux, escape, returned)
      returned = flux - s%emitted_electron_flux_m2_s(1)
      i = count(s%z_m <= height)
      associate (v => s%electron_velocity_mps, g => s%emitted_electron_vdf_s_m4(:, i))
        inward = -dot_product(g, min(v, 0.0_dp))*(v(2) - v(1))
      end associate
      print '(a,f12.6)', 'Emission [uA/m2]                ', 1.e6_dp*qe*flux
      print '(a,f12.6)', 'Returned to wall [uA/m2]        ', 1.e6_dp*qe*returned
      print '(a,f12.6)', 'Returning at 10 lengths [uA/m2] ', 1.e6_dp*qe*inward
    end block
  end if
  ! Geometric check for the hypothetical 100 km observer.
  call line%ballistic_source(400.e3_dp, source, status, message)
  call ok()
  if (source%hit) print '(a,f12.6)', 'Guiding centre offset [km]      ', norm2(source%position_m - line%footpoint_m)*1.e-3_dp
  ! Uniform B and convective E outside, then the same frozen planar
  ! layer even at displaced footprints. Check the neglected gyro phase.
  do i = 1, size(speeds)
    call trace_electron_orbit((radius + 100.e3_dp)*site, speeds(i)*site, velocity, field, radius + height, hit, status, message)
    call ok()
    if (.not. hit%hit) cycle
    call hit%through_sheath(s, height, flight, status, message)
    call ok()
    offset = norm2(hit%position_m - (radius + height)*site)
    phase = qe*norm2(field)*flight%flight_time_s/wind%electron_mass_kg
    print '(a,f12.6)', 'Outward velocity [km/s]         ', speeds(i)*1.e-3_dp
    print '(a,f12.6)', 'Helical offset at match [km]    ', offset*1.e-3_dp
    print '(a,f12.6)', 'Normal energy at match [eV]     ', hit%normal_energy_ev
    print '(a,f12.6)', 'Closest height [m]              ', flight%closest_height_m
    print '(a,f12.6)', 'Gyro phase in layer [rad]       ', phase
    if (flight%reaches_wall) then
      print '(a)', 'Backtrace reaches wall'
    else
      print '(a)', 'Backtrace turns above wall'
    end if
  end do

contains

  function solar_spectrum(include_tail, cosine) result(emission)
    logical, intent(in) :: include_tail
    real(dp), intent(in) :: cosine
    type(lambertian_spectrum) :: emission
    character(len=256) :: row
    real(dp), allocatable :: edge(:), flux(:)
    real(dp) :: uv, uv_tail
    integer :: unit, ios, n, j

    open (newunit=unit, file='examples/data/wind_'//trim(day)//'.dat', status='old', action='read', iostat=ios)
    if (ios /= 0) error stop 'run the example from the repository root'
    n = 0
    do
      read (unit, '(a)', iostat=ios) row
      if (is_iostat_end(ios)) exit
      if (ios /= 0) error stop 'failed to read the solar spectrum'
      if (row(1:1) /= '#') n = n + 1
    end do
    rewind (unit)
    allocate (edge(0:n), flux(n))
    edge(0) = 0
    j = 0
    do while (j < n)
      read (unit, '(a)') row
      if (row(1:1) == '#') cycle
      j = j + 1
      read (row, *) edge(j), uv, uv_tail
      flux(j) = cosine*merge(uv_tail, uv, include_tail)
    end do
    close (unit)
    emission%total_energy_edges_ev = edge
    emission%bin_flux_m2_s = flux
  end function solar_spectrum

  subroutine projected(sphere)
    logical, intent(in) :: sphere
    type(steady_profile) :: column
    type(steady_sheath) :: d
    type(exterior_plane) :: p
    real(dp), parameter :: distances(*) = [0._dp, 100.e3_dp/radius, 1._dp, 2._dp, 4._dp, 10._dp, 20._dp, 40._dp]
    integer :: k
    real(dp) :: fraction, above
    if (sphere) then
      call solve_steady_sphere(wind, d, status, message, radius, norm2(line%convection_mps), site(1))
      print '(a)', 'Steady spherical dayside, linear projected exterior.'
    else
      call solve_steady_disk(wind, d, status, message, radius, norm2(line%convection_mps))
      print '(a)', 'Steady disk, linear exterior.'
    end if
    call ok()
    print '(a,a13)', 'Wind date                       ', trim(day)
    print '(a,f12.6)', 'Transverse flow [km/s]           ', d%transverse_speed_mps*1.e-3_dp
    print '(a,f12.6)', 'Wall vs wind [V]                 ', d%layer%wall_potential_v
    print '(a,f12.6)', 'Inner minimum vs wind [V]        ', d%layer%minimum_potential_v
    print '(a,f12.6)', 'Wall vs edge [V]                 ', d%layer%wall_potential_v - d%layer%edge_potential_v
    print '(a,f12.6)', 'Wall to minimum [m]              ', d%layer%minimum_height_m
    print '(a,f12.6)', 'Ion density change estimate [%]  ', d%layer%ion_density_change*100
    print '(a,2f12.6)', 'Exterior E range bound [uV/m]    ', d%field_bounds_v_m*1.e6_dp
    print '(a,f12.6)', 'VDF fraction lower bound         ', d%distribution_fraction_lower_bound
    print '(a,f16.4)', 'Integral of exterior phi [V km]  ', d%potential_integral_vm*1.e-3_dp
    if (.not. sphere) then
      ! Match the chords of a flattened dayside projection by scaling h/R.
      fraction = 0.5_dp*(1 + site(1))
      call d%exterior_voltage_at(100.e3_dp/fraction, above, status, message)
      call ok()
      print '(a,f12.6)', 'Daylit chord radius [km]         ', radius*fraction*1.e-3_dp
      print '(a,f12.6)', 'Wall vs 100 km, daylit width [V] ', d%layer%wall_potential_v - above
    end if
    call d%profile_at([0._dp, 0.5_dp*d%layer%minimum_height_m, d%layer%minimum_height_m, 50._dp, 100._dp, 1.e3_dp, &
        100.e3_dp, radius, 4*radius, 40*radius, 200*radius], column, status, message)
    call ok()
    print '(a,f12.6)', 'Wall vs 100 km [V]               ', column%potential_v(1) - column%potential_v(7)
    print '(a)', 'Composite column from the wall [m]   phi [V]   E [V/m]'
    do k = 1, size(column%z_m)
      print '(es18.5,f16.8,es16.6)', column%z_m(k), column%potential_v(k), column%electric_field_v_m(k)
    end do
    print '(a)', 'Exterior from edge h/R, phi [V], E [uV/m], half L1 wind mismatch [%]'
    do k = 1, size(distances)
      call d%exterior_at(distances(k)*radius, p, status, message)
      call ok()
      print '(4f12.6)', distances(k), p%potential_v, p%field_v_m*1.e6_dp, 100*p%mismatch_fraction
    end do
  end subroutine

  subroutine oblique()
    type(gyrotropic_wind) :: gyro
    type(magnetized_result) :: column
    type(magnetized_options) :: config
    type(return_response) :: returns
    type(emission_source) :: thermal
    real(dp), parameter :: noon(3) = [1._dp, 0._dp, 0._dp]
    real(dp) :: age, strength, monitor, first, last, delay, wp
    character(len=64) :: arg
    integer :: k, j

    age = 32._dp
    config = magnetized_options(8, 32, sequence=17)
    call get_command_argument(3, arg)
    if (arg /= '') read (arg, *) age
    call get_command_argument(4, arg)
    if (arg /= '') read (arg, *) config%samples_per_cell
    call get_command_argument(5, arg)
    if (arg /= '') read (arg, *) config%cells_per_debye
    if (config%cells_per_debye <= 0) error stop 'cells_per_debye must be positive'
    config%max_step_omega_pe_t = .5_dp/config%cells_per_debye
    gyro%axis = field
    gyro%velocity_mps = velocity
    gyro%electrons = [(gyrotropic_electrons(density(k), temperature(k), transverse(k), drift(k)), k=1, 3)]
    monitor = 10*sqrt(8.8541878128e-12_dp*temperature(1)/(sum(density)*qe))
    select case (model)
    case ('', 'maxwellian')
      thermal = maxwellian_emission(1._dp, 1.47_dp)
      thermal = thermal%with_outward_flux(4.5e-6_dp/qe, wind%electron_mass_kg)
    case ('uv', 'uv-tail')
      full = solar_spectrum(model == 'uv-tail', 1._dp)
    case default
      error stop 'choose maxwellian, uv or uv-tail'
    end select
    first = 0
    last = .6_dp*age
    delay = .4_dp*age
    if (age >= 1240) then
      first = 80
      last = 240
      delay = 1000
    end if
    print '(a)', 'Subsolar, constant ions. Check convergence before interpreting the wall sign.'
    print '(a,2f12.4)', 'First exits [omega_pe t]        ', first, last
    print '(a,f12.4)', 'Follow-up [omega_pe t]          ', delay
    j = 1 + 10*config%cells_per_debye
    do k = 1, 2
      strength = merge(norm2(field), 0._dp, k == 1)
      if (model == 'uv' .or. model == 'uv-tail') then
        call solve_magnetized_connection(gyro, full, noon, strength, age, monitor, column, status, message, config)
      else
        call solve_magnetized_connection(gyro, thermal, noon, strength, age, monitor, column, status, message, config)
      end if
      call ok()
      print '(a,f12.6)', 'Field [nT]                      ', strength*1.e9_dp
      if (strength > 0) then
        wp = column%plasma_frequency_rad_s
        print '(a,f12.6)', 'Follow-up [gyroperiods]         ', delay*qe*strength/(2*acos(-1._dp)*wind%electron_mass_kg*wp)
      end if
      print '(a,f12.6)', 'Wall, Gauss law [V]             ', column%potential_v(1)
      associate (v => column%force_potential_v)
        print '(a,f12.6)', 'Wall, interpolated field [V]    ', v(1)
        print '(a,f12.6)', 'Wall minus min below monitor [V]', v(1) - minval(v(:j))
        print '(a,f12.6)', 'Monitor height [m]              ', monitor
        print '(a,f12.6)', 'Monitor vs wind [V]             ', v(j)
      end associate
      print '(a,f12.6)', 'Reference band RMS [V]          ', column%reference_rms_v
      wp = column%plasma_frequency_rad_s
      call column%return_response(first/wp, last/wp, delay/wp, returns, status, message)
      if (status /= SHEATH_OK) then
        print '(a)', trim(message)
        cycle
      end if
      print '(a,f12.6)', 'First exits [10^6/m^2]          ', 1.e-6_dp*returns%outgoing_m2
      print '(a,f12.6)', 'First return [%]                ', 100*real(returns%kernel, dp)
      print '(a,f12.6)', 'Reabsorbed [%]                  ', 100*returns%reabsorbed_m2/returns%outgoing_m2
      print '(a,f12.6)', 'Cut off before return [%]       ', 100*returns%lost_m2/returns%outgoing_m2
      if (returns%returned_m2 > 0) then
        print '(a,f12.6)', 'Mean return delay [ms]          ', 1.e3_dp*returns%mean_delay_s
        print '(a,f12.6)', 'RMS lateral displacement [km]  ', 1.e-3_dp*returns%rms_displacement_m
      end if
    end do
  end subroutine

  subroutine ok()
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'wind connection failed'
    end if
  end subroutine ok

end program wind_connection
