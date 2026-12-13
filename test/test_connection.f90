! SPDX-License-Identifier: MIT
program test_connection
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model
  use sheath_model_transport, only: accelerate, streaming
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, eps0 = 8.8541878128e-12_dp
  type(fixed_reservoir_input) :: wind
  type(kinetic_wind_input) :: kinetic
  type(connection_options) :: opt
  type(connection_result) :: s
  type(energy_barriers) :: barriers
  type(magnetic_connection) :: line
  type(electron_projection) :: projection
  type(ballistic_source) :: source
  type(electron_crossing) :: hit
  type(sheath_transit) :: transit
  type(steady_outflow) :: outflow
  type(inflow_balance) :: balance
  integer(i32) :: status
  integer :: n, j
  character(len=256) :: message
  real(dp) :: dv, incoming, loss, beam(12, 2), vel(12), r(3), u(3), b(3), total, escape, returning
  real(dp), allocatable :: dz(:), ne(:), charge(:)

  ! A sharp beam must receive exactly the electric impulse even where
  ! the limiter changes the parabolic reconstruction.
  beam = 0.0_dp
  beam(6, :) = 1.0_dp
  vel = [(real(j - 1, dp), j=1, 12)]
  loss = 0.0_dp
  call accelerate(beam, [2.25_dp, -3.5_dp], loss)
  if (loss /= 0 .or. any(beam < 0)) error stop 'beam lost'
  if (any(abs(sum(beam, dim=1) - 1) > 1.e-14_dp)) error stop 'beam mass'
  if (any(abs(matmul(vel, beam) - [7.25_dp, 1.5_dp]) > 1.e-14_dp)) error stop 'beam impulse'

  ! Same warm two-component case with a binned source as tests/test_connection.py.
  wind%ion_density_m3 = 1.e7_dp
  wind%ion_entry_speed_mps = 250.e3_dp
  wind%ion_temperature_ev = 8.0_dp
  wind%electrons = [maxwellian_electrons(9.5e6_dp, 10.0_dp, 225.e3_dp), maxwellian_electrons(5.e5_dp, 22.0_dp, 725.e3_dp)]
  ! Isotropic energy shell: integral from 1 to 3 of 2 E (1 - 1/E) dE = 4.
  wind%emission = lambertian_emission([1.0_dp, 3.0_dp], [8.0_dp])
  call emitted_fluxes(wind%emission, wind%electron_mass_kg, 1.0_dp, total, escape, returning)
  if (total /= 8 .or. escape /= 4 .or. returning /= 4) error stop 'normal energy projection'
  wind%emission = lambertian_emission([1.0_dp, 1.0_dp], [2.0_dp])
  call solve_connection(wind, 1.0_dp, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'invalid total energy bins'
  wind%emission = binned_emission([0.0_dp, 0.5_dp, 3.0_dp, 9.0_dp, 14.0_dp], [1.5e12_dp, 8.e12_dp, 4.e12_dp, 2.e12_dp])
  opt = connection_options(velocity_cells=192, wall_step_debye=0.1_dp, max_step_omega_pe_t=0.08_dp)
  call solve_connection(wind, 8.0_dp, s, status, message, opt)
  call ok()
  if (abs(s%wall_potential_v - 2.345326660675_dp) > 1.e-8_dp) error stop 'wall potential'
  if (allocated(s%ion_velocity_mps) .or. allocated(s%ion_vdf_s_m4)) error stop 'fluid ion distribution'
  if (allocated(s%ion_energy)) error stop 'kinetic energy for isothermal ions'
  if (allocated(s%emitted_electron_vdf_s_m4) .or. allocated(s%emitted_electron_flux_m2_s)) &
      error stop 'emission tracking disabled'
  if (abs(s%minimum_potential_v + 2.621628333643_dp) > 1.e-8_dp) error stop 'minimum'
  if (abs(s%minimum_height_m/s%debye_length_m - 2.4_dp) > 1.e-10_dp) error stop 'minimum height'
  if (abs(s%mean_time_s*s%plasma_frequency_rad_s - 6.4_dp) > 1.e-12_dp) error stop 'mean age'
  if (abs(s%potential_std_v(1) - 0.404186983910_dp) > 1.e-8_dp) error stop 'temporal rms'
  if (s%wall_relative_std_v(1) /= 0 .or. s%wall_relative_std_v(size(s%z_m)) /= s%potential_std_v(1)) &
      error stop 'reference fluctuations'
  if (abs(s%current_a_m2(1)) < 1.e-9_dp) error stop 'wall still charging'
  if (maxval(abs(s%current_a_m2 + s%displacement_current_a_m2)) > 2.e-18_dp) error stop 'total current'
  n = size(s%z_m) - 1
  if (s%potential_v(n + 1) /= 0 .or. abs(s%electric_field_v_m(n + 1)) > 1.e-12_dp) error stop 'far reference'
  dz = s%z_m(2:) - s%z_m(:n)
  dv = s%electron_velocity_mps(2) - s%electron_velocity_mps(1)
  if (any(s%electron_vdf_s_m4 < 0)) error stop 'negative phase density'
  ne = dv*sum(s%electron_vdf_s_m4, dim=1)
  if (any(abs(ne/s%electron_density_m3 - 1) > 1.e-12_dp)) error stop 'electron moment'
  charge = qe*(s%ion_density_m3 - ne)
  if (any(abs(eps0*(s%electric_field_v_m(2:) - s%electric_field_v_m(:n))/dz - charge) > 1.e-22_dp)) &
      error stop 'Gauss law'
  if (abs(dot_product(dz, charge) + eps0*s%electric_field_v_m(1)) > 1.e-21_dp) error stop 'floating column'
  if (any(abs((s%potential_v(2:) - s%potential_v(:n))/dz + &
      0.5_dp*(s%electric_field_v_m(2:) + s%electric_field_v_m(:n))) > 1.e-13_dp)) error stop 'voltage integral'
  if (abs(dot_product(s%electron_velocity_mps, s%electron_vdf_s_m4(:, n))*dv/(250.e3_dp*1.e7_dp) + 1) > 1.e-12_dp) &
      error stop 'wind current'
  call s%barriers_at(0.0_dp, -1, barriers, status, message)
  call ok()
  if (barriers%height_to_wall_ev /= 0 .or. &
      abs(barriers%height_to_wind_ev - s%wall_potential_v + s%minimum_potential_v) > 1.e-12_dp) error stop 'wall path'
  call s%barriers_at(s%z_m(2)/2, -1, barriers, status, message)
  call ok()
  if (abs(barriers%height_potential_v - sum(s%potential_v(:2))/2) > 1.e-12_dp) error stop 'local reference'
  if (barriers%height_to_wall_ev /= 0 .or. barriers%wind_to_height_ev /= -s%minimum_potential_v) error stop 'outer path'
  call s%barriers_at(s%z_m(n + 1), -1, barriers, status, message)
  call ok()
  if (barriers%height_to_wind_ev /= 0 .or. barriers%height_to_wall_ev /= -s%minimum_potential_v) error stop 'far path'
  call s%barriers_at(-1.0_dp, -1, barriers, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'negative height'
  call s%barriers_at(0.0_dp, 0, barriers, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'zero charge'
  block
    type(connection_result) :: profile
    profile%z_m = [0.0_dp, 1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp, 5.0_dp]
    profile%potential_v = [3.0_dp, -2.0_dp, 1.0_dp, -3.0_dp, 5.0_dp, 0.0_dp]
    profile%wall_potential_v = profile%potential_v(1)
    call profile%barriers_at(2.5_dp, 2, barriers, status, message)
    call ok()
    if (barriers%height_potential_v /= -1 .or. barriers%wall_relative_v /= 4) error stop 'ion reference'
    if (barriers%wall_to_height_ev /= 0 .or. barriers%height_to_wall_ev /= 8) error stop 'ion inner maximum'
    if (barriers%height_to_wind_ev /= 12 .or. barriers%wind_to_height_ev /= 10) error stop 'ion outer maximum'
  end block

  opt%track_emission = .true.
  call solve_connection(wind, 8.0_dp, s, status, message, opt)
  call ok()
  if (abs(s%wall_potential_v - 2.345326660675_dp) > 1.e-8_dp) error stop 'tracking changed field'
  if (any(s%emitted_electron_vdf_s_m4 < 0 .or. s%emitted_electron_vdf_s_m4 > s%electron_vdf_s_m4)) &
      error stop 'invalid partition'
  if (abs(s%emitted_electron_flux_m2_s(1)/1.e12_dp - 4.22308933330_dp) > 1.e-8_dp) error stop 'net wall emission'
  returning = -dv*dot_product(min(0.0_dp, s%electron_velocity_mps), s%emitted_electron_vdf_s_m4(:, 11))
  if (abs(returning/1.e12_dp - 0.18794248253_dp) > 1.e-8_dp) error stop 'return flux'
  call solve_connection(wind, 0.02_dp, s, status, message, opt)
  call ok()
  call emitted_fluxes(wind%emission, wind%electron_mass_kg, 0.0_dp, total, escape, returning)
  n = size(s%z_m) - 1
  dz = s%z_m(2:) - s%z_m(:n)
  if (abs(s%emitted_electron_flux_m2_s(1)/total - 1) > 1.e-12_dp) error stop 'initial emission'
  if (abs(dot_product(dz, sum(s%emitted_electron_vdf_s_m4, dim=1))*dv/(total*s%mean_time_s) - 1) > 1.e-12_dp) &
      error stop 'inventory of emitted electrons'

  ! Initial current of a continuous Maxwellian, before acceleration.
  wind%electrons = [maxwellian_electrons(1.e7_dp, 12.0_dp, 250.e3_dp)]
  wind%emission = maxwellian_emission(0.0_dp, 2.2_dp)
  opt%velocity_cells = 1024
  opt%average_fraction = 0.0_dp
  call solve_connection(wind, 0.02_dp, s, status, message, opt)
  call ok()
  associate (v0 => s%thermal_speed_mps, d => wind%ion_entry_speed_mps)
    incoming = wind%ion_density_m3*(v0*exp(-0.5_dp*(d/v0)**2)/sqrt(2*acos(-1.0_dp)) &
        + 0.5_dp*d*erfc(-d/(sqrt(2.0_dp)*v0)))
  end associate
  if (abs(s%electron_flux_m2_s(1)/incoming + 1) > 4.e-5_dp) error stop 'inward half integral'
  if (any(s%emitted_electron_vdf_s_m4 /= 0) .or. any(s%emitted_electron_flux_m2_s /= 0)) error stop 'no emission'
  opt%track_emission = .false.
  if (abs(eps0*s%electric_field_v_m(1)/s%mean_time_s/s%current_a_m2(1) + 1) > 1.e-12_dp) error stop 'wall charge'

  call solve_connection(wind, -1.0_dp, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'age'
  opt%velocity_cells = 65
  call solve_connection(wind, 1.0_dp, s, status, message, opt)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'odd grid'
  opt%velocity_cells = 4
  call solve_connection(wind, 1.0_dp, s, status, message, opt)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'underresolved grid'
  wind%ion_entry_speed_mps = 240.e3_dp
  call solve_connection(wind, 1.0_dp, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'unbalanced wind'
  wind%electrons = [kappa_electrons(1.e7_dp, 12.0_dp, 3.0_dp)]
  call solve_connection(wind, 1.0_dp, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'kappa cutoff'

  r = [0.0_dp, 0.0_dp, 6.0_dp]
  u = [3.0_dp, 0.0_dp, -2.0_dp]
  b = [0.0_dp, 0.0_dp, -1.0_dp]
  call trace_magnetic_connection(r, u, b, 5.0_dp, line, status, message)
  call ok()
  if (.not. line%connected) error stop 'line missed'
  if (abs(line%age_s - 5.0_dp/3) > 1.e-12_dp .or. abs(line%distance_m - 1) > 1.e-12_dp) error stop 'contact'
  if (line%parallel_inflow_mps /= 2 .or. line%normal_inflow_mps /= 2) error stop 'normal velocity'
  call line%ballistic_source(1.0_dp, source, status, message)
  call ok()
  if (source%hit) error stop 'slow electron should miss'
  call line%ballistic_source(4.0_dp, source, status, message)
  call ok()
  if (.not. source%hit) error stop 'fast electron should hit'
  if (abs(norm2(source%position_m) - 5) > 1.e-12_dp) error stop 'surface origin'
  if (norm2(source%position_m + source%flight_time_s*[3.0_dp, 0.0_dp, 4.0_dp] - r) > 1.e-12_dp) error stop 'flight'
  r(1) = -3
  call trace_magnetic_connection(r, u, -b, 5.0_dp, line, status, message)
  call ok()
  if (abs(line%age_s - 2.0_dp/3) > 1.e-12_dp) error stop 'first contact'
  if (abs(dot_product(line%normal, line%footpoint_velocity_mps)) > 1.e-12_dp) error stop 'tangency'
  call line%project_electrons(5.e6_dp, 8.0_dp, 14.0_dp, projection, status, message, -1.e5_dp)
  call ok()
  if (abs(projection%normal%temperature_ev - 10.16_dp) > 1.e-12_dp) error stop 'temperature projection'
  if (abs(projection%normal%drift_mps - line%normal_inflow_mps + 8.e4_dp) > 1.e-8_dp) error stop 'drift projection'
  call trace_magnetic_connection(r, 0*u, b, 5.0_dp, line, status, message)
  call ok()
  call line%project_electrons(5.e6_dp, 8.0_dp, 8.0_dp, projection, status, message)
  call ok()
  if (abs(projection%guiding_center_flux_m2_s/projection%inward_flux_m2_s - 0.8_dp) > 1.e-12_dp) &
      error stop 'isotropic flux projection'
  call trace_magnetic_connection(r, 2*b, b, 5.0_dp, line, status, message)
  call ok()
  if (ieee_is_finite(line%age_s)) error stop 'stationary line'
  r(1) = 5
  call trace_magnetic_connection(r, u, b, 5.0_dp, line, status, message)
  call ok()
  if (line%connected) error stop 'tangent line'
  call trace_magnetic_connection(r, u, 0*b, 5.0_dp, line, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'no magnetic direction'

  ! A subsonic wind requires both signs of ion velocity.
  opt = connection_options(velocity_cells=192, wall_step_debye=0.1_dp, max_step_omega_pe_t=0.08_dp)
  kinetic%electrons = [maxwellian_electrons(4.e6_dp, 12.0_dp, 20.e3_dp)]
  kinetic%emission = maxwellian_emission(1.0_dp, 2.0_dp)
  kinetic%emission = kinetic%emission%with_outward_flux(1.e13_dp, kinetic%electron_mass_kg)
  call solve_connection(kinetic, 8.0_dp, s, status, message, opt)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'zero ion temperature'
  kinetic%ion_temperature_ev = 45.0_dp
  call solve_connection(kinetic, 8.0_dp, s, status, message, opt)
  call ok()
  if (abs(s%wall_potential_v + 1.452930749774_dp) > 1.e-8_dp) error stop 'kinetic wall'
  if (abs(s%minimum_potential_v + 5.223417495344_dp) > 1.e-8_dp) error stop 'kinetic minimum'
  if (abs(s%ion_flux_m2_s(1)/1.e12_dp + 0.142936884427_dp) > 1.e-9_dp) error stop 'kinetic ion flux'
  dv = s%ion_velocity_mps(2) - s%ion_velocity_mps(1)
  if (any(s%ion_vdf_s_m4 < 0)) error stop 'negative ion distribution'
  if (any(abs(dv*sum(s%ion_vdf_s_m4, dim=1)/s%ion_density_m3 - 1) > 1.e-12_dp)) error stop 'kinetic ion density'
  if (maxval(abs(s%current_a_m2 + s%displacement_current_a_m2)) > 2.e-18_dp) error stop 'kinetic total current'
  if (.not. allocated(s%ion_energy)) error stop 'missing ion energy'
  if (abs(1 + (s%electron_energy%electric_work_j_m2 + s%ion_energy%electric_work_j_m2)/s%field_energy_j_m2) > 1.e-11_dp) &
      error stop 'electric work'
  if (abs(s%emission_energy_j_m2/(qe*2.e13_dp*s%end_time_s) - 1) > 0.002_dp) error stop 'emission energy'
  if (abs(s%electron_energy%residual_j_m2/s%emission_energy_j_m2 - 0.039016828_dp) > 1.e-8_dp) error stop 'electron heating'
  if (abs(s%ion_energy%residual_j_m2/s%emission_energy_j_m2 - 0.000372560_dp) > 1.e-8_dp) error stop 'ion heating'
  opt%track_emission = .true.
  opt%average_fraction = 0.0_dp
  opt%wall_step_debye = 0.05_dp
  opt%max_step_omega_pe_t = 0.04_dp
  call solve_connection(kinetic, 8.0_dp, s, status, message, opt)
  call ok()
  if (abs(s%electron_energy%residual_j_m2/s%emission_energy_j_m2 - 0.010866509_dp) > 1.e-8_dp) error stop 'refine energy'
  ! Equal-mass, equal-temperature, oppositely charged populations free stream.
  kinetic%ion_mass_kg = kinetic%electron_mass_kg
  kinetic%ion_temperature_ev = 12.0_dp
  kinetic%emission = maxwellian_emission(0.0_dp, 1.0_dp)
  call solve_connection(kinetic, 1.0_dp, s, status, message, opt)
  call ok()
  if (maxval(abs(s%potential_v)) > 1.e-12_dp) error stop 'symmetric pair plasma'
  if (s%ion_density_m3(1) >= 0.7_dp*4.e6_dp) error stop 'absorption'
  ! The perturbed column lacks exactly the outward free stream.
  n = size(s%electron_density_m3)
  dv = s%electron_velocity_mps(2) - s%electron_velocity_mps(1)
  loss = 0.5_dp*kinetic%electron_mass_kg*s%end_time_s*dv &
      *dot_product(max(0.0_dp, s%electron_velocity_mps)**3, s%electron_vdf_s_m4(:, n))
  if (s%emission_energy_j_m2 /= 0) error stop 'dark emission energy'
  if (abs(s%electron_energy%net_inflow_j_m2/loss + 1) > 1.e-11_dp) error stop 'free electron energy flux'
  if (abs(s%ion_energy%change_j_m2/loss + 1) > 1.e-11_dp) error stop 'free ion energy'

  ! Unit gyrofrequency. The outgoing electron meets the sphere again
  ! after three quarters of a turn, not on departure.
  r = [1, 0, 0]
  b = [0.0_dp, 0.0_dp, wind%electron_mass_kg/qe]
  call trace_electron_orbit(r, r, 0*r, b, 1.0_dp, hit, status, message, backward=.false.)
  call ok()
  if (.not. hit%hit) error stop 'missed gyro return'
  if (abs(hit%flight_time_s - 1.5_dp*acos(-1.0_dp)) > 1.e-10_dp) error stop 'gyro time'
  if (norm2(hit%position_m - [0, 1, 0]) > 1.e-11_dp) error stop 'gyro return position'
  if (norm2(hit%velocity_mps - [0, -1, 0]) > 1.e-11_dp) error stop 'gyro return velocity'
  if (abs(2*qe*hit%normal_energy_ev/wind%electron_mass_kg - 1) > 1.e-10_dp) error stop 'normal energy'
  call trace_electron_orbit(2*r, r, 0*r, b, 1.0_dp, hit, status, message)
  call ok()
  if (hit%hit) error stop 'gyro miss'
  call trace_electron_orbit(3*r, 2*r, 0*r, 0*b, 1.0_dp, hit, status, message)
  call ok()
  if (.not. hit%hit) error stop 'zero field hit'
  if (abs(hit%flight_time_s - 1) > 1.e-12_dp) error stop 'zero field time'
  b = [1.0_dp, 0.4_dp, 0.5_dp]*wind%electron_mass_kg/qe
  u = [0.12_dp, 0.25_dp, -0.2_dp]
  call trace_electron_orbit([2.0_dp, 0.2_dp, 0.35_dp], [1.0_dp, 0.35_dp, 0.4_dp], u, b, 1.0_dp, hit, status, message)
  call ok()
  if (.not. hit%hit) error stop 'oblique orbit'
  if (abs(hit%flight_time_s - 1.30454317725_dp) > 1.e-9_dp) error stop 'oblique orbit time'

  ! Enter at z=2.5 inside a cell with local voltage 1 V. The minimum
  ! is at 1 m and the wall is 2 V higher than the entry point.
  s%z_m = [0.0_dp, 1.0_dp, 3.0_dp, 5.0_dp]
  s%potential_v = [3.0_dp, -2.0_dp, 2.0_dp, 0.0_dp]
  s%wall_potential_v = 3
  dv = sqrt(2*qe/wind%electron_mass_kg)
  u = dv*[1.0_dp, 0.7_dp, 0.0_dp]
  call trace_electron_orbit(10*r, u, 0*r, 0*r, 10.0_dp, hit, status, message)
  call ok()
  call hit%through_sheath(s, 2.5_dp, transit, status, message)
  call ok()
  if (transit%reaches_wall .or. abs(transit%closest_height_m - 2) > 1.e-12_dp) error stop 'reflection'
  if (abs(transit%flight_time_s*dv - 2) > 1.e-12_dp) error stop 'return time'
  if (abs(transit%displacement_m(2) + 1.4_dp) > 1.e-12_dp) error stop 'backtrace displacement'
  if (abs(transit%velocity_mps(1)/dv + 1) > 1.e-12_dp) error stop 'return direction'
  u(1) = -2*dv
  call trace_electron_orbit(10*r, u, 0*r, 0*r, 10.0_dp, hit, status, message, backward=.false.)
  call ok()
  call hit%through_sheath(s, 2.5_dp, transit, status, message)
  call ok()
  if (.not. transit%reaches_wall .or. transit%closest_height_m /= 0) error stop 'transmission'
  if (abs(transit%flight_time_s*dv - 1 - 2/(1 + sqrt(6.0_dp))) > 1.e-12_dp) error stop 'flight time'
  if (abs(transit%velocity_mps(1)/dv + sqrt(6.0_dp)) > 1.e-12_dp) error stop 'acceleration'
  u(1) = dv*sqrt(3.0_dp)
  call trace_electron_orbit(10*r, u, 0*r, 0*r, 10.0_dp, hit, status, message)
  call ok()
  call hit%through_sheath(s, 2.5_dp, transit, status, message)
  if (status /= SHEATH_NUMERICAL_FAILURE) error stop 'ambiguous threshold'

  ! This example balances total current but cannot reconstruct the
  ! prescribed outward half of the wind by collisionless transport.
  wind%ion_density_m3 = 8.7e6_dp
  wind%ion_entry_speed_mps = 468.e3_dp*sqrt(0.75_dp)
  wind%electrons = [maxwellian_electrons(wind%ion_density_m3, 12.0_dp, wind%ion_entry_speed_mps)]
  wind%emission = maxwellian_emission(64.e6_dp*sqrt(0.75_dp), 2.2_dp)
  call steady_outflow_above(wind, 1.1296130246884069_dp, -2.7623346624615173_dp, 0.0_dp, outflow, status, message)
  call ok()
  if (abs(outflow%excess_m2_s) > 1.0_dp) error stop 'total current'
  if (abs(outflow%reflected_flux_m2_s*qe*1.e6_dp - 0.180919148_dp) > 1.e-8_dp) error stop 'reflected wind'
  call steady_outflow_above(wind, 1.1296130246884069_dp, -2.7623346624615173_dp, 10.0_dp, outflow, status, message)
  call ok()
  if (outflow%reflected_flux_m2_s /= 0) error stop 'no reflection above threshold'
  if (abs(outflow%excess_m2_s*qe*1.e6_dp + 0.18868073_dp) > 1.e-8_dp) error stop 'high energy deficit'
  call steady_outflow_above(wind, -1.0_dp, 0.0_dp, 0.0_dp, outflow, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'minimum must include the wall'
  call steady_inflow_balance(wind, 1.1296130246884069_dp, -2.7623346624615173_dp, balance, status, message)
  call ok()
  if (abs(balance%current_a_m2) > 1.e-18_dp .or. balance%inflow_slope_m3_ev <= 0) error stop 'inflow balance'
  if (abs(balance%electron_excess_m3) < 1.e4_dp) error stop 'neutrality is independent of current'
  wind%ion_density_m3 = 4.e6_dp
  wind%ion_entry_speed_mps = 4.e5_dp
  wind%electrons = [kappa_electrons(4.e6_dp, 0.5_dp, 2.0_dp)]
  wind%emission = binned_emission([0.0_dp, 2.0_dp, 5.0_dp], [4.e12_dp, 2.e12_dp])
  call steady_outflow_above(wind, 0.0_dp, -1.0_dp, 0.0_dp, outflow, status, message)
  call ok()
  ! Log-linear cumulative flux within the first bin.
  if (abs(outflow%emitted_flux_m2_s/1.e12_dp - sqrt(12.0_dp)) > 1.e-12_dp) error stop 'interior threshold'
  call steady_inflow_balance(wind, 0.0_dp, -1.0_dp, balance, status, message)
  call ok()
  if (balance%inflow_slope_m3_ev /= 0 .or. balance%incoming_density_m3 /= 2.e6_dp) error stop 'symmetric inflow'
  if (abs(balance%reflected_density_m3/4.e6_dp - 0.25_dp - 0.5_dp/acos(-1.0_dp)) > 1.e-13_dp) error stop 'kappa integral'
  if (abs(balance%emitted_density_m3 - 4035849.22631714_dp) > 1.e-4_dp) error stop 'escaping density'
  if (abs(balance%current_a_m2 + 7.508639831378025e-7_dp) > 1.e-17_dp) error stop 'current sign'
  call steady_inflow_balance(wind, -1.0_dp, 0.0_dp, balance, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'inflow without minimum'
  call steady_density_lower_bound(wind, incoming, status, message)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION) error stop 'insufficient incident current'
  call valley_density_upper_bound(wind, 0.5_dp, total, status, message)
  call ok()
  if (abs(total - 28264388.04214492_dp) > 1.e-4_dp) error stop 'binned valley density cap'
  call valley_density_upper_bound(wind, 2.0_dp, total, status, message)
  call ok()
  if (abs(total - 11704740.69612542_dp) > 1.e-4_dp) error stop 'valley density cap at energy edge'
  call valley_density_upper_bound(wind, 5.0_dp, total, status, message)
  call ok()
  if (abs(total - 3706655.275462669_dp) > 1.e-5_dp) error stop 'no electrons over barrier'
  call valley_density_upper_bound(wind, -1.0_dp, total, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'negative drop'
  wind%ion_entry_speed_mps = 1.e5_dp
  call steady_density_lower_bound(wind, incoming, status, message)
  call ok()
  if (abs(incoming - 2345723.652392054_dp) > 1.e-5_dp) error stop 'kappa lower bound'
  wind%ion_entry_speed_mps = 4.e5_dp
  wind%ion_density_m3 = 2.e7_dp
  wind%electrons = [maxwellian_electrons(2.e7_dp, 3.5_dp, 4.e5_dp)]
  wind%emission = maxwellian_emission(1.0_dp, 2.2_dp)
  wind%emission = wind%emission%with_outward_flux(36.e-6_dp/qe, wind%electron_mass_kg)
  call steady_density_lower_bound(wind, incoming, status, message)
  call ok()
  if (abs(incoming/2.e7_dp - 1.00197165593809_dp) > 1.e-12_dp) error stop 'all-depth lower bound'
  block
    type(kinetic_wind_input) :: beam
    type(ion_reflection_bound) :: cap
    beam%electrons = wind%electrons
    beam%emission = wind%emission
    beam%ion_temperature_ev = 10
    call steady_ion_reflection_bound(beam, 500.0_dp, cap, status, message)
    call ok()
    if (abs(cap%reflected_ion_upper_m3 - 34534.2224721_dp) > 1.e-5_dp) error stop 'returning protons'
    if (abs(cap%excess_lower_m3 - 4898.8962897_dp) > 1.e-5_dp) error stop 'reflected ion bound'
    call steady_ion_reflection_bound(beam, 600.0_dp, cap, status, message)
    call ok()
    if (cap%excess_lower_m3 >= 0) error stop 'large positive ceiling'
    call steady_ion_reflection_bound(beam, -1.0_dp, cap, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'negative ceiling'
    beam%ion_mass_kg = beam%electron_mass_kg
    beam%ion_temperature_ev = 16
    call steady_ion_reflection_bound(beam, 0.0_dp, cap, status, message)
    if (status /= SHEATH_NO_PHYSICAL_SOLUTION) error stop 'excess incident ion flux'
    call steady_ion_reflection_bound(beam, 100.0_dp, cap, status, message)
    call ok()
    if (cap%excess_lower_m3 >= 0) error stop 'current with ion reflection'
    beam%electrons(1)%drift_mps = 0
    beam%emission = binned_emission([0.1_dp, 0.5_dp, 2.0_dp, 9.0_dp], [4.e12_dp, 0.0_dp, 8.e12_dp])
    call steady_ion_reflection_bound(beam, 100.0_dp, cap, status, message)
    call ok()
    if (cap%incoming_ion_m3 /= 1.e7_dp) error stop 'half of the stationary distribution'
    if (abs(cap%reflected_ion_upper_m3/1.e7_dp - erf(2.5_dp)) > 1.e-13_dp) error stop 'ion thermal threshold'
    if (cap%electron_lower_m3 < 1.e7_dp) error stop 'electron incident density'
  end block
  call valley_density_upper_bound(wind, 10.0_dp, total, status, message)
  call ok()
  if (abs(total/2.e7_dp - 0.9669642548396981_dp) > 1.e-12_dp) error stop 'Maxwellian valley density cap'
  call steady_density_lower_bound(wind, incoming, status, message, panels=0)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'panel count'
  wind%emission = binned_emission([0.1_dp, 0.5_dp, 2.0_dp, 9.0_dp], [4.e12_dp, 0.0_dp, 8.e12_dp])
  call steady_density_lower_bound(wind, incoming, status, message, panels=64)
  call ok()
  call steady_density_lower_bound(wind, total, status, message, panels=128)
  call ok()
  if (total < incoming .or. incoming <= 0) error stop 'refined bin bounds'
  call drifting_wind()

contains

  ! Evolve a periodic perturbation of the wind far from the sheath.
  ! Solve Poisson from the charge independently at every step.
  subroutine drifting_wind()
    integer, parameter :: n = 12, m = 96
    real(dp), parameter :: dx = 40.0_dp, dt = 0.1_dp, dv = 16.0_dp/m
    real(dp) :: v(m), background(m), f(m, n), padded(m, n + 4), moved(m, n + 4), transfer(n + 5)
    real(dp) :: field(n), charge(n), overflow
    integer :: i, it
    type(streaming) :: stream
    v = [(dv*(i - 0.5_dp*(m + 1)), i=1, m)]
    background = exp(-0.5_dp*(v + 0.51_dp)**2)
    background = background/sum(background)
    call stream%initialize([(dx*i, i=0, n + 4)], v, dt, background, background)
    do i = 1, n
      f(:, i) = (1 + 1.e-7_dp*cos(10*acos(-1.0_dp)*(i - 1)/n))*background
    end do
    overflow = 0
    do it = 1, 800
      charge = 1 - sum(f, dim=1)
      do i = 1, n
        field(i) = dx*(sum(charge(:i)) - 0.5_dp*charge(i))
      end do
      call accelerate(f, -dt/dv*(field - sum(field)/n), overflow)
      padded(:, :2) = f(:, n - 1:)
      padded(:, 3:n + 2) = f
      padded(:, n + 3:) = f(:, :2)
      call stream%advance(padded, moved, transfer)
      f = moved(:, 3:n + 2)
      if (maxval(abs(sum(f, dim=1) - 1)) > 1.1e-7_dp) error stop 'spurious growth in drifting wind'
    end do
    if (overflow > 1.e-12_dp .or. abs(sum(f) - n) > 1.e-11_dp) error stop 'periodic wind particle loss'
  end subroutine drifting_wind

  subroutine ok()
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'unexpected failure'
    end if
  end subroutine ok

end program test_connection
