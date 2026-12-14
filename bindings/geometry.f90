! SPDX-License-Identifier: MIT
! Private C ABI for magnetic geometry and local/spherical response.
module geometry_bindings
  use, intrinsic :: iso_c_binding
  use sheath_model
  use steady_bindings, only: error_info, finish, sink
  implicit none
  private

contains

  ! Keep the order in sync with MagneticConnection._packed.
  function unpack_line(a) result(line)
    real(dp), intent(in) :: a(20)
    type(magnetic_connection) :: line
    line%connected = .true.
    line%footpoint_m = a(1:3)
    line%outward = a(4:6)
    line%field_polarity = int(a(7), i32)
    line%normal = a(8:10)
    line%distance_m = a(11)
    line%convection_mps = a(12:14)
    line%footpoint_velocity_mps = a(15:17)
    line%normal_inflow_mps = a(18)
    line%parallel_inflow_mps = a(19)
    line%age_s = a(20)
  end function

  subroutine sm_trace_line(error, position, wind, field, radius, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: position(3), wind(3), field(3)
    real(c_double), value :: radius
    procedure(sink) :: send
    type(magnetic_connection) :: line
    integer(i32) :: status
    character(256) :: message
    call trace_magnetic_connection(position, wind, field, radius, line, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK .or. .not. line%connected) return
    call send('line'//c_null_char, 20, [line%footpoint_m, line%outward, real(line%field_polarity, dp), &
        line%normal, line%distance_m, line%convection_mps, line%footpoint_velocity_mps, &
        line%normal_inflow_mps, line%parallel_inflow_mps, line%age_s])
  end subroutine

  subroutine sm_project_electrons(error, a, density, parallel, perpendicular, drift, mass, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: a(20)
    real(c_double), value :: density, parallel, perpendicular, drift, mass
    procedure(sink) :: send
    type(magnetic_connection) :: line
    type(electron_projection) :: result
    integer(i32) :: status
    character(256) :: message
    line = unpack_line(a)
    call line%project_electrons(density, parallel, perpendicular, result, status, message, drift, mass)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('projection'//c_null_char, 5, [result%normal%density_m3, result%normal%temperature_ev, &
        result%normal%drift_mps, result%inward_flux_m2_s, result%guiding_center_flux_m2_s])
  end subroutine

  subroutine sm_ballistic(error, a, speed, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: a(20)
    real(c_double), value :: speed
    procedure(sink) :: send
    type(magnetic_connection) :: line
    type(ballistic_source) :: source
    integer(i32) :: status
    character(256) :: message
    line = unpack_line(a)
    call line%ballistic_source(speed, source, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK .or. .not. source%hit) return
    call send('source'//c_null_char, 4, [source%position_m, source%flight_time_s])
  end subroutine

  subroutine sm_trace_orbit(error, position, velocity, wind, field, radius, backward, mass, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: position(3), velocity(3), wind(3), field(3)
    real(c_double), value :: radius, mass
    logical(c_bool), value :: backward
    procedure(sink) :: send
    type(electron_crossing) :: hit
    integer(i32) :: status
    character(256) :: message
    call trace_electron_orbit(position, velocity, wind, field, radius, hit, status, message, logical(backward), mass)
    call finish(error, status, message)
    if (status /= SHEATH_OK .or. .not. hit%hit) return
    call send('hit'//c_null_char, 8, [hit%position_m, hit%velocity_mps, hit%flight_time_s, hit%normal_energy_ev])
  end subroutine

  subroutine sm_transit(error, position, velocity, energy, n, z, potential, height, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: position(3), velocity(3)
    real(c_double), value :: energy, height
    integer(c_int), value :: n
    real(c_double), intent(in) :: z(n), potential(n)
    procedure(sink) :: send
    type(electron_crossing) :: hit
    type(connection_result) :: profile
    type(sheath_transit) :: transit
    integer(i32) :: status
    character(256) :: message
    hit%hit = .true.
    hit%position_m = position
    hit%velocity_mps = velocity
    hit%normal_energy_ev = energy
    profile%z_m = z
    profile%potential_v = potential
    profile%wall_potential_v = potential(1)
    call hit%through_sheath(profile, height, transit, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('transit'//c_null_char, 9, [merge(1.0_dp, 0.0_dp, transit%reaches_wall), transit%closest_height_m, &
        transit%flight_time_s, transit%displacement_m, transit%velocity_mps])
  end subroutine

  subroutine sm_gyro_escape(error, a, flux, temperature, n, speed, drop, mass, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n
    real(c_double), intent(in) :: a(20), speed(n)
    real(c_double), value :: flux, temperature, drop, mass
    procedure(sink) :: send
    type(emission_source) :: emission
    type(gyro_escape) :: result
    integer(i32) :: status
    character(256) :: message
    emission = maxwellian_emission(1.0_dp, temperature)
    emission = emission%with_outward_flux(flux, mass)
    call maxwellian_gyro_escape(unpack_line(a), emission, speed, result, status, message, drop, mass)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('vdf'//c_null_char, n, result%outward_vdf_s_m4)
    call send('flux'//c_null_char, 3, [result%outward_flux_m2_s, result%magnetic_return_flux_m2_s, &
        result%barrier_return_flux_m2_s])
  end subroutine

  subroutine sm_spherical_response(error, a, temperature, outward, center, gyro, mass, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: a(20)
    real(c_double), value :: temperature, outward, mass
    real(c_double), optional, intent(in) :: center
    logical(c_bool), value :: gyro
    procedure(sink) :: send
    type(spherical_response) :: result
    integer(i32) :: status
    character(256) :: message
    call linear_spherical_response(unpack_line(a), temperature, outward, result, status, message, center, logical(gyro), mass)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('edge'//c_null_char, 4, [result%edge_potential_v, result%edge_outward_flux_per_density_mps, &
        result%edge_mismatch_fraction, result%minimum_phase_speed_mps])
    call send('speeds'//c_null_char, size(result%phase_speed_mps), result%phase_speed_mps)
    call send('positions'//c_null_char, size(result%source_positions_m), result%source_positions_m)
    call send('mismatch'//c_null_char, size(result%source_mismatch_fraction), result%source_mismatch_fraction)
    call send('contribution'//c_null_char, size(result%contribution_v), result%contribution_v)
  end subroutine

end module geometry_bindings
