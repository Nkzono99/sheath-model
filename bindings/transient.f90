! SPDX-License-Identifier: MIT
! Private C ABI for the finite-age columns and prescribed exterior history.
! Results sent through sink are borrowed until the callback returns. The
! magnetized first passages and exterior slopes live in opaque Fortran owners.
module transient_bindings
  use, intrinsic :: iso_c_binding
  use sheath_model
  use sheath_model_constants, only: electron_mass
  use steady_bindings, only: error_info, finish, sink, wind, kinetic_wind
  implicit none
  private

contains

  subroutine sm_connection(error, params, ne, electrons, nb, energy, flux, kinetic, age, nv, controls, track, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, nv
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*), controls(5)
    logical(c_bool), value :: kinetic, track
    real(c_double), value :: age
    procedure(sink) :: send
    type(fixed_reservoir_input) :: fluid
    type(kinetic_wind_input) :: ions
    type(connection_options) :: options
    type(connection_result) :: r
    integer(i32) :: status
    character(256) :: message

    options = connection_options(nv, controls(1), controls(2), controls(3), controls(4), controls(5), logical(track))
    if (kinetic) then
      call kinetic_wind(ions, params, electrons, nb, energy, flux)
      call solve_connection(ions, age, r, status, message, options)
    else
      call wind(fluid, params, electrons, nb, energy, flux)
      call solve_connection(fluid, age, r, status, message, options)
    end if
    call finish(error, status, message)
    if (status /= SHEATH_OK) return

    call send('scales'//c_null_char, 5, [r%plasma_frequency_rad_s, r%thermal_speed_mps, r%debye_length_m, &
        r%mean_time_s, r%end_time_s])
    call send('z_m'//c_null_char, size(r%z_m), r%z_m)
    call send('potential_v'//c_null_char, size(r%potential_v), r%potential_v)
    call send('potential_std_v'//c_null_char, size(r%potential_std_v), r%potential_std_v)
    call send('wall_relative_std_v'//c_null_char, size(r%wall_relative_std_v), r%wall_relative_std_v)
    call send('electric_field_v_m'//c_null_char, size(r%electric_field_v_m), r%electric_field_v_m)
    call send('electron_flux_m2_s'//c_null_char, size(r%electron_flux_m2_s), r%electron_flux_m2_s)
    call send('ion_flux_m2_s'//c_null_char, size(r%ion_flux_m2_s), r%ion_flux_m2_s)
    call send('current_a_m2'//c_null_char, size(r%current_a_m2), r%current_a_m2)
    call send('displacement_current_a_m2'//c_null_char, size(r%displacement_current_a_m2), r%displacement_current_a_m2)
    call send('electron_velocity_mps'//c_null_char, size(r%electron_velocity_mps), r%electron_velocity_mps)
    call send('electron_vdf_s_m4'//c_null_char, size(r%electron_vdf_s_m4), r%electron_vdf_s_m4)
    call send('electron_density_m3'//c_null_char, size(r%electron_density_m3), r%electron_density_m3)
    call send('ion_density_m3'//c_null_char, size(r%ion_density_m3), r%ion_density_m3)
    call send('energies'//c_null_char, 2, [r%field_energy_j_m2, r%emission_energy_j_m2])
    call send_budget('electron_energy', r%electron_energy, send)
    if (allocated(r%ion_energy)) then
      call send_budget('ion_energy', r%ion_energy, send)
      call send('ion_velocity_mps'//c_null_char, size(r%ion_velocity_mps), r%ion_velocity_mps)
      call send('ion_vdf_s_m4'//c_null_char, size(r%ion_vdf_s_m4), r%ion_vdf_s_m4)
    end if
    if (allocated(r%emitted_electron_vdf_s_m4)) then
      call send('emitted_electron_vdf_s_m4'//c_null_char, size(r%emitted_electron_vdf_s_m4), r%emitted_electron_vdf_s_m4)
      call send('emitted_electron_flux_m2_s'//c_null_char, size(r%emitted_electron_flux_m2_s), r%emitted_electron_flux_m2_s)
    end if
  end subroutine

  subroutine send_budget(name, budget, send)
    character(*), intent(in) :: name
    type(kinetic_energy_budget), intent(in) :: budget
    procedure(sink) :: send
    call send(name//c_null_char, 3, [budget%change_j_m2, budget%net_inflow_j_m2, budget%electric_work_j_m2])
  end subroutine

  subroutine sm_barriers(error, n, z, potential, height, charge, values) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n, charge
    real(c_double), intent(in) :: z(n), potential(n)
    real(c_double), value :: height
    real(c_double), intent(out) :: values(6)
    type(connection_result) :: r
    type(energy_barriers) :: b
    integer(i32) :: status
    character(256) :: message

    r%z_m = z
    r%potential_v = potential
    r%wall_potential_v = potential(1)
    call r%barriers_at(height, charge, b, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    values = [b%height_potential_v, b%wall_relative_v, b%wall_to_height_ev, b%height_to_wall_ev, &
        b%height_to_wind_ev, b%wind_to_height_ev]
  end subroutine

  subroutine sm_magnetized(error, velocity, axis, ne, components, nb, energy, flux, normal, axial_field, age, height, &
      grid, samples, controls, sequence, send, owner) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, grid, samples, sequence
    real(c_double), intent(in) :: velocity(3), axis(3), components(4, ne), energy(*), flux(*), normal(3), controls(4)
    real(c_double), value :: axial_field, age, height
    procedure(sink) :: send
    type(c_ptr), intent(out) :: owner
    type(gyrotropic_wind) :: plasma
    type(emission_source) :: source
    type(lambertian_spectrum) :: shells
    type(magnetized_options) :: options
    type(magnetized_result), pointer :: r
    integer(i32) :: status
    integer :: i
    character(256) :: message

    owner = c_null_ptr
    plasma%velocity_mps = velocity
    plasma%axis = axis
    allocate (plasma%electrons(ne), r)
    do i = 1, ne
      plasma%electrons(i) = gyrotropic_electrons(components(1, i), components(2, i), components(3, i), components(4, i))
    end do
    options = magnetized_options(grid, samples, controls(1), controls(2), controls(3), controls(4), sequence)
    if (nb == 0) then
      source = maxwellian_emission(1.0_dp, energy(1))
      source = source%with_outward_flux(flux(1), electron_mass)
      call solve_magnetized_connection(plasma, source, normal, axial_field, age, height, r, status, message, options)
    else
      shells%total_energy_edges_ev = energy(:nb + 1)
      shells%bin_flux_m2_s = flux(:nb)
      call solve_magnetized_connection(plasma, shells, normal, axial_field, age, height, r, status, message, options)
    end if
    call finish(error, status, message)
    if (status /= SHEATH_OK) then
      deallocate (r)
      return
    end if
    owner = c_loc(r)
    call send('scales'//c_null_char, 5, [r%end_time_s, r%mean_time_s, r%plasma_frequency_rad_s, &
        r%reference_length_m, r%monitor_height_m])
    call send('height_m'//c_null_char, size(r%height_m), r%height_m)
    call send('potential_v'//c_null_char, size(r%potential_v), r%potential_v)
    call send('force_potential_v'//c_null_char, size(r%force_potential_v), r%force_potential_v)
    call send('field_v_m'//c_null_char, size(r%field_v_m), r%field_v_m)
    call send('wind_density_m3'//c_null_char, size(r%wind_density_m3), r%wind_density_m3)
    call send('emitted_density_m3'//c_null_char, size(r%emitted_density_m3), r%emitted_density_m3)
    call send('totals'//c_null_char, 7, [r%surface_charge_c_m2, r%ion_inflow_m2, r%emitted_m2, &
        r%wind_absorbed_m2, r%reabsorbed_m2, r%reference_rms_v, r%reference_emitted_fraction])
    ! Only the event history, frame, fluence and final time enter return_response.
    deallocate (r%height_m, r%potential_v, r%force_potential_v, r%field_v_m, r%wind_density_m3, r%emitted_density_m3)
  end subroutine

  subroutine sm_magnetized_release(owner) bind(c)
    type(c_ptr), value :: owner
    type(magnetized_result), pointer :: r
    if (.not. c_associated(owner)) return
    call c_f_pointer(owner, r)
    deallocate (r)
  end subroutine

  subroutine sm_response(error, owner, start, stop, delay, wavevector, omega, values) bind(c)
    type(error_info), intent(out) :: error
    type(c_ptr), value :: owner
    real(c_double), value :: start, stop, delay, omega
    real(c_double), intent(in) :: wavevector(3)
    real(c_double), intent(out) :: values(8)
    type(magnetized_result), pointer :: r
    type(return_response) :: a
    integer(i32) :: status
    character(256) :: message

    call c_f_pointer(owner, r)
    call r%return_response(start, stop, delay, a, status, message, wavevector, omega)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    values = [a%outgoing_m2, a%returned_m2, a%reabsorbed_m2, a%lost_m2, real(a%kernel, dp), aimag(a%kernel), &
        a%mean_delay_s, a%rms_displacement_m]
  end subroutine

  subroutine sm_exterior(error, normal, velocity, magnetic, nz, height, nt, time, potential, mass, owner) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: nz, nt
    real(c_double), intent(in) :: normal(3), velocity(3), magnetic(3), height(nz), time(nt), potential(nz, nt - 1)
    real(c_double), value :: mass
    type(c_ptr), intent(out) :: owner
    type(planar_exterior), pointer :: history
    integer(i32) :: status
    character(256) :: message

    owner = c_null_ptr
    allocate (history)
    call history%initialize(normal, velocity, magnetic, height, time, potential, status, message, mass)
    call finish(error, status, message)
    if (status == SHEATH_OK) then
      owner = c_loc(history)
    else
      deallocate (history)
    end if
  end subroutine

  subroutine sm_exterior_release(owner) bind(c)
    type(c_ptr), value :: owner
    type(planar_exterior), pointer :: history
    if (.not. c_associated(owner)) return
    call c_f_pointer(owner, history)
    deallocate (history)
  end subroutine

  subroutine sm_flight(error, owner, velocity, launch, stop, values) bind(c)
    type(error_info), intent(out) :: error
    type(c_ptr), value :: owner
    real(c_double), intent(in) :: velocity(3)
    real(c_double), value :: launch, stop
    real(c_double), intent(out) :: values(12)
    type(planar_exterior), pointer :: history
    type(exterior_flight) :: a
    integer(i32) :: status
    character(256) :: message

    call c_f_pointer(owner, history)
    call history%trace_electron(velocity, launch, a, status, message, stop)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    values = [merge(1.0_dp, 0.0_dp, a%returned), merge(1.0_dp, 0.0_dp, a%reached_top), a%flight_time_s, &
        a%maximum_height_m, a%displacement_m, a%velocity_mps, a%field_work_ev, a%convection_work_ev]
  end subroutine
end module transient_bindings
