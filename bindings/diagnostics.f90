! SPDX-License-Identifier: MIT
module diagnostic_bindings
  use, intrinsic :: iso_c_binding
  use sheath_model
  use sheath_model_orbits, only: electron_density, separable_electron_density
  use sheath_model_steady, only: source_threshold
  use steady_bindings, only: error_info, finish, wind, kinetic_wind
  implicit none
  private

contains

  ! Individual velocity moments, including states outside a solved profile.
  subroutine sm_orbit_density(separable, n, psi, barrier, drift, free, reflected) bind(c)
    logical(c_bool), value :: separable
    integer(c_int), value :: n
    real(c_double), intent(in) :: psi(n)
    real(c_double), value :: barrier, drift
    real(c_double), intent(out) :: free(n), reflected(n)
    integer :: i
    do i = 1, n
      if (separable) then
        call separable_electron_density(psi(i), barrier, drift, free(i), reflected(i))
      else
        call electron_density(psi(i), barrier, drift, free(i), reflected(i))
      end if
    end do
  end subroutine

  subroutine sm_critical(energy, pressure, value) bind(c)
    real(c_double), value :: energy, pressure
    real(c_double), intent(out) :: value
    value = ion_critical_potential(energy, pressure)
  end subroutine

  subroutine sm_ion_density(energy, pressure, n, phi, density) bind(c)
    real(c_double), value :: energy, pressure
    integer(c_int), value :: n
    real(c_double), intent(in) :: phi(n)
    real(c_double), intent(out) :: density(n)
    integer :: i
    do i = 1, n
      density(i) = ion_density_ratio(phi(i), energy, pressure)
    end do
  end subroutine

  subroutine sm_outflow(error, params, ne, electrons, nb, energy, flux, wall, minimum, threshold, values) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*)
    real(c_double), value :: wall, minimum, threshold
    real(c_double), intent(out) :: values(4)
    type(fixed_reservoir_input) :: input
    type(steady_outflow) :: result
    integer(i32) :: status
    character(256) :: message
    call wind(input, params, electrons, nb, energy, flux)
    call steady_outflow_above(input, wall, minimum, threshold, result, status, message)
    call finish(error, status, message)
    if (status == SHEATH_OK) values = [result%wind_flux_m2_s, result%reflected_flux_m2_s, result%emitted_flux_m2_s, &
        source_threshold(wall, minimum, threshold)]
  end subroutine

  subroutine sm_inflow(error, params, ne, electrons, nb, energy, flux, wall, minimum, values) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*)
    real(c_double), value :: wall, minimum
    real(c_double), intent(out) :: values(6)
    type(fixed_reservoir_input) :: input
    type(inflow_balance) :: result
    integer(i32) :: status
    character(256) :: message
    call wind(input, params, electrons, nb, energy, flux)
    call steady_inflow_balance(input, wall, minimum, result, status, message)
    call finish(error, status, message)
    if (status == SHEATH_OK) values = [result%incoming_density_m3, result%reflected_density_m3, result%emitted_density_m3, &
        result%electron_excess_m3, result%current_a_m2, result%inflow_slope_m3_ev]
  end subroutine

  subroutine sm_density_lower(error, params, ne, electrons, nb, energy, flux, panels, density) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, panels
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*)
    real(c_double), intent(out) :: density
    type(fixed_reservoir_input) :: input
    integer(i32) :: status
    character(256) :: message
    call wind(input, params, electrons, nb, energy, flux)
    call steady_density_lower_bound(input, density, status, message, panels)
    call finish(error, status, message)
  end subroutine

  subroutine sm_ion_reflection(error, params, ne, electrons, nb, energy, flux, ceiling, panels, values) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, panels
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*)
    real(c_double), value :: ceiling
    real(c_double), intent(out) :: values(3)
    type(kinetic_wind_input) :: input
    type(ion_reflection_bound) :: result
    integer(i32) :: status
    character(256) :: message
    call kinetic_wind(input, params, electrons, nb, energy, flux)
    call steady_ion_reflection_bound(input, ceiling, result, status, message, panels)
    call finish(error, status, message)
    if (status == SHEATH_OK) values = [result%incoming_ion_m3, result%reflected_ion_upper_m3, result%electron_lower_m3]
  end subroutine

  subroutine sm_valley_upper(error, params, ne, electrons, nb, energy, flux, drop, density) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*)
    real(c_double), value :: drop
    real(c_double), intent(out) :: density
    type(fixed_reservoir_input) :: input
    integer(i32) :: status
    character(256) :: message
    call wind(input, params, electrons, nb, energy, flux)
    call valley_density_upper_bound(input, drop, density, status, message)
    call finish(error, status, message)
  end subroutine

  subroutine sm_column(error, normal, velocity, field, density, step, n, flux, electric, mass, &
      potential, mean, stress, magnetic, current) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n
    real(c_double), intent(in) :: normal(3), velocity(3), field(3), flux(3, n), electric(n + 1)
    real(c_double), value :: density, step, mass
    real(c_double), intent(out) :: potential(n + 1), mean(n), stress(n), magnetic(n), current(3, n)
    type(column_voltage) :: result
    integer(i32) :: status
    character(256) :: message
    call reconstruct_column_voltage(normal, velocity, field, density, step, flux, electric, result, status, message, mass)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    potential = result%potential_v
    mean = result%mean_potential_v
    stress = result%normal_stress_v
    magnetic = result%magnetic_v
    current = result%integrated_current_a_m
  end subroutine
end module diagnostic_bindings
