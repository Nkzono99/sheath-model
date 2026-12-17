! SPDX-License-Identifier: MIT
! Private C ABI for sheath_model/rarefaction.py.
module rarefaction_bindings
  use, intrinsic :: iso_c_binding
  use sheath_model
  use steady_bindings, only: error_info, finish
  implicit none
  private

contains

  ! params: ion speed, ion temperature, ion pressure factor, ion mass, electron mass, then the peak yield,
  ! peak energy and temperature of the secondaries. electrons holds a density, a temperature and kappa (zero
  ! for a Maxwellian, else the temperature is that of the core) per component. nb < 0 is no emission, nb = 0
  ! a Maxwellian of temperature energy(1) and flux flux(1), nb > 0 that many bins between the edges
  ! energy(:nb + 1).
  subroutine unpack(input, params, electrons, nb, energy, flux)
    type(rarefaction_input), intent(out) :: input
    real(dp), intent(in) :: params(8), electrons(:, :), energy(*), flux(*)
    integer(c_int), intent(in) :: nb
    integer :: i
    input%ion_speed_mps = params(1)
    input%ion_temperature_ev = params(2)
    input%ion_pressure_factor = params(3)
    input%ion_mass_kg = params(4)
    input%electron_mass_kg = params(5)
    input%secondaries = rarefaction_secondaries(params(6), params(7), params(8))
    allocate (input%electrons(size(electrons, 2)))
    do i = 1, size(input%electrons)
      if (electrons(3, i) == 0.0_dp) then
        input%electrons(i) = maxwellian_electrons(electrons(1, i), electrons(2, i))
      else
        input%electrons(i) = kappa_electrons(electrons(1, i), electrons(2, i), electrons(3, i))
      end if
    end do
    if (nb == 0) then
      input%emission = maxwellian_emission(1.0_dp, energy(1))
      input%emission = input%emission%with_outward_flux(flux(1), input%electron_mass_kg)
    else if (nb > 0) then
      input%emission = binned_emission(energy(:nb + 1), flux(:nb))
    end if
  end subroutine

  ! scalars: the real components of rarefaction_sheath in their declared order. wave holds capacity rows of
  ! similarity speed, potential, density and ion speed, of which count are filled.
  subroutine sm_rarefaction(error, params, ne, electrons, nb, energy, flux, held, wall, monotone, scalars, &
      capacity, count, wave) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, capacity
    real(c_double), intent(in) :: params(8), electrons(3, ne), energy(*), flux(*)
    logical(c_bool), value :: held, monotone
    real(c_double), value :: wall
    real(c_double), intent(out) :: scalars(16), wave(capacity, 4)
    integer(c_int), intent(out) :: count
    type(rarefaction_input) :: input
    type(rarefaction_sheath) :: result
    integer(i32) :: status
    character(256) :: message
    count = 0
    scalars = 0.0_dp
    call unpack(input, params, electrons, nb, energy, flux)
    if (held) then
      call solve_rarefaction_at_wall(input, wall, result, status, message)
    else
      call solve_rarefaction_sheath(input, result, status, message, monotone=logical(monotone))
    end if
    if (status == SHEATH_OK .and. size(result%wave_speed_mps) > capacity) then
      status = SHEATH_NUMERICAL_FAILURE
      message = 'The wave has more samples than the caller provides.'
    end if
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    scalars = [result%normal_mach, result%wall_potential_v, result%edge_potential_v, result%edge_density_m3, &
        result%edge_speed_mps, result%ion_flux_m2_s, result%electron_flux_m2_s, result%emitted_flux_m2_s, &
        result%net_current_a_m2, result%electron_normalization, result%wall_field_v_m, result%ion_wall_energy_ev, &
        result%edge_debye_length_m, result%minimum_potential_v, result%escaping_flux_m2_s, result%secondary_yield]
    count = size(result%wave_speed_mps)
    wave(:count, 1) = result%wave_speed_mps
    wave(:count, 2) = result%wave_potential_v
    wave(:count, 3) = result%wave_density_m3
    wave(:count, 4) = result%wave_ion_speed_mps
  end subroutine

  ! state: wall potential, lowest potential, edge potential, edge density and edge speed of the solution.
  subroutine sm_rarefaction_profile(error, params, ne, electrons, nb, energy, flux, state, points, closest, &
      wall_points, height, potential, field, electron, ion) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, points, wall_points
    real(c_double), intent(in) :: params(8), electrons(3, ne), energy(*), flux(*), state(5)
    real(c_double), value :: closest
    real(c_double), intent(out) :: height(*), potential(*), field(*), electron(*), ion(*)
    type(rarefaction_input) :: input
    type(rarefaction_sheath) :: sheath
    type(rarefaction_profile) :: profile
    integer(i32) :: status
    integer :: total
    character(256) :: message
    call unpack(input, params, electrons, nb, energy, flux)
    sheath%wall_potential_v = state(1)
    sheath%minimum_potential_v = state(2)
    sheath%edge_potential_v = state(3)
    sheath%edge_density_m3 = state(4)
    sheath%edge_speed_mps = state(5)
    call rarefaction_sheath_profile(input, sheath, profile, status, message, points=int(points), closest=closest, &
        wall_points=int(wall_points))
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    total = size(profile%height_m)
    height(:total) = profile%height_m
    potential(:total) = profile%potential_v
    field(:total) = profile%electric_field_v_m
    electron(:total) = profile%electron_density_m3
    ion(:total) = profile%ion_density_m3
  end subroutine

end module rarefaction_bindings
