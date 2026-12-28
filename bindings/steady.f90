! SPDX-License-Identifier: MIT
! Private C ABI for sheath_model/_native.py. All arrays returned via send are borrowed
! only for that call. A projected sheath also has an opaque owner for subsequent queries.
module steady_bindings
  use, intrinsic :: iso_c_binding
  use sheath_model
  implicit none
  private
  public :: error_info, finish, sink, wind, kinetic_wind

  type, bind(c) :: error_info
    integer(c_int) :: status
    character(kind=c_char) :: message(256)
  end type

  abstract interface
    subroutine sink(key, n, values) bind(c)
      import c_char, c_int, c_double
      character(kind=c_char), intent(in) :: key(*)
      integer(c_int), value :: n
      real(c_double), intent(in) :: values(*)
    end subroutine
  end interface

contains

  subroutine finish(error, status, message)
    type(error_info), intent(out) :: error
    integer(i32), intent(in) :: status
    character(*), intent(in) :: message
    integer :: i
    error%status = status
    error%message = c_null_char
    do i = 1, min(len_trim(message), size(error%message) - 1)
      error%message(i) = message(i:i)
    end do
  end subroutine

  subroutine wind(input, params, electrons, nb, energy, flux)
    type(fixed_reservoir_input), intent(out) :: input
    real(dp), intent(in) :: params(6), electrons(:, :), energy(*), flux(*)
    integer(c_int), intent(in) :: nb
    integer :: i
    input%ion_density_m3 = params(1)
    input%ion_entry_speed_mps = params(2)
    input%ion_temperature_ev = params(3)
    input%ion_pressure_factor = params(4)
    input%ion_mass_kg = params(5)
    input%electron_mass_kg = params(6)
    allocate (input%electrons(size(electrons, 2)))
    do i = 1, size(input%electrons)
      if (electrons(4, i) == 0) then
        input%electrons(i) = maxwellian_electrons(electrons(1, i), electrons(2, i), electrons(3, i))
      else
        input%electrons(i) = kappa_electrons(electrons(1, i), electrons(2, i), electrons(4, i))
      end if
    end do
    if (nb == 0) then
      input%emission = maxwellian_emission(1.0_dp, energy(1))
      input%emission = input%emission%with_outward_flux(flux(1), input%electron_mass_kg)
    else
      input%emission = binned_emission(energy(:nb + 1), flux(:nb))
    end if
  end subroutine

  subroutine kinetic_wind(input, params, electrons, nb, energy, flux)
    type(kinetic_wind_input), intent(out) :: input
    real(dp), intent(in) :: params(6), electrons(:, :), energy(*), flux(*)
    integer(c_int), intent(in) :: nb
    type(fixed_reservoir_input) :: fixed
    call wind(fixed, params, electrons, nb, energy, flux)
    call move_alloc(fixed%electrons, input%electrons)
    input%ion_temperature_ev = fixed%ion_temperature_ev
    input%ion_mass_kg = fixed%ion_mass_kg
    input%electron_mass_kg = fixed%electron_mass_kg
    input%emission = fixed%emission
  end subroutine

  subroutine send_layer(a, send)
    type(inner_layer), intent(in) :: a
    procedure(sink) :: send
    call send('layer'//c_null_char, 13, [real(iachar(a%branch), dp), a%edge_potential_v, a%minimum_potential_v, &
        a%wall_potential_v, a%minimum_height_m, a%escaping_flux_m2_s, a%returned_flux_m2_s, a%returned_speed_mps, &
        a%ion_density_change, merge(1.0_dp, 0.0_dp, a%similarity_minimum_excluded), &
        a%secondary_flux_m2_s, a%secondary_yield, a%reflected_flux_m2_s])
    call send('inward_speed_mps'//c_null_char, size(a%inward_speed_mps), a%inward_speed_mps)
    call send('speed_weights_mps'//c_null_char, size(a%speed_weights_mps), a%speed_weights_mps)
    call send('inward_vdf_s_m4'//c_null_char, size(a%inward_vdf_s_m4), a%inward_vdf_s_m4)
    call send('wind_inward_speed_mps'//c_null_char, size(a%wind_inward_speed_mps), a%wind_inward_speed_mps)
    call send('z_m'//c_null_char, size(a%z_m), a%z_m)
    call send('potential_v'//c_null_char, size(a%potential_v), a%potential_v)
    call send('electric_field_v_m'//c_null_char, size(a%electric_field_v_m), a%electric_field_v_m)
    call send('electron_density_m3'//c_null_char, size(a%electron_density_m3), a%electron_density_m3)
    call send('emitted_electron_density_m3'//c_null_char, size(a%emitted_electron_density_m3), a%emitted_electron_density_m3)
  end subroutine

  subroutine send_exterior(e, send)
    type(crossflow_exterior), intent(in) :: e
    procedure(sink) :: send
    call send('exterior'//c_null_char, 6, [e%minimum_potential_v, e%minimum_speed_mps, e%returned_speed_mps, &
        e%density_error, e%pressure_error_v, e%edge_mismatch])
    call send('speed_mps'//c_null_char, size(e%speed_mps), e%speed_mps)
    call send('exterior_v'//c_null_char, size(e%potential_v), e%potential_v)
  end subroutine

  ! nr entries of the wall reflection table (energy, fraction); nr = 0 is an absorbing wall.
  subroutine sm_solve(error, params, ne, electrons, nb, energy, flux, kind, linear, radius, flow, mu, sec, nr, back_energy, &
      back_fraction, send, owner) bind(c)
    real(c_double), intent(in) :: sec(4), back_energy(*), back_fraction(*)
    type(crossflow_secondaries) :: law
    type(crossflow_reflection) :: wall
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, nr
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*)
    character(kind=c_char), value :: kind
    logical(c_bool), value :: linear
    real(c_double), value :: radius, flow, mu
    procedure(sink) :: send
    type(c_ptr), intent(out) :: owner
    type(fixed_reservoir_input) :: input
    type(crossflow_sheath), pointer :: s
    type(inner_layer) :: layer
    type(crossflow_exterior) :: exterior
    integer(i32) :: status
    character(256) :: message
    character(9) :: condition

    law = crossflow_secondaries(sec(1), sec(2), sec(3), sec(4))
    if (nr > 0) wall = crossflow_reflection(back_energy(:nr), back_fraction(:nr))
    owner = c_null_ptr
    call wind(input, params, electrons, nb, energy, flux)
    condition = merge('linear   ', 'nonlinear', linear)
    select case (kind)
    case ('L')
      call solve_crossflow_layer(input, layer, status, message, condition, law, reflection=wall)
      if (status == SHEATH_OK) call send_layer(layer, send)
    case ('E')
      if (wall%active()) then
        status = SHEATH_INVALID_ARGUMENT
        message = 'The exterior profile is not implemented with wall reflection.'
      else
        call solve_crossflow_exterior(input, exterior, status, message, law)
      end if
      if (status == SHEATH_OK) then
        call send_layer(exterior%layer, send)
        call send_exterior(exterior, send)
      end if
    case ('D', 'S')
      allocate (s)
      if (kind == 'D') then
        call solve_crossflow_disk(input, s, status, message, radius, flow, condition, law, reflection=wall)
      else
        call solve_crossflow_sphere(input, s, status, message, radius, flow, mu, condition, law, reflection=wall)
      end if
      call send_projection(s, status, send, owner)
    case default
      status = SHEATH_INVALID_ARGUMENT
      message = 'Unknown steady solve.'
    end select
    call finish(error, status, message)
  end subroutine

  subroutine sm_reproject(error, base, radius, flow, mu, send, owner) bind(c)
    type(error_info), intent(out) :: error
    type(c_ptr), value :: base
    real(c_double), value :: radius, flow, mu
    procedure(sink) :: send
    type(c_ptr), intent(out) :: owner
    type(crossflow_sheath), pointer :: original, s
    integer(i32) :: status
    character(256) :: message

    call c_f_pointer(base, original)
    allocate (s)
    if (mu == 0) then
      call original%reproject(s, status, message, radius, flow)
    else
      call original%reproject(s, status, message, radius, flow, mu)
    end if
    call send_projection(s, status, send, owner)
    call finish(error, status, message)
  end subroutine

  subroutine send_projection(s, status, send, owner)
    type(crossflow_sheath), pointer, intent(inout) :: s
    integer(i32), intent(in) :: status
    procedure(sink) :: send
    type(c_ptr), intent(out) :: owner

    owner = c_null_ptr
    if (status == SHEATH_OK) then
      owner = c_loc(s)
      call send_layer(s%layer, send)
      if (allocated(s%similarity%speed_mps)) call send_exterior(s%similarity, send)
      call send('projection'//c_null_char, 4, [s%potential_integral_vm, s%field_bounds_v_m, s%distribution_fraction_lower_bound])
      call send('outward_speed_mps'//c_null_char, size(s%outward_speed_mps), s%outward_speed_mps)
      call send('outward_weights_mps'//c_null_char, size(s%outward_weights_mps), s%outward_weights_mps)
      call send('outward_vdf_s_m4'//c_null_char, size(s%outward_vdf_s_m4), s%outward_vdf_s_m4)
      call send('mode_voltage_v'//c_null_char, size(s%mode_voltage_v), s%mode_voltage_v)
      call send('mode_reach_m'//c_null_char, size(s%mode_reach_m), s%mode_reach_m)
    else
      deallocate (s)
    end if
  end subroutine

  ! params(:, i): six wind scalars, component count and bin count.
  ! Append one temperature and flux for Maxwellians (nb=0), otherwise
  ! nb+1 energy edges and nb fluxes in the same order as the cases.
  subroutine sm_crossflow_exteriors_packed(error, n, params, electrons, energy, flux, sec, send) bind(c)
    real(c_double), intent(in) :: sec(4)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n
    real(c_double), intent(in) :: params(8, n), electrons(4, *), energy(*), flux(*)
    procedure(sink) :: send
    type(fixed_reservoir_input), allocatable :: inputs(:)
    type(crossflow_exterior), allocatable :: results(:)
    integer(i32), allocatable :: statuses(:)
    character(256), allocatable :: messages(:)
    character(32) :: prefix
    integer :: i, first, last, ie, ig, nb

    allocate (inputs(n), results(n), statuses(n), messages(n))
    first = 1
    ie = 1
    ig = 1
    do i = 1, n
      last = first + int(params(7, i)) - 1
      nb = int(params(8, i))
      call wind(inputs(i), params(:6, i), electrons(:, first:last), nb, energy(ie), flux(ig))
      ie = ie + nb + 1
      ig = ig + max(1, nb)
      first = last + 1
    end do
    call solve_crossflow_exteriors(inputs, results, statuses, messages, crossflow_secondaries(sec(1), sec(2), sec(3), sec(4)))
    do i = 1, n
      if (statuses(i) /= SHEATH_OK) then
        write (prefix, '(a,i0,a)') 'cases[', i - 1, ']'
        call finish(error, statuses(i), trim(prefix)//': '//messages(i))
        return
      end if
    end do
    ! Dispatch Python callbacks serially and only after all workers have joined.
    do i = 1, n
      call send('case'//c_null_char, 1, [real(i - 1, dp)])
      call send_layer(results(i)%layer, send)
      call send_exterior(results(i), send)
    end do
    call finish(error, SHEATH_OK, '')
  end subroutine

  subroutine sm_release(owner) bind(c)
    type(c_ptr), value :: owner
    type(crossflow_sheath), pointer :: s
    if (.not. c_associated(owner)) return
    call c_f_pointer(owner, s)
    deallocate (s)
  end subroutine

  subroutine sm_profile(error, owner, n, z, potential, field, charge, density) bind(c)
    type(error_info), intent(out) :: error
    type(c_ptr), value :: owner
    integer(c_int), value :: n
    real(c_double), intent(in) :: z(n)
    real(c_double), intent(out) :: potential(n), field(n), charge(n - 1), density(n - 1)
    type(crossflow_sheath), pointer :: s
    type(crossflow_profile) :: p
    integer(i32) :: status
    character(256) :: message
    call c_f_pointer(owner, s)
    call s%profile_at(z, p, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    potential = p%potential_v
    field = p%electric_field_v_m
    charge = p%cell_charge_c_m3
    density = p%cell_electron_density_m3
  end subroutine

  subroutine sm_voltage(error, owner, height, voltage) bind(c)
    type(error_info), intent(out) :: error
    type(c_ptr), value :: owner
    real(c_double), value :: height
    real(c_double), intent(out) :: voltage
    type(crossflow_sheath), pointer :: s
    integer(i32) :: status
    character(256) :: message
    call c_f_pointer(owner, s)
    call s%exterior_voltage_at(height, voltage, status, message)
    call finish(error, status, message)
  end subroutine

  subroutine sm_plane(error, owner, height, send) bind(c)
    type(error_info), intent(out) :: error
    type(c_ptr), value :: owner
    real(c_double), value :: height
    procedure(sink) :: send
    type(crossflow_sheath), pointer :: s
    type(exterior_plane) :: p
    integer(i32) :: status
    character(256) :: message
    call c_f_pointer(owner, s)
    call s%exterior_at(height, p, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('plane'//c_null_char, 3, [p%potential_v, p%field_v_m, p%mismatch_fraction])
    call send('inward'//c_null_char, size(p%inward_vdf_s_m4), p%inward_vdf_s_m4)
    call send('outward'//c_null_char, size(p%outward_vdf_s_m4), p%outward_vdf_s_m4)
  end subroutine

  subroutine sm_weights(error, n, speed, height, radius, flow, mu, mean, field) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n
    real(c_double), intent(in) :: speed(n)
    real(c_double), value :: height, radius, flow, mu
    real(c_double), intent(out) :: mean(n + 1), field(n + 1)
    type(projection_weights) :: w
    integer(i32) :: status
    character(256) :: message
    if (mu == 0) then
      call disk_projection_weights(speed, height, radius, flow, w, status, message)
    else
      call sphere_projection_weights(speed, height, radius, flow, mu, w, status, message)
    end if
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    mean = w%mean
    field = w%field_per_m
  end subroutine

  subroutine sm_drop(error, n, u, w, uncertainty, mass, drop) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n
    real(c_double), intent(in) :: u(n), w(n)
    real(c_double), value :: uncertainty, mass
    real(c_double), intent(out) :: drop
    integer(i32) :: status
    character(256) :: message
    call similarity_drop_lower_bound(u, w, uncertainty, drop, status, message, mass)
    call finish(error, status, message)
  end subroutine

  subroutine sm_table(n, speed, weights, vdf, edge, mass, count, edges, flux) bind(c)
    integer(c_int), value :: n
    real(c_double), intent(in) :: speed(n), weights(n), vdf(n)
    real(c_double), value :: edge, mass
    integer(c_int), intent(out) :: count
    real(c_double), intent(out) :: edges(n + 1), flux(n)
    real(dp), allocatable :: e(:), f(:)
    type(inner_layer) :: layer
    layer%inward_speed_mps = speed
    layer%speed_weights_mps = weights
    layer%inward_vdf_s_m4 = vdf
    layer%edge_potential_v = edge
    call edge_inward_table(layer, mass, e, f)
    count = size(f)
    edges(:count + 1) = e
    flux(:count) = f
  end subroutine

  subroutine sm_wall(error, params, ne, electrons, nb, energy, flux, n, speed, weights, vdf, edge, wall, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, n
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*), speed(n), weights(n), vdf(n)
    real(c_double), value :: edge, wall
    procedure(sink) :: send
    type(fixed_reservoir_input) :: input
    type(inner_layer) :: layer
    type(crossflow_wall_state), allocatable :: states(:)
    integer(i32) :: status
    integer :: i
    character(256) :: message
    call wind(input, params, electrons, nb, energy, flux)
    layer%inward_speed_mps = speed
    layer%speed_weights_mps = weights
    layer%inward_vdf_s_m4 = vdf
    layer%edge_potential_v = edge
    call solve_crossflow_at_wall(input, layer, wall, states, status, message)
    ! No frozen solution is represented by the empty tuple in Python.
    if (status == SHEATH_NO_PHYSICAL_SOLUTION) status = SHEATH_OK
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    do i = 1, size(states)
      associate (a => states(i))
        call send('state'//c_null_char, 10, [real(iachar(a%branch), dp), a%wall_potential_v, a%minimum_potential_v, &
            a%top_potential_v, a%top_charge_excess, a%wall_field_v_m, a%inward_flux_m2_s, a%escaping_flux_m2_s, &
            a%net_current_a_m2, a%ion_density_change])
      end associate
    end do
  end subroutine
end module steady_bindings
