! SPDX-License-Identifier: MIT
! C ABI for the fixed-reservoir models. Inputs and outputs use the Python API units.
module fixed_bindings
  use, intrinsic :: iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model
  use steady_bindings, only: error_info, finish, sink, wind
  use sheath_model_constants, only: electron_mass
  use sheath_model_reservoir, only: reservoir_phase, reservoir_inward_flux, reservoir_passing_density, validate_fixed_reservoir
  use sheath_model_fixed_branch, only: classify_fixed_branch, turning_field_difference
  use sheath_model_fixed_orbits, only: fixed_orbits
  use sheath_model_fixed_emission, only: fixed_emission, monotone_slopes
  use sheath_model_emission, only: emission_definition
  implicit none
  private

  abstract interface
    function spectrum(k, differential) bind(c) result(value)
      import c_double, c_bool
      real(c_double), value :: k
      logical(c_bool), value :: differential
      real(c_double) :: value
    end function
  end interface

contains

  subroutine sm_fixed_column(error, params, ne, electrons, nb, energy, flux, height, branch, points, order, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, points, order
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*)
    real(c_double), value :: height
    character(kind=c_char), intent(in) :: branch(4)
    procedure(sink) :: send
    type(fixed_reservoir_input) :: input
    type(fixed_reservoir_solver) :: solver
    type(finite_column_result) :: col
    integer(i32) :: status
    character(256) :: message
    call wind(input, params, electrons, nb, energy, flux)
    solver%height_m = height
    solver%column_points = points
    solver%column_order = order
    call solver%solve_finite_column(input, col, status, message, transfer(branch, '    '))
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('column'//c_null_char, 4, [real(iachar(col%branch), dp), col%escaping_flux_m2_s, col%minimum_height_m, &
        col%monotone_max_height_m])
    call send('z_m'//c_null_char, size(col%z_m), col%z_m)
    call send('potential_v'//c_null_char, size(col%potential_v), col%potential_v)
    call send('field_v_m'//c_null_char, size(col%field_v_m), col%field_v_m)
  end subroutine sm_fixed_column

  subroutine sm_fixed_outer(error, params, ne, electrons, nb, energy, flux, branch, nodes, order, extent, law, &
      nseed, data, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, nodes, order, nseed
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*), data(nseed)
    real(c_double), value :: extent
    character(kind=c_char), intent(in) :: branch(5), law(10)
    procedure(sink) :: send
    type(fixed_reservoir_input) :: input
    type(fixed_reservoir_solver) :: solver
    type(presheath_result) :: p
    type(outer_well_seed), allocatable :: seed
    integer(i32) :: status
    character(256) :: message
    call wind(input, params, electrons, nb, energy, flux)
    solver%presheath_nodes = nodes
    solver%presheath_order = order
    solver%far_tau = extent
    solver%presheath_replacement = transfer(law, '          ')
    if (nseed > 0) then
      allocate (seed)
      seed%minimum_depth_v = data(1)
      seed%band_above_minimum_v = data(2)
      seed%minimum_tau = data(3)
      seed%escaping_flux_m2_s = data(4)
      if (nseed > 4) then
        seed%path_coordinate = data(5 :: 2)
        seed%path_tau = data(6 :: 2)
      end if
    end if
    call solver%solve_presheath(input, transfer(branch, '     '), p, status, message, seed)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send(trim(p%branch)//c_null_char, 7, [p%wall_potential_v, p%band_potential_v, merge(1.0_dp, 0.0_dp, p%has_minimum), &
        p%minimum_potential_v, p%time_share_coefficient, p%current_residual_a_m2, p%outer_neutrality_residual_m3])
    call send('outer_tau'//c_null_char, size(p%outer_tau), p%outer_tau)
    call send('outer_potential_v'//c_null_char, size(p%outer_potential_v), p%outer_potential_v)
    call send('outer_current_a_m2'//c_null_char, size(p%outer_current_a_m2), p%outer_current_a_m2)
    call send('outer_time_share'//c_null_char, size(p%outer_time_share), p%outer_time_share)
    call send('outer_amplitude'//c_null_char, size(p%outer_amplitude), p%outer_amplitude)
    call send('sheath_z_m'//c_null_char, size(p%sheath_z_m), p%sheath_z_m)
    call send('sheath_potential_v'//c_null_char, size(p%sheath_potential_v), p%sheath_potential_v)
    call send('sheath_field_v_m'//c_null_char, size(p%sheath_field_v_m), p%sheath_field_v_m)
    call send('replaced_return_energy_ev'//c_null_char, size(p%replaced_return_energy_ev), p%replaced_return_energy_ev)
    call send('replaced_return_flux_m2_s_ev'//c_null_char, size(p%replaced_return_flux_m2_s_ev), p%replaced_return_flux_m2_s_ev)
    call send('replaced_return_bin_flux_m2_s'//c_null_char, size(p%replaced_return_bin_flux_m2_s), &
        p%replaced_return_bin_flux_m2_s)
    associate (s => p%seed)
      if (allocated(s%path_coordinate)) then
        call send('seed'//c_null_char, 4, [s%minimum_depth_v, s%band_above_minimum_v, s%minimum_tau, s%escaping_flux_m2_s])
        call send('path'//c_null_char, size(s%path_coordinate), s%path_coordinate)
        call send('tau'//c_null_char, size(s%path_tau), s%path_tau)
      end if
    end associate
  end subroutine sm_fixed_outer

  ! Only user-defined EmissionSpectrum instances require a Python callback.
  subroutine sm_fixed_branch(error, params, ne, electrons, nb, energy, flux, callback, tol, points, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: ne, nb, points
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*)
    type(c_funptr), value :: callback
    real(c_double), value :: tol
    procedure(sink) :: send
    type(fixed_reservoir_input) :: input
    type(fixed_reservoir_solver) :: solver
    type(fixed_branch_criterion) :: criterion
    type(fixed_orbits) :: model
    procedure(spectrum), pointer :: source
    logical :: valid
    integer(i32) :: status
    character(256) :: message
    call wind(input, params, electrons, nb, energy, flux)
    if (c_associated(callback)) then
      call validate_fixed_reservoir(input, status, message)
      if (status == SHEATH_OK) then
        call c_f_procpointer(callback, source)
        call model%initialize(input, 24)
        call classify_fixed_branch(model, tol, points, criterion, custom, valid)
        if (.not. valid) then
          status = SHEATH_INVALID_ARGUMENT
          message = 'The supplied emission spectrum does not bracket the required escaping flux.'
        end if
      end if
    else
      solver%ratio_tolerance = tol
      solver%scan_points = points
      call solver%classify_branch(input, criterion, status, message)
    end if
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send(trim(criterion%outcome)//c_null_char, 4, [criterion%neutral_depth_v, criterion%emission_barrier_ev, &
        criterion%ratio, criterion%effective_emission_temperature_ev])
  contains
    real(dp) function custom(k, differential)
      real(dp), intent(in) :: k
      logical, intent(in) :: differential
      custom = source(k, logical(differential, c_bool))
    end function
  end subroutine sm_fixed_branch

  subroutine sm_fixed_field(params, ne, electrons, nb, energy, flux, callback, depth, barrier, offset, value) bind(c)
    integer(c_int), value :: ne, nb
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*)
    type(c_funptr), value :: callback
    real(c_double), value :: depth, barrier, offset
    real(c_double), intent(out) :: value
    type(fixed_reservoir_input) :: input
    procedure(spectrum), pointer :: source
    call wind(input, params, electrons, nb, energy, flux)
    if (c_associated(callback)) then
      call c_f_procpointer(callback, source)
      value = turning_field_difference(input, depth, barrier, offset, custom)
    else
      value = turning_field_difference(input, depth, barrier, offset)
    end if
  contains
    real(dp) function custom(k, differential)
      real(dp), intent(in) :: k
      logical, intent(in) :: differential
      custom = source(k, logical(differential, c_bool))
    end function
  end subroutine sm_fixed_field

  subroutine sm_fixed_electrons(component, speed, kind, n, x, y) bind(c)
    real(c_double), intent(in) :: component(4)
    real(c_double), value :: speed
    character(kind=c_char), value :: kind
    integer(c_int), value :: n
    real(c_double), intent(in) :: x(n)
    real(c_double), intent(out) :: y(n)
    type(reservoir_electrons) :: e(1)
    integer :: j
    e(1) = reservoir_electrons(component(1), component(2), component(3), component(4))
    do j = 1, n
      select case (kind)
      case ('P')
        y(j) = reservoir_phase(e, speed, x(j))
      case ('F')
        y(j) = reservoir_inward_flux(e, speed, x(j))
      case ('D')
        y(j) = reservoir_passing_density(e, speed, x(j))
      end select
    end do
  end subroutine sm_fixed_electrons

  subroutine sm_fixed_targets(params, ne, electrons, nb, energy, flux, n, x, outward, inward) bind(c)
    integer(c_int), value :: ne, nb, n
    real(c_double), intent(in) :: params(6), electrons(4, ne), energy(*), flux(*), x(n)
    real(c_double), intent(out) :: outward(n), inward(n)
    type(fixed_reservoir_input) :: input
    type(fixed_orbits) :: model
    integer :: j
    call wind(input, params, electrons, nb, energy, flux)
    call model%initialize(input, 24)
    do j = 1, n
      call model%targets(x(j), outward(j), inward(j))
    end do
    outward = outward*model%density
    inward = inward*model%density
  end subroutine sm_fixed_targets

  subroutine sm_fixed_source(nb, energy, flux, kind, n, x, y) bind(c)
    integer(c_int), value :: nb, n
    real(c_double), intent(in) :: energy(*), flux(*), x(n)
    character(kind=c_char), value :: kind
    real(c_double), intent(out) :: y(n)
    type(fixed_emission) :: source
    integer :: j
    call unpack_source(nb, energy, flux, source)
    do j = 1, n
      if (kind == 'F') then
        y(j) = source%flux_above(x(j))
      else
        y(j) = source%differential(x(j))
      end if
    end do
  end subroutine sm_fixed_source

  subroutine unpack_source(nb, energy, flux, source)
    integer(c_int), intent(in) :: nb
    real(c_double), intent(in) :: energy(*), flux(*)
    type(fixed_emission), intent(out) :: source
    if (nb > 0) then
      call source%initialize(binned_emission(energy(:nb + 1), flux(:nb)), electron_mass, 1.0_dp)
    else
      source%total = flux(1)
      source%temperature = energy(1)
    end if
  end subroutine unpack_source

  subroutine sm_fixed_barrier(error, nb, edges, flux, target, barrier) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: nb
    real(c_double), intent(in) :: edges(nb + 1), flux(nb)
    real(c_double), value :: target
    real(c_double), intent(out) :: barrier
    type(fixed_emission) :: source
    logical :: ok
    call unpack_source(nb, edges, flux, source)
    call source%barrier(target, barrier, ok)
    if (ok) then
      call finish(error, SHEATH_OK, '')
    else if (target <= 0 .or. .not. ieee_is_finite(target)) then
      call finish(error, SHEATH_INVALID_ARGUMENT, 'The requested escaping flux must be positive and finite.')
    else
      call finish(error, SHEATH_NUMERICAL_FAILURE, 'Could not bracket the emission barrier.')
    end if
  end subroutine sm_fixed_barrier

  subroutine sm_fixed_integral(nb, edges, flux, n, shift, low, high, value) bind(c)
    integer(c_int), value :: nb, n
    real(c_double), intent(in) :: edges(nb + 1), flux(nb), shift(n), low(n), high(n)
    real(c_double), intent(out) :: value(n)
    type(fixed_emission) :: source
    integer :: j
    call unpack_source(nb, edges, flux, source)
    do j = 1, n
      value(j) = source%speed_integral(shift(j), low(j), high(j))
    end do
  end subroutine sm_fixed_integral

  subroutine sm_fixed_bins(nb, edges, flux, tails, slopes, final, last) bind(c)
    integer(c_int), value :: nb
    real(c_double), intent(in) :: edges(nb + 1), flux(nb)
    real(c_double), intent(out) :: tails(nb + 1), slopes(nb), final(2)
    integer(c_int), intent(out) :: last
    type(fixed_emission) :: source
    call unpack_source(nb, edges, flux, source)
    tails = source%tails
    slopes(:size(source%log_slopes)) = source%log_slopes
    final = source%final_slopes
    last = source%last
  end subroutine sm_fixed_bins

  subroutine sm_fixed_slopes(n, x, y, lower_free, slopes) bind(c)
    integer(c_int), value :: n
    real(c_double), intent(in) :: x(n), y(n)
    logical(c_bool), value :: lower_free
    real(c_double), intent(out) :: slopes(n)
    slopes = monotone_slopes(x, y, logical(lower_free))
  end subroutine sm_fixed_slopes

  subroutine sm_fixed_lambert(nb, edges, flux, n, result_edges, result_flux) bind(c)
    integer(c_int), value :: nb
    real(c_double), intent(in) :: edges(nb + 1), flux(nb)
    integer(c_int), intent(out) :: n
    real(c_double), intent(out) :: result_edges(nb + 2), result_flux(nb + 1)
    real(dp), allocatable :: projected(:), bins(:)
    real(dp) :: total, temperature
    logical :: binned
    call emission_definition(lambertian_emission(edges, flux), electron_mass, binned, total, temperature, projected, bins)
    n = size(bins)
    result_edges(:n + 1) = projected
    result_flux(:n) = bins
  end subroutine sm_fixed_lambert
end module fixed_bindings
