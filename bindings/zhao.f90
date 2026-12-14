! SPDX-License-Identifier: MIT
! C ABI for the Maxwell-source equilibrium model. See sheath_model/_zhao_native.py.
module zhao_bindings
  use, intrinsic :: iso_c_binding
  use steady_bindings, only: error_info, finish, sink
  use sheath_model
  use sheath_model_equilibrium, only: prepare_params, add_equilibrium_to_atlas
  use sheath_model_core, only: zhao_params_type
  use sheath_model_atlas, only: restore_equilibrium_points
  use sheath_model_atlas_physics, only: equilibrium_key, params_from_key
  use sheath_model_emission, only: emitted_density
  use sheath_model_zhao_local, only: local_state, sample_zhao, local_fluxes, local_vdf
  implicit none
  private
contains

  subroutine unpack_input(a, branch, input)
    real(dp), intent(in) :: a(14)
    character, intent(in) :: branch
    class(sheath_equilibrium_input), allocatable, intent(out) :: input
    type(zhao_equilibrium_input) :: solar
    type(fixed_entry_equilibrium_input) :: fixed
    character(6), parameter :: modes(3) = ['normal', 'full  ', 'zero  ']
    if (a(1) == 1) then
      solar%ion_density_m3 = a(2)
      solar%electron_temperature_ev = a(3)
      solar%ion_temperature_ev = a(4)
      solar%ion_pressure_factor = a(5)
      solar%ion_mass_kg = a(6)
      solar%electron_mass_kg = a(7)
      solar%photoelectron_temperature_ev = a(8)
      solar%photoelectron_reference_density_m3 = a(9)
      solar%solar_wind_speed_mps = a(10)
      solar%sun_elevation_deg = a(11)
      solar%electron_drift_mode = modes(int(a(12)))
      solar%ion_drift_mode = modes(int(a(13)))
      if (a(14) == 1) solar%electron_distribution = 'separable'
      allocate (input, source=solar)
    else
      fixed%plasma = plasma_input(ion_density_m3=a(2), electron_temperature_ev=a(3), ion_temperature_ev=a(4), &
          ion_pressure_factor=a(5), ion_mass_kg=a(6), electron_mass_kg=a(7), emission=maxwellian_emission(a(9), a(8)), &
          ion_entry_speed_mps=a(10), electron_drift_mps=a(11))
      allocate (input, source=fixed)
    end if
    if (branch /= '*') input%branch = branch
  end subroutine

  subroutine unpack_solver(a, solver)
    real(dp), intent(in) :: a(16)
    type(sheath_solver), intent(out) :: solver
    character(7), parameter :: methods(4) = ['auto   ', 'newton ', 'lm     ', 'bracket']
    solver%search = sheath_search_options(method=methods(int(a(1))), residual_tolerance=a(2), max_iterations=int(a(3)), &
        max_backtracks=int(a(4)), max_starts=int(a(5)), use_default_guesses=a(6) == 1, bracket_points=int(a(7)), &
        potential_extent=a(8), upstream_band_tolerance=a(9), upstream_field_floor_v_m=a(10))
    solver%continuation = sheath_continuation_options(merge('arclength', 'parameter', a(11) == 1), &
        a(12), a(13), a(14), int(a(15)), a(16))
  end subroutine

  function unpack_root(a) result(root)
    real(dp), intent(in) :: a(4)
    type(sheath_equilibrium_result) :: root
    root%valid = .true.
    root%branch = achar(int(a(1)))
    root%surface_potential_v = a(2)
    root%minimum_potential_v = a(3)
    root%ambient_electron_density_m3 = a(4)
  end function

  ! Python validates records at creation. Preserve their order, duplicates and spectrum tags.
  subroutine unpack_atlas(solver, options, rows, shape)
    type(sheath_solver), intent(inout) :: solver
    real(dp), intent(in) :: options(4), rows(:, :), shape(*)
    type(sheath_atlas_point), allocatable :: points(:)
    integer :: i, n, start
    if (options(1) == 0) return
    allocate (solver%equilibrium_atlas, points(size(rows, 2)))
    solver%equilibrium_atlas%options = sheath_atlas_options(int(options(1)), options(2), options(3) == 1, options(4))
    start = 1
    do i = 1, size(points)
      points(i)%branch = achar(int(rows(1, i)))
      points(i)%component = int(rows(2, i))
      n = int(rows(3, i))
      points(i)%key = rows(4:9, i)
      points(i)%coordinates = rows(10:12, i)
      points(i)%spectrum_shape = shape(start:start + n - 1)
      start = start + n
    end do
    call restore_equilibrium_points(solver%equilibrium_atlas, points)
  end subroutine

  subroutine send_root(root, send)
    type(sheath_equilibrium_result), intent(in) :: root
    procedure(sink) :: send
    call send('state'//c_null_char, 7, [real(iachar(root%branch), dp), root%surface_potential_v, &
        root%minimum_potential_v, root%ambient_electron_density_m3, root%residual_norm, &
        root%upstream_negative_band_v, root%upstream_field_deficit_v_m])
  end subroutine

  subroutine sm_zhao_solve(error, a, branch, controls, options, n, rows, shape, guess, limit, deflate, send, outcome) bind(c)
    type(error_info), intent(out) :: error, outcome
    integer(c_int), value :: n, limit
    character(c_char), value :: branch
    logical(c_bool), value :: deflate
    real(c_double), intent(in) :: a(14), controls(16), options(4), rows(12, n), shape(*), guess(4)
    procedure(sink) :: send
    class(sheath_equilibrium_input), allocatable :: input
    type(sheath_solver) :: solver
    type(sheath_equilibrium_result) :: root, initial(1)
    type(sheath_equilibrium_result), allocatable :: candidates(:)
    type(sheath_search_diagnostics) :: d
    integer(i32) :: status
    integer :: i, m
    character(256) :: message
    call unpack_input(a, branch, input)
    call unpack_solver(controls, solver)
    call unpack_atlas(solver, options, rows, shape)
    if (limit == 0) then
      m = 0
      if (guess(1) /= 0) then
        initial(1) = unpack_root(guess)
        m = 1
      end if
      call solver%solve_equilibrium(input, root, status, message, d, initial(:m))
      if (status == SHEATH_OK) call send_root(root, send)
    else
      call solver%solve_equilibrium_candidates(input, candidates, status, message, d, &
          deflation=logical(deflate), max_roots=limit)
      if (status == SHEATH_OK) then
        do i = 1, size(candidates)
          call send_root(candidates(i), send)
        end do
      end if
    end if
    ! An unsuccessful search still returns counters, including physical exclusions.
    call finish(outcome, status, message)
    call finish(error, merge(status, SHEATH_OK, status == SHEATH_INVALID_ARGUMENT), message)
    call send('diagnostics'//c_null_char, 51, [real([merge(1, 0, d%searched), merge(1, 0, d%excluded), d%starts, &
        d%unconverged, d%rejected, d%profile_failures, d%roots_found, d%evaluations, d%iterations, d%lm_steps, &
        d%brackets, d%atlas_starts, d%atlas_hits, d%continuation_steps, d%continuation_retries, d%deflations], dp), &
        d%best_residual])
  end subroutine

  subroutine sm_zhao_atlas(error, a, branch, controls, options, n, rows, shape, add, component, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n, component
    character(c_char), value :: branch
    real(c_double), intent(in) :: a(14), controls(16), options(4), rows(12, n), shape(*), add(4)
    procedure(sink) :: send
    class(sheath_equilibrium_input), allocatable :: input
    type(sheath_solver) :: solver
    type(sheath_atlas_point) :: point
    type(zhao_params_type) :: p
    real(dp) :: key(6)
    real(dp), allocatable :: spectrum(:), predictions(:, :)
    integer, allocatable :: indices(:)
    integer(i32) :: status
    character(256) :: message
    call unpack_input(a, branch, input)
    call unpack_solver(controls, solver)
    call unpack_atlas(solver, options, rows, shape)
    if (.not. allocated(solver%equilibrium_atlas)) allocate (solver%equilibrium_atlas)
    associate (atlas => solver%equilibrium_atlas)
      if (add(1) /= 0) then
        if (component == 0) then
          call add_equilibrium_to_atlas(input, unpack_root(add), atlas, status, message, search_options=solver%search)
        else
          call add_equilibrium_to_atlas(input, unpack_root(add), atlas, status, message, component, solver%search)
        end if
        if (status == SHEATH_OK .and. atlas%size() > n) then
          point = atlas%point(n + 1)
          call send('added'//c_null_char, 10, [real(point%component, dp), point%key, point%coordinates])
        end if
      else
        call prepare_params(input, p, status, message)
        if (status == SHEATH_OK .and. p%separable_electrons) then
          status = SHEATH_INVALID_ARGUMENT
          message = 'The atlas key describes the orbit electron map; separable electrons cannot use an atlas.'
        end if
        if (status == SHEATH_OK) then
          call equilibrium_key(p, key, spectrum)
          call send('key'//c_null_char, 6, key)
          if (branch /= '*') then
            call atlas%neighbors(key, spectrum, branch, indices)
            call atlas%predictions(key, spectrum, branch, predictions)
            call send('neighbors'//c_null_char, size(indices), real(indices - 1, dp))
            call send('predictions'//c_null_char, size(predictions), reshape(predictions, [size(predictions)]))
          end if
        end if
      end if
    end associate
    call finish(error, status, message)
  end subroutine

  subroutine sm_zhao_from_key(error, a, key, fixed) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: a(14), key(6)
    real(c_double), intent(out) :: fixed(10)
    class(sheath_equilibrium_input), allocatable :: input
    type(zhao_params_type) :: reference, p
    integer(i32) :: status
    character(256) :: message
    logical :: valid
    real(dp) :: free, captured
    call unpack_input(a, '*', input)
    call prepare_params(input, reference, status, message)
    if (status == SHEATH_OK) then
      call params_from_key(key, reference, p, valid)
      if (.not. valid) then
        status = SHEATH_INVALID_ARGUMENT
        message = 'Invalid dimensionless plasma key.'
      else
        call emitted_density(p%emission, p%m_e_kg, 0.0_dp, 0.0_dp, 0.0_dp, .false., free, captured)
        fixed = [p%n_swi_inf_m3, p%v_d_ion_mps, p%t_swi_ev, p%ion_pressure_factor, p%t_swe_ev, &
            p%v_d_electron_mps, 2*free, p%potential_scale_v, p%m_i_kg, p%m_e_kg]
      end if
    end if
    call finish(error, status, message)
  end subroutine

  subroutine sm_zhao_profile(error, a, state, controls, grid, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: a(14), state(4), controls(16), grid(5)
    procedure(sink) :: send
    class(sheath_equilibrium_input), allocatable :: input
    type(sheath_solver) :: solver
    type(sheath_equilibrium_result) :: root
    type(sheath_profile_result) :: profile
    logical, allocatable :: keep(:)
    real(dp) :: offset
    type(zhao_params_type) :: p
    integer(i32) :: status
    integer :: n
    character(256) :: message
    root = unpack_root(state)
    call unpack_input(a, root%branch, input)
    call unpack_solver(controls, solver)
    call prepare_params(input, p, status, message)
    if (status == SHEATH_OK) then
      solver%profile = sheath_profile_options(int(grid(1)), grid(2)*p%length_scale_m, grid(3)*p%potential_scale_v, &
          grid(4))
      call solver%build_profile(input, root, profile, status, message)
    end if
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    ! Thin the output only. The Poisson integration retains its full resolution
    ! at the singular endpoint even if a wide sampling offset was requested.
    allocate (keep(size(profile%z_m)))
    keep = .true.
    if (root%branch == 'A') then
      offset = min(grid(5)*p%potential_scale_v, 0.05_dp*abs(root%minimum_potential_v))
      keep = profile%potential_v - root%minimum_potential_v >= offset
      keep(1) = .true.
      keep(size(keep)) = .true.
      if (size(keep) >= solver%profile%points_per_segment) keep(solver%profile%points_per_segment) = .true.
    end if
    n = count(keep)
    call send('turn'//c_null_char, 1, [profile%turning_height_m])
    call send('z_m'//c_null_char, n, pack(profile%z_m, keep))
    call send('potential_v'//c_null_char, n, pack(profile%potential_v, keep))
    call send('electric_field_v_m'//c_null_char, n, pack(profile%electric_field_v_m, keep))
    call send('ion_m3'//c_null_char, n, pack(profile%density%ion_m3, keep))
    call send('electron_free_m3'//c_null_char, n, pack(profile%density%electron_free_m3, keep))
    call send('electron_reflected_m3'//c_null_char, n, pack(profile%density%electron_reflected_m3, keep))
    call send('emitted_free_m3'//c_null_char, n, pack(profile%density%emitted_free_m3, keep))
    call send('emitted_captured_m3'//c_null_char, n, pack(profile%density%emitted_captured_m3, keep))
  end subroutine

  subroutine sm_zhao_density(error, a, state, lower, n, potential, density) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n
    logical(c_bool), value :: lower
    real(c_double), intent(in) :: a(14), state(4), potential(n)
    real(c_double), intent(out) :: density(n, 5)
    class(sheath_equilibrium_input), allocatable :: input
    type(sheath_equilibrium_result) :: root
    type(sheath_density_result) :: d
    integer(i32) :: status
    character(256) :: message
    integer :: i
    root = unpack_root(state)
    call unpack_input(a, root%branch, input)
    status = SHEATH_OK
    message = ''
    do i = 1, n
      call evaluate_density(input, root, potential(i), d, status, message, merge('lower', 'upper', lower))
      if (status /= SHEATH_OK) exit
      density(i, :) = [d%ion_m3, d%electron_free_m3, d%electron_reflected_m3, d%emitted_free_m3, d%emitted_captured_m3]
    end do
    call finish(error, status, message)
  end subroutine

  subroutine sm_zhao_local(error, a, state, lower, potential, mode, n, n_sigma, width, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: a(14), state(4)
    logical(c_bool), value :: lower
    real(c_double), value :: potential, n_sigma, width
    integer(c_int), value :: n
    character(c_char), value :: mode
    procedure(sink) :: send
    class(sheath_equilibrium_input), allocatable :: input
    type(sheath_equilibrium_result) :: root
    type(local_state) :: s
    real(dp) :: flux(9), current(9), mean(3), sigma
    real(dp), allocatable :: velocity(:), g(:, :)
    character(3), parameter :: names(3) = ['swe', 'phe', 'swi']
    character, parameter :: codes(3) = ['e', 'p', 'i']
    integer(i32) :: status
    character(256) :: message
    integer :: i
    root = unpack_root(state)
    call unpack_input(a, root%branch, input)
    call sample_zhao(input, root, potential, logical(lower), s, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    associate (d => s%density)
      call send('density'//c_null_char, 7, [d%ion_m3, d%electron_free_m3, d%electron_reflected_m3, &
          d%emitted_free_m3, d%emitted_captured_m3, &
          d%electron_free_m3 + d%electron_reflected_m3 + d%emitted_free_m3 + d%emitted_captured_m3, &
          d%ion_m3 - (d%electron_free_m3 + d%electron_reflected_m3 + d%emitted_free_m3 + d%emitted_captured_m3)])
    end associate
    call send('local'//c_null_char, 7, [s%swe_cutoff, s%phe_cutoff, s%swe_cutoff*s%p%v_swe_th_mps, &
        s%phe_cutoff*s%p%velocity_scale_mps, s%ion_speed, merge(1.0_dp, 0.0_dp, s%reflected), merge(1.0_dp, 0.0_dp, s%captured)])
    if (mode == 'f') then
      call local_fluxes(s, flux, current, mean)
      call send('flux'//c_null_char, 10, [flux, sum(flux(:3))])
      call send('current'//c_null_char, 10, [current, sum(current(:3))])
      call send('mean'//c_null_char, 3, mean)
    else if (n > 0) then
      allocate (velocity(n), g(n, 3))
      do i = 1, 3
        if (mode /= '*' .and. mode /= codes(i)) cycle
        call local_vdf(s, names(i), n_sigma, width, velocity, g, sigma, status, message)
        call finish(error, status, message)
        if (status /= SHEATH_OK) return
        call send(names(i)//'_velocity'//c_null_char, n, velocity)
        call send(names(i)//'_g'//c_null_char, n, g(:, 1))
        if (names(i) == 'swi') then
          call send('sigma'//c_null_char, 1, [sigma])
        else
          call send(names(i)//'_secondary_1'//c_null_char, n, g(:, 2))
          call send(names(i)//'_secondary_2'//c_null_char, n, g(:, 3))
          call send(names(i)//'_total'//c_null_char, n, sum(g, dim=2))
        end if
      end do
    end if
  end subroutine
end module
