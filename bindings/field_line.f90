! SPDX-License-Identifier: MIT
! Private C ABI for sheath_model/field_line.py and sheath_model/wake.py.
module field_line_bindings
  use, intrinsic :: iso_c_binding
  use sheath_model
  use steady_bindings, only: error_info, finish, sink
  implicit none
  private
  character(9), parameter :: closures(4) = [character(9) :: 'curvature', 'fan', 'frozen', 'poisson']

contains

  ! p: eleven scalars of field_line_input, the peak yield, peak energy, temperature and perpendicular
  ! temperature of the secondaries, then the number n of entries of the surface reflection table, its n
  ! energies and its n fractions, then the number m of entries of the shadow table, its m zenith angles and
  ! its m fractions, then 1 for the nonlinear exterior and 0 for the linear one, then the number k of field
  ! ratios of the mirror and these.
  function wind(p)
    real(c_double), intent(in) :: p(*)
    type(field_line_input) :: wind
    integer :: n, m, k
    wind = field_line_input(p(1), p(2), p(3), p(4), p(5), p(6), p(7), p(8), p(9), p(10), p(11))
    wind%secondaries = crossflow_secondaries(p(12), p(13), p(14), p(15))
    n = nint(p(16))
    if (n > 0) wind%reflection = crossflow_reflection(p(17:16 + n), p(17 + n:16 + 2*n))
    m = nint(p(17 + 2*n))
    if (m > 0) then
      wind%shadow_zenith_deg = p(18 + 2*n:17 + 2*n + m)
      wind%shadow_fraction = p(18 + 2*n + m:17 + 2*n + 2*m)
    end if
    if (p(18 + 2*n + 2*m) > 0) wind%exterior = 'nonlinear'
    k = nint(p(19 + 2*n + 2*m))
    if (k > 0) wind%mirror%ratio = p(20 + 2*n + 2*m:19 + 2*n + 2*m + k)
  end function

  subroutine send_contact(c, code, send)
    type(field_line_contact), intent(in) :: c
    integer(i32), intent(in) :: code
    procedure(sink) :: send
    call send('case'//c_null_char, 1, [c%x_r])
    call send('point'//c_null_char, 31, [real(code, dp), real(iachar(c%branch), dp), merge(1._dp, 0._dp, c%thin), &
        c%x_r, c%y_r, c%background_v, c%density_m3, c%relative_speed_mps, c%debye_to_gradient, c%edge_field_v_m, &
        c%curvature, c%layer_height_m, c%layer_to_curvature, c%wall_v, c%minimum_v, c%edge_v, c%parallel_field_v_m, &
        c%ion_density_change, c%ion_flux_m2_s, c%source_flux_m2_s, c%escaping_flux_m2_s, c%electron_flux_m2_s, &
        c%cone_angle_deg, real(c%side, dp), c%solar_elevation_deg, c%magnetic_tilt_rad, c%ion_temperature_ev, &
        c%shadow_fraction, c%shadow_edge_v, c%shadow_wall_v, c%secondary_flux_m2_s])
  end subroutine

  subroutine send_boundary(b, send)
    type(field_line_boundary_conditions), intent(in) :: b
    procedure(sink) :: send
    call send('boundary'//c_null_char, 25, [real(iachar(b%branch), dp), merge(1._dp, 0._dp, b%gyro_escape_resolved), &
        b%cone_angle_deg, real(b%side, dp), b%x_r, b%y_r, b%solar_elevation_deg, &
        b%magnetic_tilt_rad, b%magnetic_tilt_deg, b%magnetic_normal_cosine, &
        b%phi_wall_v, b%phi_min_v, b%phi_edge_v, b%background_v, b%plane_field_v_m, &
        b%electron_inward_flux_total_m2_s, b%electron_edge_flux_total_m2_s, real(b%n_ion_streams, dp), &
        b%zenith_photo_flux_m2_s, b%local_photo_flux_m2_s, b%source_flux_m2_s, b%escaping_flux_m2_s, &
        b%geometric_escape_fraction, b%gyro_escape_fraction, b%net_current_a_m2])
    call send('electron_inward_energy_edges_ev'//c_null_char, size(b%electron_inward_energy_edges_ev), &
        b%electron_inward_energy_edges_ev)
    call send('electron_inward_flux_m2_s'//c_null_char, size(b%electron_inward_flux_m2_s), &
        b%electron_inward_flux_m2_s)
    if (b%n_ion_streams >= 1_i32) then
      associate (s => b%ion_streams(1))
        call send('ion_stream_1'//c_null_char, 7, [s%density_m3, s%parallel_speed_mps, s%normal_speed_mps, &
            s%tangential_speed_mps, s%entry_potential_v, s%flux_m2_s, s%temperature_ev])
      end associate
    end if
    if (b%n_ion_streams >= 2_i32) then
      associate (s => b%ion_streams(2))
        call send('ion_stream_2'//c_null_char, 7, [s%density_m3, s%parallel_speed_mps, s%normal_speed_mps, &
            s%tangential_speed_mps, s%entry_potential_v, s%flux_m2_s, s%temperature_ev])
      end associate
    end if
  end subroutine

  subroutine send_profile(p, send)
    type(field_line_profile), intent(in) :: p
    procedure(sink) :: send
    integer :: n
    n = size(p%height_m)
    call send('height_m'//c_null_char, n, p%height_m)
    call send('potential_v'//c_null_char, n, p%potential_v)
    call send('field_v_m'//c_null_char, n, p%field_v_m)
    call send('ion_density_m3'//c_null_char, n, p%ion_density_m3)
    call send('electron_density_m3'//c_null_char, n, p%electron_density_m3)
    call send('photo_density_m3'//c_null_char, n, p%photo_density_m3)
    if (.not. allocated(p%fan%height_m)) return
    associate (b => p%fan)
      n = size(b%height_m)
      call send('fan'//c_null_char, 2, [real(b%iterations, dp), b%gauss_error])
      call send('fan_height_m'//c_null_char, n, b%height_m)
      call send('fan_potential_v'//c_null_char, n, b%potential_v)
      call send('fan_field_v_m'//c_null_char, n, b%field_v_m)
      call send('fan_ion_density_m3'//c_null_char, n, b%ion_density_m3)
      call send('fan_electron_density_m3'//c_null_char, n, b%electron_density_m3)
      call send('fan_ion_velocity_mps'//c_null_char, n, b%ion_velocity_mps)
      call send('fan_tangent_log_density'//c_null_char, n, b%tangent_log_density)
    end associate
  end subroutine

  subroutine sm_field_line_contacts(error, params, n, x, bins, mode, profile, single, cone, side, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n, bins, mode, side
    real(c_double), intent(in) :: params(*), x(n)
    real(c_double), value :: cone
    logical(c_bool), value :: profile, single
    procedure(sink) :: send
    type(field_line_contact), allocatable :: points(:)
    type(field_line_profile), allocatable :: profiles(:)
    integer(i32), allocatable :: codes(:)
    integer(i32) :: status
    character(256) :: message
    integer :: i

    if (mode < 1 .or. mode > size(closures) .or. n <= 0 .or. (single .and. n /= 1)) then
      call finish(error, SHEATH_INVALID_ARGUMENT, 'Expected a transition and at least one contact.')
      return
    end if
    allocate (points(n), codes(n))
    if (profile) allocate (profiles(n))
    if (single) then
      if (profile) then
        call solve_field_line_contact(wind(params), x(1), points(1), status, message, bins, closures(mode), &
            profiles(1), cone_angle_deg=cone, side=int(side, i32))
      else
        call solve_field_line_contact(wind(params), x(1), points(1), status, message, bins, closures(mode), &
            cone_angle_deg=cone, side=int(side, i32))
      end if
      codes(1) = status
    else
      if (profile) then
        call solve_field_line_contacts(wind(params), x, points, codes, status, message, bins, closures(mode), &
            profiles, cone_angle_deg=cone, side=int(side, i32))
      else
        call solve_field_line_contacts(wind(params), x, points, codes, status, message, bins, closures(mode), &
            cone_angle_deg=cone, side=int(side, i32))
      end if
    end if
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    do i = 1, n
      call send_contact(points(i), codes(i), send)
      if (profile .and. codes(i) == SHEATH_OK) call send_profile(profiles(i), send)
    end do
  end subroutine

  subroutine sm_prepare_field_line(error, params, panels, bins, mode, partial, cone, send, owner) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: params(*)
    real(c_double), value :: cone
    integer(c_int), value :: panels, bins, mode
    logical(c_bool), value :: partial
    procedure(sink) :: send
    type(c_ptr), intent(out) :: owner
    type(field_line_history), pointer :: h
    integer(i32) :: status
    character(256) :: message
    integer :: i

    owner = c_null_ptr
    if (mode < 1 .or. mode > size(closures)) then
      call finish(error, SHEATH_INVALID_ARGUMENT, 'Unknown transition.')
      return
    end if
    allocate (h)
    call prepare_field_line(wind(params), panels, h, status, message, bins, logical(partial), closures(mode), &
        cone_angle_deg=cone)
    call finish(error, status, message)
    if (status /= SHEATH_OK) then
      deallocate (h)
      return
    end if
    owner = c_loc(h)
    call send('history'//c_null_char, 9, [real(h%missed_day, dp), real(h%missed_night, dp), &
        h%launched_column_m2, h%missing_source_bound_m2, h%cone_angle_deg, &
        real(h%minus_missed_day, dp), real(h%minus_missed_night, dp), &
        h%minus_launched_column_m2, h%minus_missing_source_bound_m2])
    do i = 1, size(h%code)
      call send_contact(h%contact(i), h%code(i), send)
    end do
    do i = 1, size(h%minus_code)
      call send_contact(h%minus_contact(i), h%minus_code(i), send)
    end do
  end subroutine

  subroutine sm_sample_field_line(error, owner, x, dy, n, coupled, side, has_y_min, y_min, send) bind(c)
    type(error_info), intent(out) :: error
    type(c_ptr), value :: owner
    real(c_double), value :: x, dy, y_min
    integer(c_int), value :: n, side
    logical(c_bool), value :: coupled, has_y_min
    procedure(sink) :: send
    type(field_line_history), pointer :: h
    type(field_line_slice) :: s
    integer(i32) :: status
    character(256) :: message
    if (.not. c_associated(owner)) then
      call finish(error, SHEATH_INVALID_ARGUMENT, 'Expected an initialized field-line history.')
      return
    end if
    call c_f_pointer(owner, h)
    if (logical(has_y_min)) then
      call sample_field_line(h, x, dy, n, s, status, message, logical(coupled), side=int(side, i32), y_min_r=y_min)
    else
      call sample_field_line(h, x, dy, n, s, status, message, logical(coupled), side=int(side, i32))
    end if
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('slice'//c_null_char, 10, [s%x_r, s%time_s, s%y0_r, s%dy_r, real(s%missed_day, dp), &
        real(s%missed_night, dp), s%launched_column_m2, s%missing_source_bound_m2, &
        s%cone_angle_deg, real(s%side, dp)])
    call send('y_r'//c_null_char, n, s%y_r)
    call send('ion_density_m3'//c_null_char, n, s%ion_density_m3)
    call send('opposite_density_m3'//c_null_char, n, s%opposite_density_m3)
    call send('electron_density_m3'//c_null_char, n, s%electron_density_m3)
    call send('background_v'//c_null_char, n, s%background_v)
    call send('mode_v'//c_null_char, n, s%mode_v)
    call send('photo_density_m3'//c_null_char, n, s%photo_density_m3)
    call send('parallel_flux_m2_s'//c_null_char, n, s%parallel_flux_m2_s)
  end subroutine

  subroutine sm_field_line_boundary(error, params, x, bins, mode, cone, side, with_gyro, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: params(*)
    real(c_double), value :: x, cone
    integer(c_int), value :: bins, mode, side
    logical(c_bool), value :: with_gyro
    procedure(sink) :: send
    type(field_line_boundary_conditions) :: b
    integer(i32) :: status
    character(256) :: message
    if (mode < 1 .or. mode > size(closures)) then
      call finish(error, SHEATH_INVALID_ARGUMENT, 'Unknown transition.')
      return
    end if
    call evaluate_field_line_boundary(wind(params), x, b, status, message, bins=bins, transition=closures(mode), &
        cone_angle_deg=cone, side=int(side, i32), with_gyro=logical(with_gyro))
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send_boundary(b, send)
  end subroutine

  subroutine sm_field_line_wake_boundary(error, params, cone, side, x, n, y_r, bg_v, mode_v, ne_m3, &
      cell_index, bins, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: params(*), y_r(n), bg_v(n), mode_v(n), ne_m3(n)
    real(c_double), value :: cone, x
    integer(c_int), value :: side, n, cell_index, bins
    procedure(sink) :: send
    type(field_line_slice) :: s
    type(field_line_boundary_conditions) :: b
    integer(i32) :: status
    character(256) :: message
    if (n <= 0) then
      call finish(error, SHEATH_INVALID_ARGUMENT, 'Expected a nonempty wake slice.')
      return
    end if
    s%cone_angle_deg = cone
    s%side = int(side, i32)
    s%x_r = x
    s%y_r = y_r
    s%background_v = bg_v
    s%mode_v = mode_v
    s%electron_density_m3 = ne_m3
    call evaluate_field_line_wake_boundary(wind(params), s, cell_index, b, status, message, bins=bins)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send_boundary(b, send)
  end subroutine

  subroutine sm_release_field_line(owner) bind(c)
    type(c_ptr), value :: owner
    type(field_line_history), pointer :: h
    if (.not. c_associated(owner)) return
    call c_f_pointer(owner, h)
    deallocate (h)
  end subroutine
  subroutine sm_wake_response(error, p, n, faces, ions, symmetric, kappa, cutoff, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n
    real(c_double), intent(in) :: p(*), faces(n + 1), ions(n)
    logical(c_bool), value :: symmetric
    real(c_double), value :: kappa, cutoff
    procedure(sink) :: send
    real(dp), allocatable :: phi(:), ne(:)
    integer(i32) :: status
    character(256) :: message
    allocate (phi(n), ne(n))
    call solve_wake_response(wind(p), faces, ions, logical(symmetric), kappa, cutoff, phi, ne, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('potential_v'//c_null_char, n, phi)
    call send('electron_density_m3'//c_null_char, n, ne)
  end subroutine

  subroutine sm_wake_ion_fans(error, p, x, n, y, tilt, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n
    real(c_double), intent(in) :: p(*), y(n)
    real(c_double), value :: x, tilt
    procedure(sink) :: send
    type(wake_ion_fan_result) :: fans
    integer(i32) :: status
    character(256) :: message
    call wake_ion_fans(wind(p), x, y, tilt, fans, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('plus_density_m3'//c_null_char, n, fans%plus_density_m3)
    call send('minus_density_m3'//c_null_char, n, fans%minus_density_m3)
    call send('plus_flux_m2_s'//c_null_char, n, fans%plus_flux_m2_s)
    call send('minus_flux_m2_s'//c_null_char, n, fans%minus_flux_m2_s)
  end subroutine

  subroutine sm_wake_continuity(error, speed, nx, nf, x, faces, density, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), value :: speed
    integer(c_int), value :: nx, nf
    real(c_double), intent(in) :: x(nx), faces(nf), density(nf - 1, nx)
    procedure(sink) :: send
    integer(i32) :: status
    character(256) :: message
    real(dp), allocatable :: flux(:, :)
    allocate (flux(nf, nx - 1))
    call wake_continuity_flux(speed, x, faces, density, flux, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('flux'//c_null_char, size(flux), flux)
  end subroutine

  subroutine sm_arrival_wake(error, p, x, n, faces, supplied, ions, nv, edges, order, weighted, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n, nv, order
    logical(c_bool), value :: supplied, weighted
    real(c_double), value :: x
    real(c_double), intent(in) :: p(*), faces(n + 1), ions(*), edges(*)
    procedure(sink) :: send
    type(arrival_wake_result) :: r
    real(dp), allocatable :: ion_density(:), velocity_edges(:)
    integer(i32) :: status
    character(256) :: message
    if (supplied) ion_density = ions(1:n)
    if (nv > 0) velocity_edges = edges(1:nv + 1)
    call solve_arrival_wake(wind(p), x, faces, r, status, message, ion_density, velocity_edges, order, logical(weighted))
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('potential_v'//c_null_char, n, r%potential_v)
    call send('ion_density_m3'//c_null_char, n, r%ion_density_m3)
    call send('electron_density_m3'//c_null_char, n, r%electron_density_m3)
    call send('inward_electron_m3'//c_null_char, n, r%inward_electron_m3)
    call send('reflected_electron_m3'//c_null_char, n, r%reflected_electron_m3)
    call send('opposite_electron_m3'//c_null_char, n, r%opposite_electron_m3)
    call send('electron_flux_m2_s'//c_null_char, n, r%electron_flux_m2_s)
    call send('electron_temperature_ev'//c_null_char, n, r%electron_temperature_ev)
    if (nv > 0) call send('electron_bins_m3'//c_null_char, n*nv, r%electron_bins_m3)
    call send('diagnostics'//c_null_char, 2, [real(r%iterations, dp), r%gauss_error])
  end subroutine

  subroutine sm_evolve_arrival(error, p, nx, x, n, faces, step, sub, order, weighted, finite_front, ratio, &
      supplied, density, velocity, allow_folds, passes, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: nx, n, sub, order, passes
    logical(c_bool), value :: weighted, finite_front, supplied, allow_folds
    real(c_double), value :: step, ratio
    real(c_double), intent(in) :: p(*), x(nx), faces(n + 1), density(*), velocity(*)
    procedure(sink) :: send
    type(arrival_evolution) :: r
    real(dp), allocatable :: front, initial_density(:), initial_velocity(:)
    integer(i32) :: status
    character(256) :: message
    if (finite_front) front = ratio
    if (supplied) then
      initial_density = density(1:n + 1)
      initial_velocity = velocity(1:n + 1)
    end if
    call evolve_arrival_wake(wind(p), x, faces, r, status, message, step, sub, order, logical(weighted), front, &
        initial_density, initial_velocity, logical(allow_folds), passes)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('potential_v'//c_null_char, n*nx, r%potential_v)
    call send('field_v_m'//c_null_char, (n + 1)*nx, r%field_v_m)
    call send('ion_source_m3'//c_null_char, n*nx, r%ion_source_m3)
    call send('ion_field_v_m'//c_null_char, (n + 1)*nx, r%ion_field_v_m)
    call send('plus_density_m3'//c_null_char, n*nx, r%plus_density_m3)
    call send('minus_density_m3'//c_null_char, n*nx, r%minus_density_m3)
    call send('plus_flux_m2_s'//c_null_char, n*nx, r%plus_flux_m2_s)
    call send('minus_flux_m2_s'//c_null_char, n*nx, r%minus_flux_m2_s)
    call send('electron_density_m3'//c_null_char, n*nx, r%electron_density_m3)
    call send('inward_electron_m3'//c_null_char, n*nx, r%inward_electron_m3)
    call send('electron_flux_m2_s'//c_null_char, n*nx, r%electron_flux_m2_s)
    call send('escaped_column_m2'//c_null_char, nx, r%escaped_column_m2)
    if (finite_front) then
      call send('front_y_r'//c_null_char, nx, r%front_y_r)
      call send('front_velocity_mps'//c_null_char, nx, r%front_velocity_mps)
    end if
    call send('diagnostics'//c_null_char, 6, [real(r%steps, dp), r%min_stretch, r%max_gauss_error, r%max_mass_error, &
        r%first_fold_x_r, r%max_inverted_fraction])
  end subroutine

  subroutine sm_trace_wake(error, p, nx, ny, x, grid, field, ns, nv, y, v, step, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: nx, ny, ns, nv
    real(c_double), value :: step
    real(c_double), intent(in) :: p(*), x(nx), grid(ny, nx), field(ny, nx), y(ns), v(nv)
    procedure(sink) :: send
    type(wake_trace_result) :: r
    integer(i32) :: status
    character(256) :: message
    real(dp), allocatable :: origin(:, :)
    call trace_wake_electrons(wind(p), x, grid, field, y, v, r, status, message, step)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    origin = real(r%origin, dp)
    call send('origin'//c_null_char, ns*nv, origin)
    call send('upstream_velocity_mps'//c_null_char, ns*nv, r%upstream_velocity_mps)
    call send('phase_density_s_m4'//c_null_char, ns*nv, r%phase_density_s_m4)
  end subroutine

  subroutine sm_wake_beam_modes(error, p, density, speed, temp, n, k, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n
    real(c_double), value :: density, speed, temp
    real(c_double), intent(in) :: p(*), k(n)
    procedure(sink) :: send
    type(wake_beam_modes) :: r
    integer(i32) :: status
    character(256) :: message
    call solve_wake_beam_modes(wind(p), density, speed, temp, k, r, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('wavelength_m'//c_null_char, n, r%wavelength_m)
    call send('frequency_rad_s'//c_null_char, n, r%frequency_rad_s)
    call send('growth_rate_per_s'//c_null_char, n, r%growth_rate_per_s)
    call send('residual'//c_null_char, n, r%residual)
  end subroutine

  subroutine sm_wake_beam_vlasov(error, p, density, speed, temp, k_val, end_t, seed, ny, nv, nw, nsnap, kinetic, send) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: p(*)
    real(c_double), value :: density, speed, temp, k_val, end_t, seed
    integer(c_int), value :: ny, nv, nw, nsnap
    logical(c_bool), value :: kinetic
    procedure(sink) :: send
    type(wake_beam_vlasov) :: r
    integer(i32) :: status
    character(256) :: message
    call solve_wake_beam_vlasov(wind(p), density, speed, temp, k_val, end_t, r, status, message, &
        seed_amplitude=seed, cells=ny, velocity_nodes=nv, wavelengths=nw, snapshots=nsnap, &
        kinetic_electrons=logical(kinetic))
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('scalars'//c_null_char, 6, [r%wavelength_m, r%box_length_m, r%fitted_growth_rate_per_s, &
        r%fitted_frequency_rad_s, r%max_potential_span_v, r%mass_error])
    call send('time_s'//c_null_char, size(r%time_s), r%time_s)
    call send('mode_amplitude_v'//c_null_char, size(r%mode_amplitude_v), r%mode_amplitude_v)
    call send('mode_phase_rad'//c_null_char, size(r%mode_phase_rad), r%mode_phase_rad)
    call send('potential_span_v'//c_null_char, size(r%potential_span_v), r%potential_span_v)
    call send('field_energy_j_m3'//c_null_char, size(r%field_energy_j_m3), r%field_energy_j_m3)
    call send('y_m'//c_null_char, size(r%y_m), r%y_m)
    call send('velocity_mps'//c_null_char, size(r%velocity_mps), r%velocity_mps)
    call send('final_potential_v'//c_null_char, size(r%final_potential_v), r%final_potential_v)
    call send('final_ion_density_m3'//c_null_char, size(r%final_ion_density_m3), r%final_ion_density_m3)
    call send('final_electron_density_m3'//c_null_char, size(r%final_electron_density_m3), r%final_electron_density_m3)
    call send('final_ion_vdf_s_m4'//c_null_char, size(r%final_ion_vdf_s_m4), r%final_ion_vdf_s_m4)
  end subroutine

  subroutine sm_kinetic_line(error, p, n, x, bins, opts, sonic, moving, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n, bins
    real(c_double), intent(in) :: p(*), x(n), opts(10)
    logical(c_bool), value :: sonic, moving
    procedure(sink) :: send
    type(kinetic_line_options) :: o
    type(kinetic_line_result) :: r
    integer(i32) :: status
    character(256) :: message
    o%half_bins = bins
    o%first_height_r = opts(1)
    o%max_height_step_r = opts(2)
    o%growth = opts(3)
    o%extent_r = opts(4)
    o%courant = opts(5)
    o%electron_limit_thermal = opts(6)
    o%ion_limit_cs = opts(7)
    o%ion_temperature_ev = opts(8)
    o%electron_kappa = opts(9)
    o%correction_scale = opts(10)
    o%sonic_estimate = sonic
    o%surface_frame_emission = moving
    call solve_kinetic_line(wind(p), x, r, status, message, o)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('time_s'//c_null_char, size(r%time_s), r%time_s)
    call send('y_r'//c_null_char, size(r%y_r), r%y_r)
    call send('potential_v'//c_null_char, size(r%potential_v), r%potential_v)
    call send('field_v_m'//c_null_char, size(r%field_v_m), r%field_v_m)
    call send('ion_density_m3'//c_null_char, size(r%ion_density_m3), r%ion_density_m3)
    call send('electron_density_m3'//c_null_char, size(r%electron_density_m3), r%electron_density_m3)
    call send('photo_density_m3'//c_null_char, size(r%photo_density_m3), r%photo_density_m3)
    call send('opposite_density_m3'//c_null_char, size(r%opposite_density_m3), r%opposite_density_m3)
    call send('ion_flux_m2_s'//c_null_char, size(r%ion_flux_m2_s), r%ion_flux_m2_s)
    call send('opposite_flux_m2_s'//c_null_char, size(r%opposite_flux_m2_s), r%opposite_flux_m2_s)
    call send('electron_temperature_ev'//c_null_char, size(r%electron_temperature_ev), r%electron_temperature_ev)
    call send('ion_temperature_ev'//c_null_char, size(r%ion_temperature_ev), r%ion_temperature_ev)
    call send('trapped_electron_m3'//c_null_char, size(r%trapped_electron_m3), r%trapped_electron_m3)
    call send('electron_velocity_mps'//c_null_char, size(r%electron_velocity_mps), r%electron_velocity_mps)
    call send('ion_velocity_mps'//c_null_char, size(r%ion_velocity_mps), r%ion_velocity_mps)
    call send('wind_bins_m3'//c_null_char, size(r%wind_bins_m3), r%wind_bins_m3)
    call send('photo_bins_m3'//c_null_char, size(r%photo_bins_m3), r%photo_bins_m3)
    call send('ion_bins_m3'//c_null_char, size(r%ion_bins_m3), r%ion_bins_m3)
    call send('diagnostics'//c_null_char, 8, [r%max_inventory_error, r%max_gauss_error, r%max_current_error, &
        r%max_outer_field, r%electron_overflow, r%ion_overflow, r%corrected_column, r%crossing_column])
    call send('present'//c_null_char, n, merge(1._dp, 0._dp, r%surface%present))
    call send('resolved'//c_null_char, n, merge(1._dp, 0._dp, r%surface%resolved))
    call send('surface_wall_potential_v'//c_null_char, n, r%surface%wall_potential_v)
    call send('surface_debye_to_gradient'//c_null_char, n, r%surface%debye_to_gradient)
    call send('surface_ion_flux_m2_s'//c_null_char, n, r%surface%ion_flux_m2_s)
    call send('surface_electron_flux_m2_s'//c_null_char, n, r%surface%electron_flux_m2_s)
    call send('surface_escaping_flux_m2_s'//c_null_char, n, r%surface%escaping_flux_m2_s)
    call send('surface_sonic_fraction'//c_null_char, n, r%surface%sonic_fraction)
  end subroutine
end module field_line_bindings
