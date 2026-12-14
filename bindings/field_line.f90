! SPDX-License-Identifier: MIT
! Private C ABI for sheath_model/field_line.py.
module field_line_bindings
  use, intrinsic :: iso_c_binding
  use sheath_model
  use steady_bindings, only: error_info, finish, sink
  implicit none
  private
  character(9), parameter :: closures(3) = [character(9) :: 'curvature', 'fan', 'frozen']

contains

  function wind(p)
    real(c_double), intent(in) :: p(8)
    type(field_line_input) :: wind
    wind = field_line_input(p(1), p(2), p(3), p(4), p(5), p(6), p(7), p(8))
  end function

  subroutine send_contact(c, code, send)
    type(field_line_contact), intent(in) :: c
    integer(i32), intent(in) :: code
    procedure(sink) :: send
    call send('case'//c_null_char, 1, [c%x_r])
    call send('point'//c_null_char, 22, [real(code, dp), real(iachar(c%branch), dp), merge(1._dp, 0._dp, c%thin), &
        c%x_r, c%y_r, c%background_v, c%density_m3, c%relative_speed_mps, c%debye_to_gradient, c%edge_field_v_m, &
        c%curvature, c%layer_height_m, c%layer_to_curvature, c%wall_v, c%minimum_v, c%edge_v, c%parallel_field_v_m, &
        c%ion_density_change, c%ion_flux_m2_s, c%source_flux_m2_s, c%escaping_flux_m2_s, c%electron_flux_m2_s])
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

  subroutine sm_field_line_contacts(error, params, n, x, bins, mode, profile, single, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: n, bins, mode
    real(c_double), intent(in) :: params(8), x(n)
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
        call solve_field_line_contact(wind(params), x(1), points(1), status, message, bins, closures(mode), profiles(1))
      else
        call solve_field_line_contact(wind(params), x(1), points(1), status, message, bins, closures(mode))
      end if
      codes(1) = status
    else
      call solve_field_line_contacts(wind(params), x, points, codes, status, message, bins, closures(mode), profiles)
    end if
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    do i = 1, n
      call send_contact(points(i), codes(i), send)
      if (profile .and. codes(i) == SHEATH_OK) call send_profile(profiles(i), send)
    end do
  end subroutine

  subroutine sm_prepare_field_line(error, params, panels, bins, mode, partial, send, owner) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), intent(in) :: params(8)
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
    call prepare_field_line(wind(params), panels, h, status, message, bins, logical(partial), closures(mode))
    call finish(error, status, message)
    if (status /= SHEATH_OK) then
      deallocate (h)
      return
    end if
    owner = c_loc(h)
    call send('history'//c_null_char, 4, [real(h%missed_day, dp), real(h%missed_night, dp), &
        h%launched_column_m2, h%missing_source_bound_m2])
    do i = 1, size(h%code)
      call send_contact(h%contact(i), h%code(i), send)
    end do
  end subroutine

  subroutine sm_sample_field_line(error, owner, x, dy, n, send) bind(c)
    type(error_info), intent(out) :: error
    type(c_ptr), value :: owner
    real(c_double), value :: x, dy
    integer(c_int), value :: n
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
    call sample_field_line(h, x, dy, n, s, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    call send('slice'//c_null_char, 8, [s%x_r, s%time_s, s%y0_r, s%dy_r, real(s%missed_day, dp), &
        real(s%missed_night, dp), s%launched_column_m2, s%missing_source_bound_m2])
    call send('y_r'//c_null_char, n, s%y_r)
    call send('ion_density_m3'//c_null_char, n, s%ion_density_m3)
    call send('opposite_density_m3'//c_null_char, n, s%opposite_density_m3)
    call send('electron_density_m3'//c_null_char, n, s%electron_density_m3)
    call send('background_v'//c_null_char, n, s%background_v)
    call send('mode_v'//c_null_char, n, s%mode_v)
    call send('photo_density_m3'//c_null_char, n, s%photo_density_m3)
    call send('parallel_flux_m2_s'//c_null_char, n, s%parallel_flux_m2_s)
  end subroutine

  subroutine sm_release_field_line(owner) bind(c)
    type(c_ptr), value :: owner
    type(field_line_history), pointer :: h
    if (.not. c_associated(owner)) return
    call c_f_pointer(owner, h)
    deallocate (h)
  end subroutine
end module field_line_bindings
