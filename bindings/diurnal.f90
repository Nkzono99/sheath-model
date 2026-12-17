! SPDX-License-Identifier: MIT
! Private C ABI for sheath_model/diurnal.py.
module diurnal_bindings
  use, intrinsic :: iso_c_binding
  use sheath_model
  use steady_bindings, only: error_info, finish, sink
  implicit none
  private

contains

  subroutine sm_diurnal(error, params, count, angles, hours, latitude, declination, profile, send) bind(c)
    type(error_info), intent(out) :: error
    integer(c_int), value :: count
    real(c_double), intent(in) :: params(20), angles(count)
    logical(c_bool), value :: hours, profile
    real(c_double), value :: latitude, declination
    procedure(sink) :: send
    type(diurnal_input) :: wind
    type(diurnal_sheath), allocatable :: results(:)
    integer(i32) :: status
    character(256) :: message
    integer :: i, n

    wind = diurnal_input(params(1), params(2), params(3), params(4), params(5), params(6), params(7), &
        params(8), params(9), params(10), rarefaction_secondaries(params(11), params(12), params(13)), params(14), &
        crossflow_secondaries(params(15), params(16), params(17), params(18)), &
        params(19) /= 0.0_dp, params(20) /= 0.0_dp)
    allocate (results(count))
    if (hours) then
      call solve_diurnal_cycle(wind, angles, results, status, message, latitude, declination, logical(profile))
    else
      call solve_diurnal_sheath(wind, angles(1), results(1), status, message, logical(profile))
    end if
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    do i = 1, count
      associate (s => results(i))
        call send('case'//c_null_char, 1, [real(i - 1, dp)])
        call send('point'//c_null_char, 11, [s%solar_elevation_deg, s%ion_speed_mps, s%photo_flux_m2_s, &
            s%nominal_mach, s%crossflow_weight, merge(1.0_dp, 0.0_dp, s%model == 'crossflow'), &
            real(iachar(s%branch), dp), real(s%rarefaction_status, dp), real(s%crossflow_status, dp), &
            real(s%exterior_status, dp), merge(1.0_dp, 0.0_dp, s%linear_exterior)])
        if (s%rarefaction_status == SHEATH_OK) call boundary('rarefaction', s%rarefaction)
        if (s%crossflow_status == SHEATH_OK) call boundary('crossflow', s%crossflow)
        call boundary('estimate', s%estimate)
        if (.not. profile) cycle
        n = size(s%profile%height_m)
        call send('height_m'//c_null_char, n, s%profile%height_m)
        call send('potential_v'//c_null_char, n, s%profile%potential_v)
        call send('electric_field_v_m'//c_null_char, n, s%profile%electric_field_v_m)
        call send('electron_density_m3'//c_null_char, n, s%profile%electron_density_m3)
        call send('ion_density_m3'//c_null_char, n, s%profile%ion_density_m3)
        if (s%exterior_status /= SHEATH_OK) cycle
        n = size(s%exterior_speed_mps)
        call send('speed_mps'//c_null_char, n, s%exterior_speed_mps)
        call send('exterior_v'//c_null_char, n, s%exterior_potential_v)
        call send('density_m3'//c_null_char, n, s%exterior_density_m3)
      end associate
    end do

  contains

    subroutine boundary(name, b)
      character(*), intent(in) :: name
      type(diurnal_boundary), intent(in) :: b
      call send(name//c_null_char, 9, [b%wall_potential_v, b%edge_potential_v, b%minimum_potential_v, &
          b%wall_field_v_m, b%ion_flux_m2_s, b%electron_flux_m2_s, b%emitted_flux_m2_s, b%escaping_flux_m2_s, &
          b%net_current_a_m2()])
    end subroutine boundary
  end subroutine sm_diurnal
end module diurnal_bindings
