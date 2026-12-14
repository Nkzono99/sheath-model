! SPDX-License-Identifier: MIT
! Private C ABI for sheath_model/modes.py.
module modes_bindings
  use, intrinsic :: iso_c_binding
  use sheath_model
  use steady_bindings, only: error_info, finish
  implicit none
  private

contains

  subroutine sm_planar_charge_mode(error, wavenumber, relative_permittivity, n, height, charge, &
      potential, field, exterior) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), value :: wavenumber, relative_permittivity
    integer(c_int), value :: n
    real(c_double), intent(in) :: height(n), charge(n)
    real(c_double), intent(out) :: potential(n), field(n), exterior(n)
    type(mode_field) :: result
    integer(i32) :: status
    character(256) :: message
    call planar_charge_mode(wavenumber, relative_permittivity, height, charge, result, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    potential = result%potential_v
    field = result%normal_field_v_m
    exterior = result%exterior_charge_c_m2
  end subroutine

  subroutine sm_spherical_charge_mode(error, radius, degree, relative_permittivity, n, height, charge, &
      potential, field, exterior) bind(c)
    type(error_info), intent(out) :: error
    real(c_double), value :: radius, relative_permittivity
    integer(c_int), value :: degree, n
    real(c_double), intent(in) :: height(n), charge(n)
    real(c_double), intent(out) :: potential(n), field(n), exterior(n)
    type(mode_field) :: result
    integer(i32) :: status
    character(256) :: message
    call spherical_charge_mode(radius, degree, relative_permittivity, height, charge, result, status, message)
    call finish(error, status, message)
    if (status /= SHEATH_OK) return
    potential = result%potential_v
    field = result%normal_field_v_m
    exterior = result%exterior_charge_c_m2
  end subroutine

end module modes_bindings
