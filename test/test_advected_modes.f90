! SPDX-License-Identifier: MIT
program test_advected_modes
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_is_nan
  use sheath_model_constants, only: dp, i32, qe, pi
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_field_line, only: field_line_input
  use sheath_model_advected_modes
  implicit none
  type(field_line_input) :: w
  type(field_line_contact) :: p, q, left, right
  type(field_line_history) :: history
  type(field_line_slice) :: col, reference
  integer(i32) :: status
  integer, parameter :: panels = 12
  integer :: i, j
  character(256) :: message
  real(dp) :: m, cs, s, z, sigma, fraction, v, x, cut, surplus, scale, column
  real(dp), parameter :: samples(*) = [-1._dp, -.45_dp, 0._dp, .3_dp, 1._dp, 1.05_dp, 4._dp]
  w = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp, 1.58822518786716e13_dp)
  cs = sqrt(qe*w%electron_temperature_ev/w%ion_mass_kg)
  m = w%speed_mps/cs
  call contact(-.5_dp, p)
  if (p%branch /= 'A' .or. p%minimum_v >= min(p%edge_v, p%wall_v)) error stop 'daytime potential minimum'
  if (abs(p%wall_v + 4.45132_dp) > 1.e-4_dp .or. abs(p%edge_v + 4.33723_dp) > 1.e-4_dp) error stop 'daytime layer'
  if (p%parallel_field_v_m <= 0 .or. p%escaping_flux_m2_s >= p%source_flux_m2_s) error stop 'emission barrier'
  ! Independently integrate the surface-rest source in parallel velocity.
  s = sqrt(.75_dp)
  sigma = sqrt(qe*w%photo_temperature_ev/w%electron_mass_kg)
  cut = .5_dp*w%speed_mps/(s*sigma)
  fraction = 0
  do j = 1, 20000
    v = (j - .5_dp)*.0005_dp
    fraction = fraction + v*exp(-.5_dp*(v + cut)**2)*.0005_dp
  end do
  if (abs(p%source_flux_m2_s/(.5_dp*s*w%zenith_photo_flux_m2_s) - fraction) > 2.e-8_dp) error stop 'launch spectrum'
  call solve_field_line_contact(w, -.5_dp, q, status, message)
  if (status /= SHEATH_OK) error stop message
  if (q%branch /= 'A' .or. q%transition /= 'curvature') error stop 'mobile valley'
  if (abs(q%wall_v + 4.45174_dp) > 1.e-4_dp .or. abs(q%edge_v + 4.31978_dp) > 1.e-4_dp) error stop 'mobile A action'
  do i = 1, 3
    select case (i)
    case (1)
      x = -1/m
    case (2)
      x = -1/sqrt(1 + m*m)
    case (3)
      x = 0
    end select
    call contact(x - 1.e-8_dp, left)
    call contact(x + 1.e-8_dp, right)
    if (abs(right%wall_v - left%wall_v) > 1.e-4_dp .or. abs(right%edge_v - left%edge_v) > 1.e-4_dp) error stop 'matching jump'
    if (abs(right%ion_flux_m2_s/left%ion_flux_m2_s - 1) > 1.e-6_dp) error stop 'ion flux jump'
  end do
  call contact(0._dp, p)
  if (p%branch /= 'C' .or. p%wall_v /= p%minimum_v .or. p%source_flux_m2_s /= 0 .or. p%escaping_flux_m2_s /= 0) error stop 'dark C'
  if (abs(p%wall_v + 47.08973_dp) > 1.e-4_dp .or. abs(p%background_v + 12) > 1.e-12_dp) error stop 'terminator'
  call contact(.2_dp, q)
  if (q%escaping_flux_m2_s /= 0 .or. abs((q%wall_v - p%wall_v) - (q%background_v - p%background_v)) > 1.e-8_dp) &
      error stop 'absorbing branch'
  call solve_field_line_contact(w, .9_dp, p, status, message)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. p%thin .or. .not. ieee_is_nan(p%wall_v)) error stop 'depleted contact'
  call solve_field_line_contact(w, 1._dp, p, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'no contact on open field'

  call prepare_field_line(w, panels, history, status, message, 16)
  if (status == SHEATH_OK) error stop 'partial history requires opt-in'
  call sample_field_line(history, 0._dp, .01_dp, 300, col, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'unprepared spectrum'
  call prepare_field_line(w, panels, history, status, message, 16, .true.)
  if (status /= SHEATH_OK) error stop message
  if (history%missed_day < 1 .or. history%missed_night < 1) error stop 'missing arcs unreported'
  if (any(history%contact%resolved .neqv. (history%code == 0))) error stop 'contact statuses'
  if (history%launched_column_m2 <= 0 .or. history%missing_source_bound_m2 < 0) error stop 'invalid source inventory'
  ! Independently integrate escaping flux per moving intersection
  ! over the angular panels, then integrate the transported tracer.
  scale = w%density_m3*w%radius_m
  column = 0
  do i = 1, panels
    if (.not. history%contact(i)%resolved) cycle
    z = pi/(2*panels)
    column = column + history%contact(i)%escaping_flux_m2_s*(cos((i - 1)*z) - cos(i*z))/sin((i - .5_dp)*z)
  end do
  column = column*w%radius_m/w%speed_mps
  if (abs(column - history%launched_column_m2) > 1.e-12_dp*scale) error stop 'source geometry'
  do i = 1, size(samples)
    x = samples(i)
    call sample_field_line(history, x, .025_dp, 4800, col, status, message)
    if (status /= SHEATH_OK) error stop message
    if (.not. all(ieee_is_finite(col%background_v + col%mode_v))) error stop 'unresolved field'
    if (any(col%photo_density_m3 < 0) .or. minval(col%ion_density_m3 - col%opposite_density_m3) < 0) &
        error stop 'negative population'
    if (x <= 1 .and. any(col%opposite_density_m3 /= 0)) error stop 'blocked counterstream'
    if (x >= 0 .and. col%launched_column_m2 /= history%launched_column_m2) error stop 'spurious dark injection'
    surplus = sum(col%photo_density_m3)*col%dy_r*w%radius_m - col%launched_column_m2
    if (abs(surplus) > 1.e-9_dp*scale) error stop 'retarded tracer flux'
    if (x == -1 .and. any(col%mode_v /= 0)) error stop 'signal before launch'
    if (x > 0 .and. maxval(col%photo_density_m3) <= 0) error stop 'lost earlier photoelectrons'
    if (x == 0) reference = col
  end do
  ! Both analytic continuations have the expected axis limit.
  call sample_field_line(history, 4._dp, .0005_dp, 4000, col, status, message)
  if (status /= SHEATH_OK) error stop message
  z = exp(-1 - m/sqrt(15._dp))
  if (abs(col%ion_density_m3(1)/(2*z*w%density_m3) - 1) > 2.e-6_dp) error stop 'axis density'
  if (abs(col%opposite_density_m3(1)/(z*w%density_m3) - 1) > .002_dp) error stop 'opposite ray'
  call sample_field_line(history, 0._dp, .025_dp, 4800, col, status, message)
  if (status /= SHEATH_OK) error stop message
  if (any(col%mode_v /= reference%mode_v) .or. any(col%photo_density_m3 /= reference%photo_density_m3)) &
      error stop 'sampling order dependence'
  call sample_field_line(history, 4._dp, .01_dp, 10, col, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'truncated fan'
  w%zenith_photo_flux_m2_s = 0
  call prepare_field_line(w, 4, history, status, message, allow_partial=.true., transition='frozen')
  if (status /= SHEATH_OK) error stop message
  call sample_field_line(history, 2._dp, .02_dp, 160, col, status, message)
  if (status /= SHEATH_OK) error stop message
  if (any(col%photo_density_m3 /= 0) .or. col%launched_column_m2 /= 0) error stop 'reflected wind tagged as emission'
contains
  subroutine contact(t, a)
    real(dp), intent(in) :: t
    type(field_line_contact), intent(out) :: a
    call solve_field_line_contact(w, t, a, status, message, transition='frozen')
    if (status /= SHEATH_OK) error stop message
    if (.not. a%resolved .or. .not. a%thin) error stop 'missing thin layer'
    if (.not. (abs(a%electron_flux_m2_s - a%ion_flux_m2_s - a%escaping_flux_m2_s) < 1.e-6_dp*a%electron_flux_m2_s)) &
        error stop 'wall current'
  end subroutine
end program test_advected_modes
