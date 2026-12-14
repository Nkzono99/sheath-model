! SPDX-License-Identifier: MIT
program test_sonic_transition
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_is_nan
  use sheath_model_constants, only: dp, i32, qe, eps0, pi
  use sheath_model_status, only: SHEATH_OK, SHEATH_NO_PHYSICAL_SOLUTION, SHEATH_INVALID_ARGUMENT
  use sheath_model, only: field_line_input, field_line_contact, field_line_profile, field_line_history, field_line_fan, &
      solve_field_line_contact, solve_field_line_contacts, prepare_field_line
  use sheath_model_field_line_fan, only: solve_fan
  implicit none
  type(field_line_input) :: w
  type(field_line_contact) :: p, q
  type(field_line_profile) :: sol
  type(field_line_history) :: history
  type(field_line_fan) :: fine
  integer(i32) :: status
  integer :: i
  character(256) :: message
  real(dp) :: cs, m, x, flux, work, rho, e0
  real(dp), allocatable :: t(:), d(:)
  w = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp, 1.58822518786716e13_dp)
  cs = sqrt(qe*w%electron_temperature_ev/w%ion_mass_kg)
  m = w%speed_mps/cs
  call check_contact(0._dp, 'curvature', p)
  if (abs(p%relative_speed_mps/cs - 1) > 1.e-12_dp .or. p%source_flux_m2_s /= 0) error stop 'sonic night'
  if (abs(p%wall_v + 47.089728_dp) > 1.e-4_dp .or. abs(p%parallel_field_v_m + .967796_dp) > 1.e-5_dp) &
      error stop 'terminator wall'
  if (abs(p%edge_field_v_m + .02528645_dp) > 1.e-7_dp .or. abs(p%layer_height_m - 167.62_dp) > .1_dp) &
      error stop 'terminator edge'
  if (allocated(sol%fan%field_v_m)) error stop 'unexpected fan response'
  call check_contact(-.5_dp, 'curvature', p)
  if (p%branch /= 'A' .or. p%minimum_v >= min(p%wall_v, p%edge_v)) error stop 'day valley'
  call check_contact(-sin(82._dp*pi/180), 'curvature', p)
  if (p%branch /= 'C' .or. abs(p%wall_v + .505057_dp) > 2.e-4_dp) error stop 'drifting wind'
  call solve_field_line_contact(w, -sin(88._dp*pi/180), q, status, message)
  if (status == SHEATH_OK .or. q%resolved) error stop 'unresolvable return current'
  do i = 1, 3
    select case (i)
    case (1)
      x = -1/m
    case (2)
      x = -1/sqrt(1 + m*m)
    case (3)
      x = 0
    end select
    call check_contact(x - 1.e-8_dp, 'curvature', p)
    call check_contact(x + 1.e-8_dp, 'curvature', q)
    if (max(abs(p%wall_v - q%wall_v), abs(p%edge_v - q%edge_v)) > 1.e-4_dp) error stop 'potential discontinuity'
    if (max(abs(p%parallel_field_v_m - q%parallel_field_v_m), abs(p%edge_field_v_m - q%edge_field_v_m)) > 1.e-5_dp) &
        error stop 'field discontinuity'
    if (abs(p%ion_flux_m2_s/q%ion_flux_m2_s - 1) > 1.e-6_dp) error stop 'ion supply discontinuity'
  end do
  ! Both A/C crossings have a narrow region where the lowest
  ! velocity orders disagree on height even at almost equal voltage.
  call check_contact(-sin(14.1400898_dp*pi/180), 'curvature', p)
  call check_contact(-sin(14.1400904_dp*pi/180), 'curvature', q)
  call check_crossing(p, q)
  call check_contact(-sin(65.741168_dp*pi/180), 'curvature', p)
  call check_contact(-sin(65.741172_dp*pi/180), 'curvature', q)
  call check_crossing(q, p)
  call check_contact(0._dp, 'fan', p)
  call solve_fan(w, 0._dp, fine, status, message, cells=2048)
  if (status /= SHEATH_OK) error stop message
  if (abs(fine%field_v_m(0)/p%edge_field_v_m - 1) > 1.e-4_dp) error stop 'mesh dependence'
  if (abs(p%edge_field_v_m + .01773755_dp) > 1.e-6_dp) error stop 'fan field'
  associate (b => sol%fan)
    if (b%potential_v(0) /= p%background_v .or. b%field_v_m(0) /= p%edge_field_v_m) error stop 'fan match'
    if (b%gauss_error > 1.e-10_dp .or. any(b%field_v_m > 0)) error stop 'fan monotonicity'
    t = b%tangent_log_density
    d = t - b%potential_v/w%electron_temperature_ev
    if (minval(d) < -1.e-10_dp) error stop 'accelerating response'
    if (maxval(abs(b%ion_density_m3*(1 + t - b%ion_velocity_mps/cs)/(w%density_m3*exp(t)) - 1)) > 1.e-12_dp) &
        error stop 'ray flux'
    if (maxval(abs(exp(b%potential_v/w%electron_temperature_ev) - b%electron_density_m3/w%density_m3)) > 1.e-12_dp) &
        error stop 'Boltzmann response'
    flux = 0
    do i = 1, ubound(b%height_m, 1)
      rho = sum(b%ion_density_m3(i - 1:i) - b%electron_density_m3(i - 1:i))*qe/(2*eps0)
      flux = flux + rho*(b%height_m(i) - b%height_m(i - 1))
      if (abs(flux + b%field_v_m(0) - b%field_v_m(i)) > 1.e-9_dp) error stop 'fan Gauss integral'
    end do
  end associate
  call check_contact(-.5_dp, 'fan', p)
  if (size(sol%fan%height_m) /= 1 .or. p%edge_field_v_m /= 0) error stop 'uniform exterior'
  call solve_field_line_contact(w, -1/sqrt(1 + m*m), q, status, message, transition='fan', profile=sol)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. allocated(sol%height_m) .or. q%resolved) error stop 'no fan at tangency'
  call solve_field_line_contact(w, .5_dp, q, status, message, transition='curvature', profile=sol)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. q%thin .or. q%layer_to_curvature <= 1 .or. .not. ieee_is_nan(q%wall_v)) &
      error stop 'no scale separation'
  call solve_field_line_contact(w, 0._dp, p, status, message, transition='other')
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'unknown transition'
  block
    real(dp), parameter :: positions(*) = [0._dp, -.5_dp, .5_dp, 0._dp]
    type(field_line_contact) :: batch(4)
    type(field_line_profile) :: profiles(4)
    integer(i32) :: codes(4)
    call solve_field_line_contacts(w, positions, batch, codes, status, message, profiles=profiles)
    if (status /= SHEATH_OK) error stop message
    if (any(codes /= [SHEATH_OK, SHEATH_OK, SHEATH_NO_PHYSICAL_SOLUTION, SHEATH_OK])) error stop 'mixed status'
    if (.not. ieee_is_nan(batch(3)%wall_v) .or. allocated(profiles(3)%height_m)) error stop 'unresolved profile'
    if (batch(2)%branch /= 'A' .or. batch(1)%wall_v /= batch(4)%wall_v) error stop 'batch order'
    if (any(profiles(1)%potential_v /= profiles(4)%potential_v)) error stop 'duplicate position'
    call solve_field_line_contacts(w, positions, batch, codes(:3), status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'shape check'
    call solve_field_line_contacts(w, positions, batch, codes, status, message, bins=0)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'bin count'
  end block
  call prepare_field_line(w, 6, history, status, message, allow_partial=.true., transition='curvature')
  if (status /= SHEATH_OK) error stop message
  do i = 7, 12
    associate (a => history%contact(i))
      if (.not. a%resolved) cycle
      call check_contact(a%x_r, 'curvature', p)
      if (max(abs(a%layer_height_m/p%layer_height_m - 1), abs(a%parallel_field_v_m/p%parallel_field_v_m - 1), &
          abs(a%wall_v/p%wall_v - 1)) > 1.e-8_dp) error stop 'dark history'
    end associate
  end do
contains
  subroutine check_crossing(monotone, valley)
    type(field_line_contact), intent(in) :: monotone, valley
    if (monotone%branch /= 'C' .or. valley%branch /= 'A') error stop 'A/C branch order'
    if (abs(valley%wall_v - monotone%wall_v) > 1.e-5_dp) error stop 'A/C wall voltage'
    if (abs(valley%edge_v - monotone%edge_v) > 1.e-5_dp) error stop 'A/C edge voltage'
    if (monotone%parallel_field_v_m >= 0 .or. valley%parallel_field_v_m <= 0) error stop 'A/C field sign'
  end subroutine
  subroutine check_contact(at, closure, point)
    real(dp), intent(in) :: at
    character(*), intent(in) :: closure
    type(field_line_contact), intent(out) :: point
    real(dp), allocatable :: charge(:)
    integer :: j, n
    call solve_field_line_contact(w, at, point, status, message, transition=closure, profile=sol)
    if (status /= SHEATH_OK) error stop message
    if (.not. point%resolved .or. point%transition /= closure .or. .not. point%thin) error stop 'contact status'
    if (abs((point%electron_flux_m2_s - point%escaping_flux_m2_s)/point%ion_flux_m2_s - 1) > 1.e-6_dp) error stop 'current'
    n = size(sol%height_m)
    if (mod(n, 2) /= 1 .or. n < 3 .or. any(sol%height_m(2:) <= sol%height_m(:n - 1))) error stop 'grid'
    if (.not. all(ieee_is_finite(sol%field_v_m + sol%potential_v))) error stop 'profile'
    if (minval(sol%ion_density_m3) <= 0 .or. any(sol%electron_density_m3 < sol%photo_density_m3)) error stop 'population'
    if (maxval(abs((point%density_m3/sol%ion_density_m3)**2 - 1 - 2*qe*(point%edge_v - sol%potential_v)/ &
        (w%ion_mass_kg*point%relative_speed_mps**2))) > 1.e-11_dp) error stop 'ion energy'
    charge = qe*(sol%ion_density_m3 - sol%electron_density_m3)/eps0
    work = sol%potential_v(1)
    e0 = sol%field_v_m(1)
    do j = 1, n - 2, 2
      work = work - integral(sol%height_m(j:j + 2), sol%field_v_m(j:j + 2))
      e0 = e0 + integral(sol%height_m(j:j + 2), charge(j:j + 2))
      if (abs(work - sol%potential_v(j + 2)) > 5.e-5_dp) error stop 'potential integral'
      if (abs(e0 - sol%field_v_m(j + 2)) > 5.e-6_dp) error stop 'Gauss integral'
    end do
  end subroutine
  pure real(dp) function integral(z, f)
    real(dp), intent(in) :: z(3), f(3)
    real(dp) :: h, a
    h = z(3) - z(1)
    a = (z(2) - z(1))/h
    integral = h/6*((3 - 1/a)*f(1) + f(2)/(a*(1 - a)) + (3 - 1/(1 - a))*f(3))
  end function
end program test_sonic_transition
