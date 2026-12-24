! SPDX-License-Identifier: MIT
!> Photoelectrons with a power-law tail and a rough surface whose unlit part floats on its own field line.
!! The flux that overtakes the moving contact is checked against a direct quadrature, and the rough surface
!! against two smooth ones: the lit one with all the emission and the unlit one with none.
program test_rough_surface
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  real(dp), parameter :: kappa = 3.3_dp, e0 = 0.75_dp, x = -0.5_dp, share = 0.3_dp
  type(field_line_input) :: wind, tailed, rough, bright, dark
  type(field_line_contact) :: maxwell, power, mixed, lit, unlit
  integer(i32) :: status
  character(len=256) :: message
  real(dp) :: b, direct, u, h
  integer :: i

  wind = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp, 1.58822518786716e13_dp, e0)
  call solve_field_line_contact(wind, x, maxwell, status, message)
  if (status /= SHEATH_OK) error stop 'Maxwellian contact'
  tailed = wind
  tailed%photo_kappa = kappa
  call solve_field_line_contact(tailed, x, power, status, message)
  if (status /= SHEATH_OK) then
    print *, trim(message)
    error stop 'contact with a power-law tail'
  end if

  ! Flux of u (1 + (u + b)**2/(2 kappa))**(-kappa) over u > 0 against that of a surface at rest, kappa/(kappa - 1).
  ! The Maxwellian one is exp(-b**2/2) - b sqrt(pi/2) erfc(b/sqrt(2)).
  b = -wind%speed_mps*x/abs(power%y_r)/sqrt(qe*e0/me)
  h = 1.e-3_dp
  direct = 0
  do i = 1, 400000
    u = (i - 0.5_dp)*h
    direct = direct + h*u*(1 + (u + b)**2/(2*kappa))**(-kappa)
  end do
  direct = direct*(kappa - 1)/kappa
  if (abs(power%source_flux_m2_s/maxwell%source_flux_m2_s - &
      direct/(exp(-b*b/2) - b*sqrt(pi/2)*erfc(b/sqrt(2._dp)))) > 1.e-7_dp) error stop 'flux of the tail past the contact'
  if (power%source_flux_m2_s <= maxwell%source_flux_m2_s) error stop 'the tail overtakes the contact more easily'
  if (power%edge_v <= maxwell%edge_v) error stop 'edge with a power-law tail'
  if (abs(power%electron_flux_m2_s - power%escaping_flux_m2_s - power%ion_flux_m2_s) > 1.e-5_dp*power%ion_flux_m2_s) &
      error stop 'wall current with a power-law tail'

  tailed%photo_kappa = 1.5_dp
  call solve_field_line_contact(tailed, x, power, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'kappa without a finite energy flux'

  ! The same share of the surface is unlit at every zenith angle.
  wind%photo_temperature_ev = 2.2_dp
  rough = wind
  rough%shadow_zenith_deg = [0._dp]
  rough%shadow_fraction = [share]
  if (abs(rough%shadow(40._dp) - share) > 0 .or. wind%shadow(40._dp) /= 0) error stop 'constant shadow table'
  bright = wind
  bright%zenith_photo_flux_m2_s = wind%zenith_photo_flux_m2_s/(1 - share)
  dark = wind
  dark%zenith_photo_flux_m2_s = 0
  call solve_field_line_contact(rough, x, mixed, status, message)
  if (status /= SHEATH_OK) then
    print *, trim(message)
    error stop 'rough contact'
  end if
  call solve_field_line_contact(bright, x, lit, status, message)
  if (status /= SHEATH_OK) error stop 'lit contact'
  call solve_field_line_contact(dark, x, unlit, status, message)
  if (status /= SHEATH_OK) error stop 'unlit contact'
  ! Each part balances its own wall current, and the unlit one has gone negative without emission.
  if (abs(lit%electron_flux_m2_s - lit%escaping_flux_m2_s - lit%ion_flux_m2_s) > 1.e-5_dp*lit%ion_flux_m2_s) &
      error stop 'wall current of the lit part'
  if (abs(unlit%electron_flux_m2_s - unlit%ion_flux_m2_s) > 1.e-5_dp*unlit%ion_flux_m2_s .or. &
      unlit%escaping_flux_m2_s /= 0) error stop 'wall current of the unlit part'
  if (unlit%wall_v >= lit%wall_v - 1 .or. unlit%edge_v <= lit%edge_v) error stop 'unlit part'
  if (abs(mixed%shadow_fraction - share) > 0 .or. abs(mixed%shadow_edge_v - unlit%edge_v) > 1.e-12_dp .or. &
      abs(mixed%shadow_wall_v - unlit%wall_v) > 1.e-12_dp) error stop 'record of the unlit part'
  if (abs(mixed%edge_v - (1 - share)*lit%edge_v - share*unlit%edge_v) > 1.e-12_dp) error stop 'edge of the rough contact'
  if (abs(mixed%wall_v - lit%wall_v) > 1.e-12_dp .or. mixed%branch /= lit%branch) error stop 'lit part of the rough contact'
  if (abs(mixed%escaping_flux_m2_s - (1 - share)*lit%escaping_flux_m2_s) > 1.e-9_dp*lit%escaping_flux_m2_s) &
      error stop 'escaping flux of the rough contact'
  if (abs(mixed%source_flux_m2_s - maxwell_source(wind)) > 1.e-12_dp*mixed%source_flux_m2_s) &
      error stop 'the roughness does not change the emission of the surface'

  ! Upstream, the modes of the rough surface are those of the two smooth ones in their shares.
  block
    type(field_line_history) :: h_mixed, h_lit, h_unlit
    type(field_line_slice) :: s_mixed, s_lit, s_unlit
    real(dp) :: at(2)
    integer :: k
    call prepare_field_line(rough, 8, h_mixed, status, message, bins=16, transition='poisson')
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'rough history'
    end if
    call prepare_field_line(bright, 8, h_lit, status, message, bins=16, transition='poisson')
    if (status /= SHEATH_OK) error stop 'lit history'
    call prepare_field_line(dark, 8, h_unlit, status, message, bins=16, transition='poisson')
    if (status /= SHEATH_OK) error stop 'unlit history'
    if (count(h_mixed%contact%shadow_fraction > 0) < 3) error stop 'rough contacts of the history'
    at = [-0.3_dp, 0.6_dp]
    do k = 1, 2
      call sample_field_line(h_mixed, at(k), 0.05_dp, 80, s_mixed, status, message)
      if (status /= SHEATH_OK) error stop 'rough slice'
      call sample_field_line(h_lit, at(k), 0.05_dp, 80, s_lit, status, message)
      if (status /= SHEATH_OK) error stop 'lit slice'
      call sample_field_line(h_unlit, at(k), 0.05_dp, 80, s_unlit, status, message)
      if (status /= SHEATH_OK) error stop 'unlit slice'
      if (maxval(abs(s_lit%mode_v - s_unlit%mode_v)) < 0.1_dp) error stop 'the two surfaces differ upstream'
      if (maxval(abs(s_mixed%mode_v - (1 - share)*s_lit%mode_v - share*s_unlit%mode_v)) > 1.e-9_dp) &
          error stop 'modes of the rough surface upstream'
      if (maxval(abs(s_mixed%photo_density_m3 - (1 - share)*s_lit%photo_density_m3)) > &
          1.e-9_dp*maxval(s_lit%photo_density_m3)) error stop 'photoelectrons of the rough surface upstream'
    end do
  end block

  rough%shadow_fraction = [1._dp]
  call solve_field_line_contact(rough, x, mixed, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'fully unlit surface'
  rough%shadow_zenith_deg = [40._dp, 30._dp]
  rough%shadow_fraction = [0.1_dp, 0.2_dp]
  call solve_field_line_contact(rough, x, mixed, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'decreasing zenith angles'
  rough%shadow_zenith_deg = [30._dp, 60._dp]
  if (abs(rough%shadow(45._dp) - 0.15_dp) > 1.e-15_dp .or. rough%shadow(10._dp) /= 0.1_dp .or. &
      rough%shadow(80._dp) /= 0.2_dp) error stop 'shadow table between and outside its entries'

contains

  !> The photo flux that overtakes the contact over a smooth surface.
  real(dp) function maxwell_source(input) result(flux)
    type(field_line_input), intent(in) :: input
    type(field_line_contact) :: smooth
    integer(i32) :: code
    character(len=256) :: text
    call solve_field_line_contact(input, x, smooth, code, text)
    if (code /= SHEATH_OK) error stop 'smooth contact'
    flux = smooth%source_flux_m2_s
  end function
end program test_rough_surface
