! SPDX-License-Identifier: MIT
program test_polytropic_field_line
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model
  use sheath_model_constants, only: qe, pi
  use sheath_model_field_line, only: polytropic_sound_speed_ratio, polytropic_riemann_invariant, &
      polytropic_fan_solve, polytropic_fan_head_y
  use sheath_model_ions, only: polytropic_ion_density_ratio, polytropic_ion_action, &
      polytropic_ion_interval_mean, polytropic_ion_edge_correction
  use sheath_model_sonic_transition, only: sonic_field, sonic_field_polytropic
  implicit none

  type(field_line_input) :: w_cold, w_cold_g3, w_iso, w_near1, w_ad3
  type(field_line_contact) :: c_cold, c_cold_g3, c_iso, c_near1, c_ad3, c_fan, c_prof_c
  type(field_line_profile) :: prof
  type(field_line_history) :: h_cold, h_iso, h_ad3
  type(field_line_slice) :: sl_cold, sl_iso, sl_ad3, sl_body
  type(field_line_boundary_conditions) :: bnd, wbnd
  type(wake_ion_fan_result) :: fans
  integer(i32) :: status
  character(256) :: message
  real(dp) :: gammas(3), gamma, tau, ln_l, dl, r1, r2, dr_num, sig, r_inv, target
  real(dp) :: chi, d_val, act, mean_val, corr, num_int, d_lo, d_hi, dd, r_mid
  real(dp) :: x_mid, expected_ti, ti_p, ti_m, e_cold, e_poly, alpha2
  integer :: ig, k, j, idx_min
  logical :: ok

  w_cold = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp, 1.58822518786716e13_dp)
  w_cold_g3 = w_cold
  w_cold_g3%ion_polytropic_index = 3._dp

  w_iso = w_cold
  w_iso%ion_temperature_ev = 10._dp
  w_iso%ion_polytropic_index = 1._dp

  w_near1 = w_cold
  w_near1%ion_temperature_ev = 10._dp
  w_near1%ion_polytropic_index = 1._dp + 1.e-7_dp

  w_ad3 = w_cold
  w_ad3%ion_temperature_ev = 10._dp
  w_ad3%ion_polytropic_index = 3._dp

  ! 1. Exact cold-ion backward compatibility regardless of gamma when T_i = 0.
  call solve_field_line_contact(w_cold, 0._dp, c_cold, status, message, transition='poisson', &
      cone_angle_deg=45._dp, side=1_i32)
  if (status /= SHEATH_OK) error stop message
  call solve_field_line_contact(w_cold_g3, 0._dp, c_cold_g3, status, message, transition='poisson', &
      cone_angle_deg=45._dp, side=1_i32)
  if (status /= SHEATH_OK) error stop message
  if (abs(c_cold%wall_v - c_cold_g3%wall_v) > 1.e-13_dp .or. abs(c_cold%edge_v - c_cold_g3%edge_v) > 1.e-13_dp) &
      error stop 'cold-ion regression failed when gamma = 3'
  if (c_cold%ion_temperature_ev /= 0._dp) error stop 'cold-ion local temperature must be zero'

  ! 2. Riemann invariant derivative dR/d(ln_rho) == sigma(ln_rho) and inverse solver accuracy.
  gammas = [1._dp, 5._dp/3._dp, 3._dp]
  tau = 10._dp/12._dp
  dl = 1.e-6_dp
  do ig = 1, size(gammas)
    gamma = gammas(ig)
    do k = 1, 4
      ln_l = -real(k, dp)*1.5_dp
      r1 = polytropic_riemann_invariant(ln_l - dl, tau, gamma)
      r2 = polytropic_riemann_invariant(ln_l + dl, tau, gamma)
      dr_num = (r2 - r1)/(2._dp*dl)
      sig = polytropic_sound_speed_ratio(ln_l, tau, gamma)
      if (abs(dr_num - sig) > 1.e-8_dp*sig) error stop 'Riemann invariant ODE mismatch'
      target = polytropic_riemann_invariant(ln_l, tau, gamma) + sig
      call polytropic_fan_solve(target, tau, gamma, r1, r_inv, r2)
      if (abs(r1 - ln_l) > 1.e-11_dp .or. abs(r2 - sig) > 1.e-11_dp) error stop 'polytropic_fan_solve inverse mismatch'
    end do
    ! Deep-night extreme ln_rho = -1000 must stay finite without underflow/NaN.
    r1 = polytropic_riemann_invariant(-1000._dp, tau, gamma)
    if (.not. ieee_is_finite(r1) .or. r1 >= -900._dp) error stop 'deep-night Riemann invariant non-finite'
    call polytropic_fan_solve(-500._dp, tau, gamma, r1, r_inv, sig)
    if (.not. all(ieee_is_finite([r1, r_inv, sig]))) error stop 'deep-night fan solve non-finite'
  end do

  ! 3. Inner-layer polytropic action, interval mean, and cancellation-free edge correction.
  do ig = 1, size(gammas)
    gamma = gammas(ig)
    chi = 1._dp/(1._dp + gamma*tau + 0.5_dp)  ! Supersonic entry above Bohm speed.
    d_val = 2.5_dp
    call polytropic_ion_action(d_val, chi, tau, gamma, act, ok)
    if (.not. ok) error stop 'polytropic_ion_action failed'
    ! Independent midpoint quadrature of r(D') over [0, d_val].
    num_int = 0._dp
    dd = d_val/2000._dp
    do j = 1, 2000
      r_mid = polytropic_ion_density_ratio((j - 0.5_dp)*dd, chi, tau, gamma)
      num_int = num_int + r_mid*dd
    end do
    if (abs(act - num_int) > 1.e-6_dp*num_int) error stop 'polytropic_ion_action quadrature mismatch'

    ! Interval mean over small and large spans.
    d_lo = 1.0_dp
    d_hi = 1.0_dp + 1.e-6_dp
    call polytropic_ion_interval_mean(d_hi, d_lo, chi, tau, gamma, mean_val, ok)
    r_mid = polytropic_ion_density_ratio(0.5_dp*(d_lo + d_hi), chi, tau, gamma)
    if (.not. ok .or. abs(mean_val - r_mid) > 1.e-10_dp) error stop 'polytropic_ion_interval_mean small span mismatch'

    ! Cancellation-free edge correction (D - I(D))/D^2 at small and moderate D.
    corr = polytropic_ion_edge_correction(d_val, chi, tau, gamma)
    if (abs(corr - (d_val - act)/(d_val*d_val)) > 1.e-11_dp) error stop 'polytropic_ion_edge_correction moderate D mismatch'
    corr = polytropic_ion_edge_correction(1.e-7_dp, chi, tau, gamma)
    if (abs(corr - 0.5_dp/(1._dp/chi - gamma*tau)) > 1.e-5_dp) error stop 'polytropic_ion_edge_correction small D limit'
  end do

  ! 4. Sonic transition scaling check: tau = 0 matches sonic_field, tau > 0 scales by alpha2.
  e_cold = sonic_field(1.e-3_dp, 1._dp)
  e_poly = sonic_field_polytropic(1.e-3_dp, 1._dp, 0._dp, 3._dp)
  if (abs(e_cold - e_poly) > 1.e-15_dp) error stop 'sonic_field_polytropic cold limit mismatch'
  alpha2 = 1._dp + 0.5_dp*3._dp*4._dp*tau
  e_poly = sonic_field_polytropic(1.e-3_dp, 1._dp/(1._dp + 3._dp*tau), tau, 3._dp)
  if (abs(e_poly - e_cold*(alpha2**(-0.4_dp))) > 1.e-12_dp) error stop 'sonic_field_polytropic alpha2 scaling mismatch'

  ! 5. Smooth continuity as gamma -> 1+ across contacts (poisson and fan).
  call solve_field_line_contact(w_iso, 0._dp, c_iso, status, message, transition='poisson', &
      cone_angle_deg=45._dp, side=1_i32)
  if (status /= SHEATH_OK) error stop message
  call solve_field_line_contact(w_near1, 0._dp, c_near1, status, message, transition='poisson', &
      cone_angle_deg=45._dp, side=1_i32)
  if (status /= SHEATH_OK) error stop message
  if (abs(c_iso%wall_v - c_near1%wall_v) > 1.e-4_dp .or. abs(c_iso%edge_v - c_near1%edge_v) > 1.e-4_dp) &
      error stop 'gamma -> 1+ continuity mismatch'

  ! Finite-Debye 'fan' transition with warm polytropic ions.
  call solve_field_line_contact(w_iso, 0._dp, c_fan, status, message, transition='fan', profile=prof, &
      cone_angle_deg=90._dp, side=1_i32)
  if (status /= SHEATH_OK .or. .not. c_fan%resolved) error stop message
  if (prof%fan%gauss_error >= 1.e-9_dp) error stop 'polytropic fan Gauss error too large'

  ! 6. 45-deg IMF physical behavior: warm ions fill wake faster and make nightside shallower.
  call solve_field_line_contact(w_ad3, 0._dp, c_ad3, status, message, transition='poisson', profile=prof, &
      cone_angle_deg=45._dp, side=1_i32)
  if (status /= SHEATH_OK .or. .not. c_ad3%resolved) error stop message
  ! At gamma = 3, local ion temperature cools below upstream 10 eV in the nightside fan.
  if (c_ad3%ion_temperature_ev <= 0._dp .or. c_ad3%ion_temperature_ev >= w_ad3%ion_temperature_ev) &
      error stop 'adiabatic nightside cooling expected for gamma = 3'
  if (abs(c_iso%ion_temperature_ev - w_iso%ion_temperature_ev) > 1.e-13_dp) &
      error stop 'isothermal local ion temperature must equal upstream T_i'
  print '(a,3f10.3)', '45deg 21LT wall_v (cold / iso / ad3): ', c_cold%wall_v, c_iso%wall_v, c_ad3%wall_v
  print '(a,3f10.4)', '45deg 21LT local T_i [eV] (cold / iso / ad3): ', &
      c_cold%ion_temperature_ev, c_iso%ion_temperature_ev, c_ad3%ion_temperature_ev
  ! Both warm-ion cases must have higher nightside density and shallower wall potential than cold ions;
  ! isothermal stays warm (much shallower), while 1D adiabatic cools as rho^2 and sits between cold and isothermal.
  if (c_iso%wall_v <= c_ad3%wall_v .or. c_ad3%wall_v <= c_cold%wall_v + 4._dp) &
      error stop 'expected ordering cold < ad3 < iso at 21LT'

  ! Verify inner-layer profile ion density matches polytropic Bernoulli law.
  call solve_field_line_contact(w_ad3, -0.5_dp, c_prof_c, status, message, transition='poisson', profile=prof, &
      cone_angle_deg=45._dp, side=-1_i32)
  if (status /= SHEATH_OK .or. .not. c_prof_c%resolved) error stop message
  if (.not. all(ieee_is_finite(prof%ion_density_m3)) .or. any(prof%ion_density_m3 <= 0._dp)) &
      error stop 'invalid profile ion density for polytropic dayside contact'

  ! 7. Full-circle 45-deg histories, wall-coupled slices, asymmetric wake & wake_ion_fans match.
  call prepare_field_line(w_cold, 12, h_cold, status, message, bins=16, transition='poisson', cone_angle_deg=45._dp)
  if (status /= SHEATH_OK) error stop message
  call prepare_field_line(w_iso, 12, h_iso, status, message, bins=16, transition='poisson', cone_angle_deg=45._dp)
  if (status /= SHEATH_OK) error stop message
  call prepare_field_line(w_ad3, 12, h_ad3, status, message, bins=16, transition='poisson', cone_angle_deg=45._dp)
  if (status /= SHEATH_OK) error stop message
  if (h_iso%missed_day /= 0 .or. h_iso%missed_night /= 0 .or. &
      h_iso%minus_missed_day /= 0 .or. h_iso%minus_missed_night /= 0) error stop 'missed panels in iso poisson'
  if (h_ad3%missed_day /= 0 .or. h_ad3%missed_night /= 0 .or. &
      h_ad3%minus_missed_day /= 0 .or. h_ad3%minus_missed_night /= 0) error stop 'missed panels in ad3 poisson'

  ! Wall-coupled body slice consistency for gamma = 3.
  call sample_field_line(h_ad3, 0._dp, 2.e-5_dp, 1000, sl_body, status, message, wall_coupled=.true., side=1_i32)
  if (status /= SHEATH_OK) error stop message
  if (abs(sl_body%background_v(1) - c_ad3%background_v) > 0.05_dp) &
      error stop 'wall-coupled slice mismatch for polytropic gamma = 3'

  ! Open asymmetric wakes at X_perp = 2.0.
  call sample_field_line(h_cold, 2._dp, 0.05_dp, 500, sl_cold, status, message)
  if (status /= SHEATH_OK) error stop message
  call sample_field_line(h_iso, 2._dp, 0.05_dp, 500, sl_iso, status, message)
  if (status /= SHEATH_OK) error stop message
  call sample_field_line(h_ad3, 2._dp, 0.05_dp, 500, sl_ad3, status, message)
  if (status /= SHEATH_OK) error stop message
  print '(a,3f10.3)', '45deg X=2 wake min bg_v (cold / iso / ad3): ', &
      minval(sl_cold%background_v), minval(sl_iso%background_v), minval(sl_ad3%background_v)
  if (minval(sl_iso%background_v) <= minval(sl_ad3%background_v) .or. &
      minval(sl_ad3%background_v) <= minval(sl_cold%background_v) + 4._dp) &
      error stop 'expected wake ordering cold < ad3 < iso'

  ! Exact match vs wake_ion_fans for gamma = 3.
  call wake_ion_fans(w_ad3, 2._dp, sl_ad3%y_r, 45._dp*(pi/180._dp), fans, status, message)
  if (status /= SHEATH_OK) error stop message
  if (maxval(abs(sl_ad3%ion_density_m3 - (fans%plus_density_m3 + fans%minus_density_m3))) > 1.e-10_dp*w_ad3%density_m3) &
      error stop 'polytropic wake ion density mismatch vs wake_ion_fans'
  if (maxval(abs(sl_ad3%parallel_flux_m2_s - (fans%plus_flux_m2_s + fans%minus_flux_m2_s))) > &
      1.e-10_dp*w_ad3%density_m3*w_ad3%speed_mps) error stop 'polytropic wake ion flux mismatch vs wake_ion_fans'

  ! 8. Boundary export carries local polytropic ion temperatures on both contact and wake cells.
  call evaluate_field_line_boundary(w_ad3, 0._dp, bnd, status, message, transition='poisson', &
      cone_angle_deg=45._dp, side=1_i32)
  if (status /= SHEATH_OK .or. .not. bnd%valid) error stop message
  if (abs(bnd%ion_streams(1)%temperature_ev - c_ad3%ion_temperature_ev) > 1.e-12_dp) &
      error stop 'surface boundary ion stream temperature mismatch'
  if (abs(bnd%net_current_a_m2) > 1.e-6_dp*qe*bnd%electron_inward_flux_total_m2_s) &
      error stop 'polytropic boundary current balance'

  idx_min = minloc(sl_ad3%background_v, dim=1)
  call evaluate_field_line_wake_boundary(w_ad3, sl_ad3, idx_min, wbnd, status, message)
  if (status /= SHEATH_OK .or. .not. wbnd%valid) error stop message
  ti_p = wbnd%ion_streams(1)%temperature_ev
  ti_m = wbnd%ion_streams(2)%temperature_ev
  if (ti_p <= 0._dp .or. ti_p > w_ad3%ion_temperature_ev .or. ti_m <= 0._dp .or. ti_m > w_ad3%ion_temperature_ev) &
      error stop 'wake boundary polytropic ion stream temperatures out of range'
  expected_ti = w_ad3%ion_temperature_ev*(wbnd%ion_streams(1)%density_m3/w_ad3%density_m3)**2
  if (abs(ti_p - expected_ti) > 1.e-10_dp*max(1._dp, expected_ti)) &
      error stop 'wake stream 1 adiabatic temperature relation T_i = T_i0*(n/n0)^(gamma-1)'

  ! 9. Validation of invalid polytropic inputs and subsonic perpendicular wind.
  w_iso%ion_temperature_ev = -1._dp
  call solve_field_line_contact(w_iso, 0._dp, c_iso, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'expected rejection for negative ion_temperature_ev'
  w_iso%ion_temperature_ev = 10._dp
  w_iso%ion_polytropic_index = 0.9_dp
  call solve_field_line_contact(w_iso, 0._dp, c_iso, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'expected rejection for ion_polytropic_index < 1'
  ! At gamma = 3, T_i = 10 eV, cs0 = 63.4 km/s; U = 468 km/s at theta_B = 7 deg gives C = 57.0 km/s < cs0.
  call solve_field_line_contact(w_ad3, 0._dp, c_ad3, status, message, cone_angle_deg=7._dp)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'expected rejection when C = U sin(theta_B) <= cs0'
end program test_polytropic_field_line
