! SPDX-License-Identifier: MIT
program test_oblique_field_line
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model
  use sheath_model_constants, only: qe, pi
  implicit none

  type(field_line_input) :: w
  type(field_line_contact) :: c_def, c_90p, c_90m, c_45m, c_45p, c_froz
  type(field_line_history) :: hist
  type(field_line_slice) :: sl_p, sl_m, sl_wake
  type(field_line_boundary_conditions) :: bnd, wbnd
  type(wake_ion_fan_result) :: fans
  type(fixed_reservoir_input) :: res
  type(inner_layer) :: layer_froz
  type(crossflow_sheath) :: disk_mob
  integer(i32) :: status
  character(256) :: message
  real(dp) :: cs, u_45, c_perp, s_val, v_tot2, v_nt2, expected_flux, surplus, scale
  real(dp) :: cones(3)
  integer :: k, idx_min

  w = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp, 1.58822518786716e13_dp)
  cs = sqrt(qe*w%electron_temperature_ev/w%ion_mass_kg)

  ! 1. Exact backward compatibility at cone_angle_deg = 90 deg and mirror symmetry side = +/-1.
  call solve_field_line_contact(w, -0.4_dp, c_def, status, message)
  if (status /= SHEATH_OK) error stop message
  call solve_field_line_contact(w, -0.4_dp, c_90p, status, message, cone_angle_deg=90._dp, side=1_i32)
  if (status /= SHEATH_OK) error stop message
  call solve_field_line_contact(w, -0.4_dp, c_90m, status, message, cone_angle_deg=90._dp, side=-1_i32)
  if (status /= SHEATH_OK) error stop message
  if (abs(c_def%wall_v - c_90p%wall_v) > 1.e-13_dp .or. abs(c_def%edge_v - c_90p%edge_v) > 1.e-13_dp) &
      error stop '90 deg regression mismatch'
  if (abs(c_90p%wall_v - c_90m%wall_v) > 1.e-13_dp .or. abs(c_90p%y_r + c_90m%y_r) > 1.e-14_dp) &
      error stop '90 deg mirror symmetry mismatch'

  ! 2. Exact match at theta_B = 45 deg, side = -1, X_perp = 0 (09:00 LT, alpha = 45 deg, B || n)
  !    against crossflow_linear (solve_crossflow_layer with exterior = 'linear').
  call solve_field_line_contact(w, 0._dp, c_froz, status, message, transition='frozen', cone_angle_deg=45._dp, side=-1_i32)
  if (status /= SHEATH_OK) error stop message
  call solve_field_line_contact(w, 0._dp, c_45m, status, message, transition='poisson', cone_angle_deg=45._dp, side=-1_i32)
  if (status /= SHEATH_OK) error stop message
  if (abs(c_45m%solar_elevation_deg - 45._dp) > 1.e-11_dp .or. abs(c_45m%magnetic_tilt_rad) > 1.e-14_dp) &
      error stop '45 deg morning geometry'
  if (abs(c_45m%background_v) > 1.e-12_dp .or. abs(c_45m%density_m3/w%density_m3 - 1._dp) > 1.e-12_dp) &
      error stop '45 deg morning background'
  u_45 = w%speed_mps*cos(pi/4._dp)
  res%electrons = [maxwellian_electrons(w%density_m3, w%electron_temperature_ev, u_45)]
  res%ion_density_m3 = w%density_m3
  res%ion_entry_speed_mps = u_45
  res%ion_mass_kg = w%ion_mass_kg
  res%electron_mass_kg = w%electron_mass_kg
  res%emission = maxwellian_emission(1._dp, w%photo_temperature_ev)
  res%emission = res%emission%with_outward_flux(w%zenith_photo_flux_m2_s*sin(pi/4._dp), w%electron_mass_kg)
  call solve_crossflow_layer(res, layer_froz, status, message, exterior='linear')
  if (status /= SHEATH_OK) error stop message
  call solve_crossflow_disk(res, disk_mob, status, message, exterior='linear', mobile_ions=.true.)
  if (status /= SHEATH_OK) error stop message
  if (abs(c_froz%wall_v - layer_froz%wall_potential_v) > 1.e-6_dp .or. &
      abs(c_froz%minimum_v - layer_froz%minimum_potential_v) > 1.e-6_dp .or. &
      abs(c_froz%edge_v - layer_froz%edge_potential_v) > 1.e-6_dp) error stop 'frozen vs crossflow_linear mismatch'
  if (abs(c_45m%wall_v - disk_mob%layer%wall_potential_v) > 1.e-5_dp .or. &
      abs(c_45m%minimum_v - disk_mob%layer%minimum_potential_v) > 1.e-5_dp .or. &
      abs(c_45m%edge_v - disk_mob%layer%edge_potential_v) > 1.e-5_dp) error stop 'poisson vs mobile crossflow_linear mismatch'

  ! Compare morning (09:00 LT, side=-1) vs night (21:00 LT, side=+1) at X_perp = 0, theta_B = 45 deg.
  call solve_field_line_contact(w, 0._dp, c_45p, status, message, transition='poisson', cone_angle_deg=45._dp, side=1_i32)
  if (status /= SHEATH_OK) error stop message
  print '(a,3f12.6,2x,a)', '45deg 09LT (frozen):  ', c_froz%wall_v, c_froz%minimum_v, c_froz%edge_v, c_froz%branch
  print '(a,3f12.6,2x,a)', '45deg 09LT (poisson): ', c_45m%wall_v, c_45m%minimum_v, c_45m%edge_v, c_45m%branch
  print '(a,3f12.6,2x,a)', '45deg 21LT (poisson): ', c_45p%wall_v, c_45p%minimum_v, c_45p%edge_v, c_45p%branch
  if (c_45m%branch /= 'A' .or. c_45p%branch /= 'C') error stop '45 deg day/night branch asymmetry'
  if (c_45p%wall_v >= -50._dp .or. c_45m%wall_v <= -10._dp .or. c_45m%wall_v - c_45p%wall_v <= 50._dp) &
      error stop '45 deg day/night potential asymmetry'

  ! 3. Full-circle 'poisson' histories and tilted asymmetric wakes at 30, 45, 60 deg.
  cones = [30._dp, 45._dp, 60._dp]
  do k = 1, size(cones)
    call prepare_field_line(w, 16, hist, status, message, bins=16, transition='poisson', cone_angle_deg=cones(k))
    if (status /= SHEATH_OK) then
      print '(a,f6.1,2x,a)', 'prepare_field_line failed at cone=', cones(k), trim(message)
      block
        integer :: ii
        do ii = 1, size(hist%code)
          if (hist%code(ii) /= SHEATH_OK) print '(a,i3,5es13.4,i4)', '  +1 fail:', ii, hist%contact(ii)%x_r, &
              hist%contact(ii)%solar_elevation_deg, hist%contact(ii)%curvature, hist%contact(ii)%edge_field_v_m, &
              hist%contact(ii)%source_flux_m2_s, hist%code(ii)
          if (hist%minus_code(ii) /= SHEATH_OK) print '(a,i3,5es13.4,i4)', '  -1 fail:', ii, hist%minus_contact(ii)%x_r, &
              hist%minus_contact(ii)%solar_elevation_deg, hist%minus_contact(ii)%curvature, &
              hist%minus_contact(ii)%edge_field_v_m, hist%minus_contact(ii)%source_flux_m2_s, hist%minus_code(ii)
        end do
      end block
      error stop message
    end if
    if (hist%missed_day /= 0 .or. hist%missed_night /= 0 .or. &
        hist%minus_missed_day /= 0 .or. hist%minus_missed_night /= 0) error stop 'missed panels in oblique poisson'
    if (hist%minus_launched_column_m2 <= hist%launched_column_m2) error stop 'windward side must emit more photoelectrons'
    ! Wall-coupled body slices on both sides at X_perp = 0.
    call sample_field_line(hist, 0._dp, 2.e-5_dp, 1000, sl_p, status, message, wall_coupled=.true., side=1_i32)
    if (status /= SHEATH_OK) error stop message
    call sample_field_line(hist, 0._dp, 2.e-5_dp, 1000, sl_m, status, message, wall_coupled=.true., side=-1_i32)
    if (status /= SHEATH_OK) error stop message
    if (sl_p%side /= 1_i32 .or. sl_m%side /= -1_i32) error stop 'body slice side label'
    if (sl_m%y_r(1) >= 0._dp .or. sl_p%y_r(1) <= 0._dp) error stop 'body slice coordinate sign'
    ! Open asymmetric wake at X_perp = 2.0.
    call sample_field_line(hist, 2._dp, 0.04_dp, 4000, sl_wake, status, message)
    if (status /= SHEATH_OK) error stop message
    if (sl_wake%side /= 0_i32) error stop 'asymmetric wake must set side = 0'
    idx_min = minloc(sl_wake%background_v, dim=1)
    if (sl_wake%y_r(idx_min) <= 0.5_dp) error stop 'tilted wake potential minimum must shift toward +Y_para'
    ! Verify ion fans match wake_ion_fans to machine precision.
    call wake_ion_fans(w, 2._dp, sl_wake%y_r, (90._dp - cones(k))*(pi/180._dp), fans, status, message)
    if (status /= SHEATH_OK) error stop message
    if (maxval(abs(sl_wake%ion_density_m3 - (fans%plus_density_m3 + fans%minus_density_m3))) > 1.e-10_dp*w%density_m3) &
        error stop 'wake ion density mismatch vs wake_ion_fans'
    if (maxval(abs(sl_wake%parallel_flux_m2_s - (fans%plus_flux_m2_s + fans%minus_flux_m2_s))) > &
        1.e-10_dp*w%density_m3*w%speed_mps) error stop 'wake ion flux mismatch vs wake_ion_fans'
    scale = w%density_m3*w%radius_m
    surplus = sum(sl_wake%photo_density_m3)*sl_wake%dy_r*w%radius_m - sl_wake%launched_column_m2
    if (abs(surplus) > 1.e-7_dp*scale) error stop 'asymmetric wake photoelectron column conservation'
  end do

  ! 4. Boundary-export API: surface contact + wake cell conservation & gyro escape.
  call evaluate_field_line_boundary(w, -0.5_dp, bnd, status, message, transition='poisson', &
      cone_angle_deg=45._dp, side=-1_i32, with_gyro=.true.)
  if (status /= SHEATH_OK .or. .not. bnd%valid) error stop message
  if (bnd%n_ion_streams /= 1_i32) error stop 'surface boundary ion stream count'
  s_val = sqrt(1._dp - 0.25_dp)
  c_perp = w%speed_mps*sin(pi/4._dp)
  if (abs(bnd%magnetic_normal_cosine - s_val) > 1.e-14_dp) error stop 'magnetic normal cosine'
  if (abs(bnd%magnetic_tilt_rad - acos(s_val)) > 1.e-14_dp) error stop 'magnetic tilt rad'
  v_tot2 = c_perp**2 + bnd%ion_streams(1)%parallel_speed_mps**2
  v_nt2 = bnd%ion_streams(1)%normal_speed_mps**2 + bnd%ion_streams(1)%tangential_speed_mps**2
  if (abs(v_tot2 - v_nt2) > 1.e-11_dp*v_tot2) error stop 'ion velocity Pythagorean identity'
  if (abs(bnd%ion_streams(1)%flux_m2_s - bnd%ion_streams(1)%density_m3*bnd%ion_streams(1)%normal_speed_mps) > &
      1.e-12_dp*bnd%ion_streams(1)%flux_m2_s) error stop 'ion stream flux consistency'
  if (abs(bnd%net_current_a_m2) > 1.e-6_dp*qe*bnd%electron_inward_flux_total_m2_s) error stop 'boundary current balance'
  if (.not. bnd%gyro_escape_resolved .or. bnd%gyro_escape_fraction <= 0._dp .or. bnd%gyro_escape_fraction > 1._dp) &
      error stop 'gyro escape fraction'
  if (abs(bnd%electron_inward_energy_edges_ev(1) + bnd%phi_edge_v) > 1.e-11_dp) error stop 'electron table lower edge'

  ! Wake boundary export with 2 counter-streaming ion components.
  call prepare_field_line(w, 12, hist, status, message, bins=16, transition='poisson', cone_angle_deg=45._dp)
  if (status /= SHEATH_OK) error stop message
  call sample_field_line(hist, 2._dp, 0.05_dp, 400, sl_wake, status, message)
  if (status /= SHEATH_OK) error stop message
  idx_min = minloc(sl_wake%background_v, dim=1)
  call evaluate_field_line_wake_boundary(w, sl_wake, idx_min, wbnd, status, message)
  if (status /= SHEATH_OK .or. .not. wbnd%valid) error stop message
  if (wbnd%n_ion_streams /= 2_i32) error stop 'wake boundary must have 2 ion streams'
  if (abs(wbnd%ion_streams(1)%density_m3 + wbnd%ion_streams(2)%density_m3 - sl_wake%ion_density_m3(idx_min)) > &
      1.e-12_dp*max(1._dp, sl_wake%ion_density_m3(idx_min))) error stop 'wake boundary ion density sum'
  expected_flux = wbnd%ion_streams(1)%density_m3*wbnd%ion_streams(1)%parallel_speed_mps + &
      wbnd%ion_streams(2)%density_m3*wbnd%ion_streams(2)%parallel_speed_mps
  if (abs(expected_flux - sl_wake%parallel_flux_m2_s(idx_min)) > &
      1.e-12_dp*max(1._dp, abs(sl_wake%parallel_flux_m2_s(idx_min)))) error stop 'wake boundary parallel flux sum'

  ! 5. Diagnostic rejection of near-radial cone angles (< 5 deg) and invalid side.
  call solve_field_line_contact(w, 0._dp, c_def, status, message, cone_angle_deg=4.5_dp)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'expected rejection below 5 deg'
  call solve_field_line_contact(w, 0._dp, c_def, status, message, cone_angle_deg=45._dp, side=0_i32)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'expected rejection for invalid side'
end program test_oblique_field_line
