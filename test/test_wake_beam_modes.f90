! SPDX-License-Identifier: MIT
program test_wake_beam_modes
  use sheath_model
  use sheath_model_constants, only: pi, qe, eps0
  implicit none
  type(field_line_input) :: w
  type(wake_beam_modes) :: cold, warm, mild
  type(wake_beam_vlasov) :: vp
  integer(i32) :: status
  character(256) :: message
  real(dp) :: k(3), lambda, omega, n, v
  w = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp)
  k = [.1_dp, .73_dp, 1._dp]
  n = .0189_dp*w%density_m3
  v = 146.22e3_dp
  lambda = sqrt(eps0*12/(qe*n))
  omega = sqrt(qe**2*n/(w%ion_mass_kg*eps0))
  call solve_wake_beam_modes(w, n, v, 0._dp, k, cold, status, message)
  if (status /= SHEATH_OK) error stop 'cold beam'
  if (maxval(abs(cold%wavelength_m*k/(2*pi*lambda) - 1)) > 1.e-12_dp) error stop 'wavelength'
  if (maxval(cold%residual) > 1.e-10_dp) error stop 'dielectric'
  if (abs(cold%growth_rate_per_s(2)/omega - .014997_dp) > 1.e-5_dp) error stop 'cold growth'
  call solve_wake_beam_modes(w, n, v, 1._dp, k, warm, status, message)
  if (status /= SHEATH_OK .or. any(warm%growth_rate_per_s >= 0)) error stop 'warm damping'
  call solve_wake_beam_modes(w, n, v, -1._dp, k, warm, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'negative temperature'
  call solve_wake_beam_modes(w, n, v, 0.08_dp, [0.73_dp], mild, status, message)
  if (status /= SHEATH_OK) error stop 'mild beam mode'
  call solve_wake_beam_vlasov(w, n, v, 0.08_dp, 0.73_dp, 0.55_dp, vp, status, message, &
      seed_amplitude=1.e-4_dp, cells=64, velocity_nodes=256, snapshots=121)
  if (status /= SHEATH_OK) error stop message
  if (vp%mass_error > 1.e-10_dp) error stop 'vlasov mass conservation'
  if (abs(vp%fitted_growth_rate_per_s - mild%growth_rate_per_s(1)) > 0.08_dp*mild%growth_rate_per_s(1)) &
      error stop 'vlasov linear growth rate mismatch'
  if (abs(vp%fitted_frequency_rad_s - mild%frequency_rad_s(1)) > 0.05_dp*mild%frequency_rad_s(1)) &
      error stop 'vlasov linear frequency mismatch'
end program
