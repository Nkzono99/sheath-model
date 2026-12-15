! SPDX-License-Identifier: MIT
program test_wake_evolution
  use sheath_model
  implicit none
  type(field_line_input) :: w
  type(arrival_evolution) :: r
  type(arrival_wake_result) :: a
  integer(i32) :: status
  integer :: j
  character(256) :: message
  real(dp) :: f(161), x(3), n(160), total(3)
  real(dp) :: initial(161), speed(161)
  w = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp)
  f = [(.0125_dp*j, j=0, 160)]
  x = [1._dp, 1.25_dp, 2._dp]
  call evolve_arrival_wake(w, x, f, r, status, message, max_step_r=.01_dp, potential_weighted=.true.)
  if (status /= SHEATH_OK) then
    print *, message
    error stop 'open-line integration'
  end if
  if (r%steps /= 100 .or. r%min_stretch <= 0) error stop 'stepper'
  if (r%max_mass_error > 1.e-12_dp .or. r%max_gauss_error > 1.e-9_dp) error stop 'balance'
  if (any(r%minus_density_m3(:, 1) /= 0) .or. any(r%minus_flux_m2_s(:, 1) /= 0)) error stop 'closed side'
  if (r%minus_density_m3(1, 3) <= 0 .or. r%minus_flux_m2_s(1, 3) <= 0 .or. &
      r%plus_flux_m2_s(1, 3) >= 0) error stop 'counter-streaming'
  if (any(r%field_v_m(1, :) /= 0)) error stop 'symmetry'
  do j = 1, 3
    n = r%plus_density_m3(:, j) + r%minus_density_m3(:, j)
    total(j) = dot_product(f(2:) - f(:160), n)*w%radius_m + r%escaped_column_m2(j)
    if (abs(sum(n) - sum(r%ion_source_m3(:, j))) > 1.e-12_dp*sum(n)) error stop 'charge transfer'
    call solve_arrival_wake(w, x(j), f, a, status, message, ion_density_m3=r%ion_source_m3(:, j), potential_weighted=.true.)
    if (status /= SHEATH_OK) error stop 'prescribed-ion check'
    if (maxval(abs(a%potential_v - r%potential_v(:, j))) > 1.e-7_dp) error stop 'common field'
  end do
  if (maxval(abs(total/total(1) - 1)) > 1.e-12_dp) error stop 'ion inventory'
  if (allocated(r%front_y_r)) error stop 'infinite simple-wave tail'
  call evolve_arrival_wake(w, x(:2), f, r, status, message, transfer_passes=4)
  if (status /= SHEATH_OK .or. r%max_mass_error > 1.e-12_dp) error stop 'repeated averaging'
  n = r%plus_density_m3(:, 2) + r%minus_density_m3(:, 2)
  do j = 1, 4
    n = ([n(1), n(:159)] + 2*n + [n(2:), n(160)])/4
  end do
  if (maxval(abs(n - r%ion_source_m3(:, 2))) > 1.e-7_dp) error stop 'averaging width'
  call evolve_arrival_wake(w, x, f, r, status, message, transfer_passes=0)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'zero transfer passes'
  call evolve_arrival_wake(w, x, f, r, status, message, front_debye_ratio=1._dp)
  if (status /= SHEATH_OK) error stop 'finite front'
  if (abs(r%front_y_r(1) - .38222962032_dp) > 1.e-9_dp) error stop 'debye estimate'
  if (r%front_y_r(3) >= 0 .or. r%front_velocity_mps(1) >= 0) error stop 'front not moving across axis'
  if (any(r%plus_density_m3(:30, 1) /= 0)) error stop 'positive ions ahead of front'
  initial = w%density_m3*min(1._dp, f)**4
  speed = -1.e5_dp*max(0._dp, 1 - f)
  call evolve_arrival_wake(w, x(:2), f, r, status, message, opening_density_m3=initial, opening_velocity_mps=speed)
  if (status /= SHEATH_OK) error stop 'prescribed opening'
  if (allocated(r%front_y_r)) error stop 'unexpected prescribed front'
  if (maxval(abs((initial(2:) + initial(:160))/2 - r%plus_density_m3(:, 1))) > 1.e-7_dp) error stop 'opening mass'
  if (r%minus_density_m3(1, 2) <= 0 .or. r%max_mass_error > 1.e-12_dp) error stop 'opening transfer'
  call evolve_arrival_wake(w, x, f, r, status, message, opening_density_m3=initial)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'missing velocity'
  call evolve_arrival_wake(w, x, f, r, status, message, opening_density_m3=initial(:160), opening_velocity_mps=speed)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'missing face'
  speed(46) = -3.e6_dp
  call evolve_arrival_wake(w, [1._dp, 1.005_dp], f, r, status, message, opening_density_m3=initial, &
      opening_velocity_mps=speed)
  if (status /= SHEATH_NUMERICAL_FAILURE) error stop 'fold must be reported by default'
  call evolve_arrival_wake(w, [1._dp, 1.005_dp], f, r, status, message, opening_density_m3=initial, &
      opening_velocity_mps=speed, allow_folds=.true.)
  if (status /= SHEATH_OK) error stop 'folded projection'
  if (r%first_fold_x_r /= 1.005_dp .or. r%min_stretch >= 0) error stop 'fold location'
  if (r%max_mass_error > 1.e-12_dp .or. r%max_inverted_fraction <= 0) error stop 'fold mass'
  if (any(r%plus_density_m3 < 0) .or. any(r%minus_density_m3 < 0)) error stop 'fold sign'
  call evolve_arrival_wake(w, x, f, r, status, message, front_debye_ratio=-1._dp)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'invalid front'
  call evolve_arrival_wake(w, x, f(:80), r, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'insufficient exterior'
  call evolve_arrival_wake(w, x(2:), f, r, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'missing initial line'
end program test_wake_evolution
