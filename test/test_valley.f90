! SPDX-License-Identifier: MIT
program test_valley
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  use sheath_model
  implicit none
  type(fixed_reservoir_input) :: wind
  type(inner_layer) :: s
  type(crossflow_wall_state), allocatable :: states(:)
  integer(i32) :: status
  character(len=256) :: message
  real(dp), parameter :: qe = 1.602176634e-19_dp, c = sqrt(0.75_dp), n = 8.7e6_dp
  real(dp) :: v0, b, d, tau, flux, inward, density, stress, passing, floor, u, w, f, expected, first
  real(dp) :: edge(101), bins(100)
  integer :: i

  block
    real(dp) :: x(4), y(4), lower
    ! A localized drop at the edge saturates all three tests.
    v0 = sqrt(qe/wind%electron_mass_kg)
    x = v0*[0.67_dp, 0.95_dp, 1.1_dp, 1.7_dp]
    y = sqrt(x**2 - 0.4_dp*v0**2)
    do i = 2, 4
      call similarity_drop_lower_bound(x(:i), y(:i), 0.0_dp, lower, status, message)
      if (status /= SHEATH_OK .or. abs(lower - 0.2_dp) > 1.e-11_dp) error stop 'sharp exterior bound'
      call similarity_drop_lower_bound(x(:i), y(:i), 2.e6_dp, lower, status, message)
      if (status /= SHEATH_OK .or. lower /= 0) error stop 'unresolved velocity contrast'
    end do
    call similarity_drop_lower_bound(x(:2), y(:3), 0.0_dp, lower, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'velocity grid mismatch'
    call similarity_drop_lower_bound(x, y, -1.0_dp, lower, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'invalid uncertainty'
    v0 = sqrt(11.48214149_dp*qe/wind%electron_mass_kg)
    x = v0*[0.07_dp, 0.1_dp, 0.15_dp, 0.23_dp]
    y = v0*[0.35580603_dp, 0.37799401_dp, 0.41538441_dp, 0.47700579_dp]
    call similarity_drop_lower_bound(x, y, 1.e-5_dp*v0, lower, status, message)
    if (status /= SHEATH_OK .or. abs(lower - 0.001062912_dp) > 1.e-9_dp) error stop 'wind cross ratio'
  end block

  wind%ion_density_m3 = n
  wind%ion_entry_speed_mps = 468.e3_dp*c
  wind%electrons = [maxwellian_electrons(n, 12.0_dp, wind%ion_entry_speed_mps)]
  wind%emission = maxwellian_emission(64.e6_dp*c, 2.2_dp)
  call solve_crossflow_layer(wind, s, status, message)
  if (status /= SHEATH_OK) then
    print *, trim(message)
    error stop 'steady layer'
  end if
  if (s%branch /= 'A' .or. s%exterior /= 'nonlinear') error stop 'default layer labels'
  if (.not. s%similarity_minimum_excluded) error stop 'similarity critical velocity'
  if (abs(s%wall_potential_v + 0.369348622_dp) > 1.e-6_dp) error stop 'wall voltage'
  if (abs(s%minimum_height_m - 12.3909755_dp) > 1.e-5_dp) error stop 'distance to minimum'
  if (abs(s%ion_density_change - 0.00250070005_dp) > 1.e-7_dp) error stop 'ion response'
  v0 = sqrt(qe*12/wind%electron_mass_kg)
  b = sqrt(2*(s%edge_potential_v - s%minimum_potential_v)/12)
  d = wind%ion_entry_speed_mps/v0
  tau = 2.2_dp/12
  flux = s%escaping_flux_m2_s/(n*v0)
  call check_layer()
  ! Emitted zeroth and second moments at the edge, integrated analytically.
  density = flux*sqrt(acos(-1.0_dp)/(2*tau))*erfc_scaled(b/sqrt(2*tau))
  stress = tau*density + b*flux
  floor = flux*sqrt(acos(-1.0_dp)*tau/2)
  inward = 0
  do i = 1, size(s%inward_speed_mps)
    u = s%inward_speed_mps(i)/v0
    w = s%speed_weights_mps(i)/v0
    f = s%inward_vdf_s_m4(i)*v0/n
    expected = exp(-0.5_dp*(s%wind_inward_speed_mps(i)/v0 - d)**2)/sqrt(2*acos(-1.0_dp))
    if (abs(f - expected) > 1.e-12_dp) error stop 'incident invariant'
    passing = merge(1.0_dp, 0.0_dp, u > b)
    inward = inward + passing*w*u*f
    density = density + (2 - passing)*w*f
    stress = stress + (2 - passing)*w*u*u*f
    floor = floor + w*u*f*sqrt(max(0.0_dp, u*u - b*b))
  end do
  if (abs(density - 1) > 1.e-8_dp) error stop 'neutral edge'
  if (abs(inward - flux - d) > 1.e-8_dp) error stop 'floating current'
  if (abs(stress - 1 - d*d - s%edge_potential_v/12) > 1.e-8_dp) error stop 'outer stress'
  if (abs(stress - floor - b*b/2) > 1.e-7_dp) error stop 'first integral at minimum'

  ! Reconstruct an exponential cumulative spectrum independently.
  first = s%escaping_flux_m2_s*exp((s%wall_potential_v - s%minimum_potential_v)/2.2_dp)
  edge = [(real(i, dp), i=0, 100)]
  bins = first*(exp(-edge(:100)/2.2_dp) - exp(-edge(2:)/2.2_dp))
  wind%emission = binned_emission(edge, bins)
  call solve_crossflow_layer(wind, s, status, message)
  if (status /= SHEATH_OK) error stop 'binned valley'
  if (.not. s%similarity_minimum_excluded) error stop 'binned similarity critical velocity'
  if (abs(s%wall_potential_v + 0.369348622_dp) > 1.e-5_dp) error stop 'binned wall voltage'
  ! A bump in the differential spectrum invalidates the monotone PV bound.
  bins = first*(exp(-.6_dp*edge(:100)/2.2_dp) - exp(-.6_dp*edge(2:)/2.2_dp))
  bins(11) = 1.5_dp*bins(11)
  wind%emission = binned_emission(.6_dp*edge, bins)
  call solve_crossflow_layer(wind, s, status, message)
  if (status /= SHEATH_OK) error stop 'nonmonotone emitted distribution'
  if (s%similarity_minimum_excluded) error stop 'inconclusive upturn'
  if (abs(s%wall_potential_v + 0.242197935_dp) > 1.e-5_dp) error stop 'wall with spectral bump'
  wind%emission = maxwellian_emission(0.0_dp, 2.2_dp)
  call solve_crossflow_layer(wind, s, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'no source for inner valley'

  ! The local floor of the layer can be above the undisturbed wind.
  wind%ion_density_m3 = 18.5e6_dp
  wind%ion_entry_speed_mps = 223.e3_dp
  wind%ion_temperature_ev = 4.7_dp
  wind%electrons = [maxwellian_electrons(18.5e6_dp, 5.0_dp, 223.e3_dp)]
  bins = 8.e-6_dp/qe*(0.92_dp*(exp(-edge(:100)/0.8_dp) - exp(-edge(2:)/0.8_dp)) &
      + 0.08_dp*(exp(-edge(:100)/12) - exp(-edge(2:)/12)))
  wind%emission = binned_emission(edge, bins)
  call solve_crossflow_layer(wind, s, status, message)
  if (status /= SHEATH_OK) error stop 'positive local minimum'
  if (s%similarity_minimum_excluded) error stop 'inconclusive hot tail'
  if (abs(s%minimum_potential_v - 0.216998396_dp) > 1.e-6_dp) error stop 'positive floor'
  if (abs(s%edge_potential_v - 0.307400180_dp) > 1.e-6_dp) error stop 'positive edge'
  if (abs(s%wall_potential_v - 2.913330267_dp) > 1.e-6_dp) error stop 'positive wall'

  ! A cold wind: the layer falls from the wall and the exterior returns the slowest emitted electrons (B). Values
  ! of sheath_model.solve_crossflow_layer. The linear exterior has no such layer and must not return a valley.
  wind%ion_density_m3 = 20.e6_dp
  wind%ion_entry_speed_mps = 400.e3_dp
  wind%ion_temperature_ev = 10.0_dp
  wind%electrons = [maxwellian_electrons(20.e6_dp, 3.0_dp, 400.e3_dp)]
  wind%emission = maxwellian_emission(1.0_dp, 2.2_dp)
  wind%emission = wind%emission%with_outward_flux(36.e-6_dp/qe, wind%electron_mass_kg)
  call solve_crossflow_layer(wind, s, status, message, exterior='linear')
  if (status == SHEATH_OK) error stop 'unresolved inner minimum'
  call solve_crossflow_layer(wind, s, status, message)
  if (status /= SHEATH_OK) error stop 'falling layer'
  if (s%branch /= 'B' .or. s%exterior /= 'nonlinear' .or. s%similarity_minimum_excluded) error stop 'falling layer labels'
  if (abs(s%wall_potential_v - 9.743734486_dp) > 1.e-6_dp) error stop 'falling wall'
  if (abs(s%edge_potential_v - 0.193602740_dp) > 1.e-6_dp) error stop 'falling edge'
  if (s%minimum_potential_v /= s%edge_potential_v .or. s%minimum_height_m /= s%z_m(size(s%z_m))) &
      error stop 'the edge is the lowest potential'
  if (abs(s%electric_field_v_m(1) - 8.11850619_dp) > 1.e-6_dp) error stop 'falling wall field'
  v0 = sqrt(qe*3/wind%electron_mass_kg)
  if (abs(s%returned_speed_mps/v0 - 0.1159667_dp) > 1.e-5_dp) error stop 'returned speed limit'
  if (abs(s%returned_flux_m2_s/s%escaping_flux_m2_s - 0.008980407_dp) > 1.e-7_dp) error stop 'returned flux'
  if (any(s%potential_v(2:) >= s%potential_v(:size(s%potential_v) - 1)) .or. any(s%electric_field_v_m <= 0)) &
      error stop 'falling profile'
  if (abs((s%potential_v(size(s%potential_v)) - s%edge_potential_v)/(s%wall_potential_v - s%edge_potential_v) &
      - 1.e-3_dp) > 1.e-10_dp) error stop 'falling profile ends at 1e-3 of the span'
  ! Returned electrons come first on the speed grid and have no wind speed; the wall current vanishes.
  i = count(s%inward_speed_mps < s%returned_speed_mps)
  if (i == 0 .or. .not. all(ieee_is_nan(s%wind_inward_speed_mps(:i))) .or. &
      any(ieee_is_nan(s%wind_inward_speed_mps(i + 1:)))) error stop 'wind speed of returned electrons'
  if (abs(sum(s%speed_weights_mps(:i)*s%inward_speed_mps(:i)*s%inward_vdf_s_m4(:i))/s%returned_flux_m2_s - 1) > &
      1.e-12_dp) error stop 'returned flux from the nodes'
  if (abs((sum(s%speed_weights_mps*s%inward_speed_mps*s%inward_vdf_s_m4) - s%escaping_flux_m2_s)/(20.e6_dp*400.e3_dp) &
      - 1) > 1.e-7_dp) error stop 'falling layer current'
  if (s%wind_inward_speed_mps(i + 1) >= 0) error stop 'slowest wind orbit was overtaken'
  ! The charge at its edge has no slope in the potential: no layer at a prescribed wall is defined on it.
  call solve_crossflow_at_wall(wind, s, s%wall_potential_v - 1.0_dp, states, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT .or. size(states) /= 0) error stop 'a falling layer is not frozen'

  ! Just above the transition the valley lies 0.4 mV below the edge, reached from a start with a shallow valley.
  wind%electrons = [maxwellian_electrons(20.e6_dp, 4.5_dp, 400.e3_dp)]
  call solve_crossflow_layer(wind, s, status, message)
  if (status /= SHEATH_OK .or. s%branch /= 'A') error stop 'shallow valley'
  if (s%returned_flux_m2_s /= 0 .or. s%returned_speed_mps /= 0) error stop 'no returned electrons in A'
  if (abs(s%wall_potential_v - 8.751450110_dp) > 1.e-6_dp) error stop 'shallow valley wall'
  if (abs(s%edge_potential_v - s%minimum_potential_v - 3.60794e-4_dp) > 1.e-7_dp) error stop 'shallow valley depth'
  ! Next to the transition neither the valley nor returned electrons are resolved: the marginal layer stands for
  ! the root, as a falling layer without returned electrons.
  wind%electrons = [maxwellian_electrons(20.e6_dp, 4.4_dp, 400.e3_dp)]
  call solve_crossflow_layer(wind, s, status, message)
  if (status /= SHEATH_OK .or. s%branch /= 'B') error stop 'marginal layer'
  if (s%returned_flux_m2_s /= 0 .or. s%returned_speed_mps /= 0) error stop 'nothing returns in the marginal layer'
  if (any(ieee_is_nan(s%wind_inward_speed_mps))) error stop 'marginal layer has wind nodes only'
  if (abs(s%wall_potential_v - 8.817106_dp) > 1.e-5_dp) error stop 'marginal wall'
  if (abs(s%edge_potential_v + 0.442533_dp) > 1.e-5_dp .or. s%minimum_potential_v /= s%edge_potential_v) &
      error stop 'marginal edge'
  if (abs((sum(s%speed_weights_mps*s%inward_speed_mps*s%inward_vdf_s_m4) - s%escaping_flux_m2_s)/(20.e6_dp*400.e3_dp) &
      - 1) > 1.e-7_dp) error stop 'marginal layer current'

  ! Slow, cold ions stop at the positive wall of the accepted layer: no other root is tried in its place.
  wind%electrons = [maxwellian_electrons(20.e6_dp, 3.0_dp, 3.e4_dp)]
  wind%ion_entry_speed_mps = 3.e4_dp
  wind%ion_temperature_ev = 0.5_dp
  call solve_crossflow_layer(wind, s, status, message)
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. index(message, 'ion beam') == 0) error stop 'blocked ion beam'
  call solve_crossflow_layer(wind, s, status, message, exterior='linear')
  if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. index(message, 'ion beam') == 0) error stop 'blocked ion beam, linear'
  wind%ion_entry_speed_mps = 400.e3_dp
  wind%ion_temperature_ev = 10.0_dp

  ! Weak emission: the layer rises from the wall under the same edge condition. Values of
  ! sheath_model.solve_crossflow_layer; the incident electrons are the wind Maxwellian at their wind speeds.
  wind%electrons = [maxwellian_electrons(20.e6_dp, 12.0_dp, 400.e3_dp)]
  wind%emission = maxwellian_emission(1.0_dp, 2.2_dp)
  wind%emission = wind%emission%with_outward_flux(0.4e-6_dp/qe, wind%electron_mass_kg)
  call solve_crossflow_layer(wind, s, status, message)
  if (status /= SHEATH_OK) error stop 'rising layer'
  if (s%branch /= 'C' .or. s%exterior /= 'nonlinear') error stop 'rising layer labels'
  if (s%minimum_height_m /= 0 .or. s%minimum_potential_v /= s%wall_potential_v) error stop 'wall is the minimum'
  if (s%similarity_minimum_excluded) error stop 'similarity test is not made for C'
  if (abs(s%wall_potential_v + 7.4454176127866125_dp) > 1.e-6_dp) error stop 'rising wall'
  if (abs(s%edge_potential_v + 2.3845776722604253_dp) > 1.e-6_dp) error stop 'rising edge'
  if (abs(s%electric_field_v_m(1) + 0.8093330245339909_dp) > 1.e-6_dp) error stop 'rising wall field'
  if (abs(s%escaping_flux_m2_s/(0.4e-6_dp/qe) - 1) > 1.e-12_dp) error stop 'all emission escapes'
  if (any(s%potential_v(2:) <= s%potential_v(:size(s%potential_v) - 1)) .or. any(s%electric_field_v_m >= 0)) &
      error stop 'rising profile'
  v0 = sqrt(qe*12/wind%electron_mass_kg)
  d = wind%ion_entry_speed_mps/v0
  if (s%wind_inward_speed_mps(1) <= 0 .or. any(s%wind_inward_speed_mps(2:) <= &
      s%wind_inward_speed_mps(:size(s%wind_inward_speed_mps) - 1))) error stop 'rising wind speeds'
  do i = 1, size(s%inward_speed_mps)
    expected = exp(-0.5_dp*(s%wind_inward_speed_mps(i)/v0 - d)**2)/sqrt(2*acos(-1.0_dp))
    if (abs(s%inward_vdf_s_m4(i)*v0/20.e6_dp - expected) > 1.e-11_dp*expected) error stop 'rising incident orbit'
  end do
  call solve_crossflow_layer(wind, s, status, message, exterior='linear')
  if (status /= SHEATH_OK .or. s%branch /= 'C' .or. s%exterior /= 'linear') error stop 'linear rising layer'
  if (abs(s%wall_potential_v + 7.435612646293678_dp) > 1.e-6_dp) error stop 'linear rising wall'
  if (abs(s%edge_potential_v + 2.4914746126385197_dp) > 1.e-6_dp) error stop 'linear rising edge'
  call solve_crossflow_layer(wind, s, status, message, exterior='other')
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'unknown edge condition'

  ! Rounded Wind mixtures with a narrow, fast third component.
  call check_beam([5581300, 501900, 6800], [11.94_dp, 65.99_dp, 0.28_dp], &
      [235, 903, 5153], 2.84_dp, -3.95012944_dp, -5.44350868_dp)
  call check_beam([5107200, 776000, 11600], [11.18_dp, 53.64_dp, 1.03_dp], &
      [302, 809, 4699], 3.74_dp, -3.21651047_dp, -5.53449415_dp)
  call check_start()
contains
  !> A start changes the way to the root, not the root: from the layer of a slightly moved sun, from a layer of the
  !! other branch, and from layers that cannot be followed.
  subroutine check_start()
    type(fixed_reservoir_input) :: day
    type(inner_layer) :: fresh(2), near(2), followed, unusable
    character(len=9), parameter :: exteriors(2) = ['nonlinear', 'linear   ']
    ! The weaker emission of the second case leaves no valley.
    real(dp), parameter :: elevation(2) = [60.0_dp, 25.0_dp], emission(2) = [64.e6_dp, 4.e6_dp]
    integer :: i, j
    do j = 1, 2
      do i = 1, 2
        call sunlit(day, elevation(i) + 0.05_dp, emission(i))
        call solve_crossflow_layer(day, near(i), status, message, exterior=exteriors(j))
        if (status /= SHEATH_OK) error stop 'nearby layer'
        call sunlit(day, elevation(i), emission(i))
        call solve_crossflow_layer(day, fresh(i), status, message, exterior=exteriors(j))
        if (status /= SHEATH_OK .or. fresh(i)%branch /= merge('A', 'C', i == 1)) error stop 'layer without start'
        call solve_crossflow_layer(day, followed, status, message, exterior=exteriors(j), start=near(i))
        call same(fresh(i), followed, 'nearby start')
        if (abs(near(i)%wall_potential_v - fresh(i)%wall_potential_v) < 1.e-3_dp) error stop 'start is not the solution'
      end do
      do i = 1, 2
        call sunlit(day, elevation(i), emission(i))
        call solve_crossflow_layer(day, followed, status, message, exterior=exteriors(j), start=near(3 - i))
        call same(fresh(i), followed, 'start of the other branch')
      end do
      ! The search is that without a start when there is nothing to follow.
      do i = 1, 3
        unusable = near(1)
        if (i == 1) unusable%speed_weights_mps(3) = 2*unusable%speed_weights_mps(3)
        if (i == 2) unusable%exterior = exteriors(3 - j)
        if (i == 3) deallocate (unusable%wind_inward_speed_mps)
        call sunlit(day, elevation(1), emission(1))
        call solve_crossflow_layer(day, followed, status, message, exterior=exteriors(j), start=unusable)
        if (status /= SHEATH_OK .or. followed%wall_potential_v /= fresh(1)%wall_potential_v) error stop 'unusable start'
      end do
    end do
  end subroutine check_start

  subroutine sunlit(day, degrees, zenith_density)
    type(fixed_reservoir_input), intent(inout) :: day
    real(dp), intent(in) :: degrees, zenith_density
    real(dp) :: sine
    sine = sin(degrees*acos(-1.0_dp)/180)
    day%ion_density_m3 = 5.e6_dp
    day%ion_entry_speed_mps = 400.e3_dp*sine
    day%ion_temperature_ev = 10.0_dp
    day%electrons = [maxwellian_electrons(5.e6_dp, 10.0_dp, 400.e3_dp*sine)]
    day%emission = maxwellian_emission(zenith_density*sine, 2.2_dp)
  end subroutine sunlit

  subroutine same(a, b, what)
    type(inner_layer), intent(in) :: a, b
    character(len=*), intent(in) :: what
    if (status /= SHEATH_OK) error stop what
    if (a%branch /= b%branch) error stop what//': branch'
    if (abs(a%wall_potential_v - b%wall_potential_v) > 1.e-6_dp) error stop what//': wall'
    if (abs(a%edge_potential_v - b%edge_potential_v) > 1.e-6_dp) error stop what//': edge'
    if (abs(a%minimum_potential_v - b%minimum_potential_v) > 1.e-6_dp) error stop what//': minimum'
    if (abs(a%electric_field_v_m(1) - b%electric_field_v_m(1)) > 1.e-6_dp*abs(a%electric_field_v_m(1))) &
        error stop what//': wall field'
    if (maxval(abs(a%inward_vdf_s_m4 - b%inward_vdf_s_m4)) > 1.e-6_dp*maxval(a%inward_vdf_s_m4)) &
        error stop what//': incident distribution'
  end subroutine same

  subroutine check_layer()
    real(dp), parameter :: eps0 = 8.8541878128e-12_dp
    real(dp) :: y, photo, area, potential, dz
    integer :: j, k
    j = minloc(s%potential_v, dim=1)
    if (abs(s%z_m(j) - s%minimum_height_m) > 1.e-12_dp) error stop 'height of minimum'
    if (abs(s%potential_v(j) - s%minimum_potential_v) > 1.e-12_dp) error stop 'voltage of minimum'
    if (any(s%electric_field_v_m(:j - 1) <= 0) .or. any(s%electric_field_v_m(j + 1:) >= 0)) error stop 'sign of field'
    area = 0
    potential = 0
    do k = 1, size(s%z_m)
      y = (s%potential_v(k) - s%minimum_potential_v)/2.2_dp
      photo = flux*sqrt(acos(-1.0_dp)/(2*tau))
      if (k < j) then
        photo = photo*exp(y)*(1 + erf(sqrt(y)))
      else
        photo = photo*erfc_scaled(sqrt(y))
      end if
      if (abs(photo - s%emitted_electron_density_m3(k)/n) > 1.e-10_dp) error stop 'two-stream photoelectrons'
      if (k == 1) cycle
      dz = s%z_m(k) - s%z_m(k - 1)
      if (dz <= 0) error stop 'layer ordering'
      area = area + dz*qe/eps0*(n - sum(s%electron_density_m3(k - 1:k))/2)
      potential = potential - dz*sum(s%electric_field_v_m(k - 1:k))/2
      if (abs(area - s%electric_field_v_m(k) + s%electric_field_v_m(1)) > 4.e-4_dp) error stop 'integrated space charge'
      if (abs(potential - s%potential_v(k) + s%wall_potential_v) > 1.e-3_dp) error stop 'integrated field'
    end do
  end subroutine check_layer

  subroutine check_beam(number, temp, speed, current, wall, expected_edge)
    integer, intent(in) :: number(3), speed(3)
    real(dp), intent(in) :: temp(3), current, wall, expected_edge
    integer :: k
    wind%electrons = [(maxwellian_electrons(real(number(k), dp), temp(k), speed(k)*1.e3_dp), k=1, 3)]
    wind%ion_density_m3 = sum(number)
    wind%ion_entry_speed_mps = dot_product(real(number, dp), real(speed, dp))*1.e3_dp/wind%ion_density_m3
    wind%ion_temperature_ev = 13.0_dp
    wind%emission = maxwellian_emission(1.0_dp, 1.47_dp)
    wind%emission = wind%emission%with_outward_flux(current*1.e-6_dp/qe, wind%electron_mass_kg)
    call solve_crossflow_layer(wind, s, status, message)
    if (status /= SHEATH_OK) error stop 'narrow beam'
    if (abs(s%wall_potential_v - wall) > 1.e-5_dp) error stop 'beam wall voltage'
    if (abs(s%edge_potential_v - expected_edge) > 1.e-5_dp) error stop 'beam edge voltage'
  end subroutine check_beam
end program test_valley
