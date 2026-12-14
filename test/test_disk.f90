! SPDX-License-Identifier: MIT
program test_disk
  use sheath_model
  use, intrinsic :: ieee_exceptions, only: ieee_get_flag, ieee_set_flag, ieee_invalid, ieee_support_flag
  implicit none
  type(fixed_reservoir_input) :: wind
  type(crossflow_sheath) :: disk
  type(exterior_plane) :: p
  real(dp), parameter :: n = 5.e6_dp, t = 10._dp, speed = 4.e5_dp, radius = 1.e6_dp, flow = 3.e5_dp
  real(dp), parameter :: qe = 1.602176634e-19_dp, flux = 4.5e-6_dp/qe, dh = radius*1.e-5_dp
  real(dp), parameter :: heights(*) = [0._dp, 0.19_dp, 1._dp, 3._dp, 200._dp]
  real(dp) :: v0, b, barrier, expected, wall, x(0:81), bins(81), left, right, height, last
  real(dp) :: net, integrated
  real(dp), allocatable :: v(:), w(:), g(:), mw(:)
  integer :: i
  logical :: invalid
  integer(i32) :: status
  character(len=256) :: message

  call disk%exterior_at(0._dp, p, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'unsolved disk'
  wind%ion_density_m3 = n
  wind%ion_entry_speed_mps = speed
  wind%ion_temperature_ev = t
  allocate (wind%electrons(-1:-1))
  wind%electrons(-1) = maxwellian_electrons(n, t, speed)
  wind%emission = maxwellian_emission(flux/sqrt(2.2_dp*qe/(2*acos(-1._dp)*wind%electron_mass_kg)), 2.2_dp)
  call solve_crossflow_disk(wind, disk, status, message, radius, 0._dp)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'aligned flow has no transverse exit'
  call solve_crossflow_disk(wind, disk, status, message, 0._dp, flow)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'zero disk radius'
  if (ieee_support_flag(ieee_invalid)) call ieee_set_flag(ieee_invalid, .false.)
  call solve_crossflow_disk(wind, disk, status, message, radius, flow)
  call success()
  if (ieee_support_flag(ieee_invalid)) then
    call ieee_get_flag(ieee_invalid, invalid)
    if (invalid) error stop 'invalid operation in steady disk'
  end if
  call disk%exterior_voltage_at(-1._dp, left, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'inside the sheath'
  v0 = sqrt(t*qe/wind%electron_mass_kg)
  associate (a => disk%layer)
    wall = a%wall_potential_v
    if (abs(wall - 3.577387774_dp) > 1.e-7_dp) error stop 'floating wall'
    if (abs(a%minimum_height_m - 21.37900912_dp) > 1.e-6_dp) error stop 'distance to minimum'
    if (abs(sum(disk%mode_voltage_v) - a%edge_potential_v) > 1.e-7_dp) error stop 'edge match'
    barrier = wall - a%minimum_potential_v
    b = sqrt(2*qe*(a%edge_potential_v - a%minimum_potential_v)/wind%electron_mass_kg)
    expected = flux*exp(-barrier/2.2_dp)
    if (abs(a%escaping_flux_m2_s/expected - 1) > 1.e-10_dp) error stop 'escape'
    if (abs(sum(disk%outward_weights_mps*disk%outward_speed_mps*disk%outward_vdf_s_m4, &
        disk%outward_speed_mps > b)/expected - 1) > 1.e-10_dp) error stop 'transmission'
    v = [-a%inward_speed_mps, disk%outward_speed_mps]/v0
    w = [a%speed_weights_mps, disk%outward_weights_mps]/v0
    mw = exp(-0.5_dp*(v + speed/v0)**2)/sqrt(2*acos(-1._dp))
    if (disk%field_bounds_v_m(2) /= 0) error stop 'field sign'
    if (disk%distribution_fraction_lower_bound < 0.7_dp) error stop 'mean distribution bound'
    last = -huge(1._dp)
    do i = 1, size(heights)
      height = heights(i)*radius
      call disk%exterior_at(height, p, status, message)
      call success()
      g = [p%inward_vdf_s_m4, p%outward_vdf_s_m4]*v0/n
      if (minval(g) < 0) error stop 'negative mean f'
      if (abs(0.5_dp*sum(w*abs(g - mw)) - p%mismatch_fraction) > 1.e-11_dp) error stop 'wind mismatch'
      if (abs(sum(g*w) - 1) > 3.e-7_dp) error stop 'neutral plane'
      if (abs(sum(g*w*v) + speed/v0) > 1.e-7_dp) error stop 'current at plane'
      if (abs(sum((g - mw)*w*v**2) - p%potential_v/t) > 1.e-7_dp) error stop 'stress at plane'
      if (p%potential_v < last .or. p%field_v_m < disk%field_bounds_v_m(1)) error stop 'field bound'
      last = p%potential_v
      if (height == 0) then
        ! Kinetic energy flux relative to the analytic drifting wind,
        ! plus electric work. The mean distance to the upwind rim is 8 R/(3 pi).
        net = t*(sum(g*w*v**3) + speed/v0*(3 + (speed/v0)**2)) + 2*speed/v0*p%potential_v
        expected = (8/(3*acos(-1._dp)))*(v0/flow)*net
        integrated = disk%potential_integral_vm
        if (abs(integrated/radius - expected) > 1.e-6_dp) error stop 'integrated potential from normal energy'
      end if
      if (height == radius) then
        call disk%exterior_voltage_at(height - dh, left, status, message)
        call success()
        call disk%exterior_voltage_at(height + dh, right, status, message)
        call success()
        if (abs(p%field_v_m - (left - right)/(2*dh)) > 1.e-13_dp) error stop 'field from potential'
        if (abs(p%mismatch_fraction - 0.11294490462_dp) > 1.e-8_dp) error stop 'distribution at one radius'
      end if
    end do
    if (last /= 0 .or. p%mismatch_fraction /= 0) error stop 'wind limit'
  end associate
  call disk%exterior_at(radius, p, status, message)
  call success()
  call check_profile()
  call check_projection(.false.)
  x = [(real(i, dp), i=0, 81)]
  bins = flux*(exp(-x(:80)/2.2_dp) - exp(-x(1:)/2.2_dp))
  wind%emission = binned_emission(x, bins)
  call solve_crossflow_disk(wind, disk, status, message, 3*radius, 2*flow)
  call success()
  if (abs(disk%layer%wall_potential_v - wall) > 1.e-7_dp) error stop 'binned source'
  call disk%exterior_at(1.5_dp*radius, p, status, message)
  call success()
  if (abs(p%potential_v - 0.5_dp*(left + right)) > 1.e-6_dp) error stop 'scaled height'
  if (abs(1.5_dp*p%field_v_m - (left - right)/(2*dh)) > 1.e-12_dp) error stop 'scaled field'
  if (abs(disk%potential_integral_vm/integrated - 1.5_dp) > 1.e-6_dp) error stop 'integral scales as radius / speed'
  wind%emission = maxwellian_emission(flux/sqrt(2.2_dp*qe/(2*acos(-1._dp)*wind%electron_mass_kg)), 2.2_dp)
  call solve_crossflow_sphere(wind, disk, status, message, radius, flow, 0._dp)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'no illuminated cap'
  call solve_crossflow_sphere(wind, disk, status, message, radius, flow, 1.1_dp)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'solar cosine'
  call solve_crossflow_sphere(wind, disk, status, message, radius, flow, 0.6_dp)
  call success()
  if (abs(disk%layer%wall_potential_v - wall) > 1.e-7_dp) error stop 'inner solution shared'
  if (abs(disk%potential_integral_vm/radius + 8.049542001_dp) > 1.e-7_dp) error stop 'sphere potential integral'
  if (disk%distribution_fraction_lower_bound < 0.7_dp) error stop 'sphere distribution bound'
  call disk%exterior_at(radius, p, status, message)
  call success()
  if (abs(p%potential_v + 2.23176199_dp) > 1.e-7_dp) error stop 'sphere potential'
  if (abs(p%mismatch_fraction - 0.0986726343_dp) > 1.e-8_dp) error stop 'sphere distribution'
  g = [p%inward_vdf_s_m4, p%outward_vdf_s_m4]*v0/n
  if (abs(sum(g*w) - 1) > 3.e-7_dp) error stop 'sphere charge'
  if (abs(sum(g*w*v) + speed/v0) > 1.e-7_dp) error stop 'sphere current'
  if (abs(sum((g - mw)*w*v**2) - p%potential_v/t) > 1.e-7_dp) error stop 'sphere pressure'
  call disk%exterior_voltage_at(radius - dh, left, status, message)
  call success()
  call disk%exterior_voltage_at(radius + dh, right, status, message)
  call success()
  if (abs(p%field_v_m - (left - right)/(2*dh)) > 1.e-13_dp) error stop 'sphere field'
  call check_profile()
  call check_projection(.true.)
  call check_rising_layer()
  print '(a)', 'steady disk and sphere checks passed'
contains
  subroutine check_rising_layer()
    type(crossflow_profile) :: profile
    real(dp), parameter :: n0 = 2.e7_dp, j0 = .4e-6_dp/qe
    real(dp) :: floor, collected
    wind%ion_density_m3 = n0
    wind%electrons(-1) = maxwellian_electrons(n0, 12._dp, speed)
    wind%emission = maxwellian_emission(j0/sqrt(2.2_dp*qe/(2*acos(-1._dp)*wind%electron_mass_kg)), 2.2_dp)
    call solve_crossflow_sphere(wind, disk, status, message, radius, flow, 0.6_dp)
    call success()
    associate (l => disk%layer)
      if (l%minimum_height_m /= 0 .or. l%minimum_potential_v /= l%wall_potential_v) error stop 'wall minimum'
      if (abs(l%wall_potential_v + 7.43561268_dp) > 1.e-5_dp) error stop 'rising potential'
      if (abs(l%electric_field_v_m(1) + .80029837_dp) > 1.e-5_dp) error stop 'rising field'
      if (abs(l%escaping_flux_m2_s/j0 - 1) > 1.e-10_dp) error stop 'rising flux'
      floor = sqrt(2*qe*(l%edge_potential_v - l%wall_potential_v)/wind%electron_mass_kg)
      collected = sum(l%inward_speed_mps*l%speed_weights_mps*l%inward_vdf_s_m4, mask=l%inward_speed_mps > floor)
      if (abs((collected - j0)/(n0*speed) - 1) > 1.e-7_dp) error stop 'rising current'
      call disk%profile_at([0._dp, 5._dp, 20._dp, radius, 1000*radius], profile, status, message)
      call success()
      if (any(profile%potential_v(2:) <= profile%potential_v(:4))) error stop 'rising column'
    end associate
    wind%electrons(-1) = maxwellian_electrons(n0, 1.25_dp, speed)
    wind%emission = maxwellian_emission(.5_dp*j0/sqrt(2.2_dp*qe/(2*acos(-1._dp)*wind%electron_mass_kg)), 2.2_dp)
    call solve_crossflow_sphere(wind, disk, status, message, 1737400._dp, speed, sqrt(.5_dp))
    call success()
    if (abs(disk%distribution_fraction_lower_bound - .0109131984_dp) > 1.e-6_dp) error stop 'tail from emission'
  end subroutine

  subroutine check_projection(sphere)
    logical, intent(in) :: sphere
    type(projection_weights) :: q
    real(dp), allocatable :: values(:)
    integer :: j, k
    k = size(disk%mode_voltage_v)
    allocate (values(k + 1))
    values(k + 1) = 0
    do j = k, 1, -1
      values(j) = disk%mode_voltage_v(j) + values(j + 1)
    end do
    if (sphere) then
      call sphere_projection_weights(disk%outward_speed_mps, radius, radius, flow, 0.6_dp, q, status, message)
    else
      call disk_projection_weights(disk%outward_speed_mps, radius, radius, flow, q, status, message)
    end if
    call success()
    if (size(q%mean) /= k + 1 .or. minval(q%mean) < 0) error stop 'projection positivity'
    if (abs(sum(q%mean) - 1) > 1.e-13_dp) error stop 'constant density'
    if (abs(radius*sum(q%field_per_m)) > 1.e-13_dp) error stop 'constant voltage'
    if (abs(dot_product(q%mean, values) - p%potential_v) > 1.e-12_dp) error stop 'projected voltage'
    if (abs(dot_product(q%field_per_m, values) - p%field_v_m) > 1.e-15_dp) error stop 'projected field'
    call disk_projection_weights([flow], 0._dp, radius, flow, q, status, message)
    call success()
    if (any(q%mean /= [1._dp, 0._dp])) error stop 'start of the first interval'
    call sphere_projection_weights([flow], 4*radius, radius, flow, 1._dp, q, status, message)
    call success()
    if (any(q%mean /= [0._dp, 1._dp])) error stop 'last interval to infinity'
    call disk_projection_weights([flow, flow], radius, radius, flow, q, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'coincident speed boundaries'
    call disk_projection_weights([real(dp) ::], radius, radius, flow, q, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'empty projection'
    call sphere_projection_weights([flow], radius, radius, flow, -1._dp, q, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'invalid illumination for the projection'
  end subroutine

  subroutine check_profile()
    type(crossflow_profile) :: column
    real(dp), parameter :: eps0 = 8.8541878128e-12_dp
    real(dp) :: z(8), sigma
    call disk%profile_at([0._dp, 0._dp], column, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'duplicate profile levels'
    call disk%profile_at([0._dp], column, status, message)
    call success()
    if (size(column%cell_charge_c_m3) /= 0) error stop 'single level'
    z = [0._dp, 5._dp, disk%layer%minimum_height_m, 60._dp, 1.e3_dp, 1.e5_dp, radius, 1000*radius]
    call disk%profile_at(z, column, status, message)
    call success()
    if (abs(column%potential_v(1) - wall) > 1.e-7_dp) error stop 'wall voltage'
    if (column%potential_v(8) /= 0 .or. column%electric_field_v_m(8) /= 0) error stop 'wind at great height'
    if (abs(column%potential_v(7) - p%potential_v) > 1.e-12_dp) error stop 'composite exterior'
    if (abs(column%electric_field_v_m(7) - p%field_v_m) > 1.e-12_dp) error stop 'composite exterior field'
    if (minval(column%cell_electron_density_m3) <= 0) error stop 'nonpositive cell density'
    sigma = eps0*column%electric_field_v_m(1)
    if (abs(sum(column%cell_charge_c_m3*(z(2:) - z(:7)))/sigma + 1) > 1.e-12_dp) error stop 'column charge'
    if (maxval(abs((n - column%cell_electron_density_m3)*qe - column%cell_charge_c_m3)) > 1.e-25_dp) &
        error stop 'column density'
  end subroutine
  subroutine success()
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'steady disk'
    end if
  end subroutine
end program
