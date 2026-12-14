! SPDX-License-Identifier: MIT
program test_steady_exterior
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  use sheath_model
  use sheath_model_valley, only: valley_model, fit_valley
  use sheath_model_steady_exterior, only: exterior_of_layer, similarity, similarity_setup, similarity_moments, &
      cell_step
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, pi = acos(-1.0_dp)
  type(fixed_reservoir_input) :: wind
  type(crossflow_exterior) :: x
  type(crossflow_sheath) :: sheath, disk
  type(crossflow_profile) :: profile
  type(exterior_plane) :: plane
  type(valley_model) :: m
  integer(i32) :: status
  character(len=256) :: message
  real(dp) :: voltage, mean
  integer :: n, low

  call check_cell_step()
  call check_cell_step_derivatives()

  wind%ion_density_m3 = 20.e6_dp
  wind%ion_entry_speed_mps = 400.e3_dp
  wind%ion_temperature_ev = 10
  wind%emission = maxwellian_emission(1.0_dp, 2.2_dp)
  wind%emission = wind%emission%with_outward_flux(36.e-6_dp/qe, wind%electron_mass_kg)

  ! A layer with an inner valley (A): the exterior rises from the edge to the wind.
  wind%electrons = [maxwellian_electrons(20.e6_dp, 7.0_dp, 400.e3_dp)]
  call solve_crossflow_exterior(wind, x, status, message)
  if (status /= SHEATH_OK) then
    print *, trim(message)
    error stop 'rising exterior'
  end if
  n = size(x%speed_mps)
  if (x%layer%branch /= 'A' .or. x%layer%exterior /= 'nonlinear') error stop 'layer of the rising exterior'
  if (x%speed_mps(1) /= 0 .or. any(x%speed_mps(2:) <= x%speed_mps(:n - 1))) error stop 'knots'
  if (x%potential_v(1) /= x%layer%edge_potential_v .or. x%potential_v(n) /= 0) error stop 'ends of the profile'
  if (any(x%potential_v(2:) < x%potential_v(:n - 1))) error stop 'the rising exterior keeps its order'
  if (x%minimum_potential_v /= x%layer%edge_potential_v .or. x%minimum_speed_mps /= 0) error stop 'lowest at the edge'
  if (abs(x%layer%edge_potential_v + 1.58525_dp) > 1.e-4_dp) error stop 'edge of the rising exterior'
  if (x%density_error > 1.e-4_dp .or. x%pressure_error_v > 2.e-3_dp .or. x%edge_mismatch > 1.e-3_dp) &
      error stop 'errors of the rising exterior'
  if (abs(interpolate(x, 1.2_dp*sqrt(qe*7/wind%electron_mass_kg)) + 0.66252_dp) > 1.e-3_dp) error stop 'rising profile'
  if (x%returned_speed_mps /= 0) error stop 'nothing returns to the edge of the rising exterior'
  call check_moments('rising')
  call check_opening('rising')

  ! The same layer under the area average over a disk and over the sphere.
  call solve_crossflow_disk(wind, disk, status, message, radius_m=1.0e6_dp, transverse_speed_mps=3.0e5_dp, &
      exterior='nonlinear')
  if (status /= SHEATH_OK) error stop 'similar disk'
  if (maxval(abs(disk%similarity%potential_v - x%potential_v)) > 1.e-12_dp) error stop 'profile behind the disk'
  if (disk%layer%wall_potential_v /= x%layer%wall_potential_v) error stop 'layer under the disk'
  if (size(disk%outward_speed_mps) /= 0 .or. .not. ieee_is_nan(disk%distribution_fraction_lower_bound)) &
      error stop 'linear outputs of the similar disk'
  call disk%exterior_voltage_at(0.0_dp, voltage, status, message)
  if (status /= SHEATH_OK .or. abs(voltage - x%layer%edge_potential_v) > 1.e-12_dp) error stop 'disk voltage at the edge'
  ! Against the profile averaged directly over the disk, at the time each point has spent over it.
  block
    real(dp), parameter :: heights(3) = [3.0e5_dp, 2.0e6_dp, 8.0e6_dp]
    real(dp) :: h, field, total, step
    integer :: i
    total = 0
    do i = 1, size(heights)
      h = heights(i)
      call disk%exterior_voltage_at(h, voltage, status, message)
      mean = disk_average(x, h, 1.0e6_dp, 3.0e5_dp)
      if (status /= SHEATH_OK .or. abs(voltage - mean) > 2.e-4_dp) error stop 'disk average of the profile'
    end do
    call disk%exterior_voltage_at(5.0e7_dp, voltage, status, message)
    if (voltage /= 0) error stop 'above the reach of the fastest front'
    ! The integral of the exterior potential and the bounds of its field.
    step = 2.0e4_dp
    do i = 1, 2500
      call disk%exterior_voltage_at((i - 0.5_dp)*step, voltage, status, message)
      total = total + voltage*step
    end do
    if (abs(total - disk%potential_integral_vm) > 1.e-4_dp*abs(total)) error stop 'integral of the disk potential'
    call disk%profile_at([0.0_dp, 1.0e3_dp, 1.0e5_dp, 1.0e6_dp, 5.0e6_dp], profile, status, message)
    if (status /= SHEATH_OK) error stop 'composite profile'
    if (abs(profile%potential_v(1) - x%layer%wall_potential_v) > 1.e-9_dp) error stop 'composite wall'
    do i = 2, 5
      field = profile%electric_field_v_m(i)
      if (field < disk%field_bounds_v_m(1) - 1.e-15_dp .or. field > disk%field_bounds_v_m(2) + 1.e-15_dp) &
          error stop 'field bounds'
    end do
  end block
  call disk%exterior_at(1.0e5_dp, plane, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'no linear distribution behind the similar exterior'
  call solve_crossflow_disk(wind, disk, status, message, exterior='smooth')
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'unknown exterior'

  ! A layer with returned electrons (B), where the linear exterior has no layer: the potential falls from
  ! the edge to a lowest point and rises to the wind.
  wind%electrons = [maxwellian_electrons(20.e6_dp, 3.5_dp, 400.e3_dp)]
  call solve_crossflow_sphere(wind, sheath, status, message)
  if (status == SHEATH_OK) error stop 'linear layer of the cold wind'
  call solve_crossflow_sphere(wind, sheath, status, message, exterior='nonlinear')
  if (status /= SHEATH_OK) then
    print *, trim(message)
    error stop 'similar sphere'
  end if
  x = sheath%similarity
  n = size(x%speed_mps)
  if (sheath%layer%branch /= 'B' .or. sheath%layer%returned_speed_mps <= 0) error stop 'layer under the sphere'
  if (abs(sheath%layer%wall_potential_v - 9.41105_dp) > 1.e-4_dp) error stop 'wall under the sphere'
  if (abs(x%minimum_potential_v + 0.0994_dp) > 2.e-3_dp) error stop 'lowest exterior potential'
  if (abs(x%minimum_speed_mps/sqrt(qe*3.5_dp/wind%electron_mass_kg) - 0.7_dp) > 0.11_dp) error stop 'place of the lowest'
  if (x%minimum_potential_v >= x%layer%edge_potential_v) error stop 'the exterior falls from the edge'
  if (x%density_error > 1.e-4_dp .or. x%pressure_error_v > 2.e-3_dp .or. x%edge_mismatch > 1.e-3_dp) &
      error stop 'errors of the falling exterior'
  ! The exterior orbits return the slowest emitted electrons below a speed of their own.
  if (abs(x%returned_speed_mps/x%layer%returned_speed_mps - 1) > 1.e-2_dp) error stop 'returned speed of the exterior'
  call check_moments('falling')
  call check_opening('falling')
  call sheath%exterior_voltage_at(0.0_dp, voltage, status, message)
  if (abs(voltage - sheath%layer%edge_potential_v) > 1.e-12_dp) error stop 'sphere voltage at the edge'
  call sheath%exterior_voltage_at(3.0e6_dp, voltage, status, message)
  if (voltage >= sheath%layer%edge_potential_v .or. voltage < x%minimum_potential_v) error stop 'sphere below the edge'

  ! Binned emission has no exterior profile.
  block
    real(dp) :: edges(3)
    edges = [0.0_dp, 2.0_dp, 6.0_dp]
    wind%electrons = [maxwellian_electrons(20.e6_dp, 12.0_dp, 400.e3_dp)]
    wind%emission = binned_emission(edges, [1.5e14_dp, 0.7e14_dp])
    call solve_crossflow_exterior(wind, x, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'binned emission'
    ! A failure leaves nothing of an earlier result.
    if (allocated(x%speed_mps) .or. allocated(x%layer%potential_v) .or. x%minimum_potential_v /= 0 .or. &
        x%density_error /= 0 .or. len_trim(x%layer%branch) /= 0) error stop 'result of a failure'
    call solve_crossflow_sphere(wind, sheath, status, message, exterior='nonlinear')
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'binned emission under the sphere'
    if (allocated(sheath%similarity%speed_mps) .or. allocated(sheath%layer%potential_v)) &
        error stop 'sheath of a failure'
  end block

contains

  !> Inverse of s - log(1 + s) = k in cell_step on both branches around the |r| = 0.25 switch, plus turning.
  subroutine check_cell_step()
    real(dp), parameter :: ys(8) = [0.10_dp, 0.10_dp, 0.50_dp, 0.20_dp, -0.10_dp, -0.10_dp, -0.50_dp, -0.20_dp]
    real(dp), parameter :: expected(8) = [0.25_dp, 0.29_dp, 0.05_dp, 1.50_dp, -0.21_dp, -0.25_dp, -0.05_dp, -0.70_dp]
    real(dp), parameter :: turn_y(2) = [0.27_dp, -0.23_dp]
    real(dp), parameter :: tol = 2.e-14_dp
    real(dp) :: y, target_out, d, out, ky, kout
    logical :: turned
    integer :: i

    do i = 1, size(ys)
      y = ys(i)
      target_out = expected(i)
      d = (target_out - log(1.0_dp + target_out)) - (y - log(1.0_dp + y))
      call cell_step(y, 1.0_dp, d, out, turned)
      if (turned) error stop 'cell_step unexpected turn'
      if (.not. (abs(out - target_out) < tol)) error stop 'cell_step branch accuracy'
    end do

    do i = 1, size(turn_y)
      y = turn_y(i)
      ky = y - log(1.0_dp + y)
      call cell_step(y, 1.0_dp, -1.0_dp, out, turned)
      if (.not. turned) error stop 'cell_step expected turn'
      if (out*y >= 0.0_dp .or. out <= -1.0_dp) error stop 'cell_step turned branch'
      kout = out - log(1.0_dp + out)
      if (.not. (abs(kout - ky) < tol)) error stop 'cell_step turned invariant'
    end do

    ! Below y = -g the inverse changes variables at m = 1. Check both directions.
    d = (4.0_dp + log(4.0_dp)) - (0.25_dp + log(0.25_dp))
    call cell_step(-5.0_dp, 1.0_dp, d, out, turned)
    if (turned .or. .not. (abs(out + 1.25_dp) < tol)) error stop 'cell_step near separatrix'
    call cell_step(1.25_dp, -1.0_dp, d, out, turned)
    if (turned .or. .not. (abs(out - 5.0_dp) < tol)) error stop 'cell_step large negative speed'
  end subroutine check_cell_step

  !> Derivatives of cell_step with respect to y and g against central finite differences away from branch
  !! boundaries, covering both signs of the slope (and zero slope), turns, and both sides of y = -g.
  subroutine check_cell_step_derivatives()
    real(dp), parameter :: ys(9) = [0.6_dp, -0.3_dp, 0.12_dp, 0.4_dp, -2.2_dp, -0.5_dp, -0.35_dp, 1.8_dp, 0.6_dp]
    real(dp), parameter :: gs(9) = [0.8_dp, 0.8_dp, 0.8_dp, 0.8_dp, 0.8_dp, -0.7_dp, -0.7_dp, -0.7_dp, 0.0_dp]
    real(dp), parameter :: ds(9) = [0.3_dp, 0.15_dp, 0.01_dp, -0.5_dp, -0.5_dp, -0.25_dp, 0.4_dp, 0.3_dp, 0.25_dp]
    logical, parameter :: turns(9) = [.false., .false., .false., .true., .false., .false., .true., .false., .false.]
    real(dp), parameter :: h = 1.e-6_dp, tol = 1.e-7_dp
    real(dp) :: out, da, dg, out_p, out_m, da_fd, dg_fd
    logical :: turned, turned_p, turned_m
    integer :: i

    do i = 1, size(ys)
      call cell_step(ys(i), gs(i), ds(i), out, turned, da, dg)
      if (turned .neqv. turns(i)) error stop 'cell_step derivative turn flag'

      call cell_step(ys(i) + h, gs(i), ds(i), out_p, turned_p)
      call cell_step(ys(i) - h, gs(i), ds(i), out_m, turned_m)
      if ((turned_p .neqv. turned) .or. (turned_m .neqv. turned)) error stop 'cell_step y-step crossed turn'
      da_fd = (out_p - out_m)/(2.0_dp*h)
      if (.not. (abs(da - da_fd) < tol*(1.0_dp + abs(da)))) error stop 'cell_step da derivative'

      call cell_step(ys(i), gs(i) + h, ds(i), out_p, turned_p)
      call cell_step(ys(i), gs(i) - h, ds(i), out_m, turned_m)
      if ((turned_p .neqv. turned) .or. (turned_m .neqv. turned)) error stop 'cell_step g-step crossed turn'
      dg_fd = (out_p - out_m)/(2.0_dp*h)
      if (.not. (abs(dg - dg_fd) < tol*(1.0_dp + abs(dg)))) error stop 'cell_step dg derivative'
    end do
  end subroutine check_cell_step_derivatives

  !> Potential [V] of the profile at a speed [m/s].
  real(dp) function interpolate(e, speed) result(value)
    type(crossflow_exterior), intent(in) :: e
    real(dp), intent(in) :: speed
    integer :: k
    value = 0
    if (speed >= e%speed_mps(size(e%speed_mps))) return
    k = count(e%speed_mps <= speed)
    value = e%potential_v(k) + (e%potential_v(k + 1) - e%potential_v(k))*(speed - e%speed_mps(k))/ &
        (e%speed_mps(k + 1) - e%speed_mps(k))
  end function interpolate

  !> Mean over a disk of the profile at height over the time since the flow entered the disk.
  real(dp) function disk_average(e, height, radius, flow) result(value)
    type(crossflow_exterior), intent(in) :: e
    real(dp), intent(in) :: height, radius, flow
    integer, parameter :: count = 600
    real(dp) :: across, chord, along
    integer :: i, j
    value = 0
    do i = 1, count
      across = radius*(2*(i - 0.5_dp)/count - 1)
      chord = 2*sqrt(radius**2 - across**2)
      do j = 1, count
        along = chord*(j - 0.5_dp)/count
        value = value + chord*interpolate(e, height*flow/along)
      end do
    end do
    value = value*(2*radius/count)/count/(pi*radius**2)
  end function disk_average

  !> Quasi-neutrality and the conservation of the electron flux, which the fit does not impose, at the knots.
  subroutine check_moments(name)
    character(len=*), intent(in) :: name
    type(inner_layer) :: layer
    type(similarity) :: s
    real(dp), allocatable :: xi(:), phi(:), density(:), flux(:), stress(:)
    real(dp), allocatable :: previous(:), original(:)
    real(dp), parameter :: weight = 0.03_dp
    logical :: ok
    call fit_valley(wind, .false., m, layer, status, message)
    if (status /= SHEATH_OK) error stop 'layer for the moments'
    allocate (xi(0:n - 1), phi(0:n - 1), density(0:n - 1), flux(0:n - 1), stress(0:n - 1))
    xi = x%speed_mps/m%v0
    phi = x%potential_v/m%temp
    low = minloc(phi, dim=1) - 1
    call similarity_setup(m, layer, xi, low, s)
    call similarity_moments(s, phi, 0, n - 1, density, flux, stress, ok)
    if (.not. ok) error stop 'orbits of '//name
    if (abs(maxval(abs(density - 1)) - x%density_error) > 1.e-6_dp) error stop 'density error of '//name
    if (maxval(abs(flux - m%drift)) > 1.e-4_dp) error stop 'electron flux of '//name
    if (maxval(abs(phi - (stress - m%far_stress)))*m%temp > x%pressure_error_v + 1.e-9_dp) error stop 'stress of '//name

    ! A trial tied with the previous cost must reach the full acceptance test, even when the knots
    ! are evaluated in a different order and the partial sum rounds upwards.
    previous = [density - 1, weight*(phi - (stress - m%far_stress))]
    original = [density, flux, stress]
    call similarity_moments(s, phi, 0, n - 1, density, flux, stress, ok, previous=previous, weight=weight)
    if (.not. ok) error stop 'premature rejection of '//name
    if (any([density, flux, stress] /= original)) error stop 'reordered moments of '//name
  end subroutine check_moments

  !> A step of the fit held at zero leaves a flat cell. The boundary between the electrons from its two sides is
  !! at rest there and moves with the slope once the step opens: the derivatives are those of the opening,
  !! which decide whether the fit keeps holding the step. Against the moments with the step opened.
  subroutine check_opening(name)
    character(len=*), intent(in) :: name
    real(dp), parameter :: h = 1.e-7_dp
    type(inner_layer) :: layer
    type(similarity) :: s
    real(dp), allocatable :: xi(:), phi(:), other(:), density(:), flux(:), stress(:), opened(:), pressure(:)
    real(dp), allocatable :: dd(:, :), ds(:, :), ddensity(:), dstress(:)
    real(dp) :: sense
    logical :: ok
    integer :: j, k, held
    call fit_valley(wind, .false., m, layer, status, message)
    if (status /= SHEATH_OK) error stop 'layer for the opening'
    allocate (xi(0:n - 1), phi(0:n - 1), other(0:n - 1), density(0:n - 1), flux(0:n - 1), stress(0:n - 1))
    allocate (opened(0:n - 1), pressure(0:n - 1), ddensity(0:n - 1), dstress(0:n - 1))
    allocate (dd(0:n - 1, n - 2), ds(0:n - 1, n - 2))
    xi = x%speed_mps/m%v0
    phi = x%potential_v/m%temp
    low = minloc(phi, dim=1) - 1
    call similarity_setup(m, layer, xi, low, s)
    call similarity_moments(s, phi, 0, n - 1, density, flux, stress, ok, dd, ds)
    if (.not. ok) error stop 'orbits for the opening of '//name
    held = 0
    do k = 1, n - 2
      if (phi(k) /= phi(k - 1) .or. .not. phi(k) < phi(n - 1)) cycle
      held = held + 1
      ! The step k moves the knots from k on that are below the wind, away from the knot before it.
      sense = merge(-1.0_dp, 1.0_dp, k <= low)
      other = phi
      ddensity = 0
      dstress = 0
      do j = k, n - 2
        if (.not. phi(j) < phi(n - 1)) cycle
        other(j) = phi(j) + sense*h
        ddensity = ddensity + sense*dd(:, j)
        dstress = dstress + sense*ds(:, j)
      end do
      if (abs(ddensity(k)) < 1.e-2_dp) error stop 'the opening changes the density at first order: '//name
      call similarity_moments(s, other, 0, n - 1, opened, flux, pressure, ok)
      if (.not. ok) error stop 'orbits of the opened step of '//name
      if (maxval(abs((opened - density)/h - ddensity)) > 2.e-4_dp) error stop 'density with the opened step of '//name
      if (maxval(abs((pressure - stress)/h - dstress)) > 2.e-4_dp) error stop 'stress with the opened step of '//name
    end do
    if (held == 0) error stop 'no held step in '//name
  end subroutine check_opening
end program test_steady_exterior
