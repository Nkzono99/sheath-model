! SPDX-License-Identifier: MIT
program test_steady_exterior
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  use sheath_model
  use sheath_model_valley, only: valley_model, fit_valley
  use sheath_model_steady_exterior, only: exterior_of_layer, similarity, similarity_setup, similarity_moments, &
      similarity_fit, cell_step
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
  integer :: n, low, k

  call check_cell_step()
  call check_cell_step_derivatives()
  call check_hot_type_a()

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
  ! It may fall below the edge only so gently that no electron returns: flat first cell, down to the lowest
  ! knot with -phi'(xi) <= xi/4 and then up. At 7 eV the fall is below a microvolt.
  low = minloc(x%potential_v, dim=1)
  if (x%potential_v(2) /= x%potential_v(1)) error stop 'flat first cell of the rising exterior'
  if (any(x%potential_v(2:low) > x%potential_v(1:low - 1)) .or. any(x%potential_v(low + 1:) < x%potential_v(low:n - 1))) &
      error stop 'the rising exterior keeps its order'
  mean = sqrt(qe*7/wind%electron_mass_kg)
  do k = 2, low
    if ((x%potential_v(k - 1) - x%potential_v(k))/7 > &
        (x%speed_mps(k) - x%speed_mps(k - 1))*x%speed_mps(k - 1)/(4*mean**2) + 1.e-12_dp) error stop 'gentle fall'
  end do
  if (x%minimum_potential_v < x%layer%edge_potential_v - 1.e-6_dp .or. x%minimum_potential_v /= x%potential_v(low)) &
      error stop 'lowest at the edge'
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

  ! The outgoing and returning velocities of a binned source share
  ! the same trial barrier. The cumulative exponential is exact up to
  ! the last bin, where its negligible tail falls smoothly to zero.
  block
    integer, parameter :: bins = 16
    real(dp) :: edges(0:bins), tail(0:bins), counts(bins)
    type(crossflow_exterior) :: thermal
    integer :: j
    edges = [(80._dp*(real(j, dp)/bins)**2, j=0, bins)]
    tail = 36.e-6_dp/qe*exp(-edges/2.2_dp)
    tail(bins) = 0
    counts = tail(:bins - 1) - tail(1:)
    wind%emission = binned_emission(edges, counts)
    thermal = x
    call solve_crossflow_exterior(wind, x, status, message)
    if (status /= SHEATH_OK) error stop message
    if (x%layer%branch /= 'B' .or. x%layer%returned_flux_m2_s <= 0) error stop 'binned return band'
    if (abs(x%layer%wall_potential_v - thermal%layer%wall_potential_v) > 1.e-5_dp .or. &
        maxval(abs(x%potential_v - thermal%potential_v)) > 5.e-6_dp) error stop 'binned cold wind'
    if (abs(x%returned_speed_mps/x%layer%returned_speed_mps - 1) > 1.e-2_dp) error stop 'binned return speed'
    call check_moments('binned return')
    call check_opening('binned return')
    call check_source()
    call check_bin_derivatives()
    wind%electrons = [maxwellian_electrons(20.e6_dp, 12.0_dp, 400.e3_dp)]
    wind%emission = binned_emission([0._dp, 2._dp, 6._dp], [1.5e14_dp, 0.7e14_dp])
    call solve_crossflow_disk(wind, disk, status, message, exterior='nonlinear')
    if (status /= SHEATH_OK) error stop message
    if (disk%layer%branch /= 'A') error stop 'binned nonlinear disk'
    call disk%exterior_voltage_at(0._dp, voltage, status, message)
    if (status /= SHEATH_OK .or. abs(voltage - disk%layer%edge_potential_v) > 1.e-12_dp) error stop 'binned disk edge'
    ! An invalid source still clears all fields from a previous solution.
    wind%emission = binned_emission([0._dp, 2._dp, 6._dp], [0._dp, 0._dp])
    call solve_crossflow_exterior(wind, x, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'empty binned emission'
    if (allocated(x%speed_mps) .or. allocated(x%layer%potential_v) .or. x%minimum_potential_v /= 0 .or. &
        x%density_error /= 0 .or. len_trim(x%layer%branch) /= 0) error stop 'result of a failure'
    call solve_crossflow_sphere(wind, sheath, status, message, exterior='nonlinear')
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'empty binned emission under the sphere'
    if (allocated(sheath%similarity%speed_mps) .or. allocated(sheath%layer%potential_v)) &
        error stop 'sheath of a failure'
  end block

contains

  !> Above a hot Type A layer, the exterior may fall gently below the edge without returning any electron.
  !! Verify zero returned speed, the no-return slope bound, smaller residuals than the monotone fit,
  !! independence from the starting profile, and the analytic Jacobian when the valley-mirror orbit turns.
  subroutine check_hot_type_a()
    real(dp), parameter :: rising(*) = [0.0_dp, 0.02_dp, 0.05_dp, 0.1_dp, 0.15_dp, 0.2_dp, 0.3_dp, 0.4_dp, 0.5_dp, &
        0.65_dp, 0.8_dp, 1.0_dp, 1.2_dp, 1.4_dp, 1.6_dp, 1.8_dp, 2.0_dp, 2.25_dp, 2.5_dp, 2.75_dp, 3.0_dp, 3.25_dp, &
        3.5_dp, 3.75_dp, 4.0_dp, 4.5_dp, 5.5_dp, 6.5_dp]
    real(dp), parameter :: weight = 0.03_dp, held = 1.e-12_dp
    type(fixed_reservoir_input) :: hot
    type(crossflow_exterior) :: ext
    type(valley_model) :: mv
    type(inner_layer) :: layer
    type(similarity) :: s
    real(dp), allocatable :: xi(:), phi(:), ref(:), density(:), flux(:), stress(:), upper(:)
    real(dp) :: edge, returned, mono_density, mono_pressure, start_fracs(2)
    logical :: converged, ok
    logical, allocatable :: tried(:)
    integer :: nk, low_k, k, iter, flat, start_idx, start_lows(2)
    integer(i32) :: st
    character(len=256) :: msg

    hot%ion_density_m3 = 20.e6_dp
    hot%ion_entry_speed_mps = 400.e3_dp
    hot%ion_temperature_ev = 10
    hot%electrons = [maxwellian_electrons(20.e6_dp, 30.0_dp, 400.e3_dp)]
    hot%emission = maxwellian_emission(1.0_dp, 2.2_dp)
    hot%emission = hot%emission%with_outward_flux(36.e-6_dp/qe, hot%electron_mass_kg)

    call solve_crossflow_exterior(hot, ext, st, msg)
    if (st /= SHEATH_OK) then
      print *, trim(msg)
      error stop 'hot Type A exterior'
    end if
    if (ext%layer%branch /= 'A' .or. ext%layer%returned_speed_mps /= 0) error stop 'hot Type A layer'
    if (ext%returned_speed_mps /= 0) error stop 'hot Type A returns no electron'
    if (ext%minimum_potential_v >= ext%layer%edge_potential_v .or. ext%minimum_speed_mps <= 0) &
        error stop 'hot Type A dips gently below the edge'

    call fit_valley(hot, .false., mv, layer, st, msg)
    if (st /= SHEATH_OK) error stop 'hot Type A valley'

    ! The first cell may not fall and every falling cell obeys -phi'(xi) <= xi(k-1)/4.
    nk = size(ext%speed_mps) - 1
    allocate (xi(0:nk), ref(0:nk), density(0:nk), flux(0:nk), stress(0:nk))
    xi = ext%speed_mps/mv%v0
    ref = ext%potential_v/mv%temp
    low_k = minloc(ref, dim=1) - 1
    if (low_k < 2) error stop 'hot Type A minimum knot'
    if (abs(ref(1) - ref(0)) > 1.e-14_dp) error stop 'hot Type A flat first cell'
    do k = 1, low_k
      if (ref(k - 1) - ref(k) > (xi(k) - xi(k - 1))*xi(k - 1)/4.0_dp + 1.e-12_dp) &
          error stop 'hot Type A slope bound'
    end do

    call similarity_setup(mv, layer, xi, low_k, s)
    call similarity_moments(s, ref, 0, nk, density, flux, stress, ok, returned=returned)
    if (.not. ok) error stop 'hot Type A moments'
    if (returned /= 0.0_dp) error stop 'hot Type A returned speed'
    if (abs(maxval(abs(density - 1)) - ext%density_error) > 1.e-6_dp) error stop 'hot Type A density error'
    ! The flux is not imposed: with a density error away from the edge it follows the continuity of the
    ! similar layer, d(flux)/dxi = -xi d(density)/dxi (flux counted toward the surface).
    returned = 0
    do k = 1, nk
      returned = returned - 0.5_dp*(xi(k) + xi(k - 1))*(density(k) - density(k - 1))
      if (abs(flux(k) - flux(0) - returned) > 2.e-4_dp) error stop 'hot Type A electron flux'
    end do
    if (abs(flux(nk) - mv%drift) > 1.e-4_dp) error stop 'hot Type A flux of the wind'

    ! Compare against the monotone (low = 0) fit on the same layer.
    block
      integer :: nm
      real(dp), allocatable :: xim(:), phim(:), dm(:), fm(:), sm(:)
      nm = size(rising) - 1
      allocate (xim(0:nm), phim(0:nm), dm(0:nm), fm(0:nm), sm(0:nm))
      xim = rising
      edge = layer%edge_potential_v/mv%temp
      phim = edge*exp(-(xim/1.245_dp)**1.41_dp)
      phim(nm) = 0
      call similarity_setup(mv, layer, xim, 0, s)
      call similarity_fit(s, phim, weight, converged, iter)
      if (.not. converged) error stop 'hot Type A monotone baseline'
      call similarity_moments(s, phim, 0, nm, dm, fm, sm, ok)
      if (.not. ok) error stop 'hot Type A monotone moments'
      mono_density = maxval(abs(dm - 1))
      mono_pressure = maxval(abs(phim - (sm - mv%far_stress)))*mv%temp
    end block
    if (ext%density_error >= mono_density) &
        error stop 'hot Type A density error not improved over monotone fit'
    if (ext%pressure_error_v >= mono_pressure) &
        error stop 'hot Type A pressure error not improved over monotone fit'

    ! Two very different feasible starts (narrow/shallow and wide/deep).
    edge = layer%edge_potential_v/mv%temp
    start_lows = [minloc(abs(xi - 0.05_dp), dim=1) - 1, minloc(abs(xi - 1.0_dp), dim=1) - 1]
    start_fracs = [0.2_dp, 0.9_dp]
    allocate (phi(0:nk), tried(0:nk), upper(nk - 1))
    do start_idx = 1, 2
      low_k = start_lows(start_idx)
      phi(0) = edge
      do k = 1, low_k
        phi(k) = phi(k - 1) - start_fracs(start_idx)*(xi(k) - xi(k - 1))*xi(k - 1)/4.0_dp
      end do
      phi(low_k + 1:) = phi(low_k)*exp(-((xi(low_k + 1:) - xi(low_k))/1.245_dp)**1.41_dp)
      phi(nk) = 0
      tried = .false.
      do
        call similarity_setup(mv, layer, xi, low_k, s)
        upper = huge(1.0_dp)
        do k = 1, min(low_k, nk - 1)
          upper(k) = (xi(k) - xi(k - 1))*xi(k - 1)/4.0_dp
        end do
        call similarity_fit(s, phi, weight, converged, iter, upper=upper)
        if (.not. converged) error stop 'hot Type A alternate start did not converge'
        tried(low_k) = .true.
        flat = 0
        do k = low_k, 2, -1
          if (phi(k - 1) - phi(k) > held) exit
          flat = flat + 1
        end do
        if (flat == 0) then
          do k = low_k + 1, nk - 1
            if (phi(k) - phi(k - 1) > held) exit
            flat = flat - 1
          end do
        end if
        if (flat == 0) exit
        if (tried(low_k - flat)) exit
        low_k = low_k - flat
      end do
      call similarity_moments(s, phi, 0, nk, density, flux, stress, ok, returned=returned)
      if (.not. ok .or. returned /= 0.0_dp) error stop 'hot Type A alternate start moments'
      ! No exact quasi-neutral profile exists in this family; the fit finds the least residual near its start.
      ! The solver starts from the monotone fit, and other starts must not reach a smaller residual.
      if (hypot(maxval(abs(density - 1)), weight*maxval(abs(phi - (stress - mv%far_stress)))) < &
          hypot(ext%density_error, weight*ext%pressure_error_v/mv%temp)) error stop 'hot Type A better fit from another start'
    end do

    call check_dip_derivatives(mv)
  end subroutine check_hot_type_a

  !> Check the analytic Jacobian of similarity_moments on a gently falling profile above a valley (b > 0)
  !! where the valley-mirror orbit turns in the falling region, producing both outgoing and incoming breaks.
  subroutine check_dip_derivatives(mv)
    type(valley_model), intent(in) :: mv
    integer, parameter :: nk = 5
    real(dp), parameter :: h = 1.e-6_dp
    real(dp), parameter :: xi(0:nk) = [0.0_dp, 0.05_dp, 0.12_dp, 0.45_dp, 1.0_dp, 2.0_dp]
    type(similarity) :: sim
    type(inner_layer) :: layer
    real(dp) :: phi(0:nk), plus(0:nk), minus(0:nk), d(0:nk), f(0:nk), p(0:nk)
    real(dp) :: dp1(0:nk), dm1(0:nk), pp(0:nk), pm(0:nk), dd(0:nk, nk - 1), ds(0:nk, nk - 1)
    real(dp) :: returned
    logical :: ok
    integer :: j
    layer%edge_potential_v = -0.20_dp*mv%temp
    layer%minimum_potential_v = -0.2242_dp*mv%temp
    layer%wall_potential_v = -0.15_dp*mv%temp
    phi = [-0.20_dp, -0.20_dp, -0.2007_dp, -0.210_dp, -0.10_dp, 0.0_dp]
    call similarity_setup(mv, layer, xi, 3, sim)
    call similarity_moments(sim, phi, 0, nk, d, f, p, ok, dd, ds, returned=returned)
    if (.not. ok .or. returned /= 0.0_dp) error stop 'dip derivative orbits'
    do j = 2, nk - 1
      plus = phi
      minus = phi
      plus(j) = plus(j) + h
      minus(j) = minus(j) - h
      call similarity_moments(sim, plus, 0, nk, dp1, f, pp, ok)
      if (.not. ok) error stop 'dip derivative forward'
      call similarity_moments(sim, minus, 0, nk, dm1, f, pm, ok)
      if (.not. ok) error stop 'dip derivative backward'
      if (.not. (maxval(abs((dp1 - dm1)/(2*h) - dd(:, j))) < 3.e-5_dp)) error stop 'dip density Jacobian'
      if (.not. (maxval(abs((pp - pm)/(2*h) - ds(:, j))) < 3.e-5_dp)) error stop 'dip stress Jacobian'
    end do
  end subroutine check_dip_derivatives

  !> Verify the curvature of log tails and the final polynomial against
  !! differences, and reintegrate the differential flux in every bin.
  subroutine check_source()
    use sheath_model_fixed_emission, only: fixed_emission
    use sheath_model_quadrature, only: gauss_legendre_unit
    integer, parameter :: nb = 6
    real(dp), parameter :: e(0:nb) = [.25_dp, .5_dp, 1.4_dp, 2._dp, 3.5_dp, 9._dp, 11._dp]
    real(dp), parameter :: f(nb) = [1._dp, 4._dp, 0._dp, .8_dp, .04_dp, 0._dp]
    type(fixed_emission) :: src
    real(dp) :: u(32), w(32), h, t, measured, exact, integral, differential
    integer :: i, j
    call src%initialize(binned_emission(e, f), wind%electron_mass_kg, 1._dp)
    if (abs(src%energy_scale() - dot_product(f, (e(1:) + e(:nb - 1))/2)/sum(f)) > 1.e-13_dp) error stop 'emission scale'
    call src%differential_with_slope(.1_dp, differential, exact)
    if (differential /= 0 .or. exact /= 0) error stop 'below spectrum'
    call src%differential_with_slope(9.5_dp, differential, exact)
    if (differential /= 0 .or. exact /= 0) error stop 'above spectrum'
    call gauss_legendre_unit(size(u), u, w)
    do i = 1, nb
      h = 1.e-6_dp*(e(i) - e(i - 1))
      integral = 0
      do j = 1, size(u)
        t = e(i - 1) + (e(i) - e(i - 1))*u(j)
        measured = (src%differential(t + h) - src%differential(t - h))/(2*h)
        call src%differential_with_slope(t, differential, exact)
        if (differential /= src%differential(t)) error stop 'differential with derivative'
        if (.not. (abs(measured - exact) < 2.e-7_dp*max(1._dp, abs(exact)))) error stop 'binned spectral derivative'
        integral = integral + w(j)*differential
      end do
      if (abs(integral*(e(i) - e(i - 1)) - f(i)) > 1.e-11_dp) error stop 'integrated spectrum'
    end do
  end subroutine

  !> Check the full Jacobian of density and stress on strictly sloped
  !! profiles. The final bin clips the derivative at the join, producing
  !! a jump in the outgoing distribution. In the falling case the
  !! corresponding orbit turns, moving an inward discontinuity too.
  subroutine check_bin_derivatives()
    integer, parameter :: nk = 5
    real(dp), parameter :: h = 1.e-6_dp
    real(dp), parameter :: xi(0:nk) = [0._dp, .08_dp, .2_dp, .45_dp, .9_dp, 1.8_dp]
    type(similarity) :: sim
    type(inner_layer) :: layer
    real(dp) :: phi(0:nk), plus(0:nk), minus(0:nk), d(0:nk), f(0:nk), p(0:nk)
    real(dp) :: dp1(0:nk), dm1(0:nk), pp(0:nk), pm(0:nk), dd(0:nk, nk - 1), ds(0:nk, nk - 1)
    logical :: ok
    integer :: j, k
    layer%wall_potential_v = 0
    layer%minimum_potential_v = 0
    layer%edge_potential_v = 0
    call m%source%initialize(binned_emission([0._dp, .05_dp, .2_dp, 1.5_dp], [.03_dp, .02_dp, .001_dp]), &
        wind%electron_mass_kg, 1._dp)
    do k = 0, 2, 2
      phi = [-.28_dp, -.24_dp, -.2_dp, -.14_dp, -.08_dp, 0._dp]
      if (k == 2) phi(:2) = [.06_dp, -.06_dp, -.2_dp]
      call similarity_setup(m, layer, xi, k, sim)
      call similarity_moments(sim, phi, 0, nk, d, f, p, ok, dd, ds)
      if (.not. ok) error stop 'bin derivative orbits'
      do j = 1, nk - 1
        plus = phi
        minus = phi
        plus(j) = plus(j) + h
        minus(j) = minus(j) - h
        call similarity_moments(sim, plus, 0, nk, dp1, f, pp, ok)
        if (.not. ok) error stop 'bin derivative forward'
        call similarity_moments(sim, minus, 0, nk, dm1, f, pm, ok)
        if (.not. ok) error stop 'bin derivative backward'
        if (.not. (maxval(abs((dp1 - dm1)/(2*h) - dd(:, j))) < 3.e-5_dp)) error stop 'bin density Jacobian'
        if (.not. (maxval(abs((pp - pm)/(2*h) - ds(:, j))) < 3.e-5_dp)) error stop 'bin stress Jacobian'
      end do
    end do
  end subroutine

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
      ! Without returned electrons the first cell may not fall: its step is held at the bound, not at zero.
      if (k == 1 .and. k <= low .and. x%layer%returned_speed_mps == 0) cycle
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
