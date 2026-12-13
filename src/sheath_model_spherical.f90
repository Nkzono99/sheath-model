! SPDX-License-Identifier: MIT
!> Steady linear response of the magnetized quasineutral exterior of a sphere.
!! The emerging distribution is specified at the outer edge of the magnetic
!! transition. No boundary condition is imposed on the material wall here.
module sheath_model_spherical
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, pi, qe, electron_mass
  use sheath_model_quadrature, only: gauss_legendre_unit, dawson
  use sheath_model_geometry, only: magnetic_connection
  use sheath_model_gyro, only: gyro_frame, make_gyro_frame
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  implicit none
  private
  public :: spherical_response, linear_spherical_response

  !> Potentials are relative to the wind, excluding the motional field.
  !! The edge is the present footprint. Multiply outward flux per density
  !! by wind density to obtain guiding-centre number flux per unit area.
  !! Mode speeds are along line%outward in the wind frame. Each mode
  !! originates at one column of source_positions_m. Signed contributions
  !! add to potential_v at the observer. The lower bound is a grazing ray.
  !! Mismatch fractions integrate the absolute change of the emerging
  !! distribution from the wind, normalized by the full upstream density.
  type :: spherical_response
    real(dp) :: potential_v, edge_potential_v, edge_outward_flux_per_density_mps, edge_mismatch_fraction
    real(dp) :: minimum_phase_speed_mps
    real(dp), allocatable :: phase_speed_mps(:), source_positions_m(:, :), source_mismatch_fraction(:), contribution_v(:)
  end type spherical_response

contains
  !> One upstream Maxwellian. Truncate the emerging Maxwellian to speeds
  !! outward in the local moving frame. By default its center follows
  !! each footprint. If specified, outward_center_mps is a signed center
  !! along line%outward in the body frame (zero for a stationary source).
  !! It includes reflected and emitted particles. gyro_emission instead
  !! uses the escaping shape of a Maxwellian on the body with a thin,
  !! monotone retarding sheath and no wind reflection. Normalization
  !! still follows from the exterior. Check the sheath separately.
  !! Ion density is constant.
  !! Requires weak departures from the wind, high ion Mach number
  !! and electron gyroradii small
  !! relative to the scale of the exterior. Numerical tests do not check
  !! these physical assumptions.
  subroutine linear_spherical_response(line, electron_temperature_ev, outward_temperature_ev, result, status, message, &
      outward_center_mps, gyro_emission, electron_mass_kg)
    type(magnetic_connection), intent(in) :: line
    real(dp), intent(in) :: electron_temperature_ev, outward_temperature_ev
    type(spherical_response), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: outward_center_mps, electron_mass_kg
    logical, intent(in), optional :: gyro_emission
    integer, parameter :: orders(3) = [48, 72, 108]
    integer :: i
    real(dp) :: mass, ratio, v0, current(4), previous(4), parallel, center
    logical :: valid, have_previous, gyro
    mass = electron_mass
    if (present(electron_mass_kg)) mass = electron_mass_kg
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a convecting magnetic connection on the inflow side.'
    if (.not. line%connected) return
    if (.not. ieee_is_finite(line%age_s) .or. line%parallel_inflow_mps <= 0) return
    message = 'Require positive finite temperatures and electron mass.'
    if (.not. all(ieee_is_finite([electron_temperature_ev, outward_temperature_ev, mass]))) return
    if (min(electron_temperature_ev, outward_temperature_ev, mass) <= 0) return
    ratio = outward_temperature_ev/electron_temperature_ev
    v0 = sqrt(qe*electron_temperature_ev/mass)
    if (.not. all(ieee_is_finite([ratio, v0])) .or. min(ratio, v0) <= 0) return
    center = 0
    gyro = .false.
    if (present(gyro_emission)) gyro = gyro_emission
    message = 'Gyro emission fixes the surface Maxwellian to the body.'
    if (gyro .and. present(outward_center_mps)) return
    if (present(outward_center_mps)) then
      message = 'Require a finite outward center.'
      if (.not. ieee_is_finite(outward_center_mps)) return
      center = outward_center_mps
    end if
    if (gyro .or. present(outward_center_mps)) then
      parallel = dot_product(line%footpoint_velocity_mps, line%outward) - line%parallel_inflow_mps
      center = (center - parallel)/v0
    end if
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Transverse drift outside resolved thermal range.'
    if (gyro .and. norm2(line%convection_mps) > 10*v0*sqrt(ratio)) return
    message = 'Outgoing center exceeds resolved wind speeds.'
    if (abs(center) > 11) return
    previous = 0
    have_previous = .false.
    message = 'Spherical response quadratures do not agree.'
    do i = 1, size(orders)
      call response(line, electron_temperature_ev, ratio, v0, center, present(outward_center_mps) .or. gyro, &
          gyro, orders(i), result, valid)
      if (.not. valid) then
        have_previous = .false.
        cycle
      end if
      current = [result%potential_v/electron_temperature_ev, result%edge_potential_v/electron_temperature_ev, &
          result%edge_outward_flux_per_density_mps/v0, result%edge_mismatch_fraction]
      if (.not. all(ieee_is_finite(current))) return
      if (have_previous .and. all(abs(current - previous) <= 1.e-7_dp + 2.e-6_dp*abs(previous))) then
        status = SHEATH_OK
        message = ''
        return
      end if
      previous = current
      have_previous = .true.
    end do
  end subroutine linear_spherical_response

  subroutine response(line, temperature, ratio, v0, center, prescribed, gyro, n, result, valid)
    type(magnetic_connection), intent(in) :: line
    real(dp), intent(in) :: temperature, ratio, v0, center
    logical, intent(in) :: prescribed, gyro
    integer, intent(in) :: n
    type(spherical_response), intent(out) :: result
    logical, intent(out) :: valid
    real(dp) :: x(n), w(n), radius, height, motion(3), speed, c, a, d0, gap, tangent, increment, pmin
    real(dp) :: span, delta, p, q, root, flight, cosine, source(3), u, d, edge, flux, mode
    real(dp) :: speeds(n), sources(3, n), contributions(n), mismatch(n)
    type(gyro_frame) :: frame
    logical :: resolved
    integer :: j, count
    valid = .false.
    call gauss_legendre_unit(n, x, w)
    radius = norm2(line%footpoint_m)
    height = line%distance_m/radius
    motion = line%convection_mps/v0
    speed = norm2(motion)
    c = dot_product(line%normal, line%outward)
    if (speed <= 0 .or. c <= 0) return
    a = dot_product(line%normal, motion)/speed
    d0 = line%parallel_inflow_mps/v0
    ! The intersection discriminant in the plane of convection and
    ! field is quadratic in p. The larger root is the grazing ray.
    gap = height*(2*c + height)
    tangent = speed*hypot(a, c)*sqrt(gap)
    increment = (tangent - speed*a*height)/c**2
    pmin = d0 + increment
    result%minimum_phase_speed_mps = v0*pmin
    result%edge_potential_v = 0
    result%edge_outward_flux_per_density_mps = 0
    result%edge_mismatch_fraction = 0
    if (d0 < 11) then
      if (gyro) frame = make_gyro_frame(line, line%normal, motion/sqrt(ratio))
      call edge_response(d0, ratio, center, prescribed, frame, x, w, resolved, result%edge_mismatch_fraction, &
          edge=edge, flux=flux)
      if (.not. resolved) return
      result%edge_potential_v = temperature*edge
      result%edge_outward_flux_per_density_mps = v0*c*flux
    end if
    count = 0
    ! Truncate only the Gaussian tails in speed. No length cutoff.
    span = max(0.0_dp, 11*sqrt(1 + ratio) + max(0.0_dp, center) - pmin)
    do j = 1, n
      if (span == 0 .or. d0 >= 11) exit
      delta = span*x(j)**3
      p = pmin + delta
      q = increment + delta - speed*a/c
      root = sqrt(delta*(c**2*delta + 2*tangent))
      if (height == 0) then
        flight = 0
        cosine = c
      else
        flight = gap/(speed*a + (c + height)*q + root)
        cosine = ((c + height)*speed**2 - speed*a*q + q*root)/(speed**2 + q**2)
      end if
      source = line%normal - c*line%outward - flight*motion + cosine*line%outward
      if (.not. all(ieee_is_finite(source))) return
      if (cosine <= 0 .or. abs(norm2(source) - 1) > 1.e-9_dp) return
      ! Normal velocity is the square root of the discriminant.
      ! Convert it to parallel speed in the moving footprint frame.
      u = root/cosine
      d = p - u
      if (d < -1.e-12_dp) return
      if (d >= 11) cycle
      count = count + 1
      if (gyro) frame = make_gyro_frame(line, source, motion/sqrt(ratio))
      call edge_response(max(d, 0.0_dp), ratio, center, prescribed, frame, x, w, resolved, mismatch(count), u=u, mode=mode)
      if (.not. resolved) return
      speeds(count) = v0*p
      sources(:, count) = radius*source
      contributions(count) = temperature*(3*span*x(j)**2*w(j))*mode
    end do
    result%phase_speed_mps = speeds(:count)
    result%source_positions_m = sources(:, :count)
    result%source_mismatch_fraction = mismatch(:count)
    result%contribution_v = contributions(:count)
    result%potential_v = sum(result%contribution_v)
    valid = .true.
  end subroutine response

  pure elemental real(dp) function gaussian(p)
    real(dp), intent(in) :: p
    gaussian = exp(-0.5_dp*p**2)/sqrt(2*pi)
  end function gaussian

  !> Upper boundary value of the Cauchy transform of M'(v).
  pure elemental complex(dp) function dispersion(p)
    real(dp), intent(in) :: p
    dispersion = cmplx(sqrt(2.0_dp)*p*dawson(p/sqrt(2.0_dp)) - 1, -pi*p*gaussian(p), dp)
  end function dispersion

  !> Integral of the truncated shape from start to infinity.
  pure real(dp) function outward_tail(offset, ratio, start)
    real(dp), intent(in) :: offset, ratio, start
    real(dp) :: x
    x = (start - offset)/sqrt(2*ratio)
    if (offset < 0) then
      outward_tail = exp(-0.5_dp*start*(start - 2*offset)/ratio)*erfc_scaled(x)
    else
      outward_tail = erfc(x)
    end if
    outward_tail = sqrt(pi*ratio/2)*outward_tail
  end function outward_tail

  !> Split the absolute difference at all positive crossings of two Gaussians.
  pure real(dp) function mismatch_fraction(d, offset, ratio, amplitude)
    real(dp), intent(in) :: d, offset, ratio, amplitude
    real(dp) :: a, b, c, disc, q, r1, r2, s, tail, previous, points(3)
    integer :: j
    a = 0.5_dp*(1 - 1/ratio)
    b = d + offset/ratio
    c = log(amplitude*sqrt(2*pi)) + 0.5_dp*(d*d - max(offset, 0.0_dp)**2/ratio)
    disc = b*b - 4*a*c
    r1 = 0
    r2 = 0
    if (disc > 0) then
      q = -0.5_dp*(b + sign(sqrt(disc), b))
      if (a /= 0) r1 = q/a
      r2 = c/q
    end if
    points = [max(0.0_dp, r1, r2), max(0.0_dp, min(r1, r2)), 0.0_dp]
    tail = 0
    mismatch_fraction = 0
    do j = 1, 3
      s = points(j)
      previous = tail
      tail = amplitude*outward_tail(offset, ratio, s) - 0.5_dp*erfc((s + d)/sqrt(2.0_dp))
      mismatch_fraction = mismatch_fraction + abs(tail - previous)
    end do
  end function mismatch_fraction

  pure function legendre_values(x, n) result(p)
    real(dp), intent(in) :: x
    integer, intent(in) :: n
    real(dp) :: p(0:n)
    integer :: j
    p(0) = 1
    p(1) = x
    do j = 2, n
      p(j) = ((2*j - 1)*x*p(j - 1) - (j - 1)*p(j - 2))/j
    end do
  end function legendre_values

  ! Integrate the signed interpolant at the Gauss nodes, splitting its
  ! primitive at bracketed zeros. Taking abs before the sum would leave
  ! the quadrature with a corner at each distribution crossing.
  pure real(dp) function sampled_mismatch(x, w, f)
    real(dp), intent(in) :: x(:), w(:), f(:)
    real(dp) :: coef(0:size(x) - 1), moment(0:size(x) - 1), p(0:size(x)), midpoint, lo, hi, previous, value
    integer :: i, j, n
    n = size(x)
    moment = 0
    do i = 1, n
      moment = moment + w(i)*f(i)*legendre_values(2*x(i) - 1, n - 1)
    end do
    do i = 0, n - 1
      coef(i) = (2*i + 1)*moment(i)
    end do
    previous = 0
    sampled_mismatch = 0
    do i = 1, n - 1
      if ((f(i) < 0) .eqv. (f(i + 1) < 0)) cycle
      lo = 2*x(i) - 1
      hi = 2*x(i + 1) - 1
      do j = 1, 28
        midpoint = (hi + lo)/2
        if ((dot_product(coef, legendre_values(midpoint, n - 1)) < 0) .eqv. (f(i) < 0)) then
          lo = midpoint
        else
          hi = midpoint
        end if
      end do
      midpoint = (hi + lo)/2
      p = legendre_values(midpoint, n)
      value = (moment(0)*(midpoint + 1) + dot_product(moment(1:), p(2:) - p(:n - 2)))/2
      sampled_mismatch = sampled_mismatch + abs(value - previous)
      previous = value
    end do
    sampled_mismatch = sampled_mismatch + abs(moment(0) - previous)
  end function sampled_mismatch

  !> Solve D a + M' PV int a(s)/(s-u) ds = h at one source.
  !! d is the parallel drift relative to the moving footprint. Compute
  !! either the local pressure change and normalization or a single mode.
  pure subroutine edge_response(d, ratio, center, prescribed, frame, x, w, resolved, mismatch, edge, flux, u, mode)
    real(dp), intent(in) :: d, ratio, center, x(:), w(:)
    logical, intent(in) :: prescribed
    type(gyro_frame), intent(in) :: frame
    logical, intent(out) :: resolved
    real(dp), intent(out) :: mismatch
    real(dp), intent(out), optional :: edge, flux, mode
    real(dp), intent(in), optional :: u
    real(dp) :: y(size(x)), measure(size(x)), s(0:size(x)), quad(0:size(x)), m(0:size(x))
    real(dp) :: dm(0:size(x)), emitted(0:size(x)), h(0:size(x)), kernel(0:size(x))
    real(dp) :: limit, alpha, amplitude, v, mv, dmv, hv, fv, slope, smooth, offset, exact, norm
    real(dp) :: ds(size(x)), fx(1), t(2), step, derivative, tolerance
    integer :: k, power
    limit = 11*max(1.0_dp, sqrt(ratio)) + max(0.0_dp, center)
    ! Resolve the gyro-averaged square-root cusp at zero.
    power = merge(4, 3, frame%enabled)
    s(0) = 0
    s(1:) = limit*x**power
    ds = power*limit*x**(power - 1)*w
    y = (d + 11)*x**3
    measure = 3*(d + 11)*x**2*w*gaussian(d - y)/abs(dispersion(d - y))**2
    alpha = -atan2(aimag(dispersion(d)), real(dispersion(d), dp))/pi
    ! W(s)/s = s^(alpha-1) times a regular factor. Integrate the
    ! singular endpoint term by analytic subtraction, also for small alpha.
    quad(1:) = ds*s(1:)**(alpha - 1)
    quad(0) = limit**alpha/alpha - sum(quad(1:))
    do k = 0, size(x)
      quad(k) = quad(k)*exp(dot_product(measure, log(y + s(k))))
    end do
    m = gaussian(d + s)
    dm = -(d + s)*m
    ! Normalize the shape at the peak on the outgoing half-line.
    offset = merge(center - d, 0.0_dp, prescribed)
    emitted = exp(-0.5_dp*((s - max(offset, 0.0_dp))**2 - 2*s*min(offset, 0.0_dp))/ratio)
    ! Voltage convergence alone can miss a narrow, displaced peak.
    resolved = .false.
    exact = outward_tail(offset, ratio, 0.0_dp)
    if (abs(dot_product(ds, emitted(1:)) - exact) > 1.e-6_dp*exact) return
    if (frame%enabled) emitted = emitted*frame%factor(s/sqrt(ratio), size(x))
    norm = dot_product(quad, emitted)
    if (norm <= 0) return
    amplitude = dot_product(quad, m)/norm
    if (.not. ieee_is_finite(amplitude) .or. amplitude <= 0) return
    resolved = .true.
    h = amplitude*emitted - m
    if (frame%enabled) then
      mismatch = sampled_mismatch(x, w, h(1:)*(ds/w))
    else
      mismatch = mismatch_fraction(d, offset, ratio, amplitude)
    end if
    if (present(edge)) edge = dot_product(quad, h*s)
    if (present(flux)) flux = amplitude*dot_product(ds, s(1:)*emitted(1:))
    if (.not. present(mode) .or. .not. present(u)) return
    v = d + u
    mv = gaussian(v)
    dmv = -v*mv
    fv = amplitude*exp(-0.5_dp*((u - max(offset, 0.0_dp))**2 - 2*u*min(offset, 0.0_dp))/ratio)
    derivative = -fv*(u - offset)/ratio
    tolerance = 2.e-8_dp
    if (frame%enabled) then
      fx = frame%factor([u/sqrt(ratio)], size(x))
      fv = fv*fx(1)
      tolerance = min(tolerance, 1.e-6_dp*u)
      if (any(abs(s - u) < tolerance)) then
        step = 1.e-5_dp*min(sqrt(ratio), u)
        t = [u - step, u + step]
        t = frame%factor(t/sqrt(ratio), size(x))* &
            exp(-0.5_dp*((t - max(offset, 0.0_dp))**2 - 2*t*min(offset, 0.0_dp))/ratio)
        derivative = amplitude*(t(2) - t(1))/(2*step)
      end if
    end if
    hv = fv - mv
    ! int W M'/s = -1 and int W h/s = 0 remove the moving pole.
    slope = (v**2 - 1)*mv*hv - dmv*(derivative - dmv)
    do k = 0, size(x)
      if (abs(s(k) - u) < tolerance) then
        kernel(k) = slope
      else
        kernel(k) = (dm(k)*hv - dmv*h(k))/(s(k) - u)
      end if
    end do
    smooth = exp(dot_product(measure, log(y + u)))
    mode = u**(1 - alpha)/(smooth*abs(dispersion(v))**2)*dot_product(quad, kernel)
  end subroutine edge_response
end module sheath_model_spherical
