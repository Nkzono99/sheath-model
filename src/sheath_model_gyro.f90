! SPDX-License-Identifier: MIT
!> Escape of an isotropic surface Maxwellian through a uniform oblique field.
!! The footpoint translates tangentially. In its frame the motional field
!! vanishes and only a subset of the launch phases reach the exterior.
module sheath_model_gyro
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe, electron_mass, pi
  use sheath_model_geometry, only: magnetic_connection
  use sheath_model_emission, only: emission_source, validate_emission, emitted_fluxes
  use sheath_model_quadrature, only: gauss_legendre_unit
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  implicit none
  private
  public :: gyro_escape, maxwellian_gyro_escape
  public :: gyro_frame, make_gyro_frame

  !> Number fluxes per material surface area. Integrate the reduced
  !! distribution over parallel velocity with weight u * (normal . outward)
  !! to obtain outward_flux_m2_s. Magnetic returns crossed the barrier.
  type :: gyro_escape
    real(dp), allocatable :: outward_vdf_s_m4(:)
    real(dp) :: outward_flux_m2_s, magnetic_return_flux_m2_s, barrier_return_flux_m2_s
  end type gyro_escape

  ! Shared internally with the spherical exterior. Velocities in units
  ! of the emission thermal speed. x and y are the two components of
  ! the convective velocity normal to the field in a rotating basis.
  type :: gyro_frame
    logical :: enabled = .false.
    real(dp) :: cotangent = 0, x = 0, y = 0
  contains
    procedure :: factor
  end type gyro_frame

contains

  pure function make_gyro_frame(line, normal, motion) result(frame)
    type(magnetic_connection), intent(in) :: line
    real(dp), intent(in) :: normal(3), motion(3)
    type(gyro_frame) :: frame
    real(dp) :: b(3), e1(3), e2(3), cosine, sine
    frame%enabled = .true.
    b = line%outward
    cosine = dot_product(normal, b)
    e1 = normal - cosine*b
    sine = norm2(e1)
    if (sine < 32*epsilon(sine) .or. norm2(motion) == 0) return
    e1 = e1/sine
    e2 = line%field_polarity*[b(2)*e1(3) - b(3)*e1(2), b(3)*e1(1) - b(1)*e1(3), b(1)*e1(2) - b(2)*e1(1)]
    frame%cotangent = cosine/sine
    frame%x = dot_product(motion, e1)
    frame%y = dot_product(motion, e2)
  end function make_gyro_frame

  ! Angle-averaged Maxwellian at given perpendicular speed r > a.
  ! Start at the minimum of a*theta+r*sin(theta). The last escaping
  ! launch is tangent one minimum later. Subsequent minima are higher.
  pure real(dp) function partial_turn(a, r, x, y, g, w)
    real(dp), intent(in) :: a, r, x, y, g(:), w(:)
    real(dp) :: b, lo, hi, phase, t(size(g)), cs(size(g)), sn(size(g)), vx(size(g)), vy(size(g)), weight(size(g))
    integer :: k
    b = sqrt((r - a)*(r + a))
    lo = 0
    hi = 2*pi
    if (a < 0.25_dp*r) hi = hi*sqrt(a/r)
    do k = 1, 50
      phase = (lo + hi)/2
      if (a*(2*pi - phase + sin(phase)) > 2*b*sin(phase/2)**2) then
        lo = phase
      else
        hi = phase
      end if
    end do
    t = g*((lo + hi)/2)
    cs = cos(t)
    sn = sin(t)
    vx = -a*cs + b*sn
    vy = -b*cs - a*sn
    ! The phase Jacobian is proportional to the outward normal speed.
    weight = (a*(1 - cs) + b*sn)*w
    partial_turn = dot_product(weight, exp(-0.5_dp*((vx + x)**2 + (vy + y)**2)))/sum(weight)
  end function partial_turn

  ! Perpendicular integral multiplying the body-centred parallel Gaussian.
  ! Split in radius at a, below which the whole turn escapes.
  pure function factor(self, u, order) result(values)
    class(gyro_frame), intent(in) :: self
    real(dp), intent(in) :: u(:)
    integer, intent(in) :: order
    real(dp) :: values(size(u)), g(order/2), w(order/2), node(order/2 + 4), wt(order/2 + 4)
    real(dp) :: vx(order/2), vy(order/2), cs(order/2), sn(order/2)
    real(dp) :: limit, cap, span, a, r, mean
    integer :: i, j
    values = 1
    if (self%cotangent == 0) return
    call gauss_legendre_unit(size(g), g, w)
    call gauss_legendre_unit(size(node), node, wt)
    cs = cos(2*pi*g)
    sn = sin(2*pi*g)
    limit = 10 + hypot(self%x, self%y)
    do i = 1, size(u)
      a = u(i)*self%cotangent
      cap = min(a, limit)
      span = limit - cap
      values(i) = 0
      do j = 1, size(node)
        if (a > 0) then
          r = cap*node(j)
          vx = -r*cs
          vy = -r*sn
          mean = dot_product(w*(1 + vx/a), exp(-0.5_dp*((vx + self%x)**2 + (vy + self%y)**2)))
          values(i) = values(i) + cap*wt(j)*r*mean
        end if
        if (span <= 0) cycle
        r = cap + span*node(j)**4
        if (a > 0 .and. r > a) then
          mean = partial_turn(a, r, self%x, self%y, g, w)
        else
          ! Limit from positive speeds at the grazing orbit.
          mean = exp(-0.5_dp*(self%x**2 + (self%y - r)**2))
        end if
        values(i) = values(i) + 4*span*node(j)**3*wt(j)*r*mean
      end do
    end do
  end function factor

  !> Escaping gyro-averaged phase density at nonnegative parallel speeds
  !! relative to the moving footpoint. potential_drop_v is wall minus
  !! exterior for a thin monotone retarding sheath (default zero).
  !! Assume no gyromotion in the sheath, uniform B and only the motional
  !! electric field outside. Requires gyroradii small on macroscopic scales.
  !! The return is absorbed. This does not solve for a floating potential.
  subroutine maxwellian_gyro_escape(line, emission, parallel_speed_mps, result, status, message, &
      potential_drop_v, electron_mass_kg)
    type(magnetic_connection), intent(in) :: line
    type(emission_source), intent(in) :: emission
    real(dp), intent(in) :: parallel_speed_mps(:)
    type(gyro_escape), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: potential_drop_v, electron_mass_kg
    integer, parameter :: orders(3) = [48, 72, 108]
    integer :: i, n
    real(dp) :: sigma, motion(3), cosine, offset, low, span, transmitted, total, fraction, drop, mass
    real(dp), allocatable :: x(:), w(:), u(:), f(:), current(:), previous(:)
    type(gyro_frame) :: frame
    call validate_emission(emission, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a connected line and Maxwellian emission.'
    if (.not. line%connected .or. emission%is_binned()) return
    message = 'Require a nonempty vector of finite nonnegative parallel speeds.'
    if (size(parallel_speed_mps) == 0 .or. .not. all(ieee_is_finite(parallel_speed_mps))) return
    if (any(parallel_speed_mps < 0)) return
    mass = electron_mass
    if (present(electron_mass_kg)) mass = electron_mass_kg
    drop = 0
    if (present(potential_drop_v)) drop = potential_drop_v
    message = 'Require a nonnegative drop and positive electron mass.'
    if (.not. all(ieee_is_finite([drop, mass])) .or. drop < 0 .or. mass <= 0) return
    sigma = sqrt(qe*emission%mean_normal_energy()/mass)
    message = 'Thermal speed out of range.'
    if (.not. ieee_is_finite(sigma) .or. sigma <= 0) return
    motion = line%convection_mps/sigma
    cosine = dot_product(line%normal, line%outward)
    offset = dot_product(motion, line%normal)/cosine
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Transverse drift outside resolved thermal range.'
    if (.not. ieee_is_finite(offset) .or. norm2(motion) > 10) return
    frame = make_gyro_frame(line, line%normal, motion)
    low = max(0.0_dp, offset - 10)
    span = max(0.0_dp, offset) + 10 - low
    message = 'Gyro escape quadratures do not agree.'
    do i = 1, size(orders)
      n = orders(i)
      allocate (x(n), w(n))
      call gauss_legendre_unit(n, x, w)
      u = [low + span*x**2, parallel_speed_mps/sigma]
      f = frame%factor(u, n)*exp(-0.5_dp*(u - offset)**2)
      fraction = cosine*dot_product(2*span*x*w, u(:n)*f(:n))
      if (frame%cotangent == 0) fraction = min(1.0_dp, cosine)
      current = [fraction, f(n + 1:)]
      if (.not. all(ieee_is_finite(current))) return
      if (i > 1 .and. fraction >= 0 .and. fraction <= 1 + 1.e-9_dp) then
        if (all(abs(current - previous) <= 1.e-9_dp + 2.e-7_dp*abs(previous))) then
          call emitted_fluxes(emission, mass, drop, total, transmitted, result%barrier_return_flux_m2_s)
          fraction = min(1.0_dp, fraction)
          result%outward_flux_m2_s = fraction*transmitted
          result%magnetic_return_flux_m2_s = (1 - fraction)*transmitted
          result%outward_vdf_s_m4 = f(n + 1:)*(transmitted/sigma**2)
          status = SHEATH_OK
          message = ''
          return
        end if
      end if
      previous = current
      deallocate (x, w)
    end do
  end subroutine maxwellian_gyro_escape
end module sheath_model_gyro
