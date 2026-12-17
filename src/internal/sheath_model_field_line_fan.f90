! SPDX-License-Identifier: MIT
!> Finite Debye length in the rarefaction fan of a moving intersection.
!! Independent check on the sonic estimate. Close the cold ion response
!! locally along the tangent rays. The ion trajectories and the reflected
!! electron modes do not feed back into the positions of these rays.
module sheath_model_field_line_fan
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe, eps0
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE, SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_field_line, only: field_line_input, validate_field_line, validate_oblique_cone
  implicit none
  private
  public :: field_line_fan, solve_fan

  !> Heights start at the neutral entrance to the inner layer and end at
  !! the head of the simple wave. Only the background potential is stored.
  !! The analytic tail outside the head tends to zero at infinity.
  type :: field_line_fan
    integer :: iterations = 0
    real(dp) :: gauss_error = 0
    real(dp), allocatable :: height_m(:), potential_v(:), field_v_m(:)
    real(dp), allocatable :: ion_density_m3(:), electron_density_m3(:), ion_velocity_mps(:)
    real(dp), allocatable :: tangent_log_density(:)
  end type

contains

  !> R = (1+2D)**(-1/2) - exp(-D), derivative and primitive from zero.
  !! D is the extra potential drop relative to the simple wave, in Te.
  !! With a = sqrt(1+2D)-1 and D=a+a**2/2, the quadratic term cancels
  !! in I = a + exp(-D) - 1. Evaluate the cubic remainder directly.
  pure subroutine response(drop, charge, slope, action)
    real(dp), intent(in) :: drop
    real(dp), intent(out) :: charge, slope, action
    real(dp) :: a, t
    integer :: k
    a = 2*drop/(1 + sqrt(1 + 2*drop))
    if (drop < 0.5_dp) then
      t = 1
      do k = 18, 4, -1
        t = 1 - drop*t/k
      end do
      action = a*a*(drop + a)/4 - drop**3*t/6
    else
      action = a - (1 - exp(-drop))
    end if
    charge = a*a/(1 + a) - action
    slope = 2*drop/(1 + a)**3 - charge
  end subroutine

  !> y'' = -exp(t)*R(t-y), in local Debye lengths and Te relative to
  !! the edge. y(0)=t(0)=0. Outside the fan t is constant. Its exact
  !! outgoing slope sqrt(2 exp(t) I) closes the mesh without a finite
  !! distant electrode. Linearize and eliminate faces from right to
  !! left: the derivative immediately to the left of node j is B-A*y_j.
  !! This avoids subtracting large neighboring gradients at the origin.
  subroutine integrate(z, t, y, electric, iterations, error, ok)
    real(dp), intent(in) :: z(0:), t(0:)
    real(dp), intent(out) :: y(0:), electric(0:), error
    integer, intent(out) :: iterations
    logical, intent(out) :: ok
    real(dp) :: h(ubound(t, 1)), v(size(h)), a(size(h)), b(size(h)), rho(size(h)), dr(size(h))
    real(dp) :: next(0:size(h)), gap, w, integral, flux, slope, scale, change, factor, residual
    integer :: i, n, k

    n = size(h)
    h = z(1:) - z(:n - 1)
    v = h/2
    v(:n - 1) = v(:n - 1) + h(2:)/2
    ok = .false.
    if (.not. all(h > 0)) return
    y = t
    do k = 1, 80
      do i = 1, n
        gap = t(i) - y(i)
        if (gap < -1.e-11_dp) return
        call response(max(0._dp, gap), rho(i), dr(i), integral)
        w = exp(t(i))
        rho(i) = rho(i)*w
        dr(i) = dr(i)*w
        if (dr(i) < 0) return
      end do
      flux = sqrt(2*w*integral)
      slope = 0
      if (flux > 0) slope = rho(n)/flux
      a(n) = slope + v(n)*dr(n)
      b(n) = flux + v(n)*rho(n) + a(n)*y(n)
      do i = n - 1, 1, -1
        factor = 1/(1 + h(i + 1)*a(i + 1))
        a(i) = a(i + 1)*factor + v(i)*dr(i)
        b(i) = b(i + 1)*factor + v(i)*(rho(i) + dr(i)*y(i))
      end do
      next(0) = 0
      do i = 1, n
        next(i) = (next(i - 1) + h(i)*b(i))/(1 + h(i)*a(i))
      end do
      if (.not. all(ieee_is_finite(next))) return
      change = maxval(abs(next - y))
      residual = next(1)/h(1) - flux - dot_product(v, rho)
      if (change < 1.e-12_dp .and. abs(residual) < 1.e-10_dp) then
        if (any(next(1:) < next(:n - 1)) .or. any(next > t + 1.e-11_dp)) return
        iterations = k
        error = abs(residual)
        y = next
        electric(n) = -flux
        do i = n, 2, -1
          electric(i - 1) = electric(i) - h(i)*(rho(i) + rho(i - 1))/2
        end do
        electric(0) = -next(1)/h(1)
        ok = .true.
        return
      end if
      scale = 0.25_dp/max(0.25_dp, change)
      do while (any(y + scale*(next - y) > t + 1.e-11_dp))
        if (scale < 1.e-7_dp) return
        scale = scale/2
      end do
      y = y + scale*(next - y)
    end do
  end subroutine

  !> At a point with tangent log density l, let D = l - phi/Te.
  !! Accelerate the cold ions relative to their own outgoing ray,
  !! preserving its flux: n_i/n0 = exp(l)/sqrt(1+2D). Electrons in
  !! the background obey n_e/n0 = exp(phi/Te). This is a stationary
  !! response about the rarefaction wave, not a time-dependent ion orbit.
  subroutine solve_fan(input, x_r, fan, status, message, cells, cone_angle_deg, side)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x_r
    type(field_line_fan), intent(out) :: fan
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    integer, optional, intent(in) :: cells
    real(dp), optional, intent(in) :: cone_angle_deg
    integer(i32), optional, intent(in) :: side
    real(dp) :: cs, m_perp, m_out, s, head, depth, lambda, frac, h, error, cone, cone_rad, c_perp, u_para, a_head
    real(dp), allocatable :: z(:), t(:), y(:), electric(:), speed(:)
    integer :: n, i, iterations
    integer(i32) :: s_side
    logical :: ok
    cone = 90._dp
    if (present(cone_angle_deg)) cone = cone_angle_deg
    s_side = 1_i32
    if (present(side)) s_side = side
    call validate_field_line(input, [x_r], status, message)
    if (status /= SHEATH_OK) return
    call validate_oblique_cone(input, cone, s_side, cone_rad, c_perp, u_para, status, message)
    if (status /= SHEATH_OK) return
    n = 512
    if (present(cells)) n = cells
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected a supersonic wind, a contact on the circle, and at least eight fan cells.'
    cs = sqrt(qe*input%electron_temperature_ev/input%ion_mass_kg)
    m_perp = c_perp/cs
    m_out = real(s_side, dp)*u_para/cs
    if (m_perp <= 1 .or. abs(x_r) >= 1 .or. n < 8) return
    s = sqrt((1 - x_r)*(1 + x_r))
    depth = max(0._dp, 1._dp + m_out + m_perp*x_r/s)
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'No separation of the sonic transition and the ion fan.'
    if (depth > -log(tiny(1._dp))) return
    lambda = sqrt(eps0*input%electron_temperature_ev/(qe*input%density_m3))*exp(depth/2)
    if (depth > 0 .and. 2*m_perp**2*(lambda/input%radius_m) >= s**3) return
    ! With no fan the background is the uniform plasma everywhere.
    if (depth <= 0) n = 0
    allocate (z(0:n), t(0:n), y(0:n), electric(0:n), speed(0:n))
    z(0) = 0
    t(0) = 0
    if (n == 0) then
      y = 0
      electric = 0
    else
      ! Rationalized height and slope at the curved foot. Both ends
      ! of the fan are resolved on a mesh that clusters quadratically.
      a_head = (1._dp + m_out)/m_perp
      head = (s*depth/m_perp)**2/(sqrt(1._dp + a_head**2) + s - a_head*x_r)
      do i = 1, n
        frac = real(i, dp)/n
        h = head*frac**2/(frac**2 + (1 - frac)**2)
        z(i) = h*input%radius_m/lambda
        if (x_r > 0._dp) then
          t(i) = min(depth, m_perp*h*(2._dp/s + h)/(sqrt(h*(2*s + h)) + x_r*h))
        else
          t(i) = min(depth, m_perp*(sqrt(h*(2*s + h)) - x_r*h)/s**2)
        end if
      end do
      t(n) = depth
      call integrate(z, t, y, electric, iterations, error, ok)
      status = SHEATH_NUMERICAL_FAILURE
      message = 'No monotone finite-Debye solution of the tangent ion response.'
      if (.not. ok) return
      fan%iterations = iterations
      fan%gauss_error = error
    end if
    speed = sqrt(1 + 2*(t - y))
    ! Use zero-based arrays so the neutral entrance is always node 0.
    allocate (fan%height_m(0:n), fan%potential_v(0:n), fan%field_v_m(0:n), fan%ion_density_m3(0:n), &
        fan%electron_density_m3(0:n), fan%ion_velocity_mps(0:n), fan%tangent_log_density(0:n))
    fan%height_m = lambda*z
    fan%potential_v = input%electron_temperature_ev*(y - depth)
    fan%field_v_m = (input%electron_temperature_ev/lambda)*electric
    fan%tangent_log_density = t - depth
    fan%ion_density_m3 = input%density_m3*exp(t - depth)/speed
    fan%electron_density_m3 = input%density_m3*exp(y - depth)
    fan%ion_velocity_mps = cs*(m_out + (t - depth) + (1 - speed))
    status = SHEATH_OK
    message = ''
  end subroutine
end module sheath_model_field_line_fan
