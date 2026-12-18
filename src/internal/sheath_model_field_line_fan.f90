! SPDX-License-Identifier: MIT
!> Finite Debye length in the rarefaction fan of a moving intersection.
!! Independent check on the sonic estimate. Close the cold or polytropic ion
!! response locally along the tangent rays. The ion trajectories and the
!! reflected electron modes do not feed back into the positions of these rays.
module sheath_model_field_line_fan
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe, eps0
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE, SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_field_line, only: field_line_input, validate_field_line, validate_oblique_cone, &
      polytropic_sound_speed_ratio, polytropic_fan_solve, polytropic_fan_state, polytropic_fan_head_y
  use sheath_model_ions, only: polytropic_ion_response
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

  !> y'' = -exp(t)*R(t-y; tau_i, gamma), in local Debye lengths and Te relative to
  !! the edge. y(0)=t(0)=0. Outside the fan t is constant. Its exact
  !! outgoing slope sqrt(2 exp(t) I) closes the mesh without a finite
  !! distant electrode. Linearize and eliminate faces from right to
  !! left: the derivative immediately to the left of node j is B-A*y_j.
  !! This avoids subtracting large neighboring gradients at the origin.
  subroutine integrate(z, t, tau_node, gamma, y, electric, r_ratio, iterations, error, ok)
    real(dp), intent(in) :: z(0:), t(0:), tau_node(0:), gamma
    real(dp), intent(out) :: y(0:), electric(0:), r_ratio(0:), error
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
    r_ratio = 1._dp
    do k = 1, 80
      do i = 1, n
        gap = t(i) - y(i)
        if (gap < -1.e-11_dp) return
        call polytropic_ion_response(max(0._dp, gap), tau_node(i), gamma, rho(i), dr(i), integral, r_ratio(i))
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
        r_ratio(0) = 1._dp
        do i = 1, n
          call polytropic_ion_response(max(0._dp, t(i) - y(i)), tau_node(i), gamma, rho(i), dr(i), integral, r_ratio(i))
          rho(i) = rho(i)*exp(t(i))
        end do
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
  !! Accelerate the cold or polytropic ions relative to their own outgoing ray,
  !! preserving its flux. Electrons in the background obey n_e/n0 = exp(phi/Te).
  !! This is a stationary response about the rarefaction wave, not a time-dependent ion orbit.
  subroutine solve_fan(input, x_r, fan, status, message, cells, cone_angle_deg, side)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x_r
    type(field_line_fan), intent(out) :: fan
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    integer, optional, intent(in) :: cells
    real(dp), optional, intent(in) :: cone_angle_deg
    integer(i32), optional, intent(in) :: side
    real(dp) :: cs_cold, m_perp, m_out, s, head, depth, lambda, frac, h, error
    real(dp) :: cone, cone_rad, c_perp, u_para, tau0, gamma, ln0, r0, sig0, ln_i, r_i, sig_i, arg
    real(dp), allocatable :: z(:), t(:), y(:), electric(:), r_ratio(:), tau_node(:), r_inv(:), sig_node(:)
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
    cs_cold = sqrt(qe*input%electron_temperature_ev/input%ion_mass_kg)
    tau0 = input%ion_temperature_ev/input%electron_temperature_ev
    gamma = input%ion_polytropic_index
    m_perp = c_perp/cs_cold
    m_out = real(s_side, dp)*u_para/cs_cold
    if (m_perp <= polytropic_sound_speed_ratio(0._dp, tau0, gamma) .or. abs(x_r) >= 1 .or. n < 8) return
    s = sqrt((1 - x_r)*(1 + x_r))
    call polytropic_fan_solve(-m_perp*x_r/s - m_out, tau0, gamma, ln0, r0, sig0)
    depth = max(0._dp, -ln0)
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'No separation of the sonic transition and the ion fan.'
    if (depth > -log(tiny(1._dp))) return
    lambda = sqrt(eps0*input%electron_temperature_ev/(qe*input%density_m3))*exp(depth/2)
    if (depth > 0 .and. 2*(m_perp/sig0)**2*(lambda/input%radius_m) >= s**3) return
    ! With no fan the background is the uniform plasma everywhere.
    if (depth <= 0) n = 0
    allocate (z(0:n), t(0:n), y(0:n), electric(0:n), r_ratio(0:n), tau_node(0:n), r_inv(0:n), sig_node(0:n))
    z(0) = 0
    t(0) = 0
    r_inv(0) = r0
    sig_node(0) = sig0
    arg = (gamma - 1._dp)*ln0
    tau_node(0) = merge(0._dp, tau0*exp(max(-700._dp, arg)), tau0 <= 0._dp)
    if (n == 0) then
      y = 0
      electric = 0
      r_ratio = 1._dp
    else
      head = max(0._dp, polytropic_fan_head_y(m_perp, m_out, tau0, gamma, x_r) - s)
      do i = 1, n
        frac = real(i, dp)/n
        h = head*frac**2/(frac**2 + (1 - frac)**2)
        z(i) = h*input%radius_m/lambda
        if (i == n) then
          ln_i = 0._dp
          r_i = 0._dp
          sig_i = polytropic_sound_speed_ratio(0._dp, tau0, gamma)
        else
          call polytropic_fan_state(m_perp, m_out, tau0, gamma, x_r, s + h, ln_i, r_i, sig_i)
        end if
        t(i) = max(0._dp, min(depth, ln_i - ln0))
        r_inv(i) = r_i
        sig_node(i) = sig_i
        arg = (gamma - 1._dp)*(t(i) - depth)
        tau_node(i) = merge(0._dp, tau0*exp(max(-700._dp, arg)), tau0 <= 0._dp)
      end do
      t(n) = depth
      call integrate(z, t, tau_node, gamma, y, electric, r_ratio, iterations, error, ok)
      status = SHEATH_NUMERICAL_FAILURE
      message = 'No monotone finite-Debye solution of the tangent ion response.'
      if (.not. ok) return
      fan%iterations = iterations
      fan%gauss_error = error
    end if
    ! Use zero-based arrays so the neutral entrance is always node 0.
    allocate (fan%height_m(0:n), fan%potential_v(0:n), fan%field_v_m(0:n), fan%ion_density_m3(0:n), &
        fan%electron_density_m3(0:n), fan%ion_velocity_mps(0:n), fan%tangent_log_density(0:n))
    fan%height_m = lambda*z
    fan%potential_v = input%electron_temperature_ev*(y - depth)
    fan%field_v_m = (input%electron_temperature_ev/lambda)*electric
    fan%tangent_log_density = t - depth
    fan%ion_density_m3 = input%density_m3*exp(t - depth)*r_ratio
    fan%electron_density_m3 = input%density_m3*exp(y - depth)
    fan%ion_velocity_mps = cs_cold*(m_out + r_inv + sig_node*(1._dp - 1._dp/r_ratio))
    status = SHEATH_OK
    message = ''
  end subroutine
end module sheath_model_field_line_fan
