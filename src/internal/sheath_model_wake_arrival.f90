! SPDX-License-Identifier: MIT
!> Approximate directional electron access on a newly open perpendicular line.
!! The speed of a tangent to the absorbing circle is used twice: for the
!! straight-line flight constraint and as a local estimate of the speed of
!! a translating potential ramp. This is a closure, not a Vlasov evolution.
module sheath_model_wake_arrival
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use, intrinsic :: iso_fortran_env, only: int64
  use sheath_model_constants, only: dp, i32, qe, pi
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  use sheath_model_field_line, only: field_line_input, validate_field_wind, tangent_slope, log_density
  use sheath_model_wake, only: solve_wake_response, wake_stencil, wake_newton_step
  use sheath_model_quadrature, only: gauss_legendre_unit
  implicit none
  private
  public :: arrival_wake_result, solve_arrival_wake

  ! At 40 thermal speeds even the peak of the incident branch underflows.
  real(dp), parameter :: absent = 40._dp, qmax = 12._dp
  real(dp), parameter :: missing = transfer(int(z'7FF8000000000000', int64), 0._dp)

  type :: arrival_wake_result
    integer :: iterations = 0
    real(dp) :: gauss_error = 0
    real(dp), allocatable :: potential_v(:), ion_density_m3(:), electron_density_m3(:)
    real(dp), allocatable :: inward_electron_m3(:), reflected_electron_m3(:), opposite_electron_m3(:)
    real(dp), allocatable :: electron_flux_m2_s(:), electron_temperature_ev(:)
    real(dp), allocatable :: electron_bins_m3(:, :)  ! (velocity interval, spatial cell)
  end type

  type :: branch_integral
    real(dp) :: density = 0, first = 0, second = 0, slope = 0
  end type

contains

  !> For psi <= 0 the upstream speed is s + sqrt(q**2 - 2*psi), where
  !! s is the ramp speed and q>=0 the local speed relative to the ramp.
  !! A small positive potential uses a Boltzmann continuation from zero.
  pure real(dp) function phase(psi, s, q) result(f)
    real(dp), intent(in) :: psi, s, q
    f = exp(psi - .5_dp*(q*q + s*s) - s*sqrt(q*q + 2*max(-psi, 0._dp)))/sqrt(2*pi)
  end function

  !> Integrate in sqrt(q) to resolve the corner at small negative psi.
  !! v = origin + sign_v*q. The slope holds both endpoints fixed.
  pure function integrate(psi, s, origin, sign_v, lo, hi, nodes, weights) result(m)
    real(dp), intent(in) :: psi, s, origin, sign_v, lo, hi, nodes(:), weights(:)
    type(branch_integral) :: m
    real(dp) :: a, h, t, q, v, w, z
    integer :: j
    if (s >= absent .or. hi <= lo) return
    a = sqrt(lo)
    h = sqrt(hi) - a
    do j = 1, size(nodes)
      t = a + h*nodes(j)
      q = t*t
      v = origin + sign_v*q
      z = sqrt(q*q + 2*max(-psi, 0._dp))
      w = weights(j)*2*h*t*phase(psi, s, q)
      m%density = m%density + w
      m%first = m%first + w*v
      m%second = m%second + w*v*v
      if (psi < 0) m%slope = m%slope + w*s/z
    end do
    m%slope = m%slope + m%density
  end function

  !> On the positive-Y half, the direct upper beam ends at -d. Electrons
  !! turning before the axis occupy [-d,-d+p]. Start the lower beam at
  !! max(b,-d+p), leaving the unfilled interval empty. The three velocity
  !! intervals do not overlap. Reflected electrons may still have v<0.
  pure subroutine moments(psi, axis, d, b, nodes, weights, ne, local, k, result, i, edges)
    real(dp), intent(in) :: psi, axis, d, b, nodes(:), weights(:)
    real(dp), intent(out) :: ne, local, k
    type(arrival_wake_result), intent(inout), optional :: result
    integer, intent(in), optional :: i
    real(dp), intent(in), optional :: edges(:)
    type(branch_integral) :: direct, reflected, other, m
    real(dp) :: p, start, end_q, turn, left, right, flux, second
    integer :: j
    p = sqrt(2*max(0._dp, psi - axis))
    turn = min(qmax, p)
    start = max(0._dp, p - d - b)
    end_q = sqrt(start**2 + qmax**2)
    direct = integrate(psi, d, -d, -1._dp, 0._dp, qmax, nodes, weights)
    reflected = integrate(psi, d, -d, 1._dp, 0._dp, turn, nodes, weights)
    other = integrate(psi, b, b, 1._dp, start, end_q, nodes, weights)
    ne = direct%density + reflected%density + other%density
    local = direct%slope + reflected%slope + other%slope
    ! Leibniz endpoint terms: d(ne) = local*d(psi) + k*d(psi-axis).
    k = 0
    if (p > 0) then
      if (p < qmax .and. d < absent) k = phase(psi, d, p)
      if (start > 0 .and. b < absent) k = k - phase(psi, b, start)
      k = k/p
    end if
    if (.not. present(result)) return
    m = integrate(psi, d, -d, 1._dp, 0._dp, min(turn, d), nodes, weights)
    result%inward_electron_m3(i) = direct%density + m%density
    result%reflected_electron_m3(i) = reflected%density
    result%opposite_electron_m3(i) = other%density
    flux = direct%first + reflected%first + other%first
    second = direct%second + reflected%second + other%second
    result%electron_flux_m2_s(i) = flux
    if (ne > 0) then
      result%electron_temperature_ev(i) = max(0._dp, second/ne - (flux/ne)**2)
    else
      result%electron_temperature_ev(i) = missing
    end if
    do j = 1, size(edges) - 1
      left = edges(j)
      right = edges(j + 1)
      m = integrate(psi, d, -d, -1._dp, max(0._dp, -d - right), min(qmax, -d - left), nodes, weights)
      result%electron_bins_m3(j, i) = m%density
      m = integrate(psi, d, -d, 1._dp, max(0._dp, left + d), min(turn, right + d), nodes, weights)
      result%electron_bins_m3(j, i) = result%electron_bins_m3(j, i) + m%density
      m = integrate(psi, b, b, 1._dp, max(start, left - b), min(end_q, right - b), nodes, weights)
      result%electron_bins_m3(j, i) = result%electron_bins_m3(j, i) + m%density
    end do
  end subroutine

  !> At the onset of reflection the density grows as sqrt(delta) with
  !! delta=psi-axis. A Newton update directly in delta can oscillate across
  !! zero. Apply the same tangent step in z=delta+a*sqrt(2*max(delta,0)),
  !! using the ratio of endpoint and regular derivatives for a. The inverse
  !! is analytic and allows the solution to cross the onset either way.
  pure subroutine advance(u, d, k, regular, step)
    real(dp), intent(inout) :: u(:)
    real(dp), intent(in) :: d(:), k(:), regular(:), step(:)
    real(dp) :: alpha, delta, p, r, a, z
    integer :: i
    alpha = 1/max(1._dp, maxval(step))
    do i = 2, size(u)
      delta = u(i) - u(1)
      p = sqrt(2*max(0._dp, delta))
      r = max(0._dp, k(i))/regular(i)
      a = p*r
      if (p == 0 .and. d(i) < absent) a = phase(u(i), d(i), 0._dp)/regular(i)
      z = delta + a*p + alpha*(step(i) - step(1))*(1 + r)
      if (z > 0 .and. a > 0) z = 2*(z/(a + sqrt(a*a + 2*z)))**2
      u(i) = u(1) + alpha*step(1) + z
    end do
    u(1) = u(1) + alpha*step(1)
  end subroutine

  !> X>=1, perpendicular wind, Y>=0. Ions are supplied by the caller or
  !! independent cold fans. Maxwellian wind electrons only, no emission.
  !! Zero field on the axis, zero potential at the last face. This local
  !! construction neither conserves flux in X nor updates the ion orbits.
  subroutine solve_arrival_wake(wind, x_r, faces_r, result, status, message, ion_density_m3, velocity_edges_mps, &
      quadrature_order)
    type(field_line_input), intent(in) :: wind
    real(dp), intent(in) :: x_r, faces_r(:)
    type(arrival_wake_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp), intent(in), optional :: ion_density_m3(:), velocity_edges_mps(:)
    integer, intent(in), optional :: quadrature_order
    real(dp), allocatable :: nodes(:), weights(:), edges(:), d(:), b(:), h(:), stencil(:), u(:)
    real(dp), allocatable :: ions(:), ne(:), slope(:), k(:), step(:), regular(:)
    real(dp) :: mach, c, vte, te, n0, y
    integer :: n, i, order, iteration, nv
    logical :: ok
    call validate_field_wind(wind, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    n0 = wind%density_m3
    te = wind%electron_temperature_ev
    mach = wind%speed_mps/sqrt(qe*te/wind%ion_mass_kg)
    vte = sqrt(qe*te/wind%electron_mass_kg)
    c = wind%speed_mps/vte
    message = 'Arrival wake requires X >= 1 and supersonic perpendicular flow.'
    if (.not. ieee_is_finite(x_r)) return
    if (x_r < 1 .or. mach <= 1) return
    message = 'Use an increasing half-grid from zero, with at least two cells.'
    n = size(faces_r) - 1
    if (n < 2 .or. .not. all(ieee_is_finite(faces_r))) return
    if (faces_r(1) /= 0) return
    h = faces_r(2:) - faces_r(:n)
    if (any(h <= 0)) return
    if (present(ion_density_m3)) then
      message = 'Provide one finite, nonnegative ion density per cell.'
      if (size(ion_density_m3) /= n .or. .not. all(ieee_is_finite(ion_density_m3))) return
      if (any(ion_density_m3 < 0)) return
    end if
    order = 40
    if (present(quadrature_order)) order = quadrature_order
    message = 'Use a Gauss-Legendre order between 16 and 128.'
    if (order < 16 .or. order > 128) return
    nv = 0
    if (present(velocity_edges_mps)) then
      nv = size(velocity_edges_mps) - 1
      message = 'Velocity intervals require finite, increasing edges.'
      if (nv < 1 .or. .not. all(ieee_is_finite(velocity_edges_mps))) return
      if (any(velocity_edges_mps(2:) <= velocity_edges_mps(:nv))) return
      edges = velocity_edges_mps/vte
    else
      allocate (edges(0))
    end if
    allocate (nodes(order), weights(order), stencil(0:n), ions(n), d(n), b(n), u(n), ne(n), slope(n), k(n), step(n), regular(n))
    call gauss_legendre_unit(order, nodes, weights)
    call wake_stencil(wind, h, .true., stencil)
    do i = 1, n
      y = faces_r(i) + .5_dp*h(i)
      d(i) = min(absent, max(0._dp, -c*tangent_slope(x_r, y)))
      b(i) = absent
      if (x_r > 1) b(i) = min(absent, -c*tangent_slope(x_r, -y))
      if (present(ion_density_m3)) then
        ions(i) = ion_density_m3(i)
      else
        ions(i) = n0*exp(log_density(mach, x_r, y))
        if (x_r > 1) ions(i) = ions(i) + n0*exp(log_density(mach, x_r, -y))
      end if
    end do
    call solve_wake_response(wind, faces_r, ions, .true., 0._dp, 0._dp, u, ne, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Directional wake Newton iteration failed.'
    u = u/te
    ions = ions/n0
    do iteration = 1, 80
      if (maxval(u) > log(huge(te)) - 10) return
      do i = 1, n
        call moments(u(i), u(1), d(i), b(i), nodes, weights, ne(i), slope(i), k(i))
      end do
      regular = slope + (stencil(:n - 1) + stencil(1:))/h
      if (any(regular <= 0)) return
      call wake_newton_step(h, stencil, u, ions, ne, slope, step, result%gauss_error, ok, k)
      if (.not. ok) return
      if (maxval(abs(step)) < 1.e-10_dp .and. result%gauss_error < 1.e-9_dp) exit
      call advance(u, d, k, regular, step)
    end do
    if (iteration > 80) return
    result%iterations = iteration
    result%potential_v = te*u
    result%ion_density_m3 = n0*ions
    result%electron_density_m3 = n0*ne
    allocate (result%inward_electron_m3(n), result%reflected_electron_m3(n), result%opposite_electron_m3(n), &
        result%electron_flux_m2_s(n), result%electron_temperature_ev(n), result%electron_bins_m3(nv, n))
    do i = 1, n
      call moments(u(i), u(1), d(i), b(i), nodes, weights, ne(i), slope(i), k(i), result, i, edges)
    end do
    result%inward_electron_m3 = n0*result%inward_electron_m3
    result%reflected_electron_m3 = n0*result%reflected_electron_m3
    result%opposite_electron_m3 = n0*result%opposite_electron_m3
    result%electron_bins_m3 = n0*result%electron_bins_m3
    result%electron_flux_m2_s = n0*vte*result%electron_flux_m2_s
    where (ne > 0) result%electron_temperature_ev = te*result%electron_temperature_ev
    status = SHEATH_OK
    message = ''
  end subroutine
end module sheath_model_wake_arrival
