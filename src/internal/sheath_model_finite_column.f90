! SPDX-License-Identifier: MIT
!> Collisionless zero-current sheath with a fixed inlet in a finite 0 V column (port of finite_column.py).
!! The top field is free. Monotone profiles (B, C) fix the top field and turning profiles (A) the valley depth so
!! that the Poisson first integral spans the column height.
module sheath_model_finite_column
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use sheath_model_constants, only: dp, i32, eps0, qe
  use sheath_model_status, only: SHEATH_OK, SHEATH_NO_PHYSICAL_SOLUTION, SHEATH_NUMERICAL_FAILURE
  use sheath_model_fixed_orbits, only: fixed_orbits
  use sheath_model_fixed_results, only: finite_column_result
  use sheath_model_quadrature, only: scalar_function, brent_root, cubic_spline, build_cubic_spline, &
      cumulative_trapezoid, adaptive_integral, sort_unique
  implicit none
  private
  public :: column_solve, column_states_at

  type :: monotone_profile
    logical :: found = .false.
    real(dp) :: limit = 0.0_dp
    real(dp), allocatable :: z(:), phi(:), field(:)
  end type monotone_profile

  !> One side of a turning orbit from its valley: distance [m], potential [V] and field magnitude [V/m].
  type :: turning_segment
    real(dp), allocatable :: distance(:), phi(:), field(:)
  end type turning_segment

contains

  !> Solve branch A, B, C, or ' ' (the monotone branch of the escape balance first, then the turning branch when
  !! the monotone length cannot reach height_m) at height_m.
  subroutine column_solve(model, height_m, branch, points, result, status, message)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: height_m
    character(len=1), intent(in) :: branch
    integer, intent(in) :: points
    type(finite_column_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(monotone_profile) :: profile
    real(dp), allocatable :: depths(:)
    real(dp) :: factor, available, depth, wall, limit, lo, upper, high, cutoff_target
    logical :: ok

    factor = 2.0_dp*qe*model%density/eps0
    high = 1.0_dp
    status = SHEATH_NO_PHYSICAL_SOLUTION
    available = model%escape(0.0_dp)
    message = 'Electron influx at 0 V does not exceed the ion flux.'
    if (.not. available > 0.0_dp) return
    if (available == model%source .and. (branch == ' ' .or. branch == 'B')) then
      if (abs(model%surface_excess(0.0_dp, 0.0_dp, 0.0_dp)) < 1e-12_dp) then
        call flat_column(model, height_m, points, available, result)
        status = SHEATH_OK
        message = ''
        return
      end if
    end if

    limit = 0.0_dp
    if (available > model%source .and. branch /= 'B') then
      call cutoff(model%source, depth, ok)
      message = 'Could not bracket the negative wall potential.'
      if (.not. ok) return
      call monotone(c_excess, -depth, 0.0_dp, height_m, factor, points, profile, status, message)
      if (status /= SHEATH_OK) return
      limit = profile%limit
      if (profile%found .and. branch /= 'A') then
        call store_negative(model, height_m, profile, model%source, result)
        status = SHEATH_OK
        message = ''
        return
      end if
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The monotone negative-wall branch cannot span the requested height.'
      if (branch == 'C') return
    end if
    message = 'Zero current with all emitted electrons escaping requires a negative wall.'
    if (branch == 'C') return

    if (available < model%source) then
      call model%emission%barrier(available, wall, ok)
      if (ok .and. wall < model%ion_limit) then
        call monotone(b_excess, 0.0_dp, wall, height_m, factor, points, profile, status, message)
        if (status /= SHEATH_OK) return
        limit = profile%limit
        if (profile%found .and. branch /= 'A') then
          call store_positive(model, height_m, profile, available, result)
          status = SHEATH_OK
          message = ''
          return
        end if
      end if
    end if
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'The monotone positive-wall branch cannot span the requested height.'
    if (branch == 'B') return

    lo = 0.0_dp
    if (available > model%source) then
      call cutoff(model%source, lo, ok)
      if (.not. ok) return
    end if
    call cutoff(0.0_dp, upper, ok)
    message = 'Could not bracket the zero-current valley depth.'
    if (.not. ok) return
    call turning_depths(model, height_m, points, lo, upper, .false., 0.0_dp, .true., depths)
    message = 'No real turning orbit was bracketed at the requested height.'
    if (size(depths) == 0) return
    call turning_result(model, depths(1), height_m, points, .false., 0.0_dp, limit, result, ok)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Turning orbit root search failed.'
    if (.not. ok) return
    status = SHEATH_OK
    message = ''
  contains
    subroutine cutoff(target, root, found)
      real(dp), intent(in) :: target
      real(dp), intent(out) :: root
      logical, intent(out) :: found
      do while (model%escape(high) > target .and. high < 1e12_dp)
        high = 2.0_dp*high
      end do
      cutoff_target = target
      call brent_root(cutoff_gap, 0.0_dp, high, 1e-14_dp, root, found)
    end subroutine cutoff

    real(dp) function cutoff_gap(d)
      real(dp), intent(in) :: d
      cutoff_gap = model%escape(d) - cutoff_target
    end function cutoff_gap

    real(dp) function c_excess(h)
      real(dp), intent(in) :: h
      c_excess = model%upstream_edge_excess(h, depth, -depth)
    end function c_excess

    real(dp) function b_excess(h)
      real(dp), intent(in) :: h
      b_excess = model%surface_excess(h, 0.0_dp, wall)
    end function b_excess
  end subroutine column_solve

  !> Profiles at a prescribed wall potential [V] with a free wall current: the monotone branch of the wall sign
  !! (B above 0 V, C below) and every turning root (A) on the valley-depth scan, in that order. The depth scan covers
  !! each interval where the valley is electron rich (fixed_orbits%rich_valleys); a finite scan can miss roots.
  subroutine column_states_at(model, height_m, wall, points, results, status, message)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: height_m, wall
    integer, intent(in) :: points
    type(finite_column_result), allocatable, intent(out) :: results(:)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(monotone_profile) :: profile
    type(finite_column_result) :: trial
    real(dp), allocatable :: depths(:), lows(:), highs(:)
    real(dp) :: factor, limit
    integer(i32) :: st
    integer :: i, k
    logical :: ok, numerical
    character(len=256) :: attempt

    allocate (results(0))
    numerical = .false.
    factor = 2.0_dp*qe*model%density/eps0
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'The wall potential blocks the incoming ions.'
    if (wall >= model%ion_limit) return
    limit = 0.0_dp
    if (wall > 0.0_dp) then
      call monotone(b_excess, 0.0_dp, wall, height_m, factor, points, profile, st, attempt)
      numerical = st == SHEATH_NUMERICAL_FAILURE
      if (st == SHEATH_OK) then
        limit = profile%limit
        if (profile%found) then
          call store_positive(model, height_m, profile, model%emission%flux_above(wall), trial)
          results = [results, trial]
        end if
      end if
    else if (wall < 0.0_dp) then
      call monotone(c_excess, wall, 0.0_dp, height_m, factor, points, profile, st, attempt)
      numerical = st == SHEATH_NUMERICAL_FAILURE
      if (st == SHEATH_OK .and. profile%found) then
        call store_negative(model, height_m, profile, model%source, trial)
        results = [results, trial]
      end if
    else if (abs(model%surface_excess(0.0_dp, 0.0_dp, 0.0_dp)) < 1e-12_dp) then
      call flat_column(model, height_m, points, model%source, trial)
      results = [results, trial]
    end if

    call model%rich_valleys(wall, lows, highs)
    do k = 1, size(lows)
      call turning_depths(model, height_m, points, lows(k), highs(k), .true., wall, .false., depths)
      do i = 1, size(depths)
        call turning_result(model, depths(i), height_m, points, .true., wall, limit, trial, ok)
        if (ok) results = [results, trial]
      end do
    end do
    message = 'No finite-column profile spans the height at the prescribed wall potential.'
    if (numerical) then
      status = SHEATH_NUMERICAL_FAILURE
      message = 'Monotone column at the prescribed wall potential: '//trim(attempt)
    end if
    if (size(results) == 0) return
    status = SHEATH_OK
    message = ''
  contains
    real(dp) function b_excess(h)
      real(dp), intent(in) :: h
      b_excess = model%surface_excess(h, 0.0_dp, wall)
    end function b_excess

    real(dp) function c_excess(h)
      real(dp), intent(in) :: h
      c_excess = model%upstream_edge_excess(h, -wall, wall)
    end function c_excess
  end subroutine column_states_at

  !> Uniform 0 V column (the wall is neutral at 0 V and every emitted electron escapes).
  subroutine flat_column(model, height_m, points, escaping, result)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: height_m, escaping
    integer, intent(in) :: points
    type(finite_column_result), intent(out) :: result
    integer :: i
    allocate (result%z_m(points), result%potential_v(points), result%field_v_m(points))
    result%z_m = [(height_m*real(i - 1, dp)/real(points - 1, dp), i=1, points)]
    result%potential_v = 0.0_dp
    result%field_v_m = 0.0_dp
    call finish_column(model, 'B', escaping, height_m, huge(1.0_dp), 0.0_dp, result)
  end subroutine flat_column

  !> Branch B from a monotone profile that falls from the wall to the 0 V top.
  subroutine store_positive(model, height_m, profile, escaping, result)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: height_m, escaping
    type(monotone_profile), intent(in) :: profile
    type(finite_column_result), intent(out) :: result
    result%z_m = profile%z
    result%potential_v = profile%phi
    result%field_v_m = profile%field
    call finish_column(model, 'B', escaping, height_m, profile%limit, 0.0_dp, result)
  end subroutine store_positive

  !> Branch C from a monotone profile that rises from the negative wall to the 0 V top.
  subroutine store_negative(model, height_m, profile, escaping, result)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: height_m, escaping
    type(monotone_profile), intent(in) :: profile
    type(finite_column_result), intent(out) :: result
    integer :: n
    n = size(profile%z)
    result%z_m = height_m - profile%z(n:1:-1)
    result%potential_v = profile%phi(n:1:-1)
    result%field_v_m = -profile%field(n:1:-1)
    call finish_column(model, 'C', escaping, 0.0_dp, profile%limit, result%potential_v(1), result)
  end subroutine store_negative

  !> Monotone profile between phi_min and phi_max whose Poisson length is height; found is false when the
  !! monotone branch cannot reach it. limit is its maximum height (+huge for an interior zero-field point).
  subroutine monotone(excess, phi_min, phi_max, height, factor, points, profile, status, message)
    procedure(scalar_function) :: excess
    real(dp), intent(in) :: phi_min, phi_max, height, factor
    integer, intent(in) :: points
    type(monotone_profile), intent(out) :: profile
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(cubic_spline) :: gradient
    real(dp), allocatable :: y(:), grad(:), cumulative(:), ends(:), roots(:), coordinate(:), distances(:), interior(:)
    real(dp) :: ymax, bottom, floor, curvature, pivot, coefficients(4), hi, lo, constant, a, b, scale, span, log_c
    real(dp) :: value, best, length_constant
    integer :: i, n
    logical :: reverse, ok

    status = SHEATH_NUMERICAL_FAILURE
    message = 'Monotone column profile has non-finite charge density.'
    n = points
    ymax = sqrt(phi_max - phi_min)
    allocate (y(n), grad(n))
    do i = 1, n
      y(i) = ymax*real(i - 1, dp)/real(n - 1, dp)
      grad(i) = factor*excess(y(i)*y(i))
    end do
    if (.not. all(ieee_is_finite(grad))) return
    call build_cubic_spline(y, grad, gradient)
    allocate (cumulative(n))
    cumulative(1) = 0.0_dp
    do i = 1, n - 1
      cumulative(i + 1) = cumulative(i) + piece_integral(i, y(i + 1) - y(i))
    end do
    roots = cubic_roots(gradient)
    ends = [0.0_dp, roots, ymax]
    best = huge(1.0_dp)
    bottom = 0.0_dp
    do i = 1, size(ends)
      value = integral(ends(i))
      if (value < best) then
        best = value
        bottom = ends(i)
      end if
    end do
    floor = integral(bottom)
    curvature = 0.0_dp
    if (bottom > 0.0_dp .and. bottom < ymax) curvature = gradient%slope(bottom)/(4.0_dp*bottom)
    pivot = bottom*bottom
    if (curvature > 0.0_dp) then
      do i = 2, 5
        coefficients(6 - i) = derivative_at(bottom, i)/real(factorial(i), dp)
      end do
    end if
    span = ymax*ymax
    reverse = bottom == ymax

    if (curvature > 0.0_dp) then
      profile%limit = huge(1.0_dp)
    else
      profile%limit = length(0.0_dp)
    end if
    status = SHEATH_OK
    message = ''
    if (height > profile%limit) return
    hi = 1.0_dp
    do while (length(hi) > height)
      hi = 4.0_dp*hi
    end do
    lo = 0.0_dp
    status = SHEATH_NUMERICAL_FAILURE
    if (curvature > 0.0_dp) then
      lo = 1e-8_dp
      do while (length(lo) < height .and. lo > 1e-23_dp)
        lo = 0.01_dp*lo
      end do
      message = 'Requested height is too close to the interior zero-field limit.'
      if (lo <= 1e-23_dp .and. length(lo) < height) return
    end if
    message = 'Could not match the monotone column length.'
    if (height == profile%limit) then
      constant = 0.0_dp
    else if (curvature > 0.0_dp) then
      call brent_root(log_gap, log(lo), log(hi), 2e-12_dp, log_c, ok)
      if (.not. ok) return
      constant = exp(log_c)
    else
      call brent_root(gap, lo, hi, 1e-15_dp, constant, ok)
      if (.not. ok) return
    end if

    call limits(constant, a, b, scale)
    allocate (coordinate(n), distances(n), interior(n), profile%phi(n), profile%field(n), profile%z(n))
    do i = 1, n
      coordinate(i) = a + (b - a)*real(i - 1, dp)/real(n - 1, dp)
      profile%field(i) = sqrt(constant + field_squared(offset(coordinate(i), constant), coordinate(i), constant))
      profile%phi(i) = phi_min + offset(coordinate(i), constant)
    end do
    do i = 2, n - 1
      distances(i) = derivative(coordinate(i), constant)
    end do
    distances(1) = distances(2)
    distances(n) = distances(n - 1)
    interior = cumulative_trapezoid(distances, coordinate)
    profile%z = height*interior/interior(n)
    if (profile%phi(n) > profile%phi(1)) then
      profile%z = height - profile%z(n:1:-1)
      profile%phi = profile%phi(n:1:-1)
      profile%field = profile%field(n:1:-1)
    end if
    profile%found = .true.
    status = SHEATH_OK
    message = ''
  contains
    !> Integral of 2 y g(y) over [y_i, y_i + d] for the cubic piece i.
    real(dp) function piece_integral(k, d) result(value)
      integer, intent(in) :: k
      real(dp), intent(in) :: d
      real(dp) :: c0, c1, c2, c3, yk
      yk = gradient%x(k)
      c0 = gradient%c(1, k)
      c1 = gradient%c(2, k)
      c2 = gradient%c(3, k)
      c3 = gradient%c(4, k)
      ! 2 (yk + s)(c0 + c1 s + c2 s^2 + c3 s^3)
      value = 2.0_dp*(yk*(c0*d + c1*d**2/2.0_dp + c2*d**3/3.0_dp + c3*d**4/4.0_dp) &
          + (c0*d**2/2.0_dp + c1*d**3/3.0_dp + c2*d**4/4.0_dp + c3*d**5/5.0_dp))
    end function piece_integral

    real(dp) function integral(yy) result(value)
      real(dp), intent(in) :: yy
      integer :: k
      k = interval(yy)
      value = cumulative(k) + piece_integral(k, yy - gradient%x(k))
    end function integral

    integer function interval(yy) result(k)
      real(dp), intent(in) :: yy
      integer :: lo_i, hi_i, mid
      if (yy <= y(1)) then
        k = 1
        return
      end if
      if (yy >= y(n)) then
        k = n - 1
        return
      end if
      lo_i = 1
      hi_i = n
      do while (hi_i - lo_i > 1)
        mid = (lo_i + hi_i)/2
        if (yy >= y(mid)) then
          lo_i = mid
        else
          hi_i = mid
        end if
      end do
      k = lo_i
    end function interval

    !> m-th derivative of the integral at yy (m = 2..5).
    real(dp) function derivative_at(yy, m) result(value)
      real(dp), intent(in) :: yy
      integer, intent(in) :: m
      real(dp) :: s, g(0:3)
      integer :: k
      k = interval(yy)
      s = yy - gradient%x(k)
      g(0) = gradient%c(1, k) + s*(gradient%c(2, k) + s*(gradient%c(3, k) + s*gradient%c(4, k)))
      g(1) = gradient%c(2, k) + s*(2.0_dp*gradient%c(3, k) + 3.0_dp*s*gradient%c(4, k))
      g(2) = 2.0_dp*gradient%c(3, k) + 6.0_dp*s*gradient%c(4, k)
      g(3) = 6.0_dp*gradient%c(4, k)
      ! d^m/dy^m [2 y g] = 2 y g^(m-1) + 2 (m-1) g^(m-2)
      select case (m)
      case (2)
        value = 2.0_dp*yy*g(1) + 2.0_dp*g(0)
      case (3)
        value = 2.0_dp*yy*g(2) + 4.0_dp*g(1)
      case (4)
        value = 2.0_dp*yy*g(3) + 6.0_dp*g(2)
      case default
        value = 8.0_dp*g(3)
      end select
    end function derivative_at

    real(dp) function field_squared(off, t, c) result(value)
      real(dp), intent(in) :: off, t, c
      real(dp) :: dy, delta, sc
      value = max(integral(sqrt(max(off, 0.0_dp))) - floor, 0.0_dp)
      if (curvature > 0.0_dp) then
        sc = sqrt(c/curvature)
        delta = sc*sinh(t)
        dy = delta/(sqrt(off) + bottom)
        if (abs(dy) < 1e-5_dp) then
          value = (((coefficients(1)*dy + coefficients(2))*dy + coefficients(3))*dy + coefficients(4))*dy*dy
        end if
      end if
    end function field_squared

    real(dp) function offset(t, c) result(value)
      real(dp), intent(in) :: t, c
      if (curvature > 0.0_dp) then
        value = min(max(pivot + sqrt(c/curvature)*sinh(t), 0.0_dp), span)
      else if (reverse) then
        value = span - t*t
      else
        value = t*t
      end if
    end function offset

    real(dp) function derivative(t, c) result(value)
      real(dp), intent(in) :: t, c
      real(dp) :: sc
      if (curvature > 0.0_dp) then
        sc = sqrt(c/curvature)
        value = sc*cosh(t)/sqrt(c + field_squared(offset(t, c), t, c))
      else
        value = 2.0_dp*t/sqrt(c + field_squared(offset(t, c), t, c))
      end if
    end function derivative

    subroutine limits(c, left, right, sc)
      real(dp), intent(in) :: c
      real(dp), intent(out) :: left, right, sc
      sc = 0.0_dp
      if (curvature > 0.0_dp) then
        sc = sqrt(c/curvature)
        left = asinh((0.0_dp - pivot)/sc)
        right = asinh((span - pivot)/sc)
      else
        left = 0.0_dp
        right = ymax
      end if
    end subroutine limits

    real(dp) function length(c) result(value)
      real(dp), intent(in) :: c
      real(dp) :: left, right, sc, cuts(3)
      call limits(c, left, right, sc)
      if (curvature > 0.0_dp) then
        cuts = asinh(([bottom - 1e-5_dp, bottom, bottom + 1e-5_dp]**2 - pivot)/sc)
      else
        cuts = left
      end if
      length_constant = c
      value = adaptive_integral(length_integrand, left, right, cuts, 3e-9_dp, 2000)
    end function length

    real(dp) function length_integrand(t)
      real(dp), intent(in) :: t
      length_integrand = derivative(t, length_constant)
    end function length_integrand

    real(dp) function gap(c)
      real(dp), intent(in) :: c
      gap = length(c) - height
    end function gap

    real(dp) function log_gap(lc)
      real(dp), intent(in) :: lc
      log_gap = length(exp(lc)) - height
    end function log_gap
  end subroutine monotone

  !> Roots of the spline inside its knot range, by bisection on monotone pieces of each cubic.
  function cubic_roots(spline) result(roots)
    type(cubic_spline), intent(in) :: spline
    real(dp), allocatable :: roots(:), marks(:)
    real(dp) :: h, a, b, c, disc, root
    integer :: i, k
    logical :: ok
    allocate (roots(0))
    do i = 1, size(spline%x) - 1
      h = spline%x(i + 1) - spline%x(i)
      a = 3.0_dp*spline%c(4, i)
      b = 2.0_dp*spline%c(3, i)
      c = spline%c(2, i)
      marks = [0.0_dp]
      if (a /= 0.0_dp) then
        disc = b*b - 4.0_dp*a*c
        if (disc > 0.0_dp) then
          marks = [marks, (-b - sqrt(disc))/(2.0_dp*a), (-b + sqrt(disc))/(2.0_dp*a)]
        end if
      else if (b /= 0.0_dp) then
        marks = [marks, -c/b]
      end if
      marks = sort_unique([pack(marks, marks > 0.0_dp .and. marks < h), 0.0_dp, h])
      do k = 1, size(marks) - 1
        if (piece(marks(k)) == 0.0_dp) then
          roots = [roots, spline%x(i) + marks(k)]
        else if (piece(marks(k))*piece(marks(k + 1)) < 0.0_dp) then
          call brent_root(piece, marks(k), marks(k + 1), 1e-15_dp*h, root, ok)
          if (ok) roots = [roots, spline%x(i) + root]
        end if
      end do
    end do
    if (size(spline%x) > 1) then
      if (piece_end() == 0.0_dp) roots = [roots, spline%x(size(spline%x))]
    end if
  contains
    real(dp) function piece(s)
      real(dp), intent(in) :: s
      piece = spline%c(1, i) + s*(spline%c(2, i) + s*(spline%c(3, i) + s*spline%c(4, i)))
    end function piece

    real(dp) function piece_end()
      piece_end = spline%value(spline%x(size(spline%x)))
    end function piece_end
  end function cubic_roots

  pure integer function factorial(m)
    integer, intent(in) :: m
    integer :: k
    factorial = 1
    do k = 2, m
      factorial = factorial*k
    end do
  end function factorial

  !> Wall side and upstream side of a turning orbit whose valley is at depth [V]. With prescribed the barrier is
  !! wall_in + depth and the wall current is free; otherwise the barrier lets out the zero-current escaping flux.
  !! escaping is the normalized escaping flux and wall the wall potential [V].
  subroutine turning_orbit(model, depth, points, prescribed, wall_in, escaping, wall, inner, outer, found)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: depth, wall_in
    integer, intent(in) :: points
    logical, intent(in) :: prescribed
    real(dp), intent(out) :: escaping, wall
    type(turning_segment), intent(out) :: inner, outer
    logical, intent(out) :: found
    real(dp) :: barrier, factor
    logical :: ok
    found = .false.
    factor = 2.0_dp*qe*model%density/eps0
    if (prescribed) then
      wall = wall_in
      barrier = wall + depth
      escaping = 0.0_dp
      if (.not. (barrier >= 0.0_dp .and. depth >= 0.0_dp)) return
      escaping = model%emission%flux_above(barrier)
    else
      wall = 0.0_dp
      escaping = model%escape(depth)
      if (.not. (escaping > 0.0_dp .and. escaping <= model%source)) return
      call model%emission%barrier(escaping, barrier, ok)
      if (.not. ok) return
      wall = barrier - depth
    end if
    if (wall >= model%ion_limit) return
    call segment(inner_excess, depth, barrier, points, factor, inner, ok)
    if (.not. ok) return
    call segment(outer_excess, depth, depth, points, factor, outer, found)
  contains
    real(dp) function inner_excess(h)
      real(dp), intent(in) :: h
      inner_excess = model%surface_excess(h, depth, wall)
    end function inner_excess

    real(dp) function outer_excess(h)
      real(dp), intent(in) :: h
      outer_excess = model%upstream_edge_excess(h, depth, wall)
    end function outer_excess
  end subroutine turning_orbit

  !> Poisson first integral from the valley at depth over a potential rise width on a square-root grid.
  subroutine segment(excess, depth, width, points, factor, profile, found)
    procedure(scalar_function) :: excess
    real(dp), intent(in) :: depth, width, factor
    integer, intent(in) :: points
    type(turning_segment), intent(out) :: profile
    logical, intent(out) :: found
    real(dp), allocatable :: y(:), gradient(:), field2(:)
    real(dp) :: length
    integer :: j
    logical :: ok
    found = .false.
    if (width == 0.0_dp) then
      profile%distance = [0.0_dp]
      profile%phi = [-depth]
      profile%field = [0.0_dp]
      found = .true.
      return
    end if
    allocate (y(points), gradient(points))
    do j = 1, points
      y(j) = sqrt(width)*real(j - 1, dp)/real(points - 1, dp)
      gradient(j) = factor*excess(y(j)*y(j))
    end do
    if (.not. all(ieee_is_finite(gradient))) return
    field2 = cumulative_trapezoid(2.0_dp*y*gradient, y)
    if (gradient(1) <= 0.0_dp .or. any(field2(2:) <= 0.0_dp)) return
    profile%field = sqrt(field2)
    allocate (profile%distance(points))
    profile%distance(1) = 0.0_dp
    do j = 2, points
      call cell_length(y(j)*y(j) - y(j - 1)*y(j - 1), field2(j - 1), field2(j), gradient(j - 1), gradient(j), &
          length, ok)
      if (.not. ok) return
      profile%distance(j) = profile%distance(j - 1) + length
    end do
    profile%phi = y*y - depth
    found = .true.
  end subroutine segment

  !> Length [m] of a cell of potential width [V], with the squared field quadratic in the potential across it: the
  !! node values first and last [V^2/m^2] and the change of its slope, the net charge, from slope_first to slope_last
  !! [V/m^2]. A field that vanishes at a node where the charge does not is then an integrable end point of finite
  !! length, and the length grows without bound only where the field and the charge vanish together.
  subroutine cell_length(width, first, last, slope_first, slope_last, length, found)
    real(dp), intent(in) :: width, first, last, slope_first, slope_last
    real(dp), intent(out) :: length
    logical, intent(out) :: found
    real(dp) :: a, slope, root_a, top, bottom, spread
    found = .false.
    length = 0.0_dp
    a = (slope_last - slope_first)/(2.0_dp*width)
    slope = (last - first)/width - a*width
    if (abs(a)*width*width <= 1e-9_dp*max(first, last, abs(slope)*width)) then
      length = 2.0_dp*width/(sqrt(first) + sqrt(last))
    else if (a > 0.0_dp) then
      if (slope < 0.0_dp .and. slope*slope >= 4.0_dp*a*first .and. -slope < 2.0_dp*a*width) return
      root_a = sqrt(a)
      top = 2.0_dp*root_a*sqrt(last) + 2.0_dp*a*width + slope
      bottom = 2.0_dp*root_a*sqrt(first) + slope
      if (bottom == 0.0_dp) return
      if (top/bottom <= 0.0_dp) return
      length = log(top/bottom)/root_a
    else
      spread = sqrt(max(slope*slope - 4.0_dp*a*first, 0.0_dp))
      if (spread <= 0.0_dp) return
      length = (asin(min(max((-2.0_dp*a*width - slope)/spread, -1.0_dp), 1.0_dp)) &
          - asin(min(max(-slope/spread, -1.0_dp), 1.0_dp)))/sqrt(-a)
    end if
    found = ieee_is_finite(length) .and. length > 0.0_dp
  end subroutine cell_length

  !> Side (1 wall side, 2 upstream side) and interior node of a turning orbit where the field and the charge vanish
  !! together, the weakest field of the two sides; side is 0 without one. A field that only vanishes at the top
  !! leaves the charge finite there and gives no such level.
  subroutine neutral_level(inner, outer, side, node)
    type(turning_segment), intent(in) :: inner, outer
    integer, intent(out) :: side, node
    real(dp) :: weakest
    side = 0
    node = 0
    weakest = huge(1.0_dp)
    call search(inner%field, 1)
    call search(outer%field, 2)
  contains
    subroutine search(field, which)
      real(dp), intent(in) :: field(:)
      integer, intent(in) :: which
      real(dp) :: limit
      integer :: j
      limit = 1e-3_dp*maxval(field)**2
      do j = 2, size(field) - 1
        if (field(j) > field(j - 1) .or. field(j) > field(j + 1)) cycle
        if (field(j)**2 > limit .or. field(j) >= weakest) cycle
        weakest = field(j)
        side = which
        node = j
      end do
    end subroutine search
  end subroutine neutral_level

  !> Valley depths in [lo, upper] whose turning orbit spans height_m, on a scan dense near lo. A cell from a valid to
  !! a failed orbit is sampled toward the coarse validity boundary, where the span can turn sharply. The scan brackets
  !! with at most 129 points per segment and each root is then solved with the full point count. first_only stops at
  !! the first root; a finite scan can miss roots.
  subroutine turning_depths(model, height_m, points, lo, upper, prescribed, wall_in, first_only, depths)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: height_m, lo, upper, wall_in
    integer, intent(in) :: points
    logical, intent(in) :: prescribed, first_only
    real(dp), allocatable, intent(out) :: depths(:)
    real(dp) :: f(131), depth, difference, prev_depth, prev_diff, root, older_depth, older_diff, dip_side
    integer :: i, resolution
    logical :: have_prev, have_older, ok, failed, after_failure

    allocate (depths(0))
    f(1) = 0.0_dp
    do i = 2, 131
      f(i) = 1e-7_dp*(0.999999_dp/1e-7_dp)**(real(i - 2, dp)/129.0_dp)
    end do
    have_prev = .false.
    have_older = .false.
    after_failure = .false.
    prev_depth = 0.0_dp
    prev_diff = 0.0_dp
    older_depth = 0.0_dp
    older_diff = 0.0_dp
    dip_side = 1.0_dp
    resolution = min(points, 129)
    do i = 1, 131
      depth = lo + (upper - lo)*f(i)
      difference = scan_value(depth, failed)
      if (failed) then
        if (have_prev) call boundary_cell(prev_depth, depth, lo + (upper - lo)*f(min(i + 1, 131)))
        have_prev = .false.
        have_older = .false.
        after_failure = .true.
      else
        ! Prescribed walls also search the cell from a failed orbit up to the first valid one.
        if (after_failure .and. prescribed .and. .not. first_only) &
            call boundary_cell(depth, lo + (upper - lo)*f(i - 1), lo + (upper - lo)*f(max(i - 2, 1)))
        after_failure = .false.
        if (have_prev .and. (sign(1.0_dp, difference) /= sign(1.0_dp, prev_diff))) then
          call refine(prev_depth, depth, max(lo, 2.0_dp*prev_depth - depth), min(upper, 2.0_dp*depth - prev_depth), &
              root, ok)
          if (ok) call add_root(root)
        else if (have_older) then
          call dip(older_depth, older_diff, prev_depth, prev_diff, depth, difference)
        end if
        have_older = have_prev
        older_depth = prev_depth
        older_diff = prev_diff
        have_prev = .true.
        prev_depth = depth
        prev_diff = difference
      end if
      if (first_only .and. size(depths) > 0) exit
    end do
    if (.not. first_only .and. size(depths) > 1) depths = sort_unique(depths)
  contains
    !> Roots in a coarse cell from a valid orbit at a to a failed one at b (either order): bisect the coarse validity
    !! boundary, sample the coarse span at distances to it shrinking geometrically to 1e-12 of the cell, and refine every
    !! sign change. The span can dip below and rise above the height again close to the boundary; next is the grid
    !! point beyond b.
    subroutine boundary_cell(a, b, next)
      real(dp), intent(in) :: a, b, next
      real(dp) :: valid, invalid, mid, xs(0:40), fs(0:40), value, low_window, high_window
      integer :: k, j
      logical :: bad, good, oks(0:40)
      valid = a
      invalid = b
      do k = 1, 60
        mid = 0.5_dp*(valid + invalid)
        if (mid == valid .or. mid == invalid) exit
        value = span(mid, resolution, bad)
        if (bad) then
          invalid = mid
        else
          valid = mid
        end if
      end do
      do j = 0, 40
        xs(j) = valid - (valid - a)*10.0_dp**(-12.0_dp*real(j, dp)/40.0_dp)
        if (j == 0) xs(j) = a
        fs(j) = scan_value(xs(j), bad)
        oks(j) = .not. bad
      end do
      ! A dip can straddle the last main-grid samples and the first samples of the cell.
      if (have_older .and. oks(1) .and. b > a) call dip(older_depth, older_diff, xs(0), fs(0), xs(1), fs(1))
      do j = 1, 39
        if (oks(j - 1) .and. oks(j) .and. oks(j + 1)) call dip(xs(j - 1), fs(j - 1), xs(j), fs(j), xs(j + 1), fs(j + 1))
      end do
      do j = 1, 40
        if (.not. (oks(j - 1) .and. oks(j))) cycle
        if (sign(1.0_dp, fs(j - 1)) == sign(1.0_dp, fs(j))) cycle
        ! The full-resolution boundary can lie past the coarse one, so the fallback window runs to the next grid point.
        low_window = xs(max(j - 2, 0))
        high_window = next
        call refine(xs(j - 1), xs(j), low_window, high_window, value, good)
        if (good) call add_root(value)
        if (first_only .and. size(depths) > 0) return
      end do
      if (oks(40)) then
        if (fs(40) < 0.0_dp) call limit_root(xs(40), invalid, next)
      end if
    end subroutine boundary_cell

    !> Full-resolution root next to a failed orbit when the span at the valid depth a is still short; the orbit fails
    !! at b with the coarse points and next is the grid point beyond. The length diverges logarithmically toward a
    !! neutral field-free level, so heights beyond the reach of double precision in the depth take the last valid
    !! depth; turning_result extends the level there.
    subroutine limit_root(a, b, next)
      real(dp), intent(in) :: a, b, next
      type(turning_segment) :: inner, outer
      real(dp) :: l, r, m, value, escaping, wall
      integer :: k, side, node
      logical :: bad, good, adjacent
      l = a
      r = b
      value = span(l, points, bad)
      if (bad) return
      if (value >= 0.0_dp) return
      ! The full-resolution boundary can lie past the coarse one.
      value = span(r, points, bad)
      if (.not. bad .and. value < 0.0_dp .and. next /= b) then
        l = r
        r = next
        value = span(r, points, bad)
      end if
      if (.not. bad) then
        if (value >= 0.0_dp) call bracketed(l, r)
        return
      end if
      adjacent = .false.
      do k = 1, 80
        m = 0.5_dp*(l + r)
        adjacent = m == l .or. m == r
        if (adjacent) exit
        value = span(m, points, bad)
        if (bad) then
          r = m
        else if (value >= 0.0_dp) then
          call bracketed(l, m)
          return
        else
          l = m
        end if
      end do
      if (.not. adjacent) return
      call turning_orbit(model, l, points, prescribed, wall_in, escaping, wall, inner, outer, good)
      if (.not. good) return
      call neutral_level(inner, outer, side, node)
      if (side /= 0) call add_root(l)
    end subroutine limit_root

    !> Add the full-resolution root between a short span at a and a long one at b.
    subroutine bracketed(a, b)
      real(dp), intent(in) :: a, b
      real(dp) :: root
      logical :: good
      resolution = points
      call brent_root(span_value, a, b, 2e-14_dp, root, good)
      resolution = min(points, 129)
      if (good) call add_root(root)
    end subroutine bracketed

    !> Near-tangent pair (prescribed walls only): when the middle of three valid coarse samples of one sign is closest
    !! to the height, minimize the distance to the height with the full-resolution span (golden section) and, if the
    !! extremum crosses it, solve both sides. The coarse span can stay on one side where the full span crosses.
    !! The zero-current search keeps the Python scan (no dip search) so that it selects the same first root.
    subroutine dip(x0, f0, x1, f1, x2, f2)
      real(dp), intent(in) :: x0, f0, x1, f1, x2, f2
      real(dp), parameter :: ratio = 0.6180339887498949_dp
      real(dp) :: a, b, c, d, fc, fd, xm, root, end_value
      integer :: k
      logical :: bad, good
      if (.not. prescribed .or. first_only) return
      if (sign(1.0_dp, f0) /= sign(1.0_dp, f1) .or. sign(1.0_dp, f1) /= sign(1.0_dp, f2)) return
      if (.not. (abs(f1) < abs(f0) .and. abs(f1) < abs(f2))) return
      dip_side = sign(1.0_dp, f1)
      resolution = points
      a = x0
      b = x2
      c = b - ratio*(b - a)
      d = a + ratio*(b - a)
      fc = guarded(c)
      fd = guarded(d)
      do k = 1, 100
        if (min(fc, fd) < 0.0_dp .or. abs(b - a) <= 1e-14_dp*max(abs(b), 1.0_dp)) exit
        if (fc < fd) then
          b = d
          d = c
          fd = fc
          c = b - ratio*(b - a)
          fc = guarded(c)
        else
          a = c
          c = d
          fc = fd
          d = a + ratio*(b - a)
          fd = guarded(d)
        end if
      end do
      if (min(fc, fd) < 0.0_dp) then
        xm = merge(c, d, fc < fd)
        end_value = dip_side*span(x0, points, bad)
        if (.not. bad .and. end_value > 0.0_dp) then
          call brent_root(span_value, x0, xm, 2e-14_dp, root, good)
          if (good) call add_root(root)
        end if
        end_value = dip_side*span(x2, points, bad)
        if (.not. bad .and. end_value > 0.0_dp) then
          call brent_root(span_value, xm, x2, 2e-14_dp, root, good)
          if (good) call add_root(root)
        end if
      end if
      resolution = min(points, 129)
    end subroutine dip

    !> Signed full-resolution span for dip (larger than any value for a failed orbit).
    real(dp) function guarded(x)
      real(dp), intent(in) :: x
      logical :: invalid
      guarded = dip_side*span(x, points, invalid)
      if (invalid) guarded = huge(1.0_dp)
    end function guarded

    !> Span minus height at a scan sample: the coarse span, or for prescribed walls the full-resolution span where the
    !! coarse one is within 2% of the height, so that signs next to a root follow the full resolution.
    real(dp) function scan_value(x, bad)
      real(dp), intent(in) :: x
      logical, intent(out) :: bad
      real(dp) :: full
      logical :: full_bad
      scan_value = span(x, resolution, bad)
      if (bad .or. .not. prescribed .or. first_only .or. resolution == points) return
      if (abs(scan_value) >= 0.02_dp*height_m) return
      full = span(x, points, full_bad)
      if (.not. full_bad) scan_value = full
    end function scan_value

    !> Append a root unless it repeats one already found.
    subroutine add_root(value)
      real(dp), intent(in) :: value
      if (size(depths) > 0) then
        if (any(abs(depths - value) <= 1e-12_dp*max(abs(value), 1.0_dp))) return
      end if
      depths = [depths, value]
    end subroutine add_root

    !> Root of the full-resolution span from a bracket [a, b] of the coarse span: the bracket itself when the full
    !! span changes sign on it, otherwise a full-resolution re-scan of the window [wa, wb] around it (the coarse cells
    !! next to the bracket, since a validity boundary moves with the resolution).
    subroutine refine(a, b, wa, wb, value, good)
      real(dp), intent(in) :: a, b, wa, wb
      real(dp), intent(out) :: value
      logical, intent(out) :: good
      real(dp) :: fa, fb
      logical :: bad_a, bad_b
      good = .false.
      value = a
      resolution = points
      fa = span(a, points, bad_a)
      fb = span(b, points, bad_b)
      if (.not. (bad_a .or. bad_b) .and. sign(1.0_dp, fa) /= sign(1.0_dp, fb)) &
          call brent_root(span_value, a, b, 2e-14_dp, value, good, fa, fb)
      if (.not. good) call rescan(wa, wb, 0.5_dp*(a + b), value, good)
      resolution = min(points, 129)
    end subroutine refine

    !> Full-resolution root nearest target on 33 points of [x_lo, x_hi]: sign changes between valid orbits, and a short
    !! span followed by a failed orbit, bisected toward the failure boundary. For prescribed walls every root found is
    !! added, and near-tangent pairs between the samples through dip.
    subroutine rescan(x_lo, x_hi, target, value, good)
      real(dp), intent(in) :: x_lo, x_hi, target
      real(dp), intent(out) :: value
      logical, intent(out) :: good
      real(dp) :: x0, f0, x1, f1, l, r, m, fm, root, xs(0:32), fs(0:32)
      integer :: j, k
      logical :: bad0, bad1, badm, found, oks(0:32)
      good = .false.
      value = x_lo
      x0 = x_lo
      f0 = span(x0, points, bad0)
      xs(0) = x0
      fs(0) = f0
      oks(0) = .not. bad0
      do j = 1, 32
        x1 = x_lo + (x_hi - x_lo)*real(j, dp)/32.0_dp
        f1 = span(x1, points, bad1)
        xs(j) = x1
        fs(j) = f1
        oks(j) = .not. bad1
        found = .false.
        if (.not. (bad0 .or. bad1) .and. sign(1.0_dp, f0) /= sign(1.0_dp, f1)) then
          call brent_root(span_value, x0, x1, 2e-14_dp, root, found, f0, f1)
        else if (.not. bad0 .and. bad1 .and. f0 < 0.0_dp) then
          l = x0
          r = x1
          do k = 1, 50
            m = 0.5_dp*(l + r)
            if (m == l .or. m == r) exit
            fm = span(m, points, badm)
            if (badm) then
              r = m
            else if (fm >= 0.0_dp) then
              call brent_root(span_value, l, m, 2e-14_dp, root, found)
              exit
            else
              l = m
            end if
          end do
        end if
        if (found) then
          if (.not. good .or. abs(root - target) < abs(value - target)) value = root
          good = .true.
          if (prescribed .and. .not. first_only) call add_root(root)
        end if
        x0 = x1
        f0 = f1
        bad0 = bad1
      end do
      ! A pair of full-resolution roots can fall between two of these samples.
      do j = 1, 31
        if (oks(j - 1) .and. oks(j) .and. oks(j + 1)) call dip(xs(j - 1), fs(j - 1), xs(j), fs(j), xs(j + 1), fs(j + 1))
      end do
      resolution = points
    end subroutine rescan

    real(dp) function span_value(d)
      real(dp), intent(in) :: d
      logical :: bad
      span_value = span(d, resolution, bad)
      if (bad) span_value = ieee_value(0.0_dp, ieee_quiet_nan)
    end function span_value

    real(dp) function span(d, count, bad)
      real(dp), intent(in) :: d
      integer, intent(in) :: count
      logical, intent(out) :: bad
      type(turning_segment) :: inner, outer
      real(dp) :: escaping, wall
      logical :: found
      call turning_orbit(model, d, count, prescribed, wall_in, escaping, wall, inner, outer, found)
      bad = .not. found
      span = 0.0_dp
      if (bad) return
      span = inner%distance(size(inner%distance)) + outer%distance(size(outer%distance)) - height_m
    end function span
  end subroutine turning_depths

  !> Branch A profile of the turning orbit with its valley at depth.
  subroutine turning_result(model, depth, height_m, points, prescribed, wall_in, monotone_limit, result, found)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: depth, height_m, wall_in, monotone_limit
    integer, intent(in) :: points
    logical, intent(in) :: prescribed
    type(finite_column_result), intent(out) :: result
    logical, intent(out) :: found
    type(turning_segment) :: inner, outer
    real(dp) :: escaping, wall, z_min, missing
    integer :: n_inner, n_outer, side, node
    call turning_orbit(model, depth, points, prescribed, wall_in, escaping, wall, inner, outer, found)
    if (.not. found) return
    ! The depth resolves the height only up to its last digit next to the neutral level; the level takes the rest.
    call neutral_level(inner, outer, side, node)
    missing = height_m - inner%distance(size(inner%distance)) - outer%distance(size(outer%distance))
    if (missing > 1e-9_dp*height_m) then
      if (side == 1) call extend(inner, node, missing)
      if (side == 2) call extend(outer, node, missing)
    end if
    n_inner = size(inner%distance)
    n_outer = size(outer%distance)
    z_min = inner%distance(n_inner)
    allocate (result%z_m(n_inner + n_outer - 1), result%potential_v(n_inner + n_outer - 1), &
        result%field_v_m(n_inner + n_outer - 1))
    result%z_m(:n_inner) = z_min - inner%distance(n_inner:1:-1)
    result%z_m(n_inner + 1:) = z_min + outer%distance(2:)
    result%potential_v(:n_inner) = inner%phi(n_inner:1:-1)
    result%potential_v(n_inner + 1:) = outer%phi(2:)
    result%field_v_m(:n_inner) = inner%field(n_inner:1:-1)
    result%field_v_m(n_inner + 1:) = -outer%field(2:)
    call finish_column(model, 'A', escaping, z_min, monotone_limit, -depth, result)
  contains
    !> Repeat the node and move the part beyond it away from the valley by length [m].
    subroutine extend(part, at, length)
      type(turning_segment), intent(inout) :: part
      integer, intent(in) :: at
      real(dp), intent(in) :: length
      part%distance = [part%distance(:at), part%distance(at:) + length]
      part%phi = [part%phi(:at), part%phi(at:)]
      part%field = [part%field(:at), part%field(at:)]
    end subroutine extend
  end subroutine turning_result

  !> Mark a filled profile valid and store the plane quantities and the wall current of the escaping flux
  !! (normalized) with the electron path minimum minimum_potential [V].
  subroutine finish_column(model, branch, escaping, minimum_height, monotone_limit, minimum_potential, result)
    type(fixed_orbits), intent(in) :: model
    character(len=1), intent(in) :: branch
    real(dp), intent(in) :: escaping, minimum_height, monotone_limit, minimum_potential
    type(finite_column_result), intent(inout) :: result
    result%valid = .true.
    result%branch = branch
    result%escaping_flux_m2_s = escaping*model%speed*model%density
    result%minimum_height_m = minimum_height
    result%monotone_max_height_m = monotone_limit
    result%wall_potential_v = result%potential_v(1)
    result%wall_field_v_m = result%field_v_m(1)
    result%minimum_potential_v = minimum_potential
    result%current_residual_a_m2 = qe*model%speed*model%density* &
        (model%influx(-min(minimum_potential, 0.0_dp)) - escaping - model%ion_flux)
  end subroutine finish_column

end module sheath_model_finite_column
