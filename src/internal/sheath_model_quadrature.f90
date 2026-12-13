! SPDX-License-Identifier: MIT
!> Gauss-Legendre rules, bracketed scalar roots and not-a-knot cubic splines without sheath parameters.
module sheath_model_quadrature
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, pi
  implicit none
  private
  public :: gauss_legendre_unit, dawson, brent_root, scalar_function
  public :: cubic_spline, build_cubic_spline, cumulative_trapezoid, adaptive_integral, sort_unique

  abstract interface
    real(dp) function scalar_function(x) result(y)
      import :: dp
      real(dp), intent(in) :: x
    end function scalar_function
  end interface

  !> Piecewise cubic s(x) = c0 + c1 dx + c2 dx^2 + c3 dx^3 on [x(i), x(i+1)].
  type :: cubic_spline
    real(dp), allocatable :: x(:), c(:, :)
  contains
    procedure :: value => spline_value
    procedure :: slope => spline_slope
    procedure :: slope_roots => spline_slope_roots
  end type cubic_spline

contains

  !> Gauss-Legendre nodes and weights of order n mapped to [0, 1]; the weights sum to one.
  pure subroutine gauss_legendre_unit(n, x, w)
    integer, intent(in) :: n
    real(dp), intent(out) :: x(n), w(n)
    real(dp) :: z, z1, p1, p2, p3, pp
    integer :: i, j, iteration
    do i = 1, (n + 1)/2
      z = cos(pi*(real(i, dp) - 0.25_dp)/(real(n, dp) + 0.5_dp))
      do iteration = 1, 100
        p1 = 1.0_dp
        p2 = 0.0_dp
        do j = 1, n
          p3 = p2
          p2 = p1
          p1 = ((2.0_dp*j - 1.0_dp)*z*p2 - (j - 1.0_dp)*p3)/real(j, dp)
        end do
        pp = n*(z*p1 - p2)/(z*z - 1.0_dp)
        z1 = z
        z = z1 - p1/pp
        if (abs(z - z1) <= 4.0_dp*epsilon(1.0_dp)) exit
      end do
      p1 = 1.0_dp
      p2 = 0.0_dp
      do j = 1, n
        p3 = p2
        p2 = p1
        p1 = ((2.0_dp*j - 1.0_dp)*z*p2 - (j - 1.0_dp)*p3)/real(j, dp)
      end do
      pp = n*(z*p1 - p2)/(z*z - 1.0_dp)
      x(i) = 0.5_dp*(1.0_dp - z)
      x(n + 1 - i) = 0.5_dp*(1.0_dp + z)
      w(i) = 1.0_dp/((1.0_dp - z*z)*pp*pp)
      w(n + 1 - i) = w(i)
    end do
  end subroutine gauss_legendre_unit

  !> Positive Taylor series up to 7, then the decreasing part of the
  !! asymptotic expansion. The latter avoids an exponential overflow.
  pure elemental real(dp) function dawson(x) result(value)
    real(dp), intent(in) :: x
    real(dp) :: term
    integer :: j
    if (abs(x) <= 7) then
      term = x*exp(-x*x)
      value = term
      do j = 1, 180
        term = term*(x*x/j)*(2*j - 1)/(2*j + 1)
        value = value + term
        if (abs(term) <= epsilon(value)*abs(value)) exit
      end do
    else
      term = 0.5_dp/x
      value = term
      do j = 1, 48
        term = term*((j - 0.5_dp)/x)/x
        value = value + term
        if (abs(term) <= epsilon(value)*abs(value)) exit
      end do
    end if
  end function dawson

  !> Brent's method on a sign-changing bracket [a, b]; ok is false without a sign change or a finite root.
  !! Tolerance is xtol + 4 eps |x|, as in scipy.optimize.brentq.
  subroutine brent_root(f, a, b, xtol, root, ok, fa_in, fb_in)
    procedure(scalar_function) :: f
    real(dp), intent(in) :: a, b, xtol
    real(dp), intent(out) :: root
    logical, intent(out) :: ok
    real(dp), intent(in), optional :: fa_in, fb_in
    real(dp) :: xpre, xcur, xblk, fpre, fcur, fblk, spre, scur, sbis, stry, dpre, dblk, tol
    integer :: iteration
    ok = .false.
    xpre = a
    xcur = b
    if (present(fa_in)) then
      fpre = fa_in
    else
      fpre = f(xpre)
    end if
    if (present(fb_in)) then
      fcur = fb_in
    else
      fcur = f(xcur)
    end if
    root = xcur
    if (.not. (ieee_is_finite(fpre) .and. ieee_is_finite(fcur))) return
    if (fpre == 0.0_dp) then
      root = xpre
      ok = .true.
      return
    end if
    if (fcur == 0.0_dp) then
      ok = .true.
      return
    end if
    if (sign(1.0_dp, fpre) == sign(1.0_dp, fcur)) return
    xblk = 0.0_dp
    fblk = 0.0_dp
    spre = 0.0_dp
    scur = 0.0_dp
    do iteration = 1, 200
      if (fpre /= 0.0_dp .and. fcur /= 0.0_dp .and. sign(1.0_dp, fpre) /= sign(1.0_dp, fcur)) then
        xblk = xpre
        fblk = fpre
        spre = xcur - xpre
        scur = spre
      end if
      if (abs(fblk) < abs(fcur)) then
        xpre = xcur
        xcur = xblk
        xblk = xpre
        fpre = fcur
        fcur = fblk
        fblk = fpre
      end if
      tol = (xtol + 4.0_dp*epsilon(1.0_dp)*abs(xcur))/2.0_dp
      sbis = (xblk - xcur)/2.0_dp
      if (fcur == 0.0_dp .or. abs(sbis) < tol) then
        root = xcur
        ok = ieee_is_finite(root)
        return
      end if
      if (abs(spre) > tol .and. abs(fcur) < abs(fpre)) then
        if (xpre == xblk) then
          stry = -fcur*(xcur - xpre)/(fcur - fpre)
        else
          dpre = (fpre - fcur)/(xpre - xcur)
          dblk = (fblk - fcur)/(xblk - xcur)
          stry = -fcur*(fblk*dblk - fpre*dpre)/(dblk*dpre*(fblk - fpre))
        end if
        if (2.0_dp*abs(stry) < min(abs(spre), 3.0_dp*abs(sbis) - tol)) then
          spre = scur
          scur = stry
        else
          spre = sbis
          scur = sbis
        end if
      else
        spre = sbis
        scur = sbis
      end if
      xpre = xcur
      fpre = fcur
      if (abs(scur) > tol) then
        xcur = xcur + scur
      else
        xcur = xcur + sign(tol, sbis)
      end if
      fcur = f(xcur)
      if (.not. ieee_is_finite(fcur)) return
    end do
    root = xcur
  end subroutine brent_root

  !> Not-a-knot cubic spline through (x, y), the default of scipy.interpolate.CubicSpline.
  !! Two points give a line and three a parabola.
  subroutine build_cubic_spline(x, y, spline)
    real(dp), intent(in) :: x(:), y(:)
    type(cubic_spline), intent(out) :: spline
    real(dp), allocatable :: h(:), slope(:), a(:, :), rhs(:), m(:)
    integer :: n, i
    n = size(x)
    spline%x = x
    allocate (spline%c(4, n - 1))
    allocate (h(n - 1), slope(n - 1))
    h = x(2:) - x(:n - 1)
    slope = (y(2:) - y(:n - 1))/h
    allocate (m(n))
    if (n == 2) then
      m = slope(1)
    else if (n == 3) then
      ! Parabola through three points.
      m(1) = slope(1) - h(1)*(slope(2) - slope(1))/(h(1) + h(2))
      m(2) = slope(1) + h(1)*(slope(2) - slope(1))/(h(1) + h(2))
      m(3) = slope(2) + h(2)*(slope(2) - slope(1))/(h(1) + h(2))
    else
      ! Tridiagonal system for first derivatives with not-a-knot ends (as in scipy).
      allocate (a(3, n), rhs(n))
      a = 0.0_dp
      do i = 2, n - 1
        a(1, i) = h(i)
        a(2, i) = 2.0_dp*(h(i - 1) + h(i))
        a(3, i) = h(i - 1)
        rhs(i) = 3.0_dp*(h(i)*slope(i - 1) + h(i - 1)*slope(i))
      end do
      a(2, 1) = h(2)
      a(3, 1) = h(1) + h(2)
      rhs(1) = ((h(1) + 2.0_dp*a(3, 1))*h(2)*slope(1) + h(1)**2*slope(2))/a(3, 1)
      a(2, n) = h(n - 2)
      a(1, n) = h(n - 1) + h(n - 2)
      rhs(n) = (h(n - 1)**2*slope(n - 2) + (2.0_dp*a(1, n) + h(n - 1))*h(n - 2)*slope(n - 1))/a(1, n)
      call solve_banded_first_last(n, a, rhs, m)
    end if
    do i = 1, n - 1
      spline%c(1, i) = y(i)
      spline%c(2, i) = m(i)
      spline%c(3, i) = (3.0_dp*slope(i) - 2.0_dp*m(i) - m(i + 1))/h(i)
      spline%c(4, i) = (m(i) + m(i + 1) - 2.0_dp*slope(i))/h(i)**2
    end do
  end subroutine build_cubic_spline

  !> Solve the spline derivative system: interior rows are tridiagonal (a(1,i) m(i-1) + a(2,i) m(i) + a(3,i) m(i+1));
  !! row 1 is a(2,1) m(1) + a(3,1) m(2) and row n is a(1,n) m(n-1) + a(2,n) m(n).
  subroutine solve_banded_first_last(n, a, rhs, m)
    integer, intent(in) :: n
    real(dp), intent(in) :: a(3, n), rhs(n)
    real(dp), intent(out) :: m(n)
    real(dp) :: diag(n), upper(n), lower(n), b(n), factor
    integer :: i
    ! Row i couples m(i-1), m(i), m(i+1): lower(i), diag(i), upper(i).
    lower = 0.0_dp
    upper = 0.0_dp
    diag(1) = a(2, 1)
    upper(1) = a(3, 1)
    do i = 2, n - 1
      lower(i) = a(1, i)
      diag(i) = a(2, i)
      upper(i) = a(3, i)
    end do
    lower(n) = a(1, n)
    diag(n) = a(2, n)
    b = rhs
    do i = 2, n
      factor = lower(i)/diag(i - 1)
      diag(i) = diag(i) - factor*upper(i - 1)
      b(i) = b(i) - factor*b(i - 1)
    end do
    m(n) = b(n)/diag(n)
    do i = n - 1, 1, -1
      m(i) = (b(i) - upper(i)*m(i + 1))/diag(i)
    end do
  end subroutine solve_banded_first_last

  pure integer function spline_interval(self, s) result(i)
    class(cubic_spline), intent(in) :: self
    real(dp), intent(in) :: s
    integer :: lo, hi, mid, n
    n = size(self%x)
    lo = 1
    hi = n
    if (s <= self%x(1)) then
      i = 1
      return
    end if
    if (s >= self%x(n)) then
      i = n - 1
      return
    end if
    do while (hi - lo > 1)
      mid = (lo + hi)/2
      if (s >= self%x(mid)) then
        lo = mid
      else
        hi = mid
      end if
    end do
    i = lo
  end function spline_interval

  !> Spline value; outside the knots the end cubics extrapolate.
  pure real(dp) function spline_value(self, s) result(value)
    class(cubic_spline), intent(in) :: self
    real(dp), intent(in) :: s
    real(dp) :: dx
    integer :: i
    i = spline_interval(self, s)
    dx = s - self%x(i)
    value = self%c(1, i) + dx*(self%c(2, i) + dx*(self%c(3, i) + dx*self%c(4, i)))
  end function spline_value

  pure real(dp) function spline_slope(self, s) result(value)
    class(cubic_spline), intent(in) :: self
    real(dp), intent(in) :: s
    real(dp) :: dx
    integer :: i
    i = spline_interval(self, s)
    dx = s - self%x(i)
    value = self%c(2, i) + dx*(2.0_dp*self%c(3, i) + 3.0_dp*dx*self%c(4, i))
  end function spline_slope

  !> Zeros of the spline derivative inside the knot range, ascending.
  pure function spline_slope_roots(self) result(roots)
    class(cubic_spline), intent(in) :: self
    real(dp), allocatable :: roots(:)
    real(dp) :: a, b, c, disc, r(2), h, q
    integer :: i, k, count
    allocate (roots(0))
    do i = 1, size(self%x) - 1
      h = self%x(i + 1) - self%x(i)
      a = 3.0_dp*self%c(4, i)
      b = 2.0_dp*self%c(3, i)
      c = self%c(2, i)
      count = 0
      if (a == 0.0_dp) then
        if (b /= 0.0_dp) then
          count = 1
          r(1) = -c/b
        end if
      else
        disc = b*b - 4.0_dp*a*c
        if (disc >= 0.0_dp) then
          q = -0.5_dp*(b + sign(sqrt(disc), b))
          count = 0
          if (q /= 0.0_dp) then
            count = count + 1
            r(count) = c/q
          end if
          count = count + 1
          r(count) = q/a
        end if
      end if
      do k = 1, count
        if (r(k) >= 0.0_dp .and. r(k) <= h) roots = [roots, self%x(i) + r(k)]
      end do
    end do
  end function spline_slope_roots

  !> Globally adaptive Gauss-Kronrod (7/15) integral of f over [a, b] with interior breakpoints,
  !! bisecting the panel of largest error estimate until the total estimate is at most epsabs.
  real(dp) function adaptive_integral(f, a, b, breaks, epsabs, max_panels) result(total)
    procedure(scalar_function) :: f
    real(dp), intent(in) :: a, b, breaks(:), epsabs
    integer, intent(in) :: max_panels
    real(dp), parameter :: xk(8) = [0.991455371120812639206854697526329_dp, 0.949107912342758524526189684047851_dp, &
        0.864864423359769072789712788640926_dp, 0.741531185599394439863864773280788_dp, &
        0.586087235467691130294144845693013_dp, 0.405845151377397166906606412076961_dp, &
        0.207784955007898467600689403773245_dp, 0.0_dp]
    real(dp), parameter :: wk(8) = [0.022935322010529224963732008058970_dp, 0.063092092629978553290700663189204_dp, &
        0.104790010322250183839876322541518_dp, 0.140653259715525918745189590510238_dp, &
        0.169004726639267902826583426598550_dp, 0.190350578064785409913256402421014_dp, &
        0.204432940075298892414161999234649_dp, 0.209482141084727828012999174891714_dp]
    real(dp), parameter :: wg(4) = [0.129484966168869693270611432679082_dp, 0.279705391489276667901467771423780_dp, &
        0.381830050505118944950369775488975_dp, 0.417959183673469387755102040816327_dp]
    real(dp), allocatable :: lo(:), hi(:), val(:), err(:), points(:)
    real(dp) :: mid
    integer :: n, i, worst
    points = [a, pack(breaks, breaks > a .and. breaks < b), b]
    n = size(points) - 1
    allocate (lo(max_panels + n), hi(max_panels + n), val(max_panels + n), err(max_panels + n))
    do i = 1, n
      lo(i) = points(i)
      hi(i) = points(i + 1)
      call kronrod(lo(i), hi(i), val(i), err(i))
    end do
    do while (sum(err(:n)) > epsabs .and. n < max_panels + size(points) - 1)
      worst = maxloc(err(:n), 1)
      mid = 0.5_dp*(lo(worst) + hi(worst))
      if (mid <= lo(worst) .or. mid >= hi(worst)) exit
      n = n + 1
      lo(n) = mid
      hi(n) = hi(worst)
      hi(worst) = mid
      call kronrod(lo(worst), hi(worst), val(worst), err(worst))
      call kronrod(lo(n), hi(n), val(n), err(n))
    end do
    total = sum(val(:n))
  contains
    subroutine kronrod(left, right, value, error)
      real(dp), intent(in) :: left, right
      real(dp), intent(out) :: value, error
      real(dp) :: centre, half, fc, f1, f2, gauss
      integer :: j
      centre = 0.5_dp*(left + right)
      half = 0.5_dp*(right - left)
      fc = f(centre)
      value = wk(8)*fc
      gauss = wg(4)*fc
      do j = 1, 7
        f1 = f(centre - half*xk(j))
        f2 = f(centre + half*xk(j))
        value = value + wk(j)*(f1 + f2)
        if (mod(j, 2) == 0) gauss = gauss + wg(j/2)*(f1 + f2)
      end do
      value = value*half
      error = abs(value - gauss*half)
    end subroutine kronrod
  end function adaptive_integral

  !> Ascending values with exact duplicates removed.
  pure function sort_unique(values) result(sorted)
    real(dp), intent(in) :: values(:)
    real(dp), allocatable :: sorted(:)
    real(dp) :: work(size(values)), key
    integer :: i, j, n
    work = values
    do i = 2, size(work)
      key = work(i)
      j = i - 1
      do while (j >= 1)
        if (work(j) <= key) exit
        work(j + 1) = work(j)
        j = j - 1
      end do
      work(j + 1) = key
    end do
    n = 0
    do i = 1, size(work)
      if (n > 0) then
        if (work(i) == work(n)) cycle
      end if
      n = n + 1
      work(n) = work(i)
    end do
    sorted = work(:n)
  end function sort_unique

  !> Cumulative trapezoid of y over x with a leading zero, as scipy.integrate.cumulative_trapezoid(initial=0).
  pure function cumulative_trapezoid(y, x) result(total)
    real(dp), intent(in) :: y(:), x(:)
    real(dp) :: total(size(y))
    integer :: i
    total(1) = 0.0_dp
    do i = 2, size(y)
      total(i) = total(i - 1) + 0.5_dp*(y(i) + y(i - 1))*(x(i) - x(i - 1))
    end do
  end function cumulative_trapezoid

end module sheath_model_quadrature
