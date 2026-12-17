! SPDX-License-Identifier: MIT
!> Numerical exclusion of an interior global minimum of a smooth
!! constant-density similarity exterior. Speeds are positive inward,
!! in units of sqrt(eT/me). G(z) = integral F(u)/(u-z) du.
!!
!! On either side of the resonant velocity -xi at the minimum, the
!! origins are the edge (-v) and the initial wind (w). A jump in F
!! would make Re G diverge on the wind side. Thus G_edge(-v+i0) and
!! G_wind(w+i0) must agree, with -v <= -xi <= w < w_in(v).
!! Test the two origins of the edge population separately. Failure
!! to exclude a pairing is inconclusive.
module sheath_model_similarity
  use sheath_model_constants, only: dp, pi
  use sheath_model_quadrature, only: dawson
  use sheath_model_crossflow_emission, only: crossflow_emission
  implicit none
  private
  public :: excludes_minimum
  integer, parameter :: n = 256
  real(dp), parameter :: pad = 1.e-4_dp, sqrt2pi = sqrt(2*pi)

  type :: wind_range
    real(dp) :: low, high, hmin, hmax, slope
  end type
contains

  logical function excludes_minimum(fraction, mean, sigma, source, temp, u, weight, initial, f, q, flux, a, b)
    real(dp), intent(in) :: fraction(:), mean(:), sigma(:), temp, u(:), weight(:), initial(:), f(:), q(:), flux(:), a, b
    type(crossflow_emission), intent(in) :: source
    real(dp) :: c, mirror, incident, current, first, last
    integer :: k
    excludes_minimum = .false.
    k = count(u < b)
    if (k == 0 .or. k == size(u)) return
    first = initial(1)
    last = initial(k + 1)
    c = sum(weight(k + 1:)*f(k + 1:)/u(k + 1:)) - sum(flux/(q*q + b*b))
    if (.not. (c < -pad)) return
    if (.not. reflected_excluded()) return
    mirror = dot_product(weight(:k), f(:k))
    incident = dot_product(weight(k + 1:), f(k + 1:))
    current = dot_product(weight(k + 1:)*f(k + 1:), u(k + 1:))
    excludes_minimum = emitted_excluded()

  contains
    ! Enclose M, Re G and the maximum M' in a speed interval.
    function wind(lo, hi) result(g)
      real(dp), intent(in) :: lo, hi
      type(wind_range) :: g
      real(dp) :: p, s, x, y, t, amp, h, width
      integer :: i
      h = 0
      width = 0
      g%low = 0
      g%high = 0
      g%slope = 0
      do i = 1, size(fraction)
        p = fraction(i)
        s = sigma(i)
        x = (lo - mean(i))/s
        y = (hi - mean(i))/s
        amp = p/(sqrt2pi*s)
        g%low = g%low + amp*exp(-.5_dp*max(y, -x)**2)
        g%high = g%high + amp*exp(-.5_dp*max(0._dp, x, -y)**2)
        h = h - p*sqrt(2._dp)/s*dawson((x + y)/sqrt(8._dp))
        ! The sine transform of a Gaussian gives |H'| <= 1/s^2.
        width = width + .5_dp*(hi - lo)*p/s**2
        t = min(y, max(-1._dp, x))
        g%slope = g%slope + amp/s*max(-t*exp(-.5_dp*t*t), -y*exp(-.5_dp*y*y))
      end do
      g%hmin = h - width
      g%hmax = h + width
    end function

    logical function reflected_excluded()
      type(wind_range) :: test, reflected(n), incoming
      real(dp) :: start, split, step
      integer :: i, j
      reflected_excluded = .false.
      ! w_in(0+) is between -b and the first sample. Re G there is c.
      step = (b + first + pad)/n
      do i = 1, n
        start = -b + (i - 1)*step
        test = wind(start, start + step)
        if (test%hmin <= c + pad .and. test%hmax >= c - pad) exit
      end do
      if (i > n) return
      ! M cannot agree at distinct velocities within its decreasing tail.
      step = (b + last + pad)/n
      split = -b
      do i = 1, n
        test = wind(-b + (i - 1)*step, -b + i*step)
        if (test%slope >= -1.e-8_dp) split = -b + i*step
      end do
      if (split > -b) then
        step = (b + min(first + pad, split))/n
        do i = 1, n
          reflected(i) = wind(-b + (i - 1)*step, -b + i*step)
        end do
        ! On 0<v<b the reflected terms cancel in H(-v)+H(v).
        ! Under the cumulative test below this sum is at most 2c.
        step = (last + pad - start)/n
        do i = 1, n
          incoming = wind(start + (i - 1)*step, start + i*step)
          do j = 1, n
            if (reflected(j)%low > incoming%high + 1.e-8_dp .or. reflected(j)%high < incoming%low - 1.e-8_dp) cycle
            if (.not. (reflected(j)%hmin + incoming%hmin > 2*c + 4*pad)) return
          end do
        end do
      end if
      reflected_excluded = .true.
    end function

    real(dp) function density(v)
      real(dp), intent(in) :: v
      density = temp*source%differential(temp*(a + .5_dp*(v*v - b*b)))
    end function

    real(dp) function above(v)
      real(dp), intent(in) :: v
      above = source%flux_above(temp*(a + .5_dp*(v*v - b*b)))
    end function

    ! Determine where the source VDF is nonincreasing. For the log
    ! cubic p, x,y,z are Bernstein coefficients of p' in the unit
    ! bin. Check nonnegative coefficients of (p')^2+p''. Also bound
    ! the differential flux from above in each bin.
    subroutine spectral_limits(limit, v, upper)
      real(dp), intent(out) :: limit, v(:), upper(:)
      real(dp) :: h, x, y, z, coeff(5)
      logical :: convex
      integer :: i, j
      limit = huge(1._dp)
      do i = 1, source%last
        h = source%edges(i + 1) - source%edges(i)
        v(i) = sqrt(max(0._dp, b*b + 2*(source%edges(i + 1)/temp - a)))
        if (i < source%last) then
          x = source%log_slopes(i)*h
          z = source%log_slopes(i + 1)*h
          y = 3*(source%log_tails(i + 1) - source%log_tails(i)) - x - z
          coeff = [x*x, x*y, (x*z + 2*y*y)/3, y*z, z*z]
          do j = 1, 5
            coeff(j) = coeff(j) + .5_dp*((5 - j)*(y - x) + (j - 1)*(z - y))
          end do
          convex = all(coeff >= 0)
          upper(i) = temp*source%tails(i)*max(-x, -y, -z)/h
        else
          ! The last bin interpolates the flux itself.
          x = source%final_slopes(1)
          y = -3*source%tails(i)/h - x
          convex = x <= y .and. y <= 0
          upper(i) = temp*max(-x, -y)
        end if
        if (.not. convex .and. source%edges(i + 1) >= a*temp) then
          limit = min(limit, sqrt(max(0._dp, b*b + 2*(source%edges(i)/temp - a))))
        end if
      end do
    end subroutine

    ! High-speed tail. Require L(v)<M(w) throughout -v<=w<=first.
    subroutine tail(right, limit)
      real(dp), intent(out) :: right, limit
      real(dp) :: v(source%last), upper(source%last), d, s, tau
      type(wind_range) :: g
      integer :: i
      right = max(3._dp, 2*b)
      limit = huge(1._dp)
      if (source%binned) then
        if (a*temp < source%edges(1)) then
          right = b
          return
        end if
        call spectral_limits(limit, v, upper)
        right = min(right, limit - 1.e-8_dp)
        do i = 1, source%last
          if (v(i) <= right) cycle
          g = wind(-v(i), first + pad)
          if (.not. (upper(i) < .999_dp*g%low)) then
            right = b
            return
          end if
        end do
      else
        ! A single Gaussian whose ratio to L grows suffices.
        tau = source%tail_temperature()/temp
        do i = 1, size(fraction)
          d = mean(i)
          s = sigma(i)
          if (s*s <= tau .or. right/tau <= (right + d)/s**2 .or. right + d < abs(first + pad - d)) cycle
          if (density(right) < .999_dp*fraction(i)/(sqrt2pi*s)*exp(-.5_dp*((right + d)/s)**2)) return
        end do
        right = b
      end if
    end subroutine

    logical function emitted_excluded()
      real(dp) :: right, limit, scale, peak, j0, j1, g0, g1, lo, hi, bound, lower, step
      real(dp) :: plus, minus, y, t0, t1, jt, after, edge
      type(wind_range) :: test
      integer :: i, j
      emitted_excluded = .false.
      call tail(right, limit)
      if (.not. (right > b)) return
      scale = sum(fraction/sigma)
      peak = scale/sqrt2pi
      step = (right - b)/(2*n)
      g0 = density(b)
      j0 = above(b)
      lower = 0
      do i = 1, 2*n
        lo = b + (i - 1)*step
        hi = b + i*step
        g1 = density(hi)
        j1 = above(hi)
        ! C(x) = integral_b^x (F_in-L)/t dt. Bound this from both
        ! ends. If C<=0 weighting by decreasing t^2/(t^2-v^2), v<b,
        ! can only decrease the integral.
        bound = min(peak*log(hi/b) - lower, c + j0/lo**2)
        if (.not. (g1 > peak + pad .or. bound < -pad)) return
        if (i == 1 .and. .not. (g0 >= g1 .and. g1 > peak + pad)) return
        lower = lower + (j0 - j1)/hi**2
        test = wind(-hi, first + pad)
        if (g1 <= peak + pad .and. g0 >= .999_dp*test%low) then
          if (2*hi - b >= limit .or. 2*lo - b <= hi) return
          ! Pair t=v +/- y(v-b), 0<y<1, to lower bound the PV
          ! integral of L(t)/(v-t) over the whole speed interval.
          plus = 0
          do j = 1, n - 1
            y = real(j, dp)/n
            plus = plus + max(0._dp, density(hi - y*(hi - b)) - density(lo + y*(lo - b)))*log(1 + 1._dp/j)
          end do
          ! The negative tail from 2*lo-b upwards is bounded by the
          ! outward flux divided by the minimum t*(t-hi) in each bin.
          minus = 0
          t0 = 2*lo - b
          jt = above(t0)
          do j = 1, n
            t1 = hi + 64._dp**(real(j, dp)/n)*(2*lo - b - hi)
            after = above(t1)
            minus = minus + (jt - after)/(t0*(t0 - hi))
            jt = after
            t0 = t1
          end do
          minus = minus + jt/(t0*(t0 - hi))
          ! Jensen on the positive reflected and passing terms,
          ! Cauchy-Schwarz on each Gaussian sine transform.
          edge = 2*mirror/hi + incident**2/(incident*hi + current) + plus - minus
          if (.not. (edge > .5_dp*sqrt(pi)*scale + pad)) return
        end if
        j0 = j1
        g0 = g1
      end do
      emitted_excluded = c + j0/right**2 < -pad
    end function
  end function excludes_minimum
end module sheath_model_similarity
