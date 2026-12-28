! SPDX-License-Identifier: MIT
!> Exterior of the cross-flow model above a layer of the nonlinear edge condition: the collisionless,
!! quasi-neutral potential that depends only on height over elapsed time.
!!
!! Write xi = z/t and y = (inward speed) + xi, in units of sqrt(e T_e/m) and T_e. An electron obeys
!! dy/dxi = 1 + phi'(xi)/y. phi is piecewise linear on knots; in a cell of slope g an orbit keeps
!! Y - g ln|Y| - xi with Y = y + g. Every velocity node at every knot is followed backwards in time to its
!! origin: the unperturbed wind above the last knot, or the edge, where it left as an emitted electron. A wind
!! electron mirrored by the valley of the layer is followed through the mirror.
!! The knot potentials are the unknowns. They are fitted to quasi-neutrality n_e = n_0 at the knots together
!! with the momentum balance phi = P - P_far (P is the electron stress over n_0), which the exact solution
!! satisfies too and which fixes the changes of phi the density barely responds to.
module sheath_model_steady_exterior
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE, &
      SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_reservoir, only: fixed_reservoir_input
  use sheath_model_valley, only: inner_layer, valley_model, fit_valley, incident, emitted_vdf, crossflow_secondaries, &
      sent_back, shifted_speed, merged
  use sheath_model_quadrature, only: gauss_legendre_unit
  implicit none
  private
  public :: crossflow_exterior, solve_crossflow_exterior, exterior_of_layer, similarity_modes
  ! The discretization, for tests of the moments at given knot potentials.
  public :: similarity, similarity_setup, similarity_moments, similarity_fit, cell_step
  ! Shared internally with the layer that is solved together with its exterior.
  public :: population, critical, first_minimum, emission_cuts, side, insert_cuts, solve_positive, leaving_speed

  !> Similarity profile of the exterior. speed_mps are the knots of height over elapsed time, from the edge
  !! (zero) to the undisturbed wind, and potential_v the potential there relative to the wind; between knots it
  !! is linear. minimum_potential_v and minimum_speed_mps give the lowest knot. density_error is the largest
  !! |n_e/n_0 - 1| at the knots and pressure_error_v the largest |phi - (P - P_far)|; edge_mismatch is the
  !! difference between the incident edge distribution of the layer and the one that arrives along the exterior
  !! orbits, integrated over the inward speed and divided by the incident density. returned_speed_mps is the
  !! inward speed at the edge below which the electrons come back from the exterior along these orbits, to
  !! compare with that of the layer (zero when no electron returns to the edge).
  type :: crossflow_exterior
    type(inner_layer) :: layer
    real(dp), allocatable :: speed_mps(:), potential_v(:)
    real(dp) :: minimum_potential_v = 0.0_dp, minimum_speed_mps = 0.0_dp, returned_speed_mps = 0.0_dp
    real(dp) :: density_error = 0.0_dp, pressure_error_v = 0.0_dp, edge_mismatch = 0.0_dp
  end type crossflow_exterior

  !> Discretization. Knots 0..n; low is the knot of the lowest exterior potential: phi falls up to it and rises
  !! above it (0: the edge).
  type :: similarity
    type(valley_model) :: m
    real(dp) :: a = 0.0_dp, b = 0.0_dp, edge = 0.0_dp
    integer :: n = 0, low = 0
    real(dp), allocatable :: xi(:), tail_out(:), tail_in(:), launch(:)
  end type similarity

  integer, parameter :: order = 12
  ! Where the exterior falls from the edge with the slope g, electrons slower than this times |g| start at it (trace).
  real(dp), parameter :: slowest = 0.02_dp
  real(dp), parameter :: fine(*) = [1.e-5_dp, 1.e-4_dp, 1.e-3_dp, 1.e-2_dp]
  ! Panels of a segment that ends at a boundary between electrons of different origin.
  real(dp), parameter :: graded(*) = [0.0_dp, fine, 0.1_dp, 0.5_dp, 0.9_dp, 1 - fine(4:1:-1), 1.0_dp]

contains

  !> s - log(1 + s) for s > -1.
  pure elemental real(dp) function excess(s)
    real(dp), intent(in) :: s
    integer :: k
    real(dp) :: term
    if (abs(s) < 0.05_dp) then
      excess = 0
      term = -s
      do k = 2, 14
        term = -term*s
        excess = excess + term/k
      end do
    else
      excess = s - log(1 + s)
    end if
  end function excess

  !> y after moving by d in xi along the orbit, inside a cell of slope g. turned: the orbit meets y = 0 before;
  !! out is then its other speed at the starting height. With da and dg, the derivatives of out with respect to
  !! y and g, from the conserved Y - g ln|Y| with Y = y + g. Y = 0 is itself an orbit, which its neighbours
  !! approach or leave as exp(-d/g): next to it the ratio of the two Y comes from the conserved quantity, as
  !! their difference from y is lost to rounding.
  pure subroutine cell_step(y, g, d, out, turned, da, dg)
    real(dp), intent(in) :: y, g, d
    real(dp), intent(out) :: out
    logical, intent(out) :: turned
    real(dp), intent(out), optional :: da, dg
    real(dp) :: first, last, logarithm, ratio
    if (g > 0) then
      call rising_step(y, g, d, out, turned)
    else if (g < 0) then
      call rising_step(-y, -g, -d, out, turned)
      out = -out
    else
      out = y + d
      turned = .false.
    end if
    if (present(da) .and. present(dg)) then
      first = y + g
      last = out + g
      if (out == 0 .or. first == 0 .and. g == 0) then
        da = 0
        dg = 0
      else if (g == 0) then
        ! The logarithms apart: the ratio overflows at the unresolved speeds next to rest.
        da = 1
        dg = log(abs(last)) - log(abs(first))
      else
        if (first == 0) then
          logarithm = -d/g
          ratio = exp(logarithm)
        else if (abs(last) < 1.e-6_dp*abs(g)) then
          ! A turned orbit is back at its starting height.
          logarithm = (last - first - merge(0.0_dp, d, turned))/g
          ratio = exp(logarithm)
        else
          ratio = abs(last/first)
          logarithm = log(ratio)
        end if
        da = ratio*(y/out)
        dg = (g*(1 - ratio) + last*logarithm)/out
      end if
    end if
  end subroutine cell_step

  pure subroutine rising_step(y, g, d, out, turned)
    real(dp), intent(in) :: y, g, d
    real(dp), intent(out) :: out
    logical, intent(out) :: turned
    ! For s - log(1+s) = r**2/2, the inverse s(r) with s'(0) = 1 satisfies
    ! s*s' = r*(1+s). The first omitted term is below 8.e-18 at |r| = 1/4.
    real(dp), parameter :: inverse(*) = [1._dp, 1._dp/3, 1._dp/36, -1._dp/270, 1._dp/4320, 1._dp/17010, &
        -139._dp/5443200, 1._dp/204120, -571._dp/2351462400._dp, -281._dp/1515591000._dp, &
        163879._dp/2172751257600._dp, -5221._dp/354648294000._dp]
    real(dp) :: s, k, l, m, step, kappa, r, first
    integer :: iter
    turned = .false.
    if (y < -g) then
      ! Below the line y = -g, with m = -(y + g)/g > 0: m + ln m changes by -d/g.
      first = -(y + g)/g
      kappa = -first - log(first) + d/g
      if (kappa < -1) then
        ! Here m > 1. Solve in m directly to keep its relative accuracy at large m.
        m = -kappa - log(-kappa)
        do iter = 1, 60
          step = (m + log(m) + kappa)*(m/(m + 1))
          m = m - step
          if (abs(step) <= 4*epsilon(m)*m) exit
        end do
        out = -g*m - g
        return
      end if
      l = -kappa
      do iter = 1, 60
        m = exp(l)
        step = (m + l + kappa)/(m + 1)
        l = l - step
        if (abs(step) <= 4*epsilon(l)*max(1.0_dp, abs(l))) exit
      end do
      out = -g*exp(l) - g
      return
    else if (y == -g) then
      out = y
      return
    end if
    s = y/g
    first = excess(s)
    k = first + d/g
    if (k < 0) then
      turned = .true.
      k = first
      s = -s
    end if
    r = sqrt(2*k)
    if (r <= 0.25_dp) then
      ! Near rest Newton's residual loses digits and the steps may never settle.
      if (s <= 0) r = -r
      s = inverse(size(inverse))
      do iter = size(inverse) - 1, 1, -1
        s = inverse(iter) + r*s
      end do
      out = g*(r*s)
    else if (s > 0) then
      ! excess(s) = k on s > 0.
      if (k < 0.5_dp) then
        s = r*(1 + r/3)
      else
        s = k + log(1 + k) + 1
      end if
      do iter = 1, 60
        step = (s - log(1 + s) - k)*((1 + s)/s)
        s = s - step
        if (s <= 0) s = 0.5_dp*(s + step)
        if (abs(step) <= 4*epsilon(s)*s) exit
      end do
      out = g*s
    else
      ! excess(s) = k on -1 < s < 0, in l = log(1 + s).
      if (k < 0.5_dp) then
        l = -r*(1 + r/6)
      else
        l = -(1 + k)
      end if
      do iter = 1, 60
        s = exp(l) - 1
        step = (s - l - k)/s
        if (l - step >= 0) step = 0.5_dp*l
        l = l - step
        if (abs(step) <= 4*epsilon(l)*abs(l)) exit
      end do
      out = g*(exp(l) - 1)
    end if
  end subroutine rising_step

  !> Follow an electron backwards in time from knot lev with speed y. origin 1: the wind, label its inward
  !! speed there; origin 2: the edge, label the outward speed with which it left. With dy and dg, the derivatives
  !! of the label with respect to the starting speed and to the slopes of the cells.
  pure subroutine trace(s, g, y0, lev0, origin, label, dy, dg)
    type(similarity), intent(in) :: s
    real(dp), intent(in) :: g(:), y0
    integer, intent(in) :: lev0
    integer, intent(out) :: origin
    real(dp), intent(out) :: label
    real(dp), intent(out), optional :: dy, dg(:)
    real(dp), parameter :: crest = 0.05_dp
    real(dp) :: y, out, a, b, ty, t(s%n), d
    integer :: lev, step, cell, next
    logical :: turned, before, want
    want = present(dy) .and. present(dg)
    y = y0
    lev = lev0
    before = .false.
    origin = 0
    label = 0
    ty = 1
    if (want) t = 0
    do step = 1, 40*(s%n + 2)
      if (y > 0) then
        if (lev == s%n) then
          origin = 1
          label = y - s%xi(s%n)
          exit
        end if
        cell = lev + 1
        next = lev + 1
      else if (y < 0) then
        if (lev == 0) then
          if (-y < s%b) then
            ! Mirrored by the valley of the layer.
            y = -y
            ty = -ty
            if (want) t = -t
            ! Between the valley and a fall of slope g an electron turns about 1.5 |g|/y times before it is fast
            ! enough to pass. The slowest carry nearly the same value: they start where the turns can be followed.
            if (g(1) < 0 .and. y < slowest*abs(g(1))) then
              y = slowest*abs(g(1))
              ty = 0
              if (want) t = 0
            end if
            cycle
          else
            origin = 2
            label = -y
            ty = -ty
            if (want) t = -t
            exit
          end if
        end if
        cell = lev
        next = lev - 1
      else
        y = tiny(y)
        cycle
      end if
      d = s%xi(next) - s%xi(lev)
      if (want) then
        call cell_step(y, g(cell), d, out, turned, a, b)
        ty = a*ty
        t = a*t
        t(cell) = t(cell) + b
      else
        call cell_step(y, g(cell), d, out, turned)
      end if
      if (.not. turned) lev = next
      y = out
      ! The corner of the profile at a crest holds the slowest electrons, which turn on both sides of it many times.
      ! A smooth crest of the exterior is too flat to hold any. They start where the turns can be followed.
      if (turned .and. before .and. abs(y) < crest*abs(g(cell))) then
        y = sign(crest*abs(g(cell)), y)
        ty = 0
        if (want) t = 0
      end if
      before = turned
    end do
    if (want) then
      ! In a nearly flat cell the orbits next to its stationary speed part faster than numbers can tell. They carry
      ! no weight.
      if (.not. all(ieee_is_finite(t)) .or. .not. ieee_is_finite(ty)) then
        ty = 0
        t = 0
      end if
      dy = ty
      dg = t
    end if
  end subroutine trace

  !> Distribution at knot lev0 and speed y0, followed backwards in time through every reflection at the wall. An
  !! orbit that reaches the edge left the wall: it carries the emission there and the reflected fraction of the
  !! electrons that struck the wall with the same speed in the frame of the surface, which are followed on. Under a layer
  !! that moves towards the surface these may have been too slow to come from the edge: they had turned in the layer and
  !! left the wall before, at that speed. With dy and dg, the derivatives
  !! with respect to the starting speed and to the slopes of the cells. ok is false where the orbit is not
  !! resolved.
  subroutine population(s, g, y0, lev0, f, ok, dy, dg)
    type(similarity), intent(in) :: s
    real(dp), intent(in) :: g(:), y0
    integer, intent(in) :: lev0
    real(dp), intent(out) :: f
    logical, intent(out) :: ok
    real(dp), intent(out), optional :: dy, dg(:)
    integer, parameter :: bounces = 200
    real(dp), parameter :: negligible = 1.e-14_dp
    real(dp) :: y, label, part, energy, source(1), slope(1), share, dshare, r, dr, h, ds, dlabel, ty, py
    real(dp) :: t(s%n), tangent(s%n), pg(s%n), speed, rate
    integer :: lev, origin, k
    logical :: want
    if (s%m%mirror%active()) then
      if (s%m%climb /= 0) then
        call scattered(s, g, y0, lev0, f, ok, dy, dg)
      else
        call mirrored(s, g, y0, lev0, f, ok, dy, dg)
      end if
      return
    end if
    want = present(dy) .and. present(dg)
    f = 0
    ok = .false.
    if (want) then
      dy = 0
      dg = 0
    end if
    y = y0
    lev = lev0
    share = 1
    ! Derivatives of the current speed (ty, t) and of the share (py, pg) with respect to y0 and the slopes.
    ty = 1
    t = 0
    py = 0
    pg = 0
    do k = 1, bounces
      if (want) then
        call trace(s, g, y, lev, origin, label, dlabel, tangent)
        t = dlabel*t + tangent
        ty = dlabel*ty
      else
        call trace(s, g, y, lev, origin, label)
      end if
      if (origin == 0) return
      if (origin == 1) then
        call incident(s%m, [label], source, slope)
        f = f + share*source(1)
        if (want) then
          dy = dy + py*source(1) + share*slope(1)*ty
          dg = dg + pg*source(1) + share*slope(1)*t
        end if
        ok = .true.
        return
      end if
      energy = s%a + 0.5_dp*(label**2 - s%b**2)
      speed = label
      do
        ! t and ty are the derivatives of speed here, whose square over two differs from the energy by a constant.
        if (want) then
          part = emitted_vdf(s%m, energy, ds)
          f = f + share*part
          dy = dy + py*part + share*ds*speed*ty
          dg = dg + pg*part + share*ds*speed*t
        else
          f = f + share*emitted_vdf(s%m, energy)
        end if
        ok = .true.
        if (.not. s%m%reflection%active()) return
        r = sent_back(s%m, energy)
        if (share*r < negligible) return
        if (want) then
          h = 1.e-4_dp*max(1.0_dp, energy)
          dr = (sent_back(s%m, energy + h) - sent_back(s%m, energy - h))/(2*h)
          dshare = share*dr*speed
          py = r*py + dshare*ty
          pg = r*pg + dshare*t
        end if
        share = share*r
        if (s%m%climb == 0) exit
        ! On to the speed at the wall with which it had struck.
        rate = speed/sqrt(2*energy)
        speed = sqrt(2*energy) + 2*s%m%climb
        if (.not. speed > 0) return
        if (want) then
          t = rate*t
          ty = rate*ty
        end if
        energy = 0.5_dp*speed**2
        if (energy > s%a) exit
      end do
      if (s%m%climb == 0) then
        ! The electron came in with the speed it left with.
        y = label
      else
        y = sqrt(s%b**2 + 2*(energy - s%a))
        if (want) then
          t = speed/y*t
          ty = speed/y*ty
        end if
      end if
      lev = 0
      ok = .false.
    end do
  end subroutine population

  !> The same where the field lines narrow below the edge (sheath_model_mirror). An electron stays on its line, with its
  !! ratio and its magnetic moment, so that the same x decides at every visit to the edge: above the reach of that visit
  !! it is mirrored, below it strikes the wall, which emits and sends the reflected fraction back. Backwards in time the
  !! reaches of the visits so far cut x into bands: share(i) is what comes back through all of them of the electrons
  !! between reach(i - 1) and reach(i).
  subroutine mirrored(s, g, y0, lev0, f, ok, dy, dg)
    type(similarity), intent(in) :: s
    real(dp), intent(in) :: g(:), y0
    integer, intent(in) :: lev0
    real(dp), intent(out) :: f
    logical, intent(out) :: ok
    real(dp), intent(out), optional :: dy, dg(:)
    integer, parameter :: visits = 200
    real(dp), parameter :: negligible = 1.e-14_dp
    real(dp) :: reach(visits + 1), share(visits + 2), dreach(0:s%n, visits + 1)
    real(dp), dimension(0:s%n) :: way, change, total
    real(dp) :: y, label, dlabel, tangent(s%n), source(1), slope(1), part, dpart, now, above, sent, more, h
    integer :: k, i, n, below, lev, origin
    logical :: want
    want = present(dy) .and. present(dg)
    f = 0
    ok = .false.
    if (want) then
      dy = 0
      dg = 0
    end if
    total = 0
    y = y0
    lev = lev0
    n = 0
    share(1) = 1
    ! Derivatives of the current speed with respect to y0 and to the slopes.
    way = 0
    way(0) = 1
    do k = 1, visits
      if (want) then
        call trace(s, g, y, lev, origin, label, dlabel, tangent)
        way = dlabel*way
        way(1:) = way(1:) + tangent
      else
        call trace(s, g, y, lev, origin, label)
      end if
      if (origin == 0) return
      if (origin == 1) then
        call incident(s%m, [label], source, slope)
        part = share(1)
        do i = 1, n
          call s%m%mirror%held(reach(i)*s%m%temp, s%m%temp, sent, more)
          part = part + (share(i + 1) - share(i))*sent
          if (want) total = total + source(1)*(share(i + 1) - share(i))*more*s%m%temp*dreach(:, i)
        end do
        f = f + part*source(1)
        if (want) then
          total = total + part*slope(1)*way
          dy = total(0)
          dg = total(1:)
        end if
        ok = .true.
        return
      end if
      now = max(0.5_dp*(label**2 - s%b**2), tiny(1.0_dp))
      above = s%a + now
      below = count(reach(:n) < now)
      part = emitted_vdf(s%m, above, dpart)
      if (part > 0) then
        if (want) then
          h = 1.e-4_dp*above
          call sent_up(above + h, more)
          call sent_up(above, sent, change)
          total = total + part*change + (dpart*sent + part*(more - sent)/h)*label*way
        else
          call sent_up(above, sent)
        end if
        f = f + part*sent
      end if
      ! This visit adds a cut: the wall takes its share of the electrons below it.
      reach(below + 2:n + 1) = reach(below + 1:n)
      reach(below + 1) = now
      share(below + 2:n + 2) = share(below + 1:n + 1)
      share(:below + 1) = s%m%reflection%at(0.0_dp)*share(:below + 1)
      if (want) then
        dreach(:, below + 2:n + 1) = dreach(:, below + 1:n)
        dreach(:, below + 1) = label*way
      end if
      n = n + 1
      if (n > 1 .and. share(2) < negligible) then
        reach(:n - 1) = reach(2:n)
        share(:n) = share(2:n + 1)
        if (want) dreach(:, :n - 1) = dreach(:, 2:n)
        n = n - 1
      end if
      ! The electron came in with the speed it left with. The slowest turn many times between the mirror and a fall of
      ! the exterior and carry nearly the same value, as above a valley (trace).
      y = label
      lev = 0
      if (g(1) < 0 .and. y < slowest*abs(g(1))) then
        y = slowest*abs(g(1))
        way = 0
      end if
    end do

  contains

    !> Share of the electrons emitted at this visit, with the energy above over the wall, that come up through the mirror
    !! and through the later visits, and its derivatives through the reaches.
    subroutine sent_up(above, sent, change)
      real(dp), intent(in) :: above
      real(dp), intent(out) :: sent
      real(dp), intent(out), optional :: change(0:)
      real(dp) :: some, dsome
      integer :: j
      sent = 0
      if (present(change)) change = 0
      if (share(below + 1) > 0) then
        call s%m%mirror%released(now*s%m%temp, above*s%m%temp, some, dsome)
        sent = share(below + 1)*some
        if (present(change)) change = share(below + 1)*dsome*s%m%temp*label*way
      end if
      do j = 1, below
        if (.not. share(j + 1) > share(j)) cycle
        call s%m%mirror%released(reach(j)*s%m%temp, above*s%m%temp, some, dsome)
        sent = sent - (share(j + 1) - share(j))*some
        if (present(change)) change = change - (share(j + 1) - share(j))*dsome*s%m%temp*dreach(:, j)
      end do
    end subroutine sent_up
  end subroutine mirrored

  !> The same where the layer moves over the surface as well. The mirror returns an electron with the speed it came with,
  !! the wall with another one. The orbits of the two part at every visit to the edge, and each is followed on for the
  !! band of x that takes it. The change of speed at the wall depends on x: the electrons of a band that come from the
  !! edge are followed with its mean x. Those that had turned in the layer are integrated over x (released).
  subroutine scattered(s, g, y0, lev0, f, ok, dy, dg)
    type(similarity), intent(in) :: s
    real(dp), intent(in) :: g(:), y0
    integer, intent(in) :: lev0
    real(dp), intent(out) :: f
    logical, intent(out) :: ok
    real(dp), intent(out), optional :: dy, dg(:)
    integer, parameter :: visits = 200
    ! Smaller parts of the distribution are not followed.
    real(dp), parameter :: negligible = 1.e-8_dp
    real(dp), dimension(0:s%n) :: total, way, still
    real(dp) :: root, back, lost
    logical :: want
    want = present(dy) .and. present(dg)
    f = 0
    ok = .true.
    total = 0
    ! Derivatives of the current speed with respect to y0 and to the slopes.
    way = 0
    way(0) = 1
    still = 0
    back = s%m%reflection%at(0.0_dp)
    root = s%m%climb*sqrt(0.5_dp*s%m%temp)
    ! Of the electrons that leave the wall of a layer moving towards the surface, those slower than this at the minimum
    ! (energy) had not come from the edge.
    lost = 0
    if (s%m%climb < 0) lost = 2*s%m%climb*(s%m%climb - sqrt(2*s%a))
    call follow(y0, lev0, way, 1.0_dp, 0.0_dp, still, huge(1.0_dp), still)
    if (.not. want) return
    dy = total(0)
    dg = total(1:)

  contains

    !> The electrons with from < x < high that pass the knot lev1 with the speed y1, of which share comes back.
    recursive subroutine follow(y1, lev1, way1, share, from, dfrom, high, dhigh)
      real(dp), intent(in) :: y1, way1(0:), share, from, dfrom(0:), high, dhigh(0:)
      integer, intent(in) :: lev1
      real(dp), dimension(0:s%n) :: way, dlow, dnow, dtop, dcut, dturn
      real(dp) :: y, label, dlabel, tangent(s%n), source(1), slope(1), low, now, top, cut, turn, energy, mass, mean, p
      real(dp) :: dmass(2), dmean(2), fed
      integer :: k, j, lev, origin
      y = y1
      lev = lev1
      way = way1
      low = from
      dlow = dfrom
      do k = 1, visits
        if (want) then
          call trace(s, g, y, lev, origin, label, dlabel, tangent)
          way = dlabel*way
          way(1:) = way(1:) + tangent
        else
          call trace(s, g, y, lev, origin, label)
        end if
        if (origin == 0) exit
        if (origin == 1) then
          call incident(s%m, [label], source, slope)
          call s%m%mirror%band(low*s%m%temp, min(high*s%m%temp, huge(1.0_dp)), s%m%temp, mass, mean, dmass, dmean)
          f = f + share*mass*source(1)
          if (want) total = total + share*(source(1)*s%m%temp*(dmass(1)*dlow + dmass(2)*dhigh) + mass*slope(1)*way)
          return
        end if
        now = max(0.5_dp*(label**2 - s%b**2), tiny(1.0_dp))
        dnow = label*way
        energy = s%a + now
        if (now > low) then
          top = min(high, now)
          dtop = merge(dnow, dhigh, now < high)
          call sent_up(share, energy, dnow, low, dlow, top, dtop, 0)
          cut = top
          dcut = dtop
          if (s%m%climb < 0) then
            ! x above turn: the electron had turned in the layer j times.
            turn = max(low, now - lost)
            dturn = merge(dnow, dlow, now - lost > low)
            fed = share
            do j = 1, visits
              fed = fed*back
              if (fed < negligible) exit
              if (energy - 2*(j*s%m%climb)**2 < top) then
                top = energy - 2*(j*s%m%climb)**2
                dtop = dnow
              end if
              if (.not. top > turn) exit
              call sent_up(fed, energy, dnow, turn, dturn, top, dtop, j)
            end do
            if (now - lost < cut) then
              cut = now - lost
              dcut = dnow
            end if
          end if
          mass = 0
          if (cut > low) call s%m%mirror%band(low*s%m%temp, cut*s%m%temp, s%m%temp, mass, mean, dmass, dmean)
          if (share*back*mass > negligible) then
            mean = mean/s%m%temp
            p = sqrt(2*(energy - mean))
            y = sqrt(label**2 + 4*s%m%climb*(p + s%m%climb))
            call follow(y, 0, (dnow + 2*s%m%climb*(dnow - dmean(1)*dlow - dmean(2)*dcut)/p)/y, share*back, low, dlow, &
                cut, dcut)
            if (.not. ok) return
          end if
          if (now >= high) return
          low = now
          dlow = dnow
        end if
        ! The mirror returns the others with the speed they came with. The slowest turn many times between the mirror and a
        ! fall of the exterior and carry nearly the same value, as above a valley (trace).
        y = label
        lev = 0
        if (g(1) < 0 .and. y < slowest*abs(g(1))) then
          y = slowest*abs(g(1))
          way = 0
        end if
      end do
      ok = .false.
    end subroutine follow

    !> Add the electrons with low < x < top that the wall emitted and that leave it now with energy (x = 0) after they
    !! had been sent back j times, of which share comes through.
    subroutine sent_up(share, energy, denergy, low, dlow, top, dtop, j)
      real(dp), intent(in) :: share, energy, denergy(0:), low, dlow(0:), top, dtop(0:)
      integer, intent(in) :: j
      real(dp) :: part, dpart, some, more, dsome, unused, first, h, wall
      wall = energy
      if (j > 0) wall = 0.5_dp*(sqrt(2*energy) + 2*j*s%m%climb)**2
      part = emitted_vdf(s%m, wall, dpart)
      if (.not. part > 0) return
      call through(top, energy, j, some, dsome)
      first = 0
      if (low > 0) call through(low, energy, j, first, unused)
      f = f + share*part*(some - first)
      if (.not. want) return
      total = total + share*part*dsome*dtop
      if (low > 0) total = total - share*part*unused*dlow
      h = 1.e-4_dp*energy
      call through(top, energy + h, j, more, dsome)
      if (low > 0) then
        call through(low, energy + h, j, dsome, unused)
        more = more - dsome
      end if
      if (j > 0) dpart = dpart*sqrt(wall/energy)
      total = total + share*(dpart*(some - first) + part*(more - (some - first))/h)*denergy
    end subroutine sent_up

    !> Share released with x below reach, and its derivative.
    subroutine through(reach, energy, level, value, slope)
      real(dp), intent(in) :: reach, energy
      integer, intent(in) :: level
      real(dp), intent(out) :: value, slope
      if (level == 0) then
        call s%m%mirror%released(reach*s%m%temp, energy*s%m%temp, value, slope)
      else
        call s%m%mirror%released(reach*s%m%temp, energy*s%m%temp, value, slope, 2*level*root)
      end if
      slope = slope*s%m%temp
    end subroutine through
  end subroutine scattered

  !> Speeds y at the knots from..to of the orbit that passes knot from with speed y0 (upwards if to > from),
  !! and their derivatives with respect to the slopes of the cells. Zero from the knot where the orbit turns.
  !! In a flat cell the orbit comes to rest without passing it, and the electrons at rest at the end of the cell
  !! take its place as the boundary. Given a slope g of the sense that the fit allows in that cell (rising above
  !! the knot low, falling up to it), they move at -g: this is the derivative there.
  pure subroutine critical(s, g, from, to, y0, y, dy)
    type(similarity), intent(in) :: s
    real(dp), intent(in) :: g(:), y0
    integer, intent(in) :: from, to
    real(dp), intent(out) :: y(0:), dy(0:, :)
    real(dp) :: now, out, a, b, t(s%n)
    integer :: k, cell
    logical :: turned
    y = 0
    dy = 0
    now = y0
    y(from) = y0
    t = 0
    do k = from + sign(1, to - from), to, sign(1, to - from)
      cell = max(k, k - sign(1, to - from))
      call cell_step(now, g(cell), s%xi(k) - s%xi(k - sign(1, to - from)), out, turned, a, b)
      if (turned) return
      if (g(cell) == 0 .and. (out > 0 .neqv. now > 0)) then
        out = sign(tiny(1.0_dp), now)
        a = 0
        b = merge(-1.0_dp, 0.0_dp, (to > from) .eqv. (cell > s%low))
      end if
      now = out
      t = a*t
      t(cell) = t(cell) + b
      y(k) = now
      dy(k, :) = t
    end do
  end subroutine critical

  !> Knots from..to of the potential where it first stops falling from the edge; zero if it rises from there.
  pure subroutine first_minimum(phi, from, to)
    real(dp), intent(in) :: phi(0:)
    integer, intent(out) :: from, to
    to = 0
    do while (to < size(phi) - 1)
      if (phi(to + 1) > phi(to)) exit
      to = to + 1
    end do
    from = to
    do while (from > 0)
      if (phi(from - 1) > phi(from)) exit
      from = from - 1
    end do
    if (from == 0) to = 0
  end subroutine first_minimum

  !> A launch energy edge can produce two moving quadrature cuts at
  !! the same height. Follow the outgoing orbit and, when it turns,
  !! the inward branch back through the lower knots. An orbit that
  !! stops in a flat interval supplies no cut beyond that interval.
  !! dspeed are the derivatives of the launch speed with respect to the slopes, if it moves with them.
  pure subroutine emission_cuts(s, g, speed, cuts, dcuts, dspeed)
    type(similarity), intent(in) :: s
    real(dp), intent(in) :: g(:), speed
    real(dp), intent(out) :: cuts(0:, :), dcuts(0:, :, :)
    real(dp), intent(in), optional :: dspeed(:)
    real(dp) :: y, out, a, b, t(s%n)
    integer :: k, i
    logical :: turned
    cuts = 0
    dcuts = 0
    cuts(0, 1) = speed
    y = -speed
    t = 0
    if (present(dspeed)) t = -dspeed
    dcuts(0, :, 1) = -t
    do k = 1, s%n
      call cell_step(y, g(k), s%xi(k) - s%xi(k - 1), out, turned, a, b)
      t = a*t
      t(k) = t(k) + b
      y = out
      if (turned) then
        ! cell_step returns the speed at the starting knot on a turn.
        do i = k - 1, 0, -1
          if (y <= 0) return
          cuts(i, 2) = y
          dcuts(i, :, 2) = t
          if (i == 0) return
          call cell_step(y, g(i), s%xi(i - 1) - s%xi(i), out, turned, a, b)
          if (turned) return
          t = a*t
          t(i) = t(i) + b
          y = out
        end do
        return
      end if
      if (y >= 0) return
      cuts(k, 1) = -y
      dcuts(k, :, 1) = -t
    end do
  end subroutine emission_cuts

  !> Speed with which the electrons leave the edge again that arrive there with speed, and its derivative with respect to
  !! it. Zero where they stay in the layer. A valley and a mirror return them with the speed they had, a wall under a
  !! moving layer does not.
  pure subroutine leaving_speed(s, speed, leaving, rate)
    type(similarity), intent(in) :: s
    real(dp), intent(in) :: speed
    real(dp), intent(out) :: leaving, rate
    real(dp) :: p
    leaving = speed
    rate = 1
    if (s%m%climb == 0 .or. speed <= s%b .or. s%m%mirror%active()) return
    leaving = shifted_speed(s%a, s%b, speed, -2*s%m%climb)
    rate = 0
    if (.not. leaving > 0) return
    p = sqrt(2*s%a + speed**2 - s%b**2)
    rate = speed/p*(p - 2*s%m%climb)/leaving
  end subroutine leaving_speed

  !> Merge the ordered, nonzero launch cuts into the orbit panels.
  !! Unlike a boundary of origin, a bin edge needs no geometric
  !! grading. Keep the derivative of a moving discontinuity even
  !! when it coincides with an ordinary tail subdivision.
  pure subroutine insert_cuts(edges, dedges, cuts, dcuts)
    real(dp), allocatable, intent(inout) :: edges(:), dedges(:, :)
    real(dp), intent(in) :: cuts(:), dcuts(:, :)
    real(dp), allocatable :: values(:), derivatives(:, :)
    integer :: i, j, k, n
    real(dp) :: tolerance
    if (size(cuts) == 0) return
    if (all(cuts <= 0)) return
    n = size(edges)
    allocate (values(n + size(cuts)), derivatives(size(dedges, 1), n + size(cuts)))
    k = 0
    i = 1
    do j = 1, size(cuts)
      tolerance = 1.e-11_dp*max(1._dp, cuts(j))
      if (cuts(j) <= tolerance) cycle
      do while (i <= n)
        if (edges(i) >= cuts(j) - tolerance) exit
        k = k + 1
        values(k) = edges(i)
        derivatives(:, k) = dedges(:, i)
        i = i + 1
      end do
      if (i <= n) then
        if (abs(edges(i) - cuts(j)) <= tolerance) i = i + 1
      end if
      if (cuts(j) - values(k) <= tolerance) cycle
      k = k + 1
      values(k) = cuts(j)
      derivatives(:, k) = dcuts(:, j)
    end do
    edges = [values(:k), edges(i:)]
    dedges = reshape([derivatives(:, :k), dedges(:, i:)], [size(dedges, 1), k + n - i + 1])
  end subroutine insert_cuts

  !> Panel boundaries from zero: graded segments up to each boundary in breaks (ascending, each with the
  !! derivatives dbreaks(:, j) with respect to the slopes), then the tail. dedges(:, i) are the derivatives of
  !! edges(i).
  pure subroutine side(breaks, dbreaks, tail, edges, dedges)
    real(dp), intent(in) :: breaks(:), dbreaks(:, :), tail(:)
    real(dp), allocatable, intent(out) :: edges(:), dedges(:, :)
    real(dp), parameter :: thin = 1.e-11_dp
    real(dp) :: previous, value, dprevious(size(dbreaks, 1))
    integer :: i, j, n, count
    n = size(dbreaks, 1)
    count = 1 + size(tail) - 1
    previous = 0
    do i = 1, size(breaks)
      if (breaks(i) - previous > thin .or. previous == 0) then
        count = count + size(graded) - 1
        previous = merge(breaks(i), tiny(1.0_dp), breaks(i) > thin)
      end if
    end do
    allocate (edges(count), dedges(n, count))
    edges(1) = 0
    dedges(:, 1) = 0
    count = 1
    previous = 0
    dprevious = 0
    do i = 1, size(breaks)
      if (breaks(i) - previous > thin .or. previous == 0) then
        ! A first band too thin to resolve keeps its rate of opening only: see the nodes in similarity_moments.
        value = merge(breaks(i), tiny(1.0_dp), breaks(i) > thin)
        do j = 2, size(graded)
          edges(count + j - 1) = previous + (value - previous)*graded(j)
          dedges(:, count + j - 1) = dprevious + (dbreaks(:, i) - dprevious)*graded(j)
        end do
        count = count + size(graded) - 1
        previous = value
        dprevious = dbreaks(:, i)
      end if
    end do
    do j = 2, size(tail)
      edges(count + j - 1) = previous + tail(j)
      dedges(:, count + j - 1) = dprevious
    end do
  end subroutine side

  !> Gauss nodes of the panels between edges, with the derivatives of the nodes and weights.
  pure subroutine nodes(edges, dedges, x, wt, y, w, dy, dw)
    real(dp), intent(in) :: edges(:), dedges(:, :)
    real(dp), allocatable, intent(out) :: y(:), w(:), dy(:, :), dw(:, :)
    real(dp), intent(in) :: x(order), wt(order)
    integer :: i, j, k
    k = (size(edges) - 1)*order
    allocate (y(k), w(k), dy(size(dedges, 1), k), dw(size(dedges, 1), k))
    do i = 1, size(edges) - 1
      do j = 1, order
        k = (i - 1)*order + j
        y(k) = edges(i) + (edges(i + 1) - edges(i))*x(j)
        w(k) = (edges(i + 1) - edges(i))*wt(j)
        dy(:, k) = dedges(:, i) + (dedges(:, i + 1) - dedges(:, i))*x(j)
        dw(:, k) = (dedges(:, i + 1) - dedges(:, i))*wt(j)
      end do
    end do
  end subroutine nodes

  !> Electron density, inward flux and stress at the knots first..last for the knot potentials phi(0:n), in
  !! units of n_0, n_0 v_0 and n_0 T. ok is false where an orbit is not resolved. With ddensity and dstress, the
  !! derivatives of density(i) and stress(i) with respect to phi(j), as (i, j) for j = 1..n-1.
  !! returned is the inward speed at the edge below which the electrons there left the edge before, in units
  !! of v_0: zero when no electron returns to the edge.
  !! The knots are independent of each other: the loop over them runs in parallel when built with OpenMP.
  !! During a fit, previous and weight allow a trial that already costs more than the last accepted
  !! residual to be discarded (ok = false) before all the knots have been traced.
  !! With a reflecting wall or a mirror every orbit is followed through its reflections (population), and the electrons that
  !! come back from the exterior and are reflected add the images of returned as boundaries.
  !! Next to the edge the potential may have a minimum of its own above the lowest one: it adds boundaries like those
  !! of the lowest. Where the potential falls again towards the last knot, the electrons at rest there bound the wind electrons on
  !! the incoming side.
  !! density_slope and stress_slope (i, k), with ddensity and dstress, are the derivatives with respect to the
  !! slope of cell k.
  subroutine similarity_moments(s, phi, first, last, density, flux, stress, ok, ddensity, dstress, returned, previous, &
      weight, density_slope, stress_slope)
    type(similarity), intent(in) :: s
    real(dp), intent(in) :: phi(0:)
    integer, intent(in) :: first, last
    real(dp), intent(out) :: density(0:), flux(0:), stress(0:)
    logical, intent(out) :: ok
    real(dp), intent(out), optional :: ddensity(0:, :), dstress(0:, :), returned
    real(dp), intent(in), optional :: previous(:), weight
    real(dp), intent(out), optional :: density_slope(0:, :), stress_slope(0:, :)
    real(dp) :: g(s%n), kink(0:s%n), jump(0:s%n), up(0:s%n), down(0:s%n), width(s%n)
    real(dp) :: dkink(0:s%n, s%n), djump(0:s%n, s%n), dup(0:s%n, s%n), ddown(0:s%n, s%n)
    real(dp) :: mirror(0:s%n, 2), dmirror(0:s%n, s%n, 2), fall(0:s%n), dfall(0:s%n, s%n)
    real(dp) :: near_down(0:s%n), near_up(0:s%n), dnear_down(0:s%n, s%n), dnear_up(0:s%n, s%n)
    integer :: near_lo, near_hi
    real(dp), allocatable :: cuts(:, :, :), dcuts(:, :, :, :)
    ! Images of the limit of the returned electrons after one, two, ... reflections at the wall.
    integer, parameter :: images = 4
    real(dp) :: image(0:s%n, 2, images), dimage(0:s%n, s%n, 2, images)
    integer :: i, lo, hi, j, priority(first:last), n
    real(dp) :: score(first:last), partial, bound, cost, abscissae(order), weights(order)
    logical :: want, resolved(first:last), limited, returns

    want = present(ddensity) .and. present(dstress)
    width = s%xi(1:s%n) - s%xi(0:s%n - 1)
    g = (phi(1:s%n) - phi(0:s%n - 1))/width
    density = 0
    flux = 0
    stress = 0
    if (want) then
      ddensity = 0
      dstress = 0
    end if
    kink = 0
    jump = 0
    near_down = 0
    near_up = 0
    near_lo = 0
    near_hi = 0
    up = 0
    down = 0
    mirror = 0
    dmirror = 0
    ! Knots lo..hi of the lowest potential: more than one where steps of the fit are held at zero.
    lo = s%low
    hi = s%low
    do while (lo > 0)
      if (phi(lo - 1) > phi(lo)) exit
      lo = lo - 1
    end do
    do while (hi < s%n)
      if (phi(hi + 1) > phi(hi)) exit
      hi = hi + 1
    end do
    if (s%low == 0) then
      ! Outgoing electrons: those at rest where the potential starts to rise (the edge, or the end of a flat
      ! part next to it, which the slower electrons from the edge never leave) bound the wind electrons turned
      ! by the exterior, and those that left the edge at b bound the wind electrons mirrored by the layer.
      call critical(s, g, 0, s%n, -tiny(1.0_dp), kink, dkink)
      if (s%b > 0) call critical(s, g, 0, s%n, -s%b, jump, djump)
    else
      ! The electrons at rest at the lowest knots bound the emitted electrons returned to the edge below them
      ! and the wind electrons turned above them. Above a layer with a valley, the orbit that left the edge at
      ! b bounds the mirrored wind electrons on the outgoing side and, if it turns in the falling region, on
      ! the incoming side as well.
      call critical(s, g, hi, 0, tiny(1.0_dp), down, ddown)
      call critical(s, g, lo, s%n, -tiny(1.0_dp), up, dup)
      ! Where the potential first rises from the edge, the electrons at rest there are a boundary too.
      if (g(1) > 0) call critical(s, g, 0, s%n, -tiny(1.0_dp), kink, dkink)
      call first_minimum(phi, near_lo, near_hi)
      if (near_hi > 0 .and. near_hi < lo) then
        call critical(s, g, near_hi, 0, tiny(1.0_dp), near_down, dnear_down)
        call critical(s, g, near_lo, s%n, -tiny(1.0_dp), near_up, dnear_up)
      end if
      if (s%b > 0) call emission_cuts(s, g, s%b, mirror, dmirror)
    end if
    call critical(s, g, s%n, 0, tiny(1.0_dp), fall, dfall)
    allocate (cuts(0:s%n, 2, size(s%launch)), dcuts(0:s%n, s%n, 2, size(s%launch)))
    do j = 1, size(s%launch)
      call emission_cuts(s, g, s%launch(j), cuts(:, :, j), dcuts(:, :, :, j))
    end do
    image = 0
    dimage = 0
    returns = s%m%reflection%active() .or. s%m%mirror%active()
    if ((returns .or. s%b > 0) .and. s%low > 0) then
      if (near_down(0) > tiny(1.0_dp)) then
        call follow_image(near_down(0), dnear_down(0, :), 1)
      else if (down(0) > tiny(1.0_dp)) then
        call follow_image(down(0), ddown(0, :), 1)
      end if
      do j = 2, images
        if (image(0, 2, j - 1) <= tiny(1.0_dp)) exit
        call follow_image(image(0, 2, j - 1), dimage(0, :, 2, j - 1), j)
      end do
    end if
    call gauss_legendre_unit(order, abscissae, weights)
    limited = present(previous) .and. present(weight)
    if (limited) limited = size(previous) == 2*(last - first + 1)
    if (limited) then
      ! Try the largest contributions first. Only use the partial sum to reject a trial far enough
      ! above the bound that changing the order of addition cannot affect acceptance.
      n = last - first + 1
      score = previous(:n)**2 + previous(n + 1:)**2
      bound = dot_product(previous, previous)*(1 + 8*n*epsilon(1.0_dp))
      partial = 0
      do j = first, last
        i = first - 1 + maxloc(score, dim=1)
        priority(j) = i
        score(i) = -1
      end do
    end if
    !$omp parallel do schedule(dynamic) private(i, cost)
    do j = first, last
      i = j
      if (limited) then
        i = priority(j)
        !$omp atomic read
        cost = partial
        if (cost > bound) then
          resolved(i) = .false.
          cycle
        end if
      end if
      call at_knot(i, resolved(i))
      if (limited .and. resolved(i)) then
        cost = (density(i) - 1)**2 + (weight*(phi(i) - (stress(i) - s%m%far_stress)))**2
        !$omp atomic update
        partial = partial + cost
      end if
    end do
    !$omp end parallel do
    ok = all(resolved)
    if (present(returned)) returned = merge(0.0_dp, down(0), down(0) <= tiny(1.0_dp))

  contains

    !> The image j: where the electrons that arrive at the edge with speed are found after their return from the layer.
    subroutine follow_image(speed, dspeed, j)
      real(dp), intent(in) :: speed, dspeed(:)
      integer, intent(in) :: j
      real(dp) :: leaving, rate
      call leaving_speed(s, speed, leaving, rate)
      if (leaving > tiny(1.0_dp)) call emission_cuts(s, g, leaving, image(:, :, j), dimage(:, :, :, j), rate*dspeed)
    end subroutine follow_image

    subroutine at_knot(i, fine_orbits)
      integer, intent(in) :: i
      logical, intent(out) :: fine_orbits
      real(dp) :: breaks(4), dbreaks(s%n, 4), x, df, dn(s%n), dp_(s%n), dlabel(s%n)
      real(dp), allocatable :: edges(:), dedges(:, :), yo(:), wo(:), dyo(:, :), dwo(:, :), yi(:), wi(:), dyi(:, :)
      real(dp), allocatable :: dwi(:, :), y(:), w(:), dy(:, :), dw(:, :), f(:), label(:), far(:), dfar(:)
      real(dp), allocatable :: tangent(:, :), start(:)
      real(dp) :: energy
      integer, allocatable :: origin(:)
      integer :: j, k, nb

      nb = 0
      if (s%low == 0) then
        if (-kink(i) > 0 .and. i > lo) then
          nb = 1
          breaks(1) = -kink(i)
          dbreaks(:, 1) = -dkink(i, :)
        end if
        if (-jump(i) > 0) then
          nb = nb + 1
          breaks(nb) = -jump(i)
          dbreaks(:, nb) = -djump(i, :)
        end if
        call side(breaks(:nb), dbreaks(:, :nb), s%tail_out, edges, dedges)
        call insert_cuts(edges, dedges, cuts(i, 1, :), dcuts(i, :, 1, :))
        call nodes(edges, dedges, abscissae, weights, yo, wo, dyo, dwo)
        nb = 0
        if (i < s%n) call add_break(fall(i), dfall(i, :), nb, breaks, dbreaks)
        call side(breaks(:nb), dbreaks(:, :nb), s%tail_in, edges, dedges)
        call nodes(edges, dedges, abscissae, weights, yi, wi, dyi, dwi)
      else
        if (-up(i) > 0 .and. i > lo) then
          nb = 1
          breaks(1) = -up(i)
          dbreaks(:, 1) = -dup(i, :)
        end if
        if (mirror(i, 1) > 0) then
          nb = nb + 1
          breaks(nb) = mirror(i, 1)
          dbreaks(:, nb) = dmirror(i, :, 1)
        end if
        if (nb == 2) then
          if (breaks(1) > breaks(2)) then
            breaks(:2) = breaks(2:1:-1)
            dbreaks(:, :2) = dbreaks(:, 2:1:-1)
          end if
        end if
        call add_break(-kink(i), -dkink(i, :), nb, breaks, dbreaks)
        if (i > near_lo) call add_break(-near_up(i), -dnear_up(i, :), nb, breaks, dbreaks)
        call side(breaks(:nb), dbreaks(:, :nb), s%tail_out, edges, dedges)
        call insert_cuts(edges, dedges, cuts(i, 1, :), dcuts(i, :, 1, :))
        do j = images, 1, -1
          call insert_cuts(edges, dedges, image(i, 1, j:j), dimage(i, :, 1, j:j))
        end do
        call nodes(edges, dedges, abscissae, weights, yo, wo, dyo, dwo)
        nb = 0
        if (down(i) > 0 .and. i < hi) then
          nb = 1
          breaks(1) = down(i)
          dbreaks(:, 1) = ddown(i, :)
        end if
        if (mirror(i, 2) > 0) then
          nb = nb + 1
          breaks(nb) = mirror(i, 2)
          dbreaks(:, nb) = dmirror(i, :, 2)
        end if
        if (nb == 2) then
          if (breaks(1) > breaks(2)) then
            breaks(:2) = breaks(2:1:-1)
            dbreaks(:, :2) = dbreaks(:, 2:1:-1)
          end if
        end if
        if (i < near_hi) call add_break(near_down(i), dnear_down(i, :), nb, breaks, dbreaks)
        if (i < s%n) call add_break(fall(i), dfall(i, :), nb, breaks, dbreaks)
        call side(breaks(:nb), dbreaks(:, :nb), s%tail_in, edges, dedges)
        call insert_cuts(edges, dedges, cuts(i, 2, :), dcuts(i, :, 2, :))
        do j = images, 1, -1
          call insert_cuts(edges, dedges, image(i, 2, j:j), dimage(i, :, 2, j:j))
        end do
        call nodes(edges, dedges, abscissae, weights, yi, wi, dyi, dwi)
      end if
      ! The panels up to a boundary at rest in a flat cell have no width. They open with the slope of that cell,
      ! and hold electrons turned in it, which come from the other side: the nodes are taken there.
      y = [merge(yo, -yo, yo <= tiny(1.0_dp)), merge(-yi, yi, yi <= tiny(1.0_dp))]
      w = [wo, wi]
      k = size(y)
      allocate (dy(s%n, k), dw(s%n, k))
      do j = 1, size(yo)
        dy(:, j) = merge(dyo(:, j), -dyo(:, j), yo(j) <= tiny(1.0_dp))
      end do
      do j = 1, size(yi)
        dy(:, size(yo) + j) = merge(-dyi(:, j), dyi(:, j), yi(j) <= tiny(1.0_dp))
      end do
      dw(:, :size(yo)) = dwo
      dw(:, size(yo) + 1:) = dwi
      allocate (f(k), tangent(s%n, k), start(k))
      dn = 0
      dp_ = 0
      if (returns) then
        do j = 1, k
          if (want) then
            call population(s, g, y(j), i, f(j), fine_orbits, start(j), tangent(:, j))
          else
            call population(s, g, y(j), i, f(j), fine_orbits)
          end if
          if (.not. fine_orbits) return
          if (.not. want) cycle
          x = y(j) - s%xi(i)
          dlabel = start(j)*dy(:, j) + tangent(:, j)
          dn = dn + dw(:, j)*f(j) + w(j)*dlabel
          dp_ = dp_ + dw(:, j)*x*x*f(j) + w(j)*(2*x*dy(:, j)*f(j) + x*x*dlabel)
        end do
      else
        allocate (origin(k), label(k), far(k), dfar(k))
        do j = 1, k
          if (want) then
            call trace(s, g, y(j), i, origin(j), label(j), start(j), tangent(:, j))
          else
            call trace(s, g, y(j), i, origin(j), label(j))
          end if
        end do
        fine_orbits = all(origin /= 0)
        if (.not. fine_orbits) return
        call incident(s%m, label, far, dfar)
        do j = 1, k
          if (origin(j) == 1) then
            f(j) = far(j)
            df = dfar(j)
          else
            energy = s%a + 0.5_dp*(label(j)**2 - s%b**2)
            if (want) then
              f(j) = emitted_vdf(s%m, energy, df)
              df = label(j)*df
            else
              f(j) = emitted_vdf(s%m, energy)
            end if
          end if
          if (want) then
            x = y(j) - s%xi(i)
            dlabel = start(j)*dy(:, j) + tangent(:, j)
            dn = dn + dw(:, j)*f(j) + w(j)*df*dlabel
            dp_ = dp_ + dw(:, j)*x*x*f(j) + w(j)*(2*x*dy(:, j)*f(j) + x*x*df*dlabel)
          end if
        end do
      end if
      y = y - s%xi(i)
      density(i) = sum(w*f)
      flux(i) = sum(w*y*f)
      stress(i) = sum(w*y*y*f)
      if (want) then
        ! From the slopes to the knot potentials: g(k) = (phi(k) - phi(k-1))/width(k).
        do j = 1, s%n - 1
          ddensity(i, j) = dn(j)/width(j) - dn(j + 1)/width(j + 1)
          dstress(i, j) = dp_(j)/width(j) - dp_(j + 1)/width(j + 1)
        end do
        if (present(density_slope)) density_slope(i, :) = dn
        if (present(stress_slope)) stress_slope(i, :) = dp_
      end if
    end subroutine at_knot

    !> Add the boundary value to the ordered breaks, unless it is at rest.
    subroutine add_break(value, derivative, nb, breaks, dbreaks)
      real(dp), intent(in) :: value, derivative(:)
      integer, intent(inout) :: nb
      real(dp), intent(inout) :: breaks(:), dbreaks(:, :)
      integer :: j
      if (value <= tiny(1.0_dp)) return
      j = nb
      do while (j > 0)
        if (breaks(j) <= value) exit
        breaks(j + 1) = breaks(j)
        dbreaks(:, j + 1) = dbreaks(:, j)
        j = j - 1
      end do
      breaks(j + 1) = value
      dbreaks(:, j + 1) = derivative
      nb = nb + 1
    end subroutine add_break
  end subroutine similarity_moments

  !> Grids for a solved layer: knots (xi(0) = 0 at the edge) with the lowest one at index low.
  subroutine similarity_setup(m, layer, xi, low, s)
    type(valley_model), intent(in) :: m
    type(inner_layer), intent(in) :: layer
    real(dp), intent(in) :: xi(0:)
    integer, intent(in) :: low
    type(similarity), intent(out) :: s
    real(dp) :: ratio, top, width
    integer :: k, count
    s%m = m
    s%edge = layer%edge_potential_v/m%temp
    s%a = (layer%wall_potential_v - layer%minimum_potential_v)/m%temp
    s%b = sqrt(max(0.0_dp, 2*(layer%edge_potential_v - layer%minimum_potential_v)/m%temp))
    s%n = size(xi) - 1
    s%low = low
    s%xi = xi
    ratio = max(1.0_dp, 2*sqrt(m%source%energy_scale()/m%temp))
    s%launch = m%source%edge_speeds(m%temp, s%a, s%b)
    ! Under a layer that moves towards the surface the slowest electrons from the edge leave the wall faster.
    if (m%climb < 0) s%launch = merged(s%launch, [shifted_speed(s%a, s%b, s%b, -2*m%climb)])
    s%tail_out = [0.0_dp, fine, 0.05_dp, 0.12_dp, 0.25_dp, 0.5_dp, 0.8_dp, 1.2_dp, 1.7_dp, 2.3_dp, 3.0_dp, 4.0_dp, &
        5.5_dp, 7.5_dp, 10.0_dp]*ratio
    ! Incoming speeds up to the fastest wind electrons at the last knot, in panels no wider than the narrowest
    ! wind component resolves.
    top = maxval(m%mean + 8.5_dp*m%sigma) + xi(s%n)
    width = min(0.75_dp, 1.5_dp*minval(m%sigma))
    count = max(1, ceiling((top - 0.5_dp)/width))
    s%tail_in = [0.0_dp, fine, 0.05_dp, 0.12_dp, 0.25_dp, [(0.5_dp + width*k, k=0, count)]]
  end subroutine similarity_setup

  !> Fit the knot potentials (projected Levenberg-Marquardt). The unknowns are the sizes e(k) >= 0 of the steps
  !! of phi from knot k-1 to k, k = 1..n-1: downwards up to the lowest knot and upwards above it, so that phi
  !! keeps this order. When upper is present, each step is also bounded by e(k) <= upper(k). The last step
  !! closes to phi(n) = 0 in the same sense: steps that would pass it are cut there. Residuals: n_e/n_0 - 1,
  !! and weight times phi - (P - P_far), at the knots 1..n-1. A step at a bound that the fit would push past it
  !! is held there. converged: the potentials have stopped moving, the residual has stopped falling, or no step
  !! larger than 1e-7 lowers it. This ends the iteration; it does not show that the point is a minimum.
  subroutine similarity_fit(s, phi, weight, converged, iterations, verbose, upper)
    type(similarity), intent(in) :: s
    real(dp), intent(inout) :: phi(0:)
    real(dp), intent(in) :: weight
    logical, intent(out) :: converged
    integer, intent(out) :: iterations
    logical, intent(in), optional :: verbose
    real(dp), intent(in), optional :: upper(:)
    integer :: nz, j, iter, k, nf
    integer, allocatable :: free(:)
    real(dp), allocatable :: e(:), et(:), bound(:), r(:), rt(:), jac(:, :), trial(:, :), normal(:, :), damped(:, :)
    real(dp), allocatable :: rhs(:), gradient(:), step(:)
    ! The fit ends where the potentials move by less than small [T_e]; trials bounds the dampings of one step.
    real(dp), parameter :: small = 1.e-7_dp
    integer, parameter :: trials = 40
    real(dp) :: cost, new, damping, change
    logical :: ok, talk, stalled

    talk = .false.
    if (present(verbose)) talk = verbose
    nz = s%n - 1
    converged = .false.
    iterations = 0
    allocate (e(nz), et(nz), bound(nz), r(2*nz), rt(2*nz), jac(2*nz, nz), trial(2*nz, nz), gradient(nz))
    if (present(upper)) then
      if (size(upper) /= nz) return
      bound = max(upper, 0.0_dp)
    else
      bound = huge(1.0_dp)
    end if
    e = min(max(abs(phi(1:nz) - phi(0:nz - 1)), 0.0_dp), bound)
    call shorten(e)
    if (any(e > bound)) return
    call residual(e, r, ok, jac)
    if (.not. ok) return
    cost = dot_product(r, r)
    damping = 1.e-3_dp
    do iter = 1, 100
      iterations = iter
      gradient = matmul(transpose(jac), r)
      free = pack([(j, j=1, nz)], bound > 0 .and. (e > 0 .or. gradient < 0) .and. (e < bound .or. gradient > 0))
      nf = size(free)
      if (nf == 0) then
        converged = .true.
        exit
      end if
      normal = matmul(transpose(jac(:, free)), jac(:, free))
      rhs = -gradient(free)
      if (allocated(damped)) deallocate (damped, step)
      allocate (damped(nf, nf), step(nf))
      stalled = .false.
      do k = 1, trials
        damped = normal
        do j = 1, nf
          damped(j, j) = normal(j, j)*(1 + damping) + 1.e-300_dp
        end do
        call solve_positive(damped, rhs, step, ok)
        if (ok) then
          et = e
          et(free) = min(max(e(free) + step, 0.0_dp), bound(free))
          call shorten(et)
          if (any(et > bound)) then
            ok = .false.
          else if (all(et == e)) then
            stalled = maxval(abs(step)) < small
            if (stalled) exit
          else
            ! Small unsuccessful trials can establish convergence. Check those orbits in full.
            if (maxval(abs(et - e)) < small) then
              call residual(et, rt, ok, trial)
            else
              call residual(et, rt, ok, trial, r)
            end if
            if (ok) then
              new = dot_product(rt, rt)
              if (new < cost) exit
              ! Steps down to this size do not lower the residual: the fit has stopped here.
              stalled = maxval(abs(et - e)) < small .and. maxval(abs(step)) < small
              if (stalled) exit
            end if
          end if
        end if
        damping = merge(4.0_dp, 16.0_dp, k <= 8)*damping
      end do
      if (stalled) then
        converged = .true.
        exit
      end if
      ! No valid trial lowered the residual.
      if (k > trials) exit
      change = maxval(abs(et - e))
      if (talk) print '(a,i3,a,es10.3,a,es10.3,a,es9.2,a,es9.2,a,i3)', '   it ', iter, ': density ', &
          maxval(abs(rt(:nz))), ' pressure ', maxval(abs(rt(nz + 1:)))/weight, ' step ', change, ' damping ', damping, &
          ' free ', nf
      e = et
      r = rt
      jac = trial
      damping = max(damping/6, 1.e-9_dp)
      ! Done when the potentials stop moving, or the first trial of an iteration gains almost nothing.
      if (change < small .or. cost - new < 1.e-5_dp*cost .and. k == 1) then
        converged = .true.
        cost = new
        exit
      end if
      cost = new
    end do
    phi(0:s%n) = potentials(e)

  contains

    function potentials(steps) result(p)
      real(dp), intent(in) :: steps(:)
      real(dp) :: p(0:s%n)
      integer :: i
      p(0) = phi(0)
      do i = 1, nz
        p(i) = p(i - 1) + merge(-steps(i), steps(i), i <= s%low)
      end do
      p(s%n) = phi(s%n)
    end function potentials

    !> Shorten the last steps so that the closing step to phi(n) keeps the order.
    subroutine shorten(steps)
      real(dp), intent(inout) :: steps(:)
      real(dp) :: p(0:s%n)
      integer :: first
      p = potentials(steps)
      first = max(s%low, 1)
      if (s%low == s%n) then
        p(1:nz) = max(p(1:nz), p(s%n))
      else
        p(first:nz) = min(p(first:nz), p(s%n))
      end if
      steps = abs(p(1:nz) - p(0:nz - 1))
    end subroutine shorten

    !> Residuals and their derivatives with respect to the steps. A larger step moves the potentials of the
    !! knots from its own on, except those held at phi(n) when it moves them past it.
    subroutine residual(steps, res, fine_orbits, derivative, previous)
      real(dp), intent(in) :: steps(:)
      real(dp), intent(out) :: res(:), derivative(:, :)
      real(dp), intent(in), optional :: previous(:)
      logical, intent(out) :: fine_orbits
      real(dp) :: p(0:s%n), density(0:s%n), flux(0:s%n), stress(0:s%n)
      real(dp) :: dd(0:s%n, nz), ds(0:s%n, nz), column(2*nz), sense
      logical :: held(nz), falls
      integer :: i, jj
      p = potentials(steps)
      call similarity_moments(s, p, 1, nz, density, flux, stress, fine_orbits, dd, ds, previous=previous, weight=weight)
      if (.not. fine_orbits) return
      res(:nz) = density(1:nz) - 1
      res(nz + 1:) = weight*(p(1:nz) - (stress(1:nz) - s%m%far_stress))
      fine_orbits = all(ieee_is_finite(res)) .and. all(ieee_is_finite(dd(1:nz, :))) .and. all(ieee_is_finite(ds(1:nz, :)))
      if (.not. fine_orbits) return
      if (s%low == s%n) then
        held = p(1:nz) <= p(s%n)
      else
        held = p(1:nz) >= p(s%n)
        held(:max(s%low, 1) - 1) = .false.
      end if
      do jj = 1, nz
        falls = jj <= s%low
        sense = merge(-1.0_dp, 1.0_dp, falls)
        column = 0
        do i = jj, nz
          ! Held knots follow only a step that takes them away from phi(n).
          if (held(i) .and. (falls .eqv. (s%low == s%n))) cycle
          column(:nz) = column(:nz) + dd(1:nz, i)
          column(nz + 1:) = column(nz + 1:) - weight*ds(1:nz, i)
          column(nz + i) = column(nz + i) + weight
        end do
        derivative(:, jj) = sense*column
      end do
    end subroutine residual
  end subroutine similarity_fit

  !> Solve a x = b for a symmetric positive definite a (Cholesky).
  pure subroutine solve_positive(a, b, x, ok)
    real(dp), intent(inout) :: a(:, :)
    real(dp), intent(in) :: b(:)
    real(dp), intent(out) :: x(:)
    logical, intent(out) :: ok
    integer :: n, i, j
    real(dp) :: d
    n = size(b)
    ok = .false.
    x = 0
    do j = 1, n
      d = a(j, j) - dot_product(a(j, :j - 1), a(j, :j - 1))
      if (.not. (d > 0)) return
      a(j, j) = sqrt(d)
      do i = j + 1, n
        a(i, j) = (a(i, j) - dot_product(a(i, :j - 1), a(j, :j - 1)))/a(j, j)
      end do
    end do
    do i = 1, n
      x(i) = (b(i) - dot_product(a(i, :i - 1), x(:i - 1)))/a(i, i)
    end do
    do i = n, 1, -1
      x(i) = (x(i) - dot_product(a(i + 1:, i), x(i + 1:)))/a(i, i)
    end do
    ok = all(ieee_is_finite(x))
  end subroutine solve_positive

  !> Exterior above the nonlinear layer (solve_crossflow_layer).
  !! Accepts thermal or energy-binned outward number flux.
  !! Above a layer without returned electrons (branches A and C, and B at the transition to A) the potential
  !! is fitted among the profiles that return no electron to the edge, as that edge condition assumes: either
  !! rising from the edge, or falling gently below it under the sufficient slope bound -phi'(xi) <= xi/4 (with
  !! the first cell from the edge held flat) and then rising, keeping whichever accepted profile has the
  !! smaller residual. Where the fit holds a step at its bound, density_error measures how far this is from
  !! quasi-neutral.
  !! Above a layer with returned electrons (B) the potential first falls without that slope bound. The knot of
  !! the lowest potential is moved until the fit holds no step at zero next to it; it reaches the last knot
  !! when the potential falls all the way to the wind.
  !! A profile is returned when the fit has ended, n_e/n_0 - 1 stays within density_limit at the knots and
  !! phi - (P - P_far) within pressure_limit times T_e (and returned_speed_mps is zero when the layer has none).
  !! The fit is not a proof that a similarity solution exists, and says nothing about its stability. On failure
  !! the result is left without arrays.
  subroutine solve_crossflow_exterior(input, result, status, message, secondaries)
    type(crossflow_secondaries), intent(in), optional :: secondaries
    type(fixed_reservoir_input), intent(in) :: input
    type(crossflow_exterior), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(valley_model) :: m
    type(crossflow_exterior) :: blank

    call fit_valley(input, .false., m, result%layer, status, message, secondaries=secondaries)
    if (status == SHEATH_OK) call exterior_of_layer(m, result, status, message)
    if (status /= SHEATH_OK) result = blank
  end subroutine solve_crossflow_exterior

  !> The exterior above result%layer, a layer of the nonlinear edge condition solved with the model m.
  !! Above a layer without returned electrons (returned_speed_mps == 0), fits both a monotone profile rising
  !! from the edge and a gently falling profile bounded by -phi'(xi) <= xi/4 (no fall in the first cell, so no
  !! electron returns to the edge), checking that returned is zero and keeping the accepted profile with the
  !! smaller residual. The gentle fall starts from the monotone fit on its knots, whose profiles it includes, so
  !! it never ends with a larger residual; no exact quasi-neutral profile need exist among them, and other
  !! starts can end at other, larger residuals. Above a layer with returned electrons, fits an unbounded initial fall and moves the
  !! lowest knot until no adjacent step is held at zero.
  subroutine exterior_of_layer(m, result, status, message)
    type(valley_model), intent(in) :: m
    type(crossflow_exterior), intent(inout) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    ! Knots of height over elapsed time in units of the electron thermal speed. The second set resolves a fall
    ! next to the edge above a layer with returned electrons, and the gentle fall above a layer without them
    ! when no monotone fit is accepted.
    real(dp), parameter :: rising(*) = [0.0_dp, 0.02_dp, 0.05_dp, 0.1_dp, 0.15_dp, 0.2_dp, 0.3_dp, 0.4_dp, 0.5_dp, &
        0.65_dp, 0.8_dp, 1.0_dp, 1.2_dp, 1.4_dp, 1.6_dp, 1.8_dp, 2.0_dp, 2.25_dp, 2.5_dp, 2.75_dp, 3.0_dp, 3.25_dp, &
        3.5_dp, 3.75_dp, 4.0_dp, 4.5_dp, 5.5_dp, 6.5_dp]
    real(dp), parameter :: falling(*) = [0.0_dp, 0.01_dp, 0.02_dp, 0.035_dp, 0.05_dp, 0.075_dp, 0.1_dp, &
        0.13_dp, 0.16_dp, 0.2_dp, 0.25_dp, 0.3_dp, 0.36_dp, 0.43_dp, 0.5_dp, 0.6_dp, 0.7_dp, 0.8_dp, 0.9_dp, 1.0_dp, &
        1.15_dp, 1.3_dp, 1.5_dp, 1.75_dp, 2.0_dp, 2.25_dp, 2.5_dp, 2.75_dp, 3.0_dp, 3.25_dp, 3.5_dp, 4.0_dp, 4.5_dp, &
        5.5_dp, 6.5_dp]
    real(dp), parameter :: weight = 0.03_dp, held = 1.e-12_dp
    real(dp), parameter :: density_limit = 5.e-3_dp, pressure_limit = 1.e-2_dp
    type(similarity) :: s, mono_s, dip_s
    real(dp), allocatable :: xi(:), phi(:), far(:), df(:), labels(:), slopes(:)
    real(dp), allocatable :: mono_xi(:), mono_phi(:), dip_xi(:), dip_phi(:)
    integer, allocatable :: origins(:)
    real(dp) :: lowest, edge, c, returned
    real(dp) :: mono_density, mono_pressure, mono_returned, mono_score
    real(dp) :: dip_density, dip_pressure, dip_returned, dip_score
    logical :: accepted, mono_ok, dip_ok, use_dip
    integer :: k, n, low
    character(192) :: diagnostic, mono_diag, dip_diag

    status = SHEATH_INVALID_ARGUMENT
    message = 'The exterior profile follows a layer of the nonlinear edge condition.'
    if (m%linear_exterior) return
    status = SHEATH_NUMERICAL_FAILURE
    message = 'No similarity profile of the exterior from this layer.'
    edge = result%layer%edge_potential_v/m%temp
    c = result%layer%returned_speed_mps/m%v0
    if (c > 0) then
      n = size(falling) - 1
      allocate (dip_xi(0:n), dip_phi(0:n))
      dip_xi = falling
      ! Start with the lowest potential near 12 c, about 4 c^2 below the edge and below the wind.
      low = min(max(minloc(abs(dip_xi - 12*c), dim=1) - 1, 1), n - 1)
      lowest = min(edge - 4.3_dp*c*c, -2.e-3_dp)
      dip_phi(:low) = lowest + (edge - lowest)*(1 - dip_xi(:low)/dip_xi(low))**3
      dip_phi(low + 1:) = lowest*exp(-((dip_xi(low + 1:) - dip_xi(low))/1.245_dp)**1.41_dp)
      dip_phi(n) = 0
      call try_profile(dip_xi, dip_phi, low, .false., .false., s, xi, phi, result%density_error, &
          result%pressure_error_v, returned, accepted, diagnostic)
      if (.not. accepted) then
        if (len_trim(diagnostic) > 0) message = trim(diagnostic)
        return
      end if
    else
      ! Try both the monotone fit (rising from the edge) and a bounded gentle fall (-phi'(xi) <= xi/4, first
      ! cell flat) that returns no electron to the edge, keeping the accepted fit with the smaller residual.
      mono_ok = .false.
      mono_diag = ''
      mono_score = huge(1.0_dp)
      if (edge <= 0) then
        n = size(rising) - 1
        allocate (mono_xi(0:n), mono_phi(0:n))
        mono_xi = rising
        mono_phi = edge*exp(-(mono_xi/1.245_dp)**1.41_dp)
        mono_phi(n) = 0
        call try_profile(mono_xi, mono_phi, 0, .false., .true., mono_s, xi, phi, mono_density, mono_pressure, &
            mono_returned, mono_ok, mono_diag)
        if (mono_ok) then
          call move_alloc(xi, mono_xi)
          call move_alloc(phi, mono_phi)
          mono_score = hypot(mono_density, weight*(mono_pressure/m%temp))
        end if
      end if

      n = size(falling) - 1
      allocate (dip_xi(0:n), dip_phi(0:n))
      dip_xi = falling
      low = minloc(abs(dip_xi - 0.25_dp), dim=1) - 1
      dip_phi(0) = edge
      if (edge <= 0) then
        do k = 1, low
          dip_phi(k) = dip_phi(k - 1) - 0.5_dp*(dip_xi(k) - dip_xi(k - 1))*dip_xi(k - 1)/4.0_dp
        end do
        dip_phi(low + 1:) = dip_phi(low)*exp(-((dip_xi(low + 1:) - dip_xi(low))/1.245_dp)**1.41_dp)
      else
        do k = 1, n - 1
          dip_phi(k) = dip_phi(k - 1) - 0.8_dp*(dip_xi(k) - dip_xi(k - 1))*dip_xi(k - 1)/4.0_dp
          if (k >= low .and. dip_phi(k) < 0) then
            low = k
            exit
          end if
        end do
        if (dip_phi(low) < 0) then
          dip_phi(low + 1:) = dip_phi(low)*exp(-((dip_xi(low + 1:) - dip_xi(low))/1.245_dp)**1.41_dp)
        else
          low = n
          do k = 1, n - 1
            dip_phi(k) = max(0.0_dp, dip_phi(k - 1) - (dip_xi(k) - dip_xi(k - 1))*dip_xi(k - 1)/4.0_dp)
          end do
        end if
      end if
      dip_phi(n) = 0
      if (mono_ok) then
        ! Start from the monotone fit on its own knots, the lowest knot where it starts to rise. The bounded
        ! profiles on these knots include the monotone ones, so the fit can only lower the residual from there.
        deallocate (dip_xi, dip_phi)
        n = size(mono_xi) - 1
        allocate (dip_xi(0:n), dip_phi(0:n))
        dip_xi = mono_xi
        dip_phi = mono_phi
        low = 1
        do k = 1, n - 1
          if (dip_phi(k) > edge + held) exit
          low = k
        end do
        dip_phi(:low) = edge
      end if
      call try_profile(dip_xi, dip_phi, low, .true., .true., dip_s, xi, phi, dip_density, dip_pressure, &
          dip_returned, dip_ok, dip_diag)
      if (dip_ok) then
        call move_alloc(xi, dip_xi)
        call move_alloc(phi, dip_phi)
        dip_score = hypot(dip_density, weight*(dip_pressure/m%temp))
      else
        dip_score = huge(1.0_dp)
      end if

      if (.not. mono_ok .and. .not. dip_ok) then
        if (len_trim(dip_diag) > 0) then
          message = trim(dip_diag)
        else if (len_trim(mono_diag) > 0) then
          message = trim(mono_diag)
        end if
        return
      end if
      use_dip = .false.
      if (dip_ok) then
        if (.not. mono_ok) then
          use_dip = .true.
        else if (minval(dip_phi) < edge - held .and. dip_score < mono_score) then
          use_dip = .true.
        end if
      end if
      if (use_dip) then
        s = dip_s
        call move_alloc(dip_xi, xi)
        call move_alloc(dip_phi, phi)
        result%density_error = dip_density
        result%pressure_error_v = dip_pressure
        returned = dip_returned
      else
        s = mono_s
        call move_alloc(mono_xi, xi)
        call move_alloc(mono_phi, phi)
        result%density_error = mono_density
        result%pressure_error_v = mono_pressure
        returned = mono_returned
      end if
    end if
    n = size(xi) - 1
    result%returned_speed_mps = returned*m%v0
    ! The incident electrons of the layer against those the exterior orbits bring to the edge.
    associate (u => result%layer%inward_speed_mps, f => result%layer%inward_vdf_s_m4, &
        w => result%layer%speed_weights_mps)
      k = size(u)
      allocate (far(k), df(k), labels(k), origins(k), slopes(n))
      slopes = (phi(1:n) - phi(0:n - 1))/(xi(1:n) - xi(0:n - 1))
      do k = 1, size(u)
        call trace(s, slopes, u(k)/m%v0, 0, origins(k), labels(k))
      end do
      call incident(m, labels, far, df)
      do k = 1, size(u)
        if (origins(k) == 2) far(k) = emitted_vdf(m, s%a + 0.5_dp*(labels(k)**2 - s%b**2))
      end do
      result%edge_mismatch = sum(w*abs(far*(m%n0/m%v0) - f), mask=origins /= 0)/sum(w*f)
    end associate
    if (.not. ieee_is_finite(result%edge_mismatch)) return
    result%speed_mps = xi*m%v0
    result%potential_v = phi*m%temp
    k = minloc(phi, dim=1) - 1
    result%minimum_potential_v = phi(k)*m%temp
    result%minimum_speed_mps = xi(k)*m%v0
    message = ''
    status = SHEATH_OK

  contains

    subroutine try_profile(xi_in, phi_in, low_in, bounded, require_zero_return, sim_out, xi_out, phi_out, &
        density_err, pressure_err_v, ret_out, ok_out, diag_out)
      real(dp), intent(in) :: xi_in(0:), phi_in(0:)
      integer, intent(in) :: low_in
      logical, intent(in) :: bounded, require_zero_return
      type(similarity), intent(out) :: sim_out
      real(dp), allocatable, intent(out) :: xi_out(:), phi_out(:)
      real(dp), intent(out) :: density_err, pressure_err_v, ret_out
      logical, intent(out) :: ok_out
      character(len=*), intent(out) :: diag_out
      real(dp), allocatable :: density(:), flux(:), stress(:), upper(:)
      logical, allocatable :: tried(:)
      logical :: converged, ok_moments
      integer :: iterations, nk, idx, cur_low, flat

      ok_out = .false.
      density_err = 0.0_dp
      pressure_err_v = 0.0_dp
      ret_out = 0.0_dp
      diag_out = ''
      nk = size(xi_in) - 1
      allocate (xi_out(0:nk), phi_out(0:nk), tried(0:nk), upper(nk - 1))
      xi_out = xi_in
      phi_out = phi_in
      cur_low = low_in
      tried = .false.
      do
        call similarity_setup(m, result%layer, xi_out, cur_low, sim_out)
        if (bounded) then
          upper = huge(1.0_dp)
          do idx = 1, min(cur_low, nk - 1)
            upper(idx) = (xi_out(idx) - xi_out(idx - 1))*xi_out(idx - 1)/4.0_dp
          end do
          call similarity_fit(sim_out, phi_out, weight, converged, iterations, upper=upper)
        else
          call similarity_fit(sim_out, phi_out, weight, converged, iterations)
        end if
        if (.not. converged) return
        if (cur_low == 0) exit
        tried(cur_low) = .true.
        ! Steps held at zero below the lowest knot: the potential stops falling earlier. Above it: later.
        flat = 0
        do idx = cur_low, 2, -1
          if (phi_out(idx - 1) - phi_out(idx) > held) exit
          flat = flat + 1
        end do
        if (flat == 0) then
          do idx = cur_low + 1, nk - 1
            if (phi_out(idx) - phi_out(idx - 1) > held) exit
            flat = flat - 1
          end do
          ! Held up to the last knot before the wind: try a potential that falls all the way to the wind.
          if (cur_low - flat == nk - 1 .and. flat < 0 .and. edge > 0) flat = flat - 1
        end if
        if (flat == 0) exit
        if (tried(cur_low - flat)) exit
        cur_low = cur_low - flat
        if (cur_low == nk) then
          if (bounded) then
            phi_out(0) = edge
            do idx = 1, nk - 1
              phi_out(idx) = max(0.0_dp, phi_out(idx - 1) - (xi_out(idx) - xi_out(idx - 1))*xi_out(idx - 1)/4.0_dp)
            end do
            phi_out(nk) = 0.0_dp
          else
            phi_out = edge*(1 - xi_out/xi_out(nk))**3
          end if
        end if
      end do
      if (bounded .and. cur_low == nk) then
        if (phi_out(nk - 1) - phi_out(nk) > (xi_out(nk) - xi_out(nk - 1))*xi_out(nk - 1)/4.0_dp) return
      end if
      allocate (density(0:nk), flux(0:nk), stress(0:nk))
      call similarity_moments(sim_out, phi_out, 0, nk, density, flux, stress, ok_moments, returned=ret_out)
      if (.not. ok_moments) return
      if (require_zero_return .and. ret_out /= 0.0_dp) return
      ! The last knot too: there the potential is that of the wind, but not all its electrons need be.
      density_err = maxval(abs(density - 1))
      pressure_err_v = maxval(abs(phi_out - (stress - m%far_stress)))*m%temp
      if (.not. (density_err <= density_limit .and. pressure_err_v <= pressure_limit*m%temp)) then
        write (diag_out, '(4(a,es10.3),a)') 'Exterior residuals: density error ', density_err, &
            ' (limit ', density_limit, '), pressure error ', pressure_err_v, ' V (limit ', pressure_limit*m%temp, ' V).'
        return
      end if
      ok_out = .true.
    end subroutine try_profile
  end subroutine exterior_of_layer

  !> The profile as fronts for a projection over a finite surface: phase speeds [m/s], increasing, and signed
  !! voltages [V]. Each interval between knots gives `order` Gauss nodes that share minus its potential step, so
  !! that the voltages of the fronts that have passed a point add up to the potential there.
  subroutine similarity_modes(profile, order, speed_mps, voltage_v)
    type(crossflow_exterior), intent(in) :: profile
    integer, intent(in) :: order
    real(dp), allocatable, intent(out) :: speed_mps(:), voltage_v(:)
    real(dp) :: x(order), w(order)
    integer :: k, n
    n = size(profile%speed_mps) - 1
    call gauss_legendre_unit(order, x, w)
    allocate (speed_mps(n*order), voltage_v(n*order))
    do k = 1, n
      associate (from => profile%speed_mps(k), to => profile%speed_mps(k + 1))
        speed_mps((k - 1)*order + 1:k*order) = from + (to - from)*x
        voltage_v((k - 1)*order + 1:k*order) = -(profile%potential_v(k + 1) - profile%potential_v(k))*w
      end associate
    end do
  end subroutine similarity_modes
end module sheath_model_steady_exterior
