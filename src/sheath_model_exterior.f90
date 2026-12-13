! SPDX-License-Identifier: MIT
!> First returns from a time-dependent planar exterior in a uniform magnetic field.
module sheath_model_exterior
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, electron_mass, qe, pi
  use sheath_model_vectors, only: cross
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  implicit none
  private
  public :: planar_exterior, exterior_flight

  !> The first exit or the end of the field history. Reaching the upper
  !! height is not proof of escape. With both flags false the electron
  !! is still in flight. The two electric works sum to the change in
  !! total kinetic energy. Displacement is relative to launch.
  type :: exterior_flight
    logical :: returned, reached_top
    real(dp) :: flight_time_s, maximum_height_m
    real(dp) :: displacement_m(3), velocity_mps(3)
    real(dp) :: field_work_ev, convection_work_ev
  end type exterior_flight

  !> A history of the disturbance potential above a matching plane.
  !! Use SI, voltages in V and a body-fixed Cartesian frame.
  type :: planar_exterior
    private
    real(dp), allocatable :: z(:), time(:), slope(:, :)
    real(dp) :: n(3), wind(3), conv(3), axis(3), omega, ratio
  contains
    procedure :: initialize
    procedure :: trace_electron
  end type planar_exterior

  type :: arc
    real(dp) :: omega, vn, parallel, cosine, sine
  end type arc

contains

  !> Heights start at the plane. time_s holds the edges of the intervals.
  !! potential_v(height, interval) is linear in height, constant in time
  !! on each interval. Add the motional field -U x B separately in flight.
  subroutine initialize(self, normal, wind_velocity_mps, magnetic_field_t, height_m, time_s, potential_v, &
      status, message, electron_mass_kg)
    class(planar_exterior), intent(out) :: self
    real(dp), intent(in) :: normal(:), wind_velocity_mps(:), magnetic_field_t(:), height_m(:), time_s(:)
    real(dp), intent(in) :: potential_v(:, :)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: electron_mass_kg
    real(dp) :: mass, strength
    integer :: nz, nt, j

    status = SHEATH_INVALID_ARGUMENT
    message = 'Supply a unit normal and finite Cartesian wind and magnetic field vectors.'
    if (any([size(normal), size(wind_velocity_mps), size(magnetic_field_t)] /= 3)) return
    if (.not. all(ieee_is_finite([normal, wind_velocity_mps, magnetic_field_t]))) return
    if (abs(norm2(normal) - 1) > 1.e-12_dp) return
    mass = electron_mass
    if (present(electron_mass_kg)) mass = electron_mass_kg
    message = 'Electron mass must be positive and finite.'
    if (.not. ieee_is_finite(mass) .or. mass <= 0) return
    nz = size(height_m)
    nt = size(time_s)
    message = 'Require increasing nonnegative heights, increasing times and one profile per interval.'
    if (min(nz, nt) < 2 .or. any(shape(potential_v) /= [nz, nt - 1])) return
    if (.not. all(ieee_is_finite([height_m, time_s])) .or. .not. all(ieee_is_finite(potential_v))) return
    if (height_m(1) < 0 .or. any(height_m(2:) <= height_m(:nz - 1))) return
    if (any(time_s(2:) <= time_s(:nt - 1))) return

    status = SHEATH_NUMERICAL_FAILURE
    message = 'Exterior field or time out of range.'
    self%n = normal/norm2(normal)
    self%wind = wind_velocity_mps
    self%conv = cross(wind_velocity_mps, magnetic_field_t)
    strength = norm2(magnetic_field_t)
    self%ratio = qe/mass
    self%omega = strength*self%ratio
    self%axis = 0
    if (strength > 0) self%axis = magnetic_field_t/strength
    if (.not. all(ieee_is_finite([self%ratio, self%omega, self%conv, time_s(nt) - time_s(1)]))) return
    if (self%ratio <= 0) return
    allocate (self%slope(nz - 1, nt - 1))
    do j = 1, nt - 1
      self%slope(:, j) = (potential_v(2:, j) - potential_v(:nz - 1, j))/(height_m(2:) - height_m(:nz - 1))
    end do
    if (.not. all(ieee_is_finite(self%slope))) return
    self%z = height_m
    self%time = time_s
    status = SHEATH_OK
    message = ''
  end subroutine initialize

  !> Start on the lowest plane with positive normal velocity. Hold the
  !! exterior fixed for this trajectory. Refine both heights and times
  !! to check convergence of the supplied representation.
  subroutine trace_electron(self, velocity_mps, launch_time_s, flight, status, message, end_time_s)
    class(planar_exterior), intent(in) :: self
    real(dp), intent(in) :: velocity_mps(:), launch_time_s
    type(exterior_flight), intent(out) :: flight
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: end_time_s
    type(arc) :: path
    real(dp) :: v(3), a(3), par(3), co(3), si(3), move(3), dr(3)
    real(dp) :: t, stop, finish, dt, elapsed, step, rise, h, peak, slope, new_h, work, s, c, d
    integer :: i, j, nz, side, last, mid

    status = SHEATH_INVALID_ARGUMENT
    message = 'Initialize a planar exterior before tracing any electrons.'
    if (.not. allocated(self%time)) return
    last = size(self%time)
    stop = self%time(last)
    if (present(end_time_s)) stop = end_time_s
    message = 'Require outward velocity and an increasing time window inside the field record.'
    if (size(velocity_mps) /= 3) return
    if (.not. all(ieee_is_finite([velocity_mps, launch_time_s, stop]))) return
    if (dot_product(velocity_mps, self%n) <= 0) return
    if (launch_time_s < self%time(1) .or. launch_time_s >= stop .or. stop > self%time(last)) return

    j = 1
    do while (last - j > 1)
      mid = (last + j)/2
      if (self%time(mid) <= launch_time_s) then
        j = mid
      else
        last = mid
      end if
    end do
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Cannot resolve the next exterior crossing.'
    nz = size(self%z)
    v = velocity_mps
    t = launch_time_s
    i = 1
    h = self%z(1)
    peak = h
    work = 0
    dr = 0
    elapsed = 0
    history: do while (t < stop)
      finish = min(stop, self%time(j + 1))
      dt = finish - t
      elapsed = 0
      do while (elapsed < dt)
        slope = self%slope(i, j)
        a = self%ratio*slope*self%n + self%omega*cross(self%axis, v - self%wind)
        par = dot_product(a, self%axis)*self%axis
        co = a - par
        si = cross(self%axis, a)
        path = arc(self%omega, dot_product(v, self%n), dot_product(par, self%n), &
            dot_product(co, self%n), dot_product(si, self%n))
        step = dt - elapsed
        if (self%omega*step > 2*pi) step = 2*pi/self%omega
        call first_exit(path, self%z(i) - h, self%z(i + 1) - h, step, side, rise)
        if (.not. ieee_is_finite(step) .or. step <= 0 .or. elapsed + step <= elapsed) return
        peak = max(peak, h + rise)
        call coefficients(self%omega*step, s, c, d)
        move = step*(v + step*(0.5_dp*par + c*co + d*si))
        v = v + step*(par + s*co + self%omega*step*c*si)
        dr = dr + move
        new_h = h + dot_product(move, self%n)
        if (side /= 0) new_h = self%z(i + max(0, side))
        work = work + slope*(new_h - h)
        h = new_h
        elapsed = merge(dt, elapsed + step, step == dt - elapsed)
        i = i + side
        if (i == 0 .or. i == nz) exit history
      end do
      t = finish
      j = j + 1
    end do history
    flight%returned = i == 0
    flight%reached_top = i == nz
    flight%flight_time_s = t - launch_time_s
    if (t < stop) flight%flight_time_s = flight%flight_time_s + elapsed
    flight%maximum_height_m = peak
    flight%velocity_mps = v
    flight%displacement_m = dr
    flight%field_work_ev = work
    flight%convection_work_ev = dot_product(self%conv, dr)
    message = 'Exterior trajectory out of range.'
    if (.not. all(ieee_is_finite([v, dr, peak, work, flight%convection_work_ev, flight%flight_time_s]))) return
    status = SHEATH_OK
    message = ''
  end subroutine trace_electron

  pure subroutine coefficients(x, s, c, d)
    real(dp), intent(in) :: x
    real(dp), intent(out) :: s, c, d
    real(dp) :: y
    if (abs(x) < 0.01_dp) then
      y = x*x
      c = 0.5_dp - y*(1.0_dp/24 - y*(1.0_dp/720 - y/40320))
      d = x*(1.0_dp/6 - y*(1.0_dp/120 - y*(1.0_dp/5040 - y/362880)))
      s = 1 - x*d
    else
      s = sin(x)/x
      c = 2*(sin(0.5_dp*x)/x)**2
      d = (1 - s)/x
    end if
  end subroutine coefficients

  pure subroutine evaluate(path, t, z, v)
    type(arc), intent(in) :: path
    real(dp), intent(in) :: t
    real(dp), intent(out) :: z, v
    real(dp) :: s, c, d, x
    x = path%omega*t
    call coefficients(x, s, c, d)
    z = t*(path%vn + t*(0.5_dp*path%parallel + c*path%cosine + d*path%sine))
    v = path%vn + t*(path%parallel + s*path%cosine + x*c*path%sine)
  end subroutine evaluate

  ! Bracketed normal-speed or position zero on a monotone interval.
  pure real(dp) function root(path, left, right, turn, target, direction) result(t)
    type(arc), intent(in) :: path
    real(dp), intent(in) :: left, right, target, direction
    logical, intent(in) :: turn
    real(dp) :: lo, hi, z, v, x, y, dy, next
    integer :: j
    lo = left
    hi = right
    t = lo
    do j = 1, 100
      call evaluate(path, t, z, v)
      if (turn) then
        x = path%omega*t
        y = v
        dy = path%parallel + path%cosine*cos(x) + path%sine*sin(x)
      else
        y = z - target
        dy = v
      end if
      if (y == 0) return
      if (y*direction > 0) then
        hi = t
      else
        lo = t
      end if
      if (hi - lo <= 4*epsilon(t)*hi) return
      next = lo + 0.5_dp*(hi - lo)
      if (j <= 16 .and. dy*direction > 0) then
        x = t - y/dy
        if (abs(x - t) <= epsilon(t)*t) return
        if (lo < x .and. x < hi) next = x
      end if
      t = next
    end do
    t = -1
  end function root

  ! Acceleration is a constant plus a sinusoid. For an arc lasting at
  ! most one turn, its zeros bracket all reversals of normal velocity.
  ! Those turns partition the path into monotone intervals in height.
  pure subroutine first_exit(path, lower, upper, duration, side, rise)
    type(arc), intent(in) :: path
    real(dp), intent(in) :: lower, upper
    real(dp), intent(inout) :: duration
    integer, intent(out) :: side
    real(dp), intent(out) :: rise
    real(dp) :: acc, bound, phase, angle, x(2), extrema(3), turns(4), t, prev, z, v, w, target, gap, tol, dir
    integer :: i, ne, nt

    acc = hypot(path%cosine, path%sine)
    bound = abs(path%parallel) + acc
    ne = 0
    nt = 0
    if (abs(path%vn) <= duration*bound) then
      if (path%omega > 0 .and. abs(path%parallel) < acc) then
        phase = atan2(path%sine, path%cosine)
        angle = acos(-path%parallel/acc)
        x = modulo([phase - angle, phase + angle], 2*pi)
        x = [minval(x), maxval(x)]
        do i = 1, 2
          if (0 < x(i) .and. x(i) < path%omega*duration) then
            ne = ne + 1
            extrema(ne) = x(i)/path%omega
          end if
        end do
      end if
      extrema(ne + 1) = duration
      t = 0
      v = path%vn
      do i = 1, ne + 1
        call evaluate(path, extrema(i), z, w)
        if ((v < 0 .and. w > 0) .or. (v > 0 .and. w < 0)) then
          nt = nt + 1
          turns(nt) = root(path, t, extrema(i), .true., 0.0_dp, sign(1.0_dp, w))
          if (turns(nt) < 0) then
            duration = -1
            return
          end if
        else if (w == 0 .and. extrema(i) < duration) then
          nt = nt + 1
          turns(nt) = extrema(i)
        end if
        t = extrema(i)
        v = w
      end do
    end if
    turns(nt + 1) = duration
    t = 0
    prev = 0
    rise = 0
    do i = 1, nt + 1
      call evaluate(path, turns(i), z, v)
      if (.not. ieee_is_finite(z)) then
        duration = -1
        return
      end if
      side = merge(1, -1, z > prev)
      dir = real(side, dp)
      target = merge(upper, lower, side == 1)
      gap = dir*(target - z)
      tol = 64*epsilon(t)*turns(i)*(abs(path%vn) + bound*turns(i))
      if (gap <= tol .and. z /= prev) then
        if (abs(gap) <= tol .and. abs(v) <= 4*sqrt(bound*tol)) then
          ! Grazing a kink in potential. The next acceleration is ambiguous.
          duration = -1
          return
        end if
        duration = turns(i)
        if (gap < 0) duration = root(path, t, turns(i), .false., target, dir)
        rise = max(rise, target)
        return
      end if
      t = turns(i)
      prev = z
      rise = max(rise, z)
    end do
    side = 0
  end subroutine first_exit
end module sheath_model_exterior
