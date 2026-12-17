! SPDX-License-Identifier: MIT
!> Wind electron characteristics in a prescribed field history. This is an
!! independent diagnostic, with no Poisson iteration or numerical flux limiter.
module sheath_model_wake_trace
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe, pi
  use sheath_model_field_line, only: field_line_input, validate_field_wind
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  implicit none
  private
  public :: trace_wake_electrons, wake_trace_result, interpolate_wake_field

  type :: wake_trace_result
    ! (velocity sample, Y sample) at the last X in the field history
    integer(i32), allocatable :: origin(:, :) ! +1 or -1 for the upstream side, 0 for a wall hit
    real(dp), allocatable :: upstream_velocity_mps(:, :), phase_density_s_m4(:, :)
  end type

contains

  !> Linear in Y within a snapshot. Extend the parallel field oddly.
  !! The region outside the tabulated range contributes zero acceleration.
  pure real(dp) function interpolate_wake_field(y, grid, values) result(a)
    real(dp), intent(in) :: y, grid(:), values(:)
    real(dp) :: z, t
    integer :: lo, hi, mid
    lo = 1
    hi = size(grid)
    z = abs(y)
    a = 0
    if (z < grid(1) .or. z > grid(hi) .or. z == 0) return
    do while (hi - lo > 1)
      mid = (lo + hi)/2
      if (grid(mid) <= z) then
        lo = mid
      else
        hi = mid
      end if
    end do
    t = (z - grid(lo))/(grid(hi) - grid(lo))
    a = sign(1._dp, y)*(values(lo) + t*(values(hi) - values(lo)))
  end function

  !> Backward kick-drift-kick in units R, vte and R/vte.
  !! Align each step to the next snapshot if necessary. Check the entire
  !! drift segment for occultation even when both endpoints miss the body.
  pure subroutine backtrack(x, grid, force, extent, c, step, start_y, start_u, origin, upstream, ok)
    real(dp), intent(in) :: x(:), grid(:, :), force(:, :), extent, c, step, start_y, start_u
    integer(i32), intent(out) :: origin
    real(dp), intent(out) :: upstream
    logical, intent(out) :: ok
    real(dp) :: y, u, a, t, dt, span, q, z, tau, weight
    integer :: j, iterations
    y = start_y
    u = start_u
    j = size(x)
    a = interpolate_wake_field(y, grid(:, j), force(:, j))
    origin = 0
    upstream = 0
    ok = .true.
    if (x(j)**2 + y*y <= 1) return
    iterations = 0
    history: do j = size(x), 2, -1
      span = (x(j) - x(j - 1))/c
      t = span
      do while (t > 0)
        if (abs(y) > extent .and. y*u <= 0) exit history
        iterations = iterations + 1
        if (iterations > 1000000) then
          ok = .false.
          return
        end if
        dt = min(t, step/max(1._dp, c, abs(u)))
        q = u - .5_dp*dt*a
        z = x(j - 1) + c*t
        if (z - c*dt <= 1) then
          tau = max(0._dp, min(dt, (z*c + y*q)/(c*c + q*q)))
          if ((z - c*tau)**2 + (y - q*tau)**2 <= 1) return
        end if
        y = y - dt*q
        t = t - dt
        weight = t/span
        a = weight*interpolate_wake_field(y, grid(:, j), force(:, j)) &
            + (1 - weight)*interpolate_wake_field(y, grid(:, j - 1), force(:, j - 1))
        u = q - .5_dp*dt*a
        if (.not. ieee_is_finite(u) .or. .not. ieee_is_finite(y)) then
          ok = .false.
          return
        end if
      end do
    end do history
    origin = merge(1_i32, -1_i32, y > 0)
    upstream = u
  end subroutine

  !> Supply nonnegative-Y fields on each advected line from X=-1 to the
  !! requested X>=1. X is along the perpendicular wind, Y along B. Sample
  !! arbitrary signed positions and velocities. An unperturbed Maxwellian
  !! is imposed at X=-1 and the far boundary. The circle absorbs completely.
  !! No sheath reflection or photoelectrons. max_step_r caps the time step
  !! in R/vte and the unaccelerated travel per coordinate in radii.
  subroutine trace_wake_electrons(wind, x_r, y_r, field_v_m, sample_y_r, velocity_mps, result, status, message, max_step_r)
    type(field_line_input), intent(in) :: wind
    real(dp), intent(in) :: x_r(:), y_r(:, :), field_v_m(:, :), sample_y_r(:), velocity_mps(:)
    type(wake_trace_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp), intent(in), optional :: max_step_r
    real(dp), allocatable :: force(:, :)
    real(dp) :: c, vte, norm, u, extent, step
    integer :: nx, ny, nv, ns, i, j
    logical :: ok
    call validate_field_wind(wind, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Provide increasing X samples from -1 through the final open line.'
    nx = size(x_r)
    if (nx < 2 .or. .not. all(ieee_is_finite(x_r))) return
    if (x_r(1) /= -1 .or. x_r(nx) < 1 .or. any(x_r(2:) <= x_r(:nx - 1))) return
    message = 'Supply finite fields on increasing positive-side grids at every X.'
    ny = size(y_r, 1)
    if (ny < 2 .or. size(y_r, 2) /= nx .or. any(shape(y_r) /= shape(field_v_m))) return
    if (.not. all(ieee_is_finite(y_r)) .or. .not. all(ieee_is_finite(field_v_m))) return
    if (any(y_r(1, :) < 0) .or. any(y_r(2:, :) <= y_r(:ny - 1, :))) return
    message = 'Start each grid at the field-line intersection or the open axis.'
    if (any(abs(y_r(1, :) - sqrt(max(0._dp, (1 - x_r)*(1 + x_r)))) > 1.e-10_dp)) return
    message = 'Use finite sample velocities and positions inside the final grid.'
    nv = size(velocity_mps)
    ns = size(sample_y_r)
    if (min(nv, ns) == 0 .or. .not. all(ieee_is_finite(velocity_mps)) .or. .not. all(ieee_is_finite(sample_y_r))) return
    if (any(abs(sample_y_r) > y_r(ny, nx))) return
    message = 'Use a finite positive characteristic step.'
    step = .002_dp
    if (present(max_step_r)) step = max_step_r
    if (.not. ieee_is_finite(step)) return
    if (step <= 0) return
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Characteristic integration failed or exceeded one million steps.'
    vte = sqrt(qe*wind%electron_temperature_ev/wind%electron_mass_kg)
    c = wind%speed_mps/vte
    norm = wind%density_m3/(sqrt(2*pi)*vte)
    extent = maxval(y_r(ny, :))
    force = -field_v_m*wind%radius_m/wind%electron_temperature_ev
    allocate (result%origin(nv, ns), result%upstream_velocity_mps(nv, ns), result%phase_density_s_m4(nv, ns))
    do j = 1, ns
      do i = 1, nv
        call backtrack(x_r, y_r, force, extent, c, step, sample_y_r(j), velocity_mps(i)/vte, result%origin(i, j), u, ok)
        if (.not. ok) return
        result%upstream_velocity_mps(i, j) = u*vte
        result%phase_density_s_m4(i, j) = merge(norm*exp(-.5_dp*u*u), 0._dp, result%origin(i, j) /= 0)
      end do
    end do
    status = SHEATH_OK
    message = ''
  end subroutine
end module sheath_model_wake_trace
