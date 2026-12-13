! SPDX-License-Identifier: MIT
!> Lagrangian velocity quadrature for a floating plane. Units are v0,
!! 1/omega_pe and v0/omega_pe, except that x is stored in grid intervals.
module sheath_model_characteristics
  use, intrinsic :: iso_fortran_env, only: int64
  use sheath_model_constants, only: dp, pi
  implicit none
  private
  public :: velocity_rule, start_rule, source_rule, sample_wind, rotation, move, inject

  integer, parameter :: block = 2**14

  type :: velocity_rule
    integer(int64) :: state
    integer :: shift(4)
    integer, allocatable :: points(:, :)
  end type

  type :: source_rule
    real(dp) :: temperature
    real(dp), allocatable :: edges(:), cdf(:)
  end type

contains

  integer function word(q)
    type(velocity_rule), intent(inout) :: q
    q%state = modulo(16807_int64*q%state, 2147483647_int64)
    word = int(shiftr(q%state, 1))
  end function

  ! Linear scramble of four Sobol coordinates, independent digital shift
  ! for each block of 2**14 consecutive spatial or launch-time indices.
  subroutine start_rule(q, sequence, wall)
    type(velocity_rule), intent(out) :: q
    integer, intent(in) :: sequence
    logical, intent(in) :: wall
    integer :: j, k, i, r, m, v(14), lower(30), mask, n
    integer, parameter :: initial(3) = [1, 3, 1]
    q%state = modulo(104729_int64*sequence + merge(155921, 1, wall), 2147483646_int64) + 1
    allocate (q%points(4, 0:block - 1))
    q%points(:, 0) = 0
    do j = 0, 3
      do i = 1, 30
        mask = 2**(30 - i)
        lower(i) = mask + iand(word(q), mask - 1)
      end do
      do k = 1, 14
        if (j == 0) then
          m = 2**(30 - k)
        else if (k <= j) then
          m = initial(k)*2**(30 - k)
        else
          m = ieor(v(k - j), shiftr(v(k - j), j))
          if (j > 1) m = ieor(m, v(k - j + 1))
        end if
        v(k) = m
        r = 0
        do i = 1, 30
          if (btest(m, 30 - i)) r = ieor(r, lower(i))
        end do
        n = 2**(k - 1)
        q%points(j + 1, n:2*n - 1) = ieor(q%points(j + 1, 0:n - 1), r)
      end do
    end do
  end subroutine

  subroutine next_velocity(q, index, p)
    type(velocity_rule), intent(inout) :: q
    integer, intent(in) :: index
    real(dp), intent(out) :: p(4)
    integer :: j, k
    k = mod(index - 1, block)
    if (k == 0) then
      do j = 1, 4
        q%shift(j) = word(q)
      end do
    end if
    p = (real(ieor(q%points(:, k), q%shift), dp) + .5_dp)*2._dp**(-30)
  end subroutine

  ! B direction (c,s,0). Positive electron rotation about B. Apply
  ! the electric impulse midway through the two half rotations.
  pure subroutine rotation(c, s, omega, dt, r, kick)
    real(dp), intent(in) :: c, s, omega, dt
    real(dp), intent(out) :: r(3, 3), kick(3)
    real(dp) :: a, x, y, z
    a = omega*dt
    x = 1 - cos(a)
    y = sin(a)
    z = s*cos(.5_dp*a)
    r(1, :) = [1 - s*s*x, c*s*x, s*y]
    r(2, :) = [c*s*x, 1 - c*c*x, -c*y]
    r(3, :) = [-s*y, c*y, cos(a)]
    kick = dt*[-(c*c + s*z), c*(z - s), s*sin(.5_dp*a)]
  end subroutine

  subroutine sample_wind(q, components, c, s, per_cell, r, pop)
    type(velocity_rule), intent(inout) :: q
    real(dp), intent(in) :: components(:, :), c, s, r(3, 3)
    integer, intent(in) :: per_cell
    real(dp), intent(out) :: pop(:, :)
    real(dp) :: cdf(0:size(components, 2)), u(4), a, g, h, par, tan, vel(3)
    integer :: i, j, n
    n = size(components, 2)
    cdf(0) = 0
    do j = 1, n
      cdf(j) = cdf(j - 1) + components(1, j)
    end do
    cdf = cdf/cdf(n)
    do i = 1, size(pop, 2)
      call next_velocity(q, i, u)
      j = 1
      do while (u(1) >= cdf(j))
        j = j + 1
      end do
      a = max(2._dp**(-31), (u(1) - cdf(j - 1))/(cdf(j) - cdf(j - 1)))
      g = sqrt(-2*log(a))
      h = 2*pi*u(2)
      par = components(4, j) + sqrt(components(2, j))*g*cos(h)
      tan = sqrt(components(3, j))*g*sin(h)
      vel = [c*par - s*tan, s*par + c*tan, sqrt(-2*components(3, j)*log(u(3)))*cos(2*pi*u(4))]
      pop(1, i) = (i - .5_dp)/per_cell
      pop(2:4, i) = matmul(r, vel)
    end do
  end subroutine

  subroutine sample_surface(q, index, source, vel)
    type(velocity_rule), intent(inout) :: q
    integer, intent(in) :: index
    type(source_rule), intent(in) :: source
    real(dp), intent(out) :: vel(3)
    integer :: j
    real(dp) :: u(4), energy, r
    call next_velocity(q, index, u)
    if (allocated(source%cdf)) then
      j = 1
      do while (u(1) >= source%cdf(j))
        j = j + 1
      end do
      ! Flat phase density within the shell and Lambertian emission.
      energy = sqrt((1 - u(2))*source%edges(j)**2 + u(2)*source%edges(j + 1)**2)
      vel(1) = sqrt(2*energy*u(3))
      r = sqrt(2*energy*(1 - u(3)))
    else
      vel(1) = sqrt(-2*source%temperature*log(u(1)))
      r = sqrt(-2*source%temperature*log(u(2)))
    end if
    vel(2) = r*cos(2*pi*u(4))
    vel(3) = r*sin(2*pi*u(4))
  end subroutine

  ! Times of first departure, first return, absorption, truncation,
  ! followed by the two displacements over the first excursion.
  pure subroutine record_path(ev, x0, x1, lateral, t, dt, height, cells)
    real(dp), intent(inout) :: ev(6)
    real(dp), intent(in) :: x0, x1, lateral(2), t, dt, height
    integer, intent(in) :: cells
    real(dp) :: duration
    if (ev(1) < 0 .and. x1 >= height) ev(1) = t - dt + dt*(height - x0)/(x1 - x0)
    if (ev(1) >= 0 .and. ev(2) < 0) then
      duration = t - max(t - dt, ev(1))
      if (x1 < height) then
        ev(2) = t - dt + dt*(height - x0)/(x1 - x0)
        duration = ev(2) - (t - dt)
      end if
      ev(5:6) = ev(5:6) + lateral*duration
    end if
    if (x1 <= 0 .and. ev(1) >= 0) ev(3) = t - dt*x1/(x1 - x0)
    if (x1 >= cells) ev(4) = t
  end subroutine

  subroutine move(pop, number, r, kick, velocity, t, dt, grid, cells, nodes, counts, loss, height, events, ids)
    real(dp), intent(inout) :: pop(:, :), counts(0:)
    integer, intent(inout) :: number, loss
    real(dp), intent(in) :: r(3, 3), kick(3), velocity(3), t, dt, nodes(0:), height
    integer, intent(in) :: grid, cells
    real(dp), intent(inout), optional :: events(:, :)
    integer, intent(inout), optional :: ids(:)
    integer :: j, k, n
    real(dp) :: x, u(3), new, f
    n = 0
    do j = 1, number
      x = pop(1, j)
      k = int(x)
      f = nodes(k) + (x - k)*(nodes(k + 1) - nodes(k))
      u = matmul(r, pop(2:4, j)) + f*kick
      new = x + (dt*grid)*(u(1) + velocity(1))
      if (present(ids)) call record_path(events(:, ids(j)), x, new, u(2:3) + velocity(2:3), t, dt, height, cells)
      if (new <= 0) then
        loss = loss + 1
      else if (new < cells) then
        n = n + 1
        pop(1, n) = new
        pop(2:4, n) = u
        if (present(ids)) ids(n) = ids(j)
        k = int(new)
        f = new - k
        counts(k) = counts(k) + (1 - f)
        counts(k + 1) = counts(k + 1) + f
      end if
    end do
    number = n
  end subroutine

  subroutine inject(q,source,pop,number,ids,events,first,last,rate,surface,velocity,c,s,omega,t,dt,grid,cells,height, &
      counts, loss)
    type(velocity_rule), intent(inout) :: q
    type(source_rule), intent(in) :: source
    real(dp), intent(inout) :: pop(:, :), events(:, :), counts(0:)
    integer, intent(inout) :: ids(:), number, loss
    integer, intent(in) :: first, last, grid, cells
    real(dp), intent(in) :: rate, surface, velocity(3), c, s, omega, t, dt, height
    integer :: j, k
    real(dp) :: duration, vel(3), initial(3), mean(3), new, r(3, 3), kick(3), f
    do j = first, last
      duration = max(0._dp, t - (j - .5_dp)/rate)
      call sample_surface(q, j, source, vel)
      initial = vel - velocity
      call rotation(c, s, omega, duration, r, kick)
      mean = .5_dp*(initial + matmul(r, initial) + kick*surface) + velocity
      new = duration*grid*mean(1)
      call record_path(events(:, j), 0._dp, new, mean(2:3), t, duration, height, cells)
      if (new <= 0 .and. duration > 0) then
        loss = loss + 1
      else if (new < cells) then
        number = number + 1
        call rotation(c, s, omega, duration - .5_dp*dt, r, kick)
        pop(1, number) = new
        pop(2:4, number) = matmul(r, initial) + kick*surface
        ids(number) = j
        k = int(new)
        f = new - k
        counts(k) = counts(k) + (1 - f)
        counts(k + 1) = counts(k + 1) + f
      end if
    end do
  end subroutine
end module sheath_model_characteristics
