! SPDX-License-Identifier: MIT
!> Conservative transport in the frame of a newly connected absorbing boundary.
!! f(j,i) is the density in velocity bin j, averaged over spatial cell i.
module sheath_model_transport
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp
  implicit none
  private
  public :: streaming, accelerate, ion_stream

  ! Departure point and primitive weights at every face and velocity.
  type :: streaming
    integer, allocatable :: index(:, :)
    real(dp) :: background
    real(dp), allocatable :: net_inflow(:)
    real(dp), allocatable :: wind(:), emitted(:), dx(:), left(:), right(:)
    real(dp), allocatable :: base(:, :), linear(:, :), quadratic(:, :), exterior(:, :)
    real(dp), allocatable :: slope(:, :), curve(:, :), primitive(:, :), jump(:, :)
  contains
    procedure :: initialize
    procedure :: advance
  end type streaming

contains

  !> In 0 <= x <= 1 the reconstruction is
  !! f + slope*(2*x-1) + curve*(6*x*x-6*x+1).
  !! Keep its three Bernstein coefficients nonnegative at fixed mean.
  pure elemental subroutine limit_parabola(f, slope, curve)
    real(dp), intent(in) :: f
    real(dp), intent(inout) :: slope, curve
    real(dp) :: decrement, scale
    decrement = max(abs(slope) - curve, 2*curve)
    if (decrement > f) then
      scale = f/decrement
      slope = slope*scale
      curve = curve*scale
    end if
  end subroutine limit_parabola

  !> Split the three Bernstein ordinates between the two origins. Clip
  !! the wall part to the total and restore its mean by scaling either
  !! it or the complement. Both retain the positive outflow bound.
  pure elemental subroutine partition(f, slope, curve, g, gs, gc)
    real(dp), intent(in) :: f, slope, curve, g
    real(dp), intent(inout) :: gs, gc
    real(dp) :: l, m, r, mean, scale, rest
    ! An endpoint of the limited total can round slightly below zero.
    l = max(0.0_dp, min(f - slope + curve, g - gs + gc))
    m = max(0.0_dp, min(f - 2*curve, g - 2*gc))
    r = max(0.0_dp, min(f + slope + curve, g + gs + gc))
    mean = (l + m + r)/3
    scale = 1
    rest = 0
    if (mean > g) then
      scale = g/mean
    else if (mean < g) then
      scale = (f - g)/(f - mean)
      rest = 1 - scale
    end if
    gs = 0.5_dp*scale*(r - l) + rest*slope
    gc = 0.5_dp*scale*(mean - m) + rest*curve
  end subroutine partition

  subroutine initialize(self, z, velocity, dt, wind, emitted)
    class(streaming), intent(out) :: self
    real(dp), intent(in) :: z(:), velocity(:), dt, wind(:), emitted(:)
    real(dp) :: q, x, drift, sigma, bound, h
    integer :: n, m, i, j, k
    n = size(z) - 1
    m = size(velocity)
    allocate (self%index(m, n + 1), self%base(m, n + 1), self%linear(m, n + 1), &
        self%quadratic(m, n + 1), self%exterior(m, n + 1), self%primitive(m, n + 1), &
        self%slope(m, n), self%curve(m, n), self%jump(m, 2:n))
    self%dx = z(2:) - z(:n)
    self%wind = wind
    allocate (self%net_inflow(m), source=0.0_dp)
    self%emitted = emitted
    self%background = dt*dot_product(velocity, wind)
    self%left = [1.0_dp, self%dx(:n - 1)/self%dx(2:)]
    self%right = [self%dx(2:)/self%dx(:n - 1), 1.0_dp]
    self%primitive(:, n + 1) = 0.0_dp
    ! A shifted drifting wind produces a spurious flux if upwind diffusion
    ! is proportional to |v|. On a coarse grid this drives oscillations.
    ! The quadratic bound on |v| has integral(bound * wind') = 0.
    drift = dot_product(velocity, wind)/sum(wind)
    sigma = sqrt(dot_product((velocity - drift)**2, wind)/sum(wind))
    do i = 2, n
      ! Each endpoint of a nonnegative Bernstein parabola is at most
      ! three cell means. Limit both outflows including the swept volume.
      h = min(self%dx(i - 1), self%dx(i))
      do j = 1, m
        bound = abs(drift) + 0.5_dp*(sigma + (velocity(j) - drift)**2/sigma)
        self%jump(j, i) = 0.5_dp*max(0.0_dp, min(h/3, dt*bound) - dt*abs(velocity(j)))
      end do
    end do
    do j = 1, m
      k = 1
      do i = 1, n + 1
        x = z(i) - dt*velocity(j)
        do while (k < n)
          if (x < z(k + 1)) exit
          k = k + 1
        end do
        self%index(j, i) = k
        q = max(0.0_dp, min(1.0_dp, (x - z(k))/self%dx(k)))
        self%base(j, i) = self%dx(k)*q
        self%linear(j, i) = -self%base(j, i)*(1 - q)
        self%quadratic(j, i) = self%linear(j, i)*(2*q - 1)
        ! Only the entering half of either boundary distribution is prescribed.
        self%exterior(j, i) = min(x, 0.0_dp)
      end do
    end do
  end subroutine initialize

  !> Transport the total and optionally its wall-emitted contribution.
  subroutine advance(self, f, moved, transfer, wall, wall_moved, wall_transfer)
    class(streaming), intent(inout) :: self
    real(dp), intent(in) :: f(:, :)
    real(dp), intent(out) :: moved(:, :), transfer(:)
    real(dp), intent(in), optional :: wall(:, :)
    real(dp), intent(out), optional :: wall_moved(:, :), wall_transfer(:)
    call remap(self, f, moved, transfer, self%wind, self%background)
    if (present(wall)) then
      call remap(self, wall, wall_moved, wall_transfer, 0.0_dp*self%wind, 0.0_dp, f)
      wall_moved = min(moved, wall_moved)
    end if
  end subroutine advance

  !> Remap in space, including flights across multiple cells. Differencing
  !! the same primitive gives both new cell contents and face transfers.
  subroutine remap(self, f, moved, transfer, wind, background, total)
    class(streaming), intent(inout) :: self
    real(dp), intent(in) :: f(:, :), wind(:), background
    real(dp), intent(out) :: moved(:, :), transfer(:)
    real(dp), intent(in), optional :: total(:, :)
    real(dp) :: dl(size(f, 1)), dr(size(f, 1)), at(size(f, 1)), previous(size(f, 1))
    integer :: n, m, i, j, k
    n = size(f, 2)
    m = size(f, 1)
    do i = n, 1, -1
      dl = f(:, max(i - 1, 1)) - f(:, i)
      dr = f(:, min(i + 1, n)) - f(:, i)
      if (i == 1) then
        dl(:m/2) = -dr(:m/2)
        dl(m/2 + 1:) = self%emitted(m/2 + 1:) - f(m/2 + 1:, i)
      else if (i == n) then
        dr(:m/2) = wind(:m/2) - f(:m/2, i)
        dr(m/2 + 1:) = -dl(m/2 + 1:)
      end if
      ! Match the cell averages over the two unequal neighbours.
      dr = dr/(1 + self%right(i))
      dl = 0.5_dp*(dl/(1 + self%left(i)) + dr)/(1 + self%left(i) + self%right(i))
      dr = dr - (1 + 2*self%right(i))*dl
      if (present(total)) then
        ! Reuse the bounded ordinates of the preceding total remap.
        call partition(total(:, i), self%slope(:, i), self%curve(:, i), f(:, i), dr, dl)
      else
        call limit_parabola(f(:, i), dr, dl)
      end if
      self%curve(:, i) = dl
      self%slope(:, i) = dr
      ! Integrate the perturbation from the undisturbed end to avoid
      ! cancellation of the background over a long column.
      self%primitive(:, i) = self%primitive(:, i + 1) - self%dx(i)*(f(:, i) - wind)
    end do
    do i = 1, n + 1
      do j = 1, m
        k = self%index(j, i)
        at(j) = self%primitive(j, k) + self%base(j, i)*(f(j, k) - wind(j)) &
            + self%linear(j, i)*self%slope(j, k) + self%quadratic(j, i)*self%curve(j, k) &
            + self%exterior(j, i)*(self%emitted(j) - wind(j))
      end do
      ! Extra diffusion on the jump of the reconstructed polynomials.
      ! It vanishes at the two boundaries and on multi-cell flights.
      if (i > 1 .and. i <= n) then
        dl = f(:, i - 1) + self%slope(:, i - 1) + self%curve(:, i - 1)
        dr = f(:, i) - self%slope(:, i) + self%curve(:, i)
        at = at + self%jump(:, i)*(dr - dl)
      end if
      if (i > 1) moved(:, i - 1) = max(0.0_dp, wind + (at - previous)/self%dx(i - 1))
      transfer(i) = background + sum(self%primitive(:, i) - at)
      if (.not. present(total)) then
        ! Net entry at the ends in each velocity bin. The background
        ! cancels between the two ends and the last primitive is zero.
        if (i == 1) self%net_inflow = self%net_inflow + (self%primitive(:, 1) - at)
        if (i == n + 1) self%net_inflow = self%net_inflow + at
      end if
      previous = at
    end do
  end subroutine remap

  ! The parabolic correction is a difference of shared face terms.
  ! Limiting each term once keeps every transfer in [0, a(j)] and
  ! preserves their sum, hence the exact pre-cutoff electric impulse.
  pure subroutine fractional_transfer(a, q, part)
    real(dp), intent(in) :: a(:), q
    real(dp), intent(out) :: part(0:)
    real(dp) :: correction(size(a) - 1)
    integer :: j, m
    m = size(a)
    do j = 1, m - 1
      correction(j) = min(q*(1 - q)/6*((1 + q)*a(j) + (2 - q)*a(j + 1)), (1 - q)*a(j), q*a(j + 1))
    end do
    part(0) = 0.0_dp
    part(1:) = q*a
    part(2:) = part(2:) - correction
    part(1:m - 1) = part(1:m - 1) + correction
  end subroutine fractional_transfer

  pure subroutine shift_bins(a, part, k, tail)
    real(dp), intent(inout) :: a(:)
    real(dp), intent(in) :: part(0:)
    integer, intent(in) :: k
    real(dp), intent(out) :: tail
    integer :: m
    m = size(a)
    tail = sum(a(m - k + 1:m)) + part(m - k)
    a(k + 1:m) = a(1:m - k) - part(1:m - k) + part(:m - k - 1)
    a(1:k) = 0.0_dp
    a(m) = a(m) + tail
  end subroutine shift_bins

  !> Accelerate by a signed number of bins, retaining overflow in the
  !! end bins for charge conservation. Reject significant accumulated loss.
  subroutine accelerate(f, shift, overflow, wall)
    real(dp), intent(inout) :: f(:, :), overflow
    real(dp), intent(in) :: shift(:)
    real(dp), intent(inout), optional :: wall(:, :)
    real(dp) :: a(size(f, 1)), part(0:size(f, 1)), q, loss, tail
    real(dp) :: g(size(f, 1)), tagged(0:size(f, 1))
    integer :: m, i, k
    m = size(f, 1)
    loss = 0.0_dp
    do i = 1, size(f, 2)
      if (.not. ieee_is_finite(shift(i)) .or. abs(shift(i)) >= m) then
        overflow = huge(1.0_dp)
        return
      end if
      if (shift(i) < 0) then
        a(1:m) = f(m:1:-1, i)
      else
        a(1:m) = f(:, i)
      end if
      k = int(abs(shift(i)))
      q = abs(shift(i)) - k
      call fractional_transfer(a, q, part)
      if (present(wall)) then
        if (shift(i) < 0) then
          g = wall(m:1:-1, i)
        else
          g = wall(:, i)
        end if
        call fractional_transfer(g, q, tagged)
        ! Fit each origin into both the departing and remaining content.
        tagged(1:) = min(part(1:), max(part(1:) - (a - g), tagged(1:)))
        tagged(1:) = min(g, max(0.0_dp, tagged(1:)))
        call shift_bins(g, tagged, k, tail)
      end if
      call shift_bins(a, part, k, tail)
      loss = max(loss, tail)
      if (shift(i) < 0) then
        f(:, i) = max(a(m:1:-1), 0.0_dp)
        if (present(wall)) wall(:, i) = min(f(:, i), max(g(m:1:-1), 0.0_dp))
      else
        f(:, i) = max(a(1:m), 0.0_dp)
        if (present(wall)) wall(:, i) = min(f(:, i), max(g, 0.0_dp))
      end if
    end do
    overflow = overflow + loss
  end subroutine accelerate

  !> Supersonic inward flow. Both characteristics enter from the right.
  subroutine ion_flux(n, momentum, fraction, inlet, sound2, flux, stress, ok)
    real(dp), intent(in) :: n(:), momentum(:), fraction(:), inlet, sound2
    real(dp), intent(out) :: flux(:), stress(:)
    logical, intent(out) :: ok
    integer :: m
    real(dp) :: density(size(n))
    m = size(n)
    ok = all(n > 0) .and. all(momentum < -sqrt(sound2)*n)
    if (.not. ok) return
    density(:m - 1) = n(:m - 1) - fraction*(n(2:) - n(:m - 1))
    density(m) = n(m)
    flux(:m - 1) = momentum(:m - 1) - fraction*(momentum(2:) - momentum(:m - 1))
    flux(m) = momentum(m)
    ok = all(density > 0) .and. all(flux(:m) < -sqrt(sound2)*density)
    if (.not. ok) return
    stress(:m) = flux(:m)**2/density + sound2*density
    flux(m + 1) = -inlet
    stress(m + 1) = inlet**2 + sound2
  end subroutine ion_flux

  !> Two-stage time integration of isothermal ion mass and momentum.
  subroutine ion_stream(n, momentum, dx, dt, inlet, sound2, n1, flux, ok)
    real(dp), intent(in) :: n(:), dx(:), dt, inlet, sound2
    real(dp), intent(inout) :: momentum(:)
    real(dp), intent(out) :: n1(:), flux(:)
    logical, intent(out) :: ok
    real(dp) :: scale(size(n)), fraction(size(n) - 1), p(size(flux)), j1(size(flux)), p1(size(flux))
    integer :: m
    m = size(n)
    scale = dt/dx
    fraction = dx(:m - 1)/(dx(:m - 1) + dx(2:))
    call ion_flux(n, momentum, fraction, inlet, sound2, flux, p, ok)
    if (.not. ok) return
    ok = all(scale*(sqrt(sound2) - momentum/n) < 0.5_dp)
    if (.not. ok) return
    call ion_flux(n - scale*(flux(2:) - flux(:m)), momentum - scale*(p(2:) - p(:m)), &
        fraction, inlet, sound2, j1, p1, ok)
    if (.not. ok) return
    flux = 0.5_dp*(flux + j1)
    p = 0.5_dp*(p + p1)
    n1 = n - scale*(flux(2:) - flux(:m))
    momentum = momentum - scale*(p(2:) - p(:m))
    ok = all(n1 > 0) .and. all(momentum < -sqrt(sound2)*n1)
  end subroutine ion_stream

end module sheath_model_transport
