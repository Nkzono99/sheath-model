! SPDX-License-Identifier: MIT
!> Emitted electrons for the fixed-reservoir models, in units of the far ion density and the speed unit.
!! A binned source is reconstructed from the outward flux G above each edge: log G is the monotone cubic Hermite
!! interpolant of the edge values, and in the last nonzero bin G itself is cubic and falls to zero with zero slope.
!! Every bin keeps its flux and dGamma/dK is continuous below the last nonzero bin; it jumps at the lower edge of
!! that bin where the cubic needs a gentler slope to stay monotone. An exponential spectrum whose cumulative fluxes
!! lie on the edges from K = 0 is reproduced exactly below that bin.
!! The Zhao models use bins as they are. K is the normal energy at the emitting wall [eV]; with wall potential W
!! the far energy is E = K - W.
module sheath_model_fixed_emission
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, pi
  use sheath_model_emission, only: emission_source, emission_definition
  use sheath_model_quadrature, only: brent_root, gauss_legendre_unit
  implicit none
  private
  public :: fixed_emission, monotone_slopes

  type :: fixed_emission
    logical :: binned = .false.
    real(dp) :: temperature = 0.0_dp, total = 0.0_dp
    integer :: last = 0
    real(dp) :: final_slopes(2) = 0.0_dp
    real(dp) :: gx(8) = 0.0_dp, gw(8) = 0.0_dp
    real(dp), allocatable :: edges(:), tails(:), log_tails(:), log_slopes(:)
    integer, allocatable :: panels(:)
  contains
    procedure :: initialize => emission_initialize
    procedure :: differential => emission_differential
    procedure :: differential_with_slope => emission_differential_with_slope
    procedure :: energy_scale => emission_energy_scale
    procedure :: edge_speeds => emission_edge_speeds
    procedure :: phase => emission_phase
    procedure :: flux_above => emission_flux_above
    procedure :: barrier => emission_barrier
    procedure :: density => emission_density
    procedure :: speed_integral => emission_speed_integral
    procedure :: breaks => emission_breaks
  end type fixed_emission

contains

  !> Normalize a validated source by flux_unit = speed unit * ion density [m^-2 s^-1].
  subroutine emission_initialize(self, source, mass_kg, flux_unit)
    class(fixed_emission), intent(out) :: self
    type(emission_source), intent(in) :: source
    real(dp), intent(in) :: mass_kg, flux_unit
    real(dp), allocatable :: edges(:), fluxes(:)
    real(dp) :: outward, delta, slope, drop
    integer :: n, k
    call emission_definition(source, mass_kg, self%binned, outward, self%temperature, edges, fluxes)
    self%total = outward/flux_unit
    if (.not. self%binned) return
    call gauss_legendre_unit(8, self%gx, self%gw)
    n = size(fluxes)
    self%edges = edges
    allocate (self%tails(n + 1))
    self%tails(n + 1) = 0.0_dp
    do k = n, 1, -1
      self%tails(k) = self%tails(k + 1) + fluxes(k)/flux_unit
    end do
    self%total = self%tails(1)
    self%last = 0
    do k = 1, n
      if (self%tails(k) > 0.0_dp) self%last = k
    end do
    allocate (self%log_tails(n + 1))
    self%log_tails = log(max(self%tails, tiny(1.0_dp)))
    allocate (self%log_slopes(max(self%last, 1)))
    self%log_slopes = 0.0_dp
    if (self%last >= 2) then
      self%log_slopes = monotone_slopes(edges(:self%last), log(self%tails(:self%last)), edges(1) == 0.0_dp)
    end if
    if (self%last >= 1) then
      k = self%last
      delta = -self%tails(k)/(edges(k + 1) - edges(k))
      if (k >= 2) then
        slope = self%tails(k)*self%log_slopes(k)
      else if (edges(1) == 0.0_dp) then
        slope = delta
      else
        slope = 0.0_dp
      end if
      self%final_slopes = [min(max(slope, 3.0_dp*delta), 0.0_dp), 0.0_dp]
    end if
    allocate (self%panels(self%last))
    self%panels = 0
    do k = 1, self%last
      if (self%tails(k) <= 1e-15_dp*self%total) exit
      if (self%tails(k) - self%tails(k + 1) <= 1e-15_dp*self%total) cycle
      drop = 1.0_dp
      if (k < self%last) drop = self%log_tails(k) - self%log_tails(k + 1)
      self%panels(k) = min(max(ceiling(drop/2.0_dp), 1), 64)
    end do
  end subroutine emission_initialize

  !> Node slopes of the monotone (Fritsch-Carlson) cubic through nonincreasing y. Interior slopes are weighted
  !! harmonic means of the adjacent secants (zero beside a flat interval). The upper end uses the limited
  !! three-point estimate; the lower end too when lower_free, and is zero otherwise.
  pure function monotone_slopes(x, y, lower_free) result(slopes)
    real(dp), intent(in) :: x(:), y(:)
    logical, intent(in) :: lower_free
    real(dp) :: slopes(size(x))
    real(dp) :: widths(size(x) - 1), delta(size(x) - 1), w1, w2
    integer :: n, k
    n = size(x) - 1
    widths = x(2:) - x(:n)
    delta = (y(2:) - y(:n))/widths
    slopes = 0.0_dp
    do k = 2, n
      if (delta(k - 1) < 0.0_dp .and. delta(k) < 0.0_dp) then
        w1 = 2.0_dp*widths(k) + widths(k - 1)
        w2 = widths(k) + 2.0_dp*widths(k - 1)
        slopes(k) = (w1 + w2)/(w1/delta(k - 1) + w2/delta(k))
      end if
    end do
    if (n == 1) then
      if (lower_free) slopes(1) = delta(1)
      slopes(2) = delta(1)
      return
    end if
    if (lower_free) slopes(1) = end_slope(widths(1), widths(2), delta(1), delta(2))
    slopes(n + 1) = end_slope(widths(n), widths(n - 1), delta(n), delta(n - 1))
  contains
    pure real(dp) function end_slope(h0, h1, d0, d1) result(value)
      real(dp), intent(in) :: h0, h1, d0, d1
      value = ((2.0_dp*h0 + h1)*d0 - h0*d1)/(h0 + h1)
      if (signum(value) /= signum(d0)) then
        value = 0.0_dp
      else if (signum(d0) /= signum(d1) .and. abs(value) > 3.0_dp*abs(d0)) then
        value = 3.0_dp*d0
      end if
    end function end_slope

    pure real(dp) function signum(v)
      real(dp), intent(in) :: v
      signum = 0.0_dp
      if (v > 0.0_dp) signum = 1.0_dp
      if (v < 0.0_dp) signum = -1.0_dp
    end function signum
  end function monotone_slopes

  !> Speeds at the edge corresponding to the occupied range of
  !! wall-energy bins above the barrier. Energies a and b^2/2 are
  !! in units T, speeds in sqrt(eT/m_e).
  pure function emission_edge_speeds(self, temperature, a, b) result(speed)
    class(fixed_emission), intent(in) :: self
    real(dp), intent(in) :: temperature, a, b
    real(dp), allocatable :: speed(:), excess(:)
    if (self%binned) then
      excess = self%edges(:self%last + 1)/temperature - a
      speed = sqrt(b**2 + 2*pack(excess, excess > 0))
    else
      allocate (speed(0))
    end if
  end function emission_edge_speeds

  !> Energy scale in eV for choosing velocity panels. For bins use
  !! the flux-weighted mean of the bin centres, including empty gaps.
  pure real(dp) function emission_energy_scale(self) result(energy)
    class(fixed_emission), intent(in) :: self
    integer :: n
    energy = self%temperature
    if (.not. self%binned .or. self%total <= 0) return
    n = self%last
    energy = dot_product(0.5_dp*(self%edges(:n) + self%edges(2:n + 1)), &
        self%tails(:n) - self%tails(2:n + 1))/self%total
  end function

  !> Outward flux above K, its derivative and optional curvature for a binned source.
  pure subroutine evaluate(self, energy, value, slope, curvature)
    real(dp), optional, intent(out) :: curvature
    class(fixed_emission), intent(in) :: self
    real(dp), intent(in) :: energy
    real(dp), intent(out) :: value, slope
    integer :: lo, hi, mid
    if (present(curvature)) curvature = 0
    value = 0.0_dp
    slope = 0.0_dp
    if (energy < self%edges(1)) then
      value = self%tails(1)
      return
    end if
    if (self%last < 1) return
    if (energy >= self%edges(self%last + 1)) return
    lo = 1
    hi = self%last + 1
    do while (hi - lo > 1)
      mid = (lo + hi)/2
      if (energy >= self%edges(mid)) then
        lo = mid
      else
        hi = mid
      end if
    end do
    call evaluate_bin(self, lo, energy, self%edges(lo + 1) - self%edges(lo), value, slope, curvature)
  end subroutine evaluate

  !> Evaluate the Hermite reconstruction within a bin whose index is already known.
  pure subroutine evaluate_bin(self, k, energy, h, value, slope, curvature)
    real(dp), optional, intent(out) :: curvature
    class(fixed_emission), intent(in) :: self
    integer, intent(in) :: k
    real(dp), intent(in) :: energy, h
    real(dp), intent(out) :: value, slope
    real(dp) :: t, h00, h10, h01, h11, d00, d10, d01, d11, a, b, ma, mb, gradient
    t = (energy - self%edges(k))/h
    h00 = 2.0_dp*t**3 - 3.0_dp*t**2 + 1.0_dp
    h10 = t**3 - 2.0_dp*t**2 + t
    h01 = -2.0_dp*t**3 + 3.0_dp*t**2
    h11 = t**3 - t**2
    d00 = (6.0_dp*t**2 - 6.0_dp*t)/h
    d10 = 3.0_dp*t**2 - 4.0_dp*t + 1.0_dp
    d01 = (-6.0_dp*t**2 + 6.0_dp*t)/h
    d11 = 3.0_dp*t**2 - 2.0_dp*t
    if (k < self%last) then
      a = self%log_tails(k)
      b = self%log_tails(k + 1)
      ma = self%log_slopes(k)
      mb = self%log_slopes(k + 1)
      value = exp(h00*a + h10*h*ma + h01*b + h11*h*mb)
      gradient = d00*a + d10*ma + d01*b + d11*mb
      slope = value*gradient
    else
      a = self%tails(k)
      b = 0
      ma = self%final_slopes(1)
      mb = self%final_slopes(2)
      value = h00*a + h10*h*ma + h11*h*mb
      slope = d00*a + d10*ma + d11*mb
    end if
    if (present(curvature)) then
      ! Hermite polynomial for log G, or for G in the last occupied bin.
      curvature = ((12*t - 6)*(a - b)/h + (6*t - 4)*ma + (6*t - 2)*mb)/h
      if (k < self%last) curvature = value*(gradient**2 + curvature)
    end if
  end subroutine evaluate_bin

  !> Normalized dGamma/dK at the wall normal energy K.
  pure real(dp) function emission_differential(self, energy) result(value)
    class(fixed_emission), intent(in) :: self
    real(dp), intent(in) :: energy
    call self%differential_with_slope(energy, value)
  end function emission_differential

  !> Evaluate the differential flux and optionally its energy derivative
  !! per eV^2 in a single bin search. At breakpoints use the bin on the
  !! right. Moving quadrature boundaries account for jumps separately.
  pure subroutine emission_differential_with_slope(self, energy, value, derivative)
    class(fixed_emission), intent(in) :: self
    real(dp), intent(in) :: energy
    real(dp), intent(out) :: value
    real(dp), intent(out), optional :: derivative
    real(dp) :: g, slope, curvature
    if (.not. self%binned) then
      value = 0
      if (energy >= 0) value = self%total/self%temperature*exp(-energy/self%temperature)
      if (present(derivative)) derivative = -value/self%temperature
      return
    end if
    if (present(derivative)) then
      call evaluate(self, energy, g, slope, curvature)
      derivative = merge(-curvature, 0._dp, slope <= 0)
    else
      call evaluate(self, energy, g, slope)
    end if
    value = max(-slope, 0._dp)
  end subroutine emission_differential_with_slope

  !> Phase-space density per ion density at the wall normal energy K (zero below K = 0).
  pure real(dp) function emission_phase(self, energy) result(value)
    class(fixed_emission), intent(in) :: self
    real(dp), intent(in) :: energy
    value = 2.0_dp*emission_differential(self, energy)
  end function emission_phase

  !> Normalized outward flux with wall normal energy above K.
  pure real(dp) function emission_flux_above(self, energy) result(value)
    class(fixed_emission), intent(in) :: self
    real(dp), intent(in) :: energy
    real(dp) :: slope
    if (.not. self%binned) then
      value = self%total*exp(-max(energy, 0.0_dp)/self%temperature)
      return
    end if
    call evaluate(self, energy, value, slope)
  end function emission_flux_above

  !> Smallest wall normal energy above which the normalized outward flux is at most flux > 0.
  subroutine emission_barrier(self, flux, barrier, ok)
    class(fixed_emission), intent(in) :: self
    real(dp), intent(in) :: flux
    real(dp), intent(out) :: barrier
    logical, intent(out) :: ok
    integer :: k
    barrier = 0.0_dp
    ok = flux > 0.0_dp .and. ieee_is_finite(flux)
    if (.not. ok .or. flux >= self%total) return
    if (.not. self%binned) then
      barrier = self%temperature*log(self%total/flux)
      return
    end if
    do k = 1, size(self%edges) - 1
      if (self%tails(k + 1) <= flux) exit
    end do
    if (self%tails(k) <= flux) then
      barrier = self%edges(k)
      return
    end if
    call brent_root(gap, self%edges(k), self%edges(k + 1), 1e-15_dp, barrier, ok)
  contains
    real(dp) function gap(energy)
      real(dp), intent(in) :: energy
      gap = emission_flux_above(self, energy) - flux
    end function gap
  end subroutine emission_barrier

  !> Integral over w in [low, high] of dGamma/dK(w*w + shift), normalized. Each bin is split into subpanels of at
  !! most two e-folds of the outward flux, with eight-point Gauss-Legendre in w on each. Bins carrying less than
  !! 1e-15 of the total flux are skipped.
  pure real(dp) function emission_speed_integral(self, shift, low, high) result(value)
    class(fixed_emission), intent(in) :: self
    real(dp), intent(in) :: shift, low, high
    real(dp) :: a, b, width, w, lo_k, hi_k, k_low, k_high, h, energy, tail, slope
    integer :: k, j, i, count, first, lo, hi, mid
    value = 0.0_dp
    if (.not. high > low .or. self%last < 1) return
    ! Only bins between the end energies contribute; above the last nonnegligible bin the tail is skipped.
    k_low = low*low + shift
    k_high = high*high + shift
    first = 1
    if (k_low > self%edges(1)) then
      lo = 1
      hi = self%last + 1
      do while (hi - lo > 1)
        mid = (lo + hi)/2
        if (k_low >= self%edges(mid)) then
          lo = mid
        else
          hi = mid
        end if
      end do
      first = lo
    end if
    do k = first, self%last
      if (self%edges(k) >= k_high) exit
      count = self%panels(k)
      if (count == 0) cycle
      h = self%edges(k + 1) - self%edges(k)
      do i = 1, count
        lo_k = self%edges(k) + h*real(i - 1, dp)/real(count, dp)
        hi_k = self%edges(k) + h*real(i, dp)/real(count, dp)
        a = max(low, sqrt(max(lo_k - shift, 0.0_dp)))
        b = min(high, sqrt(max(hi_k - shift, 0.0_dp)))
        width = b - a
        if (width <= 0.0_dp) cycle
        do j = 1, 8
          w = a + width*self%gx(j)
          energy = w*w + shift
          if (energy >= self%edges(k) .and. energy < self%edges(k + 1)) then
            call evaluate_bin(self, k, energy, h, tail, slope)
          else
            ! Roundoff in the speed-to-energy conversion can put a node across a bin edge.
            call evaluate(self, energy, tail, slope)
          end if
          value = value + self%gw(j)*width*max(-slope, 0.0_dp)
        end do
      end do
    end do
  end function emission_speed_integral

  !> One-direction density per ion density at local potential phi [V] of emitted electrons with far energy in
  !! [low, high] [eV], for wall potential wall [V]. Use +-huge for open ends.
  pure real(dp) function emission_density(self, wall, phi, low, high) result(value)
    class(fixed_emission), intent(in) :: self
    real(dp), intent(in) :: wall, phi, low, high
    real(dp) :: a, b, t
    value = 0.0_dp
    a = max(low, -phi, -wall)
    b = high
    if (.not. b > a) return
    if (.not. self%binned) then
      t = self%temperature
      value = 2.0_dp*self%total/t*sqrt(pi*t)/2.0_dp*(tail(a) - tail(b))
      return
    end if
    value = 2.0_dp*emission_speed_integral(self, wall - phi, sqrt(max(a + phi, 0.0_dp)), &
        max(sqrt(max(min(b, huge(1.0_dp)/4.0_dp) + phi, 0.0_dp)), sqrt(max(a + phi, 0.0_dp))))
  contains
    pure real(dp) function tail(e)
      real(dp), intent(in) :: e
      tail = 0.0_dp
      if (e >= huge(1.0_dp)/4.0_dp) return
      tail = exp(-(wall + e)/t)*erfc_scaled(sqrt(max(e + phi, 0.0_dp)/t))
    end function tail
  end function emission_density

  !> Far energies of bin edges strictly inside (low, high); empty for a Maxwellian.
  pure function emission_breaks(self, wall, low, high) result(energies)
    class(fixed_emission), intent(in) :: self
    real(dp), intent(in) :: wall, low, high
    real(dp), allocatable :: energies(:)
    if (.not. self%binned) then
      allocate (energies(0))
      return
    end if
    energies = pack(self%edges - wall, self%edges - wall > low .and. self%edges - wall < high)
  end function emission_breaks

end module sheath_model_fixed_emission
