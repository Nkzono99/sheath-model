! SPDX-License-Identifier: MIT
!> Local branch criterion at a hypothetical neutral, zero-current valley (port of classify_branch).
!! A finite depth scan can miss roots; the test alone gives no global profile, stability or uniqueness.
module sheath_model_fixed_branch
  use sheath_model_constants, only: dp, pi
  use sheath_model_reservoir, only: reservoir_passing_density, reservoir_phase
  use sheath_model_fixed_orbits, only: fixed_orbits
  use sheath_model_fixed_results, only: fixed_branch_criterion
  use sheath_model_quadrature, only: brent_root, sort_unique
  implicit none
  private
  public :: classify_fixed_branch

contains

  subroutine classify_fixed_branch(model, ratio_tolerance, scan_points, criterion)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: ratio_tolerance
    integer, intent(in) :: scan_points
    type(fixed_branch_criterion), intent(out) :: criterion
    real(dp), allocatable :: f(:), depths(:), values(:)
    integer, allocatable :: nonzero(:), changes(:)
    real(dp) :: total, high, hi, lo, depth, barrier, differential, flux, wind_edge, photo_edge, density
    integer :: i, index, right
    logical :: ok

    total = model%source
    criterion%outcome = 'no_current'
    if (total == 0.0_dp) return
    if (balance(0.0_dp) <= 0.0_dp) return
    high = 1.0_dp
    do while (balance(high) > 0.0_dp .and. high < 1e12_dp)
      high = 2.0_dp*high
    end do
    criterion%outcome = 'unresolved'
    if (balance(high) > 0.0_dp) return
    call brent_root(balance, 0.0_dp, high, 2e-12_dp, hi, ok)
    if (.not. ok) return
    lo = 0.0_dp
    if (balance(0.0_dp) > total) then
      call brent_root(balance_minus_total, 0.0_dp, hi, 2e-12_dp, lo, ok)
      if (.not. ok) return
    end if

    f = sort_unique([(real(i, dp)/real(scan_points - 1, dp), i=0, scan_points - 1), &
        (10.0_dp**(-10.0_dp + 9.0_dp*real(i, dp)/24.0_dp), i=0, 24), &
        (1.0_dp - 10.0_dp**(-10.0_dp + 9.0_dp*real(i, dp)/24.0_dp), i=0, 24)])
    depths = lo + (hi - lo)*min(max(f, 1e-12_dp), 1.0_dp - 1e-12_dp)
    allocate (values(size(depths)))
    do i = 1, size(depths)
      values(i) = excess(depths(i))
    end do
    nonzero = pack([(i, i=1, size(values))], values /= 0.0_dp)
    allocate (changes(0))
    do i = 1, size(nonzero) - 1
      if (sign(1.0_dp, values(nonzero(i))) /= sign(1.0_dp, values(nonzero(i + 1)))) changes = [changes, nonzero(i)]
    end do
    if (size(changes) /= 1) then
      if (all(values < 0.0_dp)) criterion%outcome = 'no_minimum'
      return
    end if
    index = changes(1)
    if (values(index) < 0.0_dp) return
    do i = 1, size(nonzero)
      if (nonzero(i) == index) right = nonzero(i + 1)
    end do
    call brent_root(excess, depths(index), depths(right), 1e-14_dp, depth, ok)
    if (.not. ok) return
    density = evaluate(depth, barrier, differential, flux)
    wind_edge = reservoir_phase(model%electrons, model%speed, sqrt(depth))/model%density
    photo_edge = 2.0_dp*differential
    criterion%neutral_depth_v = depth
    criterion%emission_barrier_ev = barrier
    criterion%ratio = huge(1.0_dp)
    if (wind_edge /= 0.0_dp) criterion%ratio = photo_edge/wind_edge
    criterion%effective_emission_temperature_ev = huge(1.0_dp)
    if (differential /= 0.0_dp) criterion%effective_emission_temperature_ev = flux/differential
    if (abs(criterion%ratio - 1.0_dp) <= ratio_tolerance) then
      criterion%outcome = 'marginal'
    else if (criterion%ratio > 1.0_dp) then
      criterion%outcome = 'A'
    else
      criterion%outcome = 'B'
    end if
  contains
    real(dp) function balance(d)
      real(dp), intent(in) :: d
      balance = model%escape(d)
    end function balance

    real(dp) function balance_minus_total(d)
      real(dp), intent(in) :: d
      balance_minus_total = model%escape(d) - total
    end function balance_minus_total

    real(dp) function excess(d)
      real(dp), intent(in) :: d
      real(dp) :: b, g, fl
      excess = evaluate(d, b, g, fl)
    end function excess

    !> Neutrality excess at the valley; barrier, dGamma/dK there and the escaping flux (normalized).
    real(dp) function evaluate(d, b, g, fl) result(value)
      real(dp), intent(in) :: d
      real(dp), intent(out) :: b, g, fl
      logical :: found
      fl = balance(d)
      b = 0.0_dp
      g = 0.0_dp
      value = reservoir_passing_density(model%electrons, model%speed, d)/model%density - model%ions(-d)
      if (fl <= 0.0_dp) return
      fl = min(fl, total)
      if (.not. model%emission%binned) then
        b = model%emission%temperature*log(total/fl)
        value = value + fl*sqrt(pi/model%emission%temperature)
        g = fl/model%emission%temperature
      else
        call model%emission%barrier(fl, b, found)
        value = value + 2.0_dp*model%emission%speed_integral(b, 0.0_dp, huge(1.0_dp))
        g = model%emission%differential(b)
      end if
      fl = balance(d)
    end function evaluate
  end subroutine classify_fixed_branch

end module sheath_model_fixed_branch
