! SPDX-License-Identifier: MIT
!> Necessary tests at the upstream end or a minimum of a collisionless plane.
module sheath_model_steady
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, pi, qe
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_reservoir, only: reservoir_electrons, fixed_reservoir_input, validate_fixed_reservoir, &
      reservoir_speed_unit, reservoir_inward_flux, reservoir_phase, kinetic_wind_input, validate_kinetic_wind, &
      maxwellian_electrons
  use sheath_model_fixed_emission, only: fixed_emission
  use sheath_model_quadrature, only: gauss_legendre_unit
  implicit none
  private
  public :: inflow_balance, steady_inflow_balance, steady_density_lower_bound
  public :: steady_outflow, steady_outflow_above, source_threshold
  public :: valley_density_upper_bound
  public :: ion_reflection_bound, steady_ion_reflection_bound

  !> Outward number fluxes at infinity above a far normal energy threshold.
  !! Excess is reflected + emitted - required by the prescribed full wind.
  type :: steady_outflow
    real(dp) :: wind_flux_m2_s, reflected_flux_m2_s, emitted_flux_m2_s, excess_m2_s
  end type steady_outflow

  !> Necessary bounds on n_e, n_i and n_e - n_i at infinity [m^-3].
  type :: ion_reflection_bound
    real(dp) :: incoming_ion_m3, reflected_ion_upper_m3, electron_lower_m3, excess_lower_m3
  end type ion_reflection_bound

  !> Densities for prescribed incidence only. Positive current is outward.
  !! Inflow slope is the derivative at u=0 of the incident distribution per
  !! unit u, where u is the inward speed divided by sqrt(2e/m_e).
  type :: inflow_balance
    real(dp) :: incoming_density_m3, reflected_density_m3, emitted_density_m3
    real(dp) :: electron_excess_m3, current_a_m2, inflow_slope_m3_ev
  end type inflow_balance

contains

  ! The same lower energy limit is used for native and caller-supplied spectra.
  pure real(dp) function source_threshold(wall, minimum, threshold)
    real(dp), intent(in) :: wall, minimum, threshold
    source_threshold = wall + max(-minimum, threshold)
  end function

  !> Necessary condition for a collisionless stationary plane with no
  !! exterior sources. Include both the wall and the 0 V far end in the
  !! minimum. A nonzero excess at any threshold rules out this boundary
  !! condition. This test does not solve Poisson's equation.
  subroutine steady_outflow_above(input, wall_potential_v, minimum_potential_v, threshold_ev, result, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    real(dp), intent(in) :: wall_potential_v, minimum_potential_v, threshold_ev
    type(steady_outflow), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(reservoir_electrons), allocatable :: outward(:)
    type(fixed_emission) :: emission
    real(dp) :: unit, barrier, flux_unit
    call validate_fixed_reservoir(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a global minimum including both ends and a nonnegative energy threshold.'
    if (.not. all(ieee_is_finite([wall_potential_v, minimum_potential_v, threshold_ev]))) return
    if (minimum_potential_v > min(0.0_dp, wall_potential_v) .or. threshold_ev < 0) return
    barrier = -minimum_potential_v
    unit = reservoir_speed_unit(input%electron_mass_kg)
    outward = input%electrons
    outward%drift_mps = -outward%drift_mps
    result%wind_flux_m2_s = reservoir_inward_flux(outward, unit, threshold_ev)
    result%reflected_flux_m2_s = 0
    if (threshold_ev < barrier) then
      result%reflected_flux_m2_s = max(0.0_dp, reservoir_inward_flux(input%electrons, unit, threshold_ev) &
          - reservoir_inward_flux(input%electrons, unit, barrier))
    end if
    flux_unit = unit*input%ion_density_m3
    call emission%initialize(input%emission, input%electron_mass_kg, flux_unit)
    result%emitted_flux_m2_s = flux_unit*emission%flux_above(source_threshold(wall_potential_v, minimum_potential_v, threshold_ev))
    result%excess_m2_s = result%reflected_flux_m2_s + result%emitted_flux_m2_s - result%wind_flux_m2_s
    status = SHEATH_OK
    message = ''
  end subroutine steady_outflow_above

  !> With an absorbing wall and transmitting ions, the incident half of
  !! the distant distribution determines all reflected electrons. Floating
  !! equilibrium needs zero current and zero density excess. For a negative
  !! far tail the leading change in n_e is slope/2 * |phi| log(1 V / |phi|).
  !! A positive slope rules out a monotone approach to zero from below with
  !! vanishing field and regular ions. Passing the tests does not prove existence.
  subroutine steady_inflow_balance(input, wall_potential_v, minimum_potential_v, result, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    real(dp), intent(in) :: wall_potential_v, minimum_potential_v
    type(inflow_balance), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(fixed_emission) :: emission
    real(dp) :: unit, depth, n
    call validate_fixed_reservoir(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a finite global minimum including both ends.'
    if (.not. all(ieee_is_finite([wall_potential_v, minimum_potential_v]))) return
    if (minimum_potential_v > min(0.0_dp, wall_potential_v)) return
    unit = reservoir_speed_unit(input%electron_mass_kg)
    depth = -minimum_potential_v
    n = input%ion_density_m3
    call emission%initialize(input%emission, input%electron_mass_kg, n*unit)
    call incoming_moments(input%electrons, unit, depth, result%incoming_density_m3, &
        result%reflected_density_m3, result%inflow_slope_m3_ev)
    result%emitted_density_m3 = n*emission%density(wall_potential_v, 0.0_dp, depth, huge(1.0_dp))
    result%electron_excess_m3 = result%incoming_density_m3 + result%reflected_density_m3 + result%emitted_density_m3 - n
    result%current_a_m2 = qe*(reservoir_inward_flux(input%electrons, unit, depth) - &
        n*unit*emission%flux_above(wall_potential_v + depth) - n*input%ion_entry_speed_mps)
    status = SHEATH_OK
    message = ''
  end subroutine steady_inflow_balance

  !> Lower bound on far electron density [m^-3] for any floating stationary
  !! collisionless plane with prescribed incidence and transmitting ions.
  !! A bound above the ion density excludes neutrality at every wall voltage
  !! and minimum. The converse does not prove existence. For a binned source
  !! the bound only needs the bin totals. Doubling the number of intervals
  !! refines the coverage of sqrt(-minimum), including the semi-infinite tail.
  subroutine steady_density_lower_bound(input, density_m3, status, message, panels)
    type(fixed_reservoir_input), intent(in) :: input
    real(dp), intent(out) :: density_m3
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer, intent(in), optional :: panels
    type(fixed_emission) :: source
    real(dp) :: unit, speed
    call validate_fixed_reservoir(input, status, message)
    if (status /= SHEATH_OK) return
    unit = reservoir_speed_unit(input%electron_mass_kg)
    speed = input%ion_entry_speed_mps
    call source%initialize(input%emission, input%electron_mass_kg, input%ion_density_m3*unit)
    call density_bound(input%electrons, source, unit, input%ion_density_m3, speed, speed, &
        density_m3, status, message, panels)
  end subroutine steady_density_lower_bound

  !> Test a stationary absorbing plane with a floating wall. Prescribe
  !! only the incident halves of the kinetic wind. A singly charged ion
  !! reflects if its normal energy is below the global maximum. Require
  !! potential <= potential_ceiling_v everywhere, including wall and 0 V
  !! far end. No exterior sources, ion emission or singular population at
  !! infinity. Positive excess_lower_m3 excludes all such profiles. The
  !! converse does not establish existence. Use panels as for transmitting
  !! ions. Allow for roundoff near equality.
  subroutine steady_ion_reflection_bound(input, potential_ceiling_v, result, status, message, panels)
    type(kinetic_wind_input), intent(in) :: input
    real(dp), intent(in) :: potential_ceiling_v
    type(ion_reflection_bound), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer, intent(in), optional :: panels
    type(fixed_emission) :: source
    type(reservoir_electrons) :: ion(1)
    real(dp) :: n, speed, unit, vi, lower, upper, slope
    call validate_kinetic_wind(input, n, speed, status, message)
    if (status /= SHEATH_OK) return
    if (.not. ieee_is_finite(potential_ceiling_v) .or. potential_ceiling_v < 0) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'Require a finite nonnegative potential ceiling.'
      return
    end if
    unit = reservoir_speed_unit(input%electron_mass_kg)
    call source%initialize(input%emission, input%electron_mass_kg, n*unit)
    ! Same reduced Gaussian, evaluated in the ion velocity unit.
    ion(1) = maxwellian_electrons(n, input%ion_temperature_ev, speed)
    vi = sqrt(2*qe/input%ion_mass_kg)
    call incoming_moments(ion, vi, potential_ceiling_v, result%incoming_ion_m3, result%reflected_ion_upper_m3, slope)
    lower = reservoir_inward_flux(ion, vi, potential_ceiling_v)/n
    upper = reservoir_inward_flux(ion, vi, 0.0_dp)/n
    call density_bound(input%electrons, source, unit, n, lower, upper, result%electron_lower_m3, status, message, panels)
    if (status /= SHEATH_OK) return
    result%excess_lower_m3 = result%electron_lower_m3 - result%incoming_ion_m3 - result%reflected_ion_upper_m3
  end subroutine steady_ion_reflection_bound

  ! For b in [lo,hi], J_e(hi)-J_i,max <= G(A) <= J_e(lo)-J_i,min.
  ! Continue until even the minimum ion flux exceeds J_e(hi).
  subroutine density_bound(electrons, source, unit, n, ion_min_mps, ion_max_mps, density_m3, status, message, panels)
    type(reservoir_electrons), intent(in) :: electrons(:)
    type(fixed_emission), intent(in) :: source
    real(dp), intent(in) :: unit, n, ion_min_mps, ion_max_mps
    real(dp), intent(out) :: density_m3
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer, intent(in), optional :: panels
    real(dp) :: scale, min_ions, max_ions, incident, margin, j_left, j_right, lo, hi, tail
    real(dp) :: incoming, reflected, slope, escape, photo, floor, flux, t
    integer :: count, k, j, start
    status = SHEATH_OK
    message = ''
    count = 512
    if (present(panels)) count = panels
    if (count < 1) then
      message = 'Require a positive panel count.'
      status = SHEATH_INVALID_ARGUMENT
      return
    end if
    scale = sqrt(electrons(maxloc(electrons%density_m3, dim=1))%temperature_ev)
    min_ions = ion_min_mps/unit
    max_ions = ion_max_mps/unit
    incident = reservoir_inward_flux(electrons, unit, 0.0_dp)/(n*unit)
    margin = 64*epsilon(1.0_dp)*(incident + max_ions + source%total)
    if (incident < min_ions - margin) then
      message = 'Inward electron flux cannot balance the ions.'
      status = SHEATH_NO_PHYSICAL_SOLUTION
      return
    end if
    density_m3 = huge(1.0_dp)
    lo = 0
    j_left = incident - min_ions
    do k = 1, count
      tail = 0
      if (k < count) then
        hi = scale*k/(count - k)
        tail = reservoir_inward_flux(electrons, unit, hi*hi)/(n*unit)
      end if
      j_right = tail - max_ions
      if (j_right <= source%total + margin) then
        call incoming_moments(electrons, unit, lo*lo, incoming, reflected, slope)
        photo = 0
        escape = max(j_right - margin, 0.0_dp)
        if (escape > 0) then
          if (.not. source%binned) then
            t = source%temperature
            photo = escape*sqrt(pi/t)*erfc_scaled(hi/sqrt(t))
          else
            ! A = W + b^2. Each edge with a larger tail than required at
            ! lo lies below A throughout this interval.
            floor = 0
            start = 1
            do j = 1, source%last
              if (source%tails(j) <= j_left + margin) exit
              floor = source%edges(j)
              start = j
            end do
            ! At least the fastest 'escape' electrons get through. Bound
            ! their far speed from above by the top of each energy bin.
            do j = start, source%last
              flux = min(escape, source%tails(j)) - min(escape, source%tails(j + 1))
              photo = photo + flux/sqrt(source%edges(j + 1) - floor + hi*hi)
            end do
          end if
        end if
        density_m3 = min(density_m3, incoming + reflected + n*photo)
      end if
      if (tail < min_ions - margin .or. k == count) exit
      lo = hi
      j_left = tail - min_ions
    end do
  end subroutine density_bound

  !> Upper bound [m^-3] on electron density at a minimum which is also
  !! the lowest point between itself and the absorbing floating wall.
  !! minimum_drop_v bounds wall minus minimum from below. Assume steady
  !! collisionless planar transport in this layer and transmitted ions.
  !! Incoming trajectories come from the wind or crossed the same barrier
  !! earlier, with conserved reduced phase density. At a smooth minimum
  !! Poisson requires n_e >= n_i. Compare to the LOCAL ion density.
  subroutine valley_density_upper_bound(input, minimum_drop_v, density_m3, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    real(dp), intent(in) :: minimum_drop_v
    real(dp), intent(out) :: density_m3
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(fixed_emission) :: source
    real(dp) :: unit, n, peak, wind_peak, outward, flux
    integer :: i
    call validate_fixed_reservoir(input, status, message)
    if (status /= SHEATH_OK) return
    if (.not. ieee_is_finite(minimum_drop_v) .or. minimum_drop_v < 0) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'Require a finite nonnegative drop from the wall.'
      return
    end if
    unit = reservoir_speed_unit(input%electron_mass_kg)
    n = input%ion_density_m3
    call source%initialize(input%emission, input%electron_mass_kg, n*unit)
    call emission_envelope(source, minimum_drop_v, peak, outward)
    wind_peak = 0
    do i = lbound(input%electrons, 1), ubound(input%electrons, 1)
      associate (c => input%electrons(i))
        wind_peak = wind_peak + reservoir_phase([c], unit, c%drift_mps/unit)/n
      end associate
    end do
    ! With f <= C the smallest flux for given N is N**2/(2*C).
    flux = input%ion_entry_speed_mps/unit + source%flux_above(minimum_drop_v)
    density_m3 = n*(outward + sqrt(2*max(peak, wind_peak)*flux))
  end subroutine valley_density_upper_bound

  !> Integrate a nonincreasing upper envelope of outgoing phase density
  !! for any loss >= drop. The cumulative flux (or its log) on each bin
  !! is cubic. Use the Bernstein coefficients of its negative derivative.
  pure subroutine emission_envelope(source, drop, peak, density)
    type(fixed_emission), intent(in) :: source
    real(dp), intent(in) :: drop
    real(dp), intent(out) :: peak, density
    real(dp) :: flux, width, a, b, middle, upper, lower
    integer :: k
    flux = source%flux_above(drop)
    if (.not. source%binned) then
      peak = 2*flux/source%temperature
      density = flux*sqrt(pi/source%temperature)
      return
    end if
    peak = 0
    density = 0
    do k = source%last, 1, -1
      if (source%edges(k + 1) <= drop) exit
      width = source%edges(k + 1) - source%edges(k)
      if (k == source%last) then
        a = -source%final_slopes(1)
        middle = 3*source%tails(k)/width - a
        peak = max(peak, 2*a, 2*middle)
      else
        a = -source%log_slopes(k)
        b = -source%log_slopes(k + 1)
        middle = 3*(source%log_tails(k) - source%log_tails(k + 1))/width - a - b
        peak = max(peak, 2*source%tails(k)*max(a, b, middle))
      end if
      upper = sqrt(source%edges(k + 1) - drop)
      lower = sqrt(max(0.0_dp, source%edges(k) - drop))
      ! Cover the gap below a nonzero first edge, too.
      if (k == 1) lower = 0
      density = density + peak*(upper - lower)
    end do
    density = min(density, sqrt(2*peak*flux))
  end subroutine emission_envelope

  pure subroutine incoming_moments(electrons, unit, depth, incoming, reflected, slope)
    type(reservoir_electrons), intent(in) :: electrons(:)
    real(dp), intent(in) :: unit, depth
    real(dp), intent(out) :: incoming, reflected, slope
    real(dp) :: thermal, peak, drift, cutoff, mid, fraction
    integer :: i
    incoming = 0
    reflected = 0
    slope = 0
    do i = 1, size(electrons)
      associate (c => electrons(i))
        thermal = sqrt(c%temperature_ev)
        drift = c%drift_mps/unit/thermal
        cutoff = sqrt(depth)/thermal
        peak = reservoir_phase([c], unit, 0.0_dp)
        slope = slope + 2*drift*peak/thermal
        incoming = incoming + 0.5_dp*c%density_m3*erfc(-drift)
        if (c%kappa /= 0) then
          fraction = kappa_integral(c%kappa, cutoff)*peak*thermal/c%density_m3
        else if (cutoff < 1.e-5_dp) then
          mid = 0.5_dp*cutoff - drift
          fraction = cutoff*exp(-mid*mid)/sqrt(pi)*(1 + (2*mid*mid - 1)*cutoff**2/12)
        else if (drift < 0) then
          fraction = 0.5_dp*(erfc(-drift) - erfc(cutoff - drift))
        else if (drift > cutoff) then
          fraction = 0.5_dp*(erfc(drift - cutoff) - erfc(drift))
        else
          fraction = 0.5_dp*(erf(cutoff - drift) + erf(drift))
        end if
        reflected = reflected + c%density_m3*fraction
      end associate
    end do
  end subroutine incoming_moments

  !> Integral of the unit peak kappa shape in u/sqrt(T). Substitute sinh(x).
  !! For kappa >= 1 the transformed tail is bounded by 2 exp(-x).
  pure real(dp) function kappa_integral(kappa, cutoff) result(value)
    real(dp), intent(in) :: kappa, cutoff
    real(dp) :: nodes(20), weights(20), top, h, x, y, scale
    integer :: count, i, j
    call gauss_legendre_unit(size(nodes), nodes, weights)
    top = min(40.0_dp, asinh(cutoff))
    count = max(1, ceiling(top))
    h = top/count
    value = 0
    do i = 1, count
      do j = 1, size(nodes)
        x = h*(i - 1 + nodes(j))
        y = 1 + sinh(x)**2/kappa
        scale = sinh(x)**2
        if (y > 1) scale = scale*(log(y)/(y - 1))
        value = value + weights(j)*h*cosh(x)*exp(-scale)
      end do
    end do
  end function kappa_integral
end module sheath_model_steady
