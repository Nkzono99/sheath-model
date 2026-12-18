! SPDX-License-Identifier: MIT
!> Upstream-connected ion fluid root with constant pressure coefficient (Sana & Mishra 2026, Eq. 17)
!! and general polytropic ion fluid closure p_i / p_i0 = (n_i / n_0)**gamma (gamma >= 1) for the
!! field-line advection inner layer and finite-Debye fan.
module sheath_model_ions
  use sheath_model_constants, only: dp
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  implicit none
  private
  public :: ion_density_ratio, ion_critical_potential
  public :: polytropic_ion_density_ratio, polytropic_ion_action
  public :: polytropic_ion_interval_mean, polytropic_ion_edge_correction
  public :: polytropic_ion_response

  ! 8-point Gauss-Legendre nodes and weights on [0, 1] for cancellation-free enthalpy integrals.
  real(dp), parameter :: gl8_x(8) = [ &
      0.01985507175123188416_dp, 0.10166676129318663020_dp, &
      0.23723379504183550709_dp, 0.40828267875217509753_dp, &
      0.59171732124782490247_dp, 0.76276620495816449291_dp, &
      0.89833323870681336980_dp, 0.98014492824876811584_dp]
  real(dp), parameter :: gl8_w(8) = [ &
      0.05061426814518812958_dp, 0.11119051722668723527_dp, &
      0.15685332293894364367_dp, 0.18134189168918099148_dp, &
      0.18134189168918099148_dp, 0.15685332293894364367_dp, &
      0.11119051722668723527_dp, 0.05061426814518812958_dp]

contains

  !> Critical positive potential [V]; energies [eV] are m_i*u_0^2/(2e) and pressure_factor*T_i.
  !! NaN for invalid inputs or an upstream speed at/below the ion thermal sound speed.
  pure real(dp) function ion_critical_potential(entry_energy_ev, pressure_energy_ev) result(value)
    real(dp), intent(in) :: entry_energy_ev, pressure_energy_ev
    real(dp) :: gap, difference
    integer :: n
    ! Some Fortran runtimes raise IEEE_INVALID when constructing a quiet
    ! NaN. Do so only when the ion branch really is undefined.
    if (.not. all(ieee_is_finite([entry_energy_ev, pressure_energy_ev]))) then
      value = ieee_value(0.0_dp, ieee_quiet_nan)
      return
    end if
    if (pressure_energy_ev < 0.0_dp .or. entry_energy_ev <= 0.5_dp*pressure_energy_ev) then
      value = ieee_value(0.0_dp, ieee_quiet_nan)
      return
    end if
    value = entry_energy_ev
    if (pressure_energy_ev == 0.0_dp) return
    gap = (2.0_dp*entry_energy_ev - pressure_energy_ev)/pressure_energy_ev
    if (gap < 1e-3_dp) then
      difference = 0.0_dp
      do n = 2, 8
        difference = difference + (-1.0_dp)**n*gap**n/real(n, dp)
      end do
    else
      difference = gap - log(1.0_dp + gap)
    end if
    value = 0.5_dp*pressure_energy_ev*difference
  end function ion_critical_potential

  !> n_i/n_i,infinity on the supersonic root continuous from density ratio one at phi=0.
  !! NaN above the sonic turning potential, or at the divergent cold-ion endpoint.
  pure real(dp) function ion_density_ratio(potential_v, entry_energy_ev, pressure_energy_ev) result(value)
    real(dp), intent(in) :: potential_v, entry_energy_ev, pressure_energy_ev
    real(dp) :: critical, lower, upper, midpoint, residual, argument, exponential_difference
    integer :: iteration
    critical = ion_critical_potential(entry_energy_ev, pressure_energy_ev)
    if (.not. ieee_is_finite(critical) .or. .not. ieee_is_finite(potential_v)) then
      value = ieee_value(0.0_dp, ieee_quiet_nan)
      return
    end if
    if (potential_v > critical .or. (pressure_energy_ev == 0.0_dp .and. potential_v == critical)) then
      value = ieee_value(0.0_dp, ieee_quiet_nan)
      return
    end if
    if (pressure_energy_ev == 0.0_dp) then
      value = 1.0_dp/sqrt(1.0_dp - potential_v/entry_energy_ev)
      return
    end if
    if (potential_v == 0.0_dp) then
      value = 1.0_dp
      return
    end if
    if (potential_v == critical) then
      value = sqrt(2.0_dp*entry_energy_ev/pressure_energy_ev)
      return
    end if
    lower = 0.0_dp
    upper = 0.5_dp*log(2.0_dp*entry_energy_ev/pressure_energy_ev)
    if (potential_v < 0.0_dp) then
      lower = -0.5_dp*log(1.0_dp + 2.0_dp*abs(potential_v)/entry_energy_ev) - 1.0_dp
      upper = 0.0_dp
    end if
    do iteration = 1, 64
      midpoint = 0.5_dp*(lower + upper)
      argument = -2.0_dp*midpoint
      ! exp(x)-1 loses the weak-potential response; use its Taylor series near zero.
      if (abs(argument) < 1e-3_dp) then
        exponential_difference = argument*(1.0_dp + argument*(0.5_dp + argument*(1.0_dp/6.0_dp + &
            argument*(1.0_dp/24.0_dp + argument*(1.0_dp/120.0_dp + argument/720.0_dp)))))
      else
        exponential_difference = exp(argument) - 1.0_dp
      end if
      residual = entry_energy_ev*exponential_difference + pressure_energy_ev*midpoint + potential_v
      if (residual > 0.0_dp) then
        lower = midpoint
      else
        upper = midpoint
      end if
    end do
    value = exp(0.5_dp*(lower + upper))
  end function ion_density_ratio

  !> Polytropic enthalpy change H(r) = integral_1^r gamma * rho^(gamma-2) drho
  !! evaluated in terms of delta = 1 - r without cancellation near delta = 0 or gamma = 1.
  pure real(dp) function polytropic_enthalpy_delta(delta, gamma) result(val)
    real(dp), intent(in) :: delta, gamma
    real(dp) :: r, gm1
    r = 1.0_dp - delta
    gm1 = gamma - 1.0_dp
    if (abs(delta) < 0.05_dp .or. abs(gm1) < 1.e-4_dp) then
      val = -gamma*delta*sum(gl8_w*(1.0_dp - delta*gl8_x)**(gamma - 2.0_dp))
    else
      val = (gamma/gm1)*(r**gm1 - 1.0_dp)
    end if
  end function polytropic_enthalpy_delta

  !> Second-order residual g(1 - delta) = H(1 - delta) - ((1 - delta)^gamma - 1)
  !! = -gamma * delta^2 * integral_0^1 u * (1 - delta*u)^(gamma - 2) du.
  !! Valid for all gamma >= 1 (including gamma = 1) with zero cancellation as delta -> 0.
  pure real(dp) function polytropic_g_delta(delta, gamma) result(val)
    real(dp), intent(in) :: delta, gamma
    real(dp) :: r, gm1
    r = 1.0_dp - delta
    gm1 = gamma - 1.0_dp
    if (abs(delta) < 0.05_dp .or. abs(gm1) < 1.e-4_dp) then
      val = -gamma*delta*delta*sum(gl8_w*gl8_x*(1.0_dp - delta*gl8_x)**(gamma - 2.0_dp))
    else
      val = (gamma/gm1)*(r**gm1 - 1.0_dp) - (r**gamma - 1.0_dp)
    end if
  end function polytropic_g_delta

  !> Bernoulli drop D(1 - delta) = (1/(2*chi))*((1-delta)^(-2) - 1) + tau*H(1 - delta)
  !! and derivative dD/d(delta) = 1/(chi*(1-delta)^3) - gamma*tau*(1-delta)^(gamma-2).
  pure subroutine polytropic_drop_delta(delta, chi, tau, gamma, drop_val, ddrop)
    real(dp), intent(in) :: delta, chi, tau, gamma
    real(dp), intent(out) :: drop_val, ddrop
    real(dp) :: r
    r = 1.0_dp - delta
    drop_val = delta*(2.0_dp - delta)/(2.0_dp*chi*r*r) + tau*polytropic_enthalpy_delta(delta, gamma)
    ddrop = 1.0_dp/(chi*r*r*r) - gamma*tau*(r**(gamma - 2.0_dp))
  end subroutine polytropic_drop_delta

  !> Solve Bernoulli equation for delta = 1 - r where r = n_i/n_edge at dimensionless
  !! drop D = (phi_edge - phi)/Te, with chi = e*Te/(m_i*d^2), tau = T_i_edge/Te >= 0, gamma >= 1.
  !! Requires supersonic/sonic ion flow at the edge: chi > 0 and gamma*chi*tau < 1.
  !! Returns ok = .false. if D falls below the sonic turning drop (positive potential cutoff).
  pure subroutine solve_polytropic_delta(drop, chi, tau, gamma, delta, ok)
    real(dp), intent(in) :: drop, chi, tau, gamma
    real(dp), intent(out) :: delta
    logical, intent(out) :: ok
    real(dp) :: lo, hi, r_crit, delta_crit, d_crit, f, df, step, c1, s_cold, d_next
    integer :: iter

    ok = .false.
    delta = 0.0_dp
    if (.not. all(ieee_is_finite([drop, chi, tau, gamma]))) return
    if (chi < 0.0_dp .or. tau < 0.0_dp .or. gamma < 1.0_dp) return
    if (chi == 0.0_dp) then
      delta = 0.0_dp
      ok = .true.
      return
    end if
    if (tau == 0.0_dp) then
      if (1.0_dp + 2.0_dp*chi*drop <= 0.0_dp) return
      s_cold = sqrt(1.0_dp + 2.0_dp*chi*drop)
      delta = (2.0_dp*chi*drop)/(s_cold*(1.0_dp + s_cold))
      ok = .true.
      return
    end if
    if (gamma*chi*tau >= 1.0_dp) return
    if (drop == 0.0_dp) then
      delta = 0.0_dp
      ok = .true.
      return
    end if

    if (drop > 0.0_dp) then
      lo = 0.0_dp
      ! Upper bound: since tau*H(1-delta) <= 0 for delta > 0, we need
      ! delta*(2-delta)/(2*chi*(1-delta)^2) <= drop + |tau*H|; r_min > 0 approaches 0.
      hi = 1.0_dp - 1.0_dp/sqrt(1.0_dp + 2.0_dp*chi*(drop + tau*gamma))
      if (gamma == 1.0_dp) then
        hi = 1.0_dp - 1.0_dp/sqrt(1.0_dp + 2.0_dp*chi*(drop + tau*10.0_dp))
      end if
      hi = min(1.0_dp - 1.e-15_dp, max(hi, 1.e-12_dp))
      do iter = 1, 60
        call polytropic_drop_delta(hi, chi, tau, gamma, f, df)
        if (f >= drop) exit
        hi = 0.5_dp*(hi + 1.0_dp)
      end do
      call polytropic_drop_delta(hi, chi, tau, gamma, f, df)
      if (f < drop) return
      c1 = 1.0_dp/chi - gamma*tau
      delta = min(0.5_dp*(lo + hi), drop/c1)
      if (delta <= lo .or. delta >= hi) delta = 0.5_dp*(lo + hi)
    else
      ! Negative drop (potential above edge): turning point at r_crit = (1/(gamma*chi*tau))^(1/(gamma+1)).
      r_crit = (1.0_dp/(gamma*chi*tau))**(1.0_dp/(gamma + 1.0_dp))
      delta_crit = 1.0_dp - r_crit
      call polytropic_drop_delta(delta_crit, chi, tau, gamma, d_crit, df)
      if (drop < d_crit) return
      if (drop == d_crit) then
        delta = delta_crit
        ok = .true.
        return
      end if
      lo = delta_crit
      hi = 0.0_dp
      c1 = 1.0_dp/chi - gamma*tau
      delta = max(0.5_dp*(lo + hi), drop/c1)
      if (delta <= lo .or. delta >= hi) delta = 0.5_dp*(lo + hi)
    end if

    do iter = 1, 60
      call polytropic_drop_delta(delta, chi, tau, gamma, f, df)
      f = f - drop
      if (f < 0.0_dp) then
        lo = delta
      else
        hi = delta
      end if
      if (abs(f) <= 1.e-14_dp*max(1.0_dp, abs(drop)) .or. (hi - lo) <= 1.e-14_dp*max(1.0_dp, abs(delta))) then
        ok = .true.
        return
      end if
      if (df > 0.0_dp) then
        d_next = delta - f/df
      else
        d_next = 0.5_dp*(lo + hi)
      end if
      if (d_next <= lo .or. d_next >= hi) then
        d_next = 0.5_dp*(lo + hi)
      end if
      step = abs(d_next - delta)
      delta = d_next
      if (step <= 1.e-15_dp*max(1.0_dp, abs(delta))) then
        ok = .true.
        return
      end if
    end do
    ok = (hi - lo) <= 1.e-11_dp*max(1.0_dp, abs(delta))
  end subroutine solve_polytropic_delta

  !> Dimensionless polytropic ion density ratio r = n_i/n_edge at drop D = (phi_edge - phi)/Te.
  !! Returns NaN if D falls below the sonic turning drop.
  pure real(dp) function polytropic_ion_density_ratio(drop, chi, tau, gamma) result(r)
    real(dp), intent(in) :: drop, chi, tau, gamma
    real(dp) :: delta
    logical :: ok
    call solve_polytropic_delta(drop, chi, tau, gamma, delta, ok)
    if (.not. ok) then
      r = ieee_value(0.0_dp, ieee_quiet_nan)
    else
      r = 1.0_dp - delta
    end if
  end function polytropic_ion_density_ratio

  !> Exact antiderivative I(D) = integral_0^D r(D') dD' = (1/chi)*(1/r - 1) + tau*(r^gamma - 1)
  !! for polytropic ions. Also returns ok = .false. if D is invalid.
  pure subroutine polytropic_ion_action(drop, chi, tau, gamma, action, ok)
    real(dp), intent(in) :: drop, chi, tau, gamma
    real(dp), intent(out) :: action
    logical, intent(out) :: ok
    real(dp) :: delta, r
    action = 0.0_dp
    if (chi == 0.0_dp) then
      action = drop
      ok = .true.
      return
    end if
    if (tau == 0.0_dp) then
      if (1.0_dp + 2.0_dp*chi*drop <= 0.0_dp) then
        ok = .false.
        return
      end if
      action = 2.0_dp*drop/(1.0_dp + sqrt(1.0_dp + 2.0_dp*chi*drop))
      ok = .true.
      return
    end if
    call solve_polytropic_delta(drop, chi, tau, gamma, delta, ok)
    if (.not. ok) return
    r = 1.0_dp - delta
    if (abs(delta) < 1.e-4_dp) then
      ! Cancellation-free small-delta evaluation via D - (D - I(D))
      action = drop - (delta*delta/(2.0_dp*chi*r*r) + tau*polytropic_g_delta(delta, gamma))
    else
      action = delta/(chi*r) + tau*(r**gamma - 1.0_dp)
    end if
  end subroutine polytropic_ion_action

  !> Mean density ratio (I(drop1) - I(drop2)) / (drop1 - drop2) over [drop2, drop1],
  !! avoiding cancellation when drop1 - drop2 is small.
  pure subroutine polytropic_ion_interval_mean(drop1, drop2, chi, tau, gamma, mean, ok)
    real(dp), intent(in) :: drop1, drop2, chi, tau, gamma
    real(dp), intent(out) :: mean
    logical, intent(out) :: ok
    real(dp) :: i1, i2, diff, mid, half, d_a, d_b, r_a, r_b
    logical :: ok1, ok2
    mean = 1.0_dp
    if (chi == 0.0_dp) then
      ok = .true.
      return
    end if
    if (tau == 0.0_dp) then
      if (1.0_dp + 2.0_dp*chi*drop1 <= 0.0_dp .or. 1.0_dp + 2.0_dp*chi*drop2 <= 0.0_dp) then
        ok = .false.
        return
      end if
      mean = 2.0_dp/(sqrt(1.0_dp + 2.0_dp*chi*drop1) + sqrt(1.0_dp + 2.0_dp*chi*drop2))
      ok = .true.
      return
    end if
    diff = drop1 - drop2
    if (abs(diff) <= 1.e-4_dp*max(1.0_dp, abs(drop1), abs(drop2))) then
      mid = 0.5_dp*(drop1 + drop2)
      half = 0.5_dp*diff/sqrt(3.0_dp)
      call solve_polytropic_delta(mid - half, chi, tau, gamma, d_a, ok1)
      call solve_polytropic_delta(mid + half, chi, tau, gamma, d_b, ok2)
      ok = ok1 .and. ok2
      if (.not. ok) return
      r_a = 1.0_dp - d_a
      r_b = 1.0_dp - d_b
      mean = 0.5_dp*(r_a + r_b)
      return
    end if
    call polytropic_ion_action(drop1, chi, tau, gamma, i1, ok1)
    call polytropic_ion_action(drop2, chi, tau, gamma, i2, ok2)
    ok = ok1 .and. ok2
    if (.not. ok) return
    mean = (i1 - i2)/diff
  end subroutine polytropic_ion_interval_mean

  !> Cancellation-free edge correction (D - I(D)) / D^2 for D > 0.
  !! Reduces identically to 2*chi / (1 + sqrt(1 + 2*chi*D))^2 for tau = 0.
  pure real(dp) function polytropic_ion_edge_correction(drop, chi, tau, gamma) result(val)
    real(dp), intent(in) :: drop, chi, tau, gamma
    real(dp) :: delta, r, c1, diff_val
    logical :: ok
    val = 0.0_dp
    if (chi <= 0.0_dp) return
    if (tau == 0.0_dp) then
      val = 2.0_dp*chi/(1.0_dp + sqrt(1.0_dp + 2.0_dp*chi*drop))**2
      return
    end if
    c1 = 1.0_dp/chi - gamma*tau
    if (drop <= 1.e-12_dp) then
      val = 0.5_dp/c1
      return
    end if
    call solve_polytropic_delta(drop, chi, tau, gamma, delta, ok)
    if (.not. ok) then
      val = ieee_value(0.0_dp, ieee_quiet_nan)
      return
    end if
    r = 1.0_dp - delta
    diff_val = delta*delta/(2.0_dp*chi*r*r) + tau*polytropic_g_delta(delta, gamma)
    val = diff_val/(drop*drop)
  end function polytropic_ion_edge_correction

  !> Polytropic fan charge response R(D) = r(D) - exp(-D), dR/dD, and action integral_0^D R(D') dD'
  !! at local sonic entry (1/chi = 1 + gamma*tau) for drop D >= 0.
  pure subroutine polytropic_ion_response(drop, tau, gamma, charge, slope, action, r_out)
    real(dp), intent(in) :: drop, tau, gamma
    real(dp), intent(out) :: charge, slope, action
    real(dp), intent(out), optional :: r_out
    real(dp) :: chi, delta, r, a, t, ddd, i_ion, exp_term, alpha2, c_drop
    integer :: k
    logical :: ok
    if (tau == 0.0_dp) then
      a = 2.0_dp*drop/(1.0_dp + sqrt(1.0_dp + 2.0_dp*drop))
      if (drop < 0.5_dp) then
        t = 1.0_dp
        do k = 18, 4, -1
          t = 1.0_dp - drop*t/k
        end do
        action = a*a*(drop + a)/4.0_dp - drop**3*t/6.0_dp
      else
        action = a - (1.0_dp - exp(-drop))
      end if
      charge = a*a/(1.0_dp + a) - action
      slope = 2.0_dp*drop/(1.0_dp + a)**3 - charge
      if (present(r_out)) r_out = 1.0_dp/(1.0_dp + a)
      return
    end if
    chi = 1.0_dp/(1.0_dp + gamma*tau)
    if (drop <= 1.e-5_dp) then
      ! Exact leading sonic expansion: R(D) = alpha2*D^2 + O(D^3), I(D) = alpha2*D^3/3 + O(D^4).
      alpha2 = 1.0_dp + 0.5_dp*gamma*(gamma + 1.0_dp)*tau
      charge = alpha2*drop*drop
      slope = 2.0_dp*alpha2*drop
      action = alpha2*drop**3/3.0_dp
      if (present(r_out)) r_out = 1.0_dp - drop + (alpha2 + 0.5_dp)*drop*drop
      return
    end if
    call solve_polytropic_delta(drop, chi, tau, gamma, delta, ok)
    r = 1.0_dp - delta
    if (present(r_out)) r_out = r
    call polytropic_drop_delta(delta, chi, tau, gamma, c_drop, ddd)
    exp_term = exp(-drop)
    charge = max(0.0_dp, r - exp_term)
    slope = max(0.0_dp, exp_term - 1.0_dp/ddd)
    call polytropic_ion_action(drop, chi, tau, gamma, i_ion, ok)
    action = max(0.0_dp, i_ion - (1.0_dp - exp_term))
  end subroutine polytropic_ion_response
end module sheath_model_ions
