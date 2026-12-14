! SPDX-License-Identifier: MIT
!> Local moments and reduced velocity distributions of a Maxwell-source J=0 profile.
module sheath_model_zhao_local
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use sheath_model_constants, only: dp, i32, pi, qe
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT
  use sheath_model_equilibrium, only: sheath_equilibrium_input, sheath_equilibrium_result, sheath_density_result, &
      prepare_params, evaluate_density
  use sheath_model_core, only: zhao_params_type, swe_free_current_term, evaluate_zhao_fluxes
  implicit none
  private
  public :: local_state, sample_zhao, local_fluxes, local_vdf

  type :: local_state
    type(zhao_params_type) :: p
    type(sheath_density_result) :: density
    real(dp) :: phi, phi0, phim, ambient_m3, ion_speed, swe_cutoff, phe_cutoff
    logical :: reflected, captured
  end type
contains

  subroutine sample_zhao(input, root, potential_v, lower, state, status, message)
    class(sheath_equilibrium_input), intent(in) :: input
    type(sheath_equilibrium_result), intent(in) :: root
    real(dp), intent(in) :: potential_v
    logical, intent(in) :: lower
    type(local_state), intent(out) :: state
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    call prepare_params(input, state%p, status, message)
    if (status /= SHEATH_OK) return
    call evaluate_density(input, root, potential_v, state%density, status, message, merge('lower', 'upper', lower))
    if (status /= SHEATH_OK) return
    associate (p => state%p)
      state%phi = potential_v/p%potential_scale_v
      state%phi0 = root%surface_potential_v/p%potential_scale_v
      state%phim = root%minimum_potential_v/p%potential_scale_v
      state%ambient_m3 = root%ambient_electron_density_m3
      state%reflected = root%branch == 'C' .or. (root%branch == 'A' .and. .not. lower)
      state%captured = root%branch == 'B' .or. (root%branch == 'A' .and. lower)
      state%ion_speed = p%n_swi_inf_m3*p%v_d_ion_mps/state%density%ion_m3
      state%phe_cutoff = sqrt(max(0.0_dp, state%phi - state%phim))
      state%swe_cutoff = sqrt(max(0.0_dp, (state%phi - state%phim)/p%tau))
    end associate
  end subroutine

  !> Signed (+z) fluxes [m^-2 s^-1] and currents [A m^-2]. Order: ions, incident electrons,
  !! emission, then free/incoming/outgoing incident and free/outgoing/returning emitted electrons.
  subroutine local_fluxes(s, flux, current, mean_velocity)
    type(local_state), intent(in) :: s
    real(dp), intent(out) :: flux(9), current(9), mean_velocity(3)
    real(dp) :: incoming, ion, emitted, escaping, returning, available, reflected, captured, coefficient, psi
    real(dp) :: densities(3)
    associate (p => s%p, d => s%density)
      call evaluate_zhao_fluxes(p, s%phi0*p%potential_scale_v, s%phim*p%potential_scale_v, s%ambient_m3, &
          incoming, ion, emitted, escaping, returning)
      psi = s%phi/p%tau
      coefficient = p%velocity_scale_mps/(2.0_dp*sqrt(pi))
      if (p%separable_electrons) then
        ! The separable drifting Maxwellian has a position-dependent free flux.
        incoming = coefficient*exp(psi)*swe_free_current_term(p, s%ambient_m3, s%swe_cutoff - p%u)
        available = coefficient*exp(psi)*swe_free_current_term(p, s%ambient_m3, -p%u)
      else
        available = coefficient*swe_free_current_term(p, s%ambient_m3, sqrt(max(0.0_dp, -psi)) - p%u)
      end if
      reflected = 0.0_dp
      if (s%reflected) reflected = max(0.0_dp, available - incoming)
      captured = 0.0_dp
      if (s%captured) captured = max(0.0_dp, emitted*exp(s%phi - s%phi0) - escaping)
      flux = [-ion, -incoming, escaping, -incoming, -reflected, reflected, escaping, captured, -captured]
      current = -qe*flux
      current(1) = qe*flux(1)
      densities = [d%ion_m3, d%electron_free_m3 + d%electron_reflected_m3, d%emitted_free_m3 + d%emitted_captured_m3]
      mean_velocity = ieee_value(0.0_dp, ieee_quiet_nan)
      where (densities > 0.0_dp) mean_velocity = flux(:3)/densities
    end associate
  end subroutine

  !> Velocity grid [m/s] and reduced VDF [s/m^4] in the same component order as local_fluxes.
  !! Ions use only column 1 (a display regularization of a cold beam).
  subroutine local_vdf(s, species, n_sigma, ion_sigma_frac, velocity, g, sigma, status, message)
    type(local_state), intent(in) :: s
    character(*), intent(in) :: species
    real(dp), intent(in) :: n_sigma, ion_sigma_frac
    real(dp), intent(out) :: velocity(:), g(:, :), sigma
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: vmax, sound, cutoff, amp, psi, w, v, exponent
    integer :: i, mid
    sigma = 0.0_dp
    status = SHEATH_INVALID_ARGUMENT
    message = 'Unknown species.'
    associate (p => s%p)
      psi = s%phi/p%tau
      select case (species)
      case ('swe')
        cutoff = s%swe_cutoff*p%v_swe_th_mps
        vmax = max(cutoff, p%v_swe_th_mps*sqrt(max(0.0_dp, (abs(p%u) + n_sigma)**2 + psi)))
        amp = s%ambient_m3/(sqrt(pi)*p%v_swe_th_mps)
      case ('phe')
        cutoff = s%phe_cutoff*p%velocity_scale_mps
        vmax = max(cutoff, p%velocity_scale_mps*sqrt(n_sigma**2 + max(0.0_dp, s%phi - s%phi0)))
        amp = p%emission_density_scale_m3/(sqrt(pi)*p%velocity_scale_mps)
      case ('swi')
        message = 'warm-ion fluid pressure does not define an ion VDF; request electron species'
        if (p%t_swi_ev > 0.0_dp) return
        sound = sqrt(qe*p%t_swe_ev/p%m_i_kg)
        vmax = max(1.4_dp*s%ion_speed, s%ion_speed + 6.0_dp*sound, 2.0_dp*sound)
        sigma = max(ion_sigma_frac*s%ion_speed, 0.02_dp*sound, 1.0_dp)
        amp = s%density%ion_m3/(sqrt(2.0_dp*pi)*sigma)
      case default
        return
      end select
      mid = (size(velocity) + 1)/2
      g = 0.0_dp
      do i = 1, size(velocity)
        v = vmax*(real(i - mid, dp)/real(mid - 1, dp))
        velocity(i) = v
        select case (species)
        case ('swe')
          w = v/p%v_swe_th_mps
          if (p%separable_electrons) then
            exponent = psi - (abs(w) - p%u)**2
          else
            if (w*w < psi) cycle
            exponent = -(sqrt(w*w - psi) - p%u)**2
          end if
          if (v <= -cutoff) then
            g(i, 1) = amp*exp(exponent)
          else if (s%reflected .and. v < cutoff) then
            g(i, merge(2, 3, v <= 0.0_dp)) = amp*exp(exponent)
          end if
        case ('phe')
          w = v/p%velocity_scale_mps
          ! Evaluate only on accessible orbits to avoid exp(large) times zero.
          if (v >= cutoff) then
            g(i, 1) = amp*exp(s%phi - s%phi0 - w*w)
          else if (s%captured .and. v > -cutoff) then
            g(i, merge(2, 3, v >= 0.0_dp)) = amp*exp(s%phi - s%phi0 - w*w)
          end if
        case ('swi')
          g(i, 1) = amp*exp(-0.5_dp*((v + s%ion_speed)/sigma)**2)
        end select
      end do
    end associate
    status = SHEATH_OK
    message = ''
  end subroutine
end module
