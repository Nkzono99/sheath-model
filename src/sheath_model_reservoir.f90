! SPDX-License-Identifier: MIT
!> Fixed far reservoir at 0 V: electron velocity distributions, ion fluid inlet and emitted source.
!! Normal velocities u are measured in sqrt(eV), u = v/sqrt(2e/m_e), and are positive toward the wall.
!! Electron component densities are full-velocity-space densities [m^-3].
module sheath_model_reservoir
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, pi, qe, electron_mass, proton_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT
  use sheath_model_emission, only: emission_source, validate_emission, DEFAULT_EMISSION, rarefaction_secondaries
  use sheath_model_ions, only: ion_critical_potential
  use sheath_model_quadrature, only: gauss_legendre_unit
  implicit none
  private
  public :: reservoir_electrons, maxwellian_electrons, kappa_electrons, expand_kappa_mixture
  public :: kinetic_wind_input, validate_kinetic_wind
  public :: fixed_reservoir_input, validate_fixed_reservoir, validate_connection_wind
  public :: reservoir_phase, reservoir_inward_flux, reservoir_passing_density, reservoir_speed_unit
  !> One upstream electron component. kappa = 0 is a Maxwellian with normal drift drift_mps (positive toward the
  !! wall); kappa > 1 is a kappa distribution with core temperature temperature_ev and optional normal drift
  !! drift_mps (non-crossflow fixed-reservoir solvers require zero drift).
  type :: reservoir_electrons
    real(dp) :: density_m3 = 0.0_dp
    real(dp) :: temperature_ev = 0.0_dp
    real(dp) :: drift_mps = 0.0_dp
    real(dp) :: kappa = 0.0_dp
  end type reservoir_electrons

  !> Maxwellian electron mixture and a single Maxwellian of singly charged
  !! ions. Neutrality and zero current set ion density and inward drift.
  !! Both signs of ion velocity are resolved. No sonic constraint applies.
  type :: kinetic_wind_input
    type(reservoir_electrons), allocatable :: electrons(:)
    real(dp) :: ion_temperature_ev = 0.0_dp  ! Required, strictly positive.
    real(dp) :: ion_mass_kg = proton_mass
    real(dp) :: electron_mass_kg = electron_mass
    type(emission_source) :: emission = DEFAULT_EMISSION
  end type kinetic_wind_input

  !> Far reservoir at 0 V and the emitted source at the boundary. SI units except temperatures [eV].
  !! Ion fields have the same meaning and defaults as plasma_input. Optional surface secondary emission
  !! (peak_yield = 0 disables) is used by the cross-flow and rarefaction matching closures at the wall.
  type :: fixed_reservoir_input
    type(reservoir_electrons), allocatable :: electrons(:)
    real(dp) :: ion_density_m3 = 8.7e6_dp
    real(dp) :: ion_entry_speed_mps = 4.0529988897111727e5_dp
    real(dp) :: ion_temperature_ev = 0.0_dp
    real(dp) :: ion_pressure_factor = 1.0_dp
    real(dp) :: ion_mass_kg = proton_mass
    real(dp) :: electron_mass_kg = electron_mass
    type(emission_source) :: emission = DEFAULT_EMISSION
    type(rarefaction_secondaries) :: secondaries
  end type fixed_reservoir_input

contains

  !> Drifting Maxwellian component: density [m^-3], temperature [eV] and normal drift toward the wall [m/s].
  pure function maxwellian_electrons(density_m3, temperature_ev, drift_mps) result(component)
    real(dp), intent(in) :: density_m3, temperature_ev
    real(dp), intent(in), optional :: drift_mps
    type(reservoir_electrons) :: component
    component%density_m3 = density_m3
    component%temperature_ev = temperature_ev
    if (present(drift_mps)) component%drift_mps = drift_mps
  end function maxwellian_electrons

  !> Kappa component, proportional to (1 + (u - u_d)^2/(kappa T_core))^(-kappa); finite flux needs kappa > 1,
  !! finite kinetic temperature needs kappa > 1.5. Optional normal drift_mps defaults to zero.
  pure function kappa_electrons(density_m3, core_temperature_ev, kappa, drift_mps) result(component)
    real(dp), intent(in) :: density_m3, core_temperature_ev, kappa
    real(dp), intent(in), optional :: drift_mps
    type(reservoir_electrons) :: component
    component%density_m3 = density_m3
    component%temperature_ev = core_temperature_ev
    if (present(drift_mps)) component%drift_mps = drift_mps
    component%kappa = kappa
  end function kappa_electrons

  !> Represent a 3D drifting kappa component (kappa > 1.5) as a 10-component Gauss-Legendre scale mixture of
  !! drifting Maxwellians sharing the same density, core temperature scale and normal drift.
  pure function expand_kappa_mixture(density_m3, core_temperature_ev, kappa, drift_mps) result(components)
    real(dp), intent(in) :: density_m3, core_temperature_ev, kappa, drift_mps
    integer, parameter :: m = 10
    type(reservoir_electrons) :: components(m)
    real(dp), parameter :: u_min = -log(80.0_dp), u_max = log(4.0_dp)
    real(dp) :: x(m), wt(m), weights(m), s, u
    integer :: j
    call gauss_legendre_unit(m, x, wt)
    do j = 1, m
      u = u_min + (u_max - u_min)*x(j)
      s = kappa*exp(u)
      weights(j) = wt(j)*exp((kappa - 0.5_dp)*log(s) - s)
      components(j) = maxwellian_electrons(1.0_dp, kappa*core_temperature_ev/s, drift_mps)
    end do
    weights = weights/sum(weights)
    do j = 1, m
      components(j)%density_m3 = density_m3*weights(j)
    end do
  end function expand_kappa_mixture

  !> Validate components, ion inlet, masses and emitted source. The ion entry must be above the ion sound speed.
  subroutine validate_fixed_reservoir(input, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer :: i
    status = SHEATH_INVALID_ARGUMENT
    message = 'Fixed reservoir needs at least one electron component.'
    if (.not. allocated(input%electrons)) return
    if (size(input%electrons) < 1) return
    message = 'Electron components need finite positive density and temperature; kappa is 0 or above 1, '// &
        'and kappa components have no drift.'
    do i = lbound(input%electrons, 1), ubound(input%electrons, 1)
      associate (c => input%electrons(i))
        if (.not. all(ieee_is_finite([c%density_m3, c%temperature_ev, c%drift_mps, c%kappa]))) return
        if (c%density_m3 <= 0.0_dp .or. c%temperature_ev <= 0.0_dp) return
        if (c%kappa /= 0.0_dp .and. (c%kappa <= 1.0_dp .or. c%drift_mps /= 0.0_dp)) return
      end associate
    end do
    message = 'Ion inlet and masses must be finite and positive, with a supersonic warm-ion entry.'
    if (.not. all(ieee_is_finite([input%ion_density_m3, input%ion_entry_speed_mps, input%ion_temperature_ev, &
        input%ion_pressure_factor, input%ion_mass_kg, input%electron_mass_kg]))) return
    if (min(input%ion_density_m3, input%ion_entry_speed_mps, input%ion_pressure_factor, input%ion_mass_kg, &
        input%electron_mass_kg) <= 0.0_dp .or. input%ion_temperature_ev < 0.0_dp) return
    if (.not. ieee_is_finite(ion_critical_potential(0.5_dp*input%ion_mass_kg*input%ion_entry_speed_mps**2/qe, &
        input%ion_pressure_factor*input%ion_temperature_ev))) return
    message = 'Secondaries require a finite nonnegative peak yield and positive peak energy and temperature.'
    associate (sec => input%secondaries)
      if (.not. all(ieee_is_finite([sec%peak_yield, sec%peak_energy_ev, sec%temperature_ev]))) return
      if (sec%peak_yield < 0.0_dp .or. min(sec%peak_energy_ev, sec%temperature_ev) <= 0.0_dp) return
    end associate
    call validate_emission(input%emission, status, message)
  end subroutine validate_fixed_reservoir

  !> Reference density and signed inward drift of a neutral, current-free Maxwellian wind.
  subroutine validate_kinetic_wind(input, n0, inlet, status, message)
    type(kinetic_wind_input), intent(in) :: input
    real(dp), intent(out) :: n0, inlet
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    status = SHEATH_INVALID_ARGUMENT
    message = 'Kinetic wind requires finite drifts and positive finite temperatures, densities and masses.'
    if (.not. allocated(input%electrons)) return
    associate (e => input%electrons)
      if (size(e) < 1) return
      if (any(e%kappa /= 0)) return
      if (.not. all(ieee_is_finite([e%density_m3, e%temperature_ev, e%drift_mps, &
          input%ion_temperature_ev, input%electron_mass_kg, input%ion_mass_kg]))) return
      if (min(minval(e%density_m3), minval(e%temperature_ev), input%ion_temperature_ev, &
          input%electron_mass_kg, input%ion_mass_kg) <= 0) return
      n0 = sum(e%density_m3)
      inlet = dot_product(e%density_m3, e%drift_mps)/n0
    end associate
    call validate_emission(input%emission, status, message)
  end subroutine validate_kinetic_wind

  !> The initially uniform connected plasma has neither charge nor current.
  subroutine validate_connection_wind(input, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: n0, inlet
    call validate_fixed_reservoir(input, status, message)
    if (status /= SHEATH_OK) return
    n0 = input%ion_density_m3
    inlet = input%ion_entry_speed_mps
    status = SHEATH_INVALID_ARGUMENT
    message = 'Connection requires Maxwellian wind components.'
    if (any(input%electrons%kappa /= 0)) return
    message = 'The initial wind must be neutral and current free.'
    if (abs(sum(input%electrons%density_m3) - n0) > 1.e-12_dp*n0) return
    if (abs(sum(input%electrons%density_m3*input%electrons%drift_mps) - n0*inlet) > 1.e-12_dp*n0*inlet) return
    status = SHEATH_OK
    message = ''
  end subroutine validate_connection_wind

  !> sqrt(2e/m_e) [m/s per sqrt(eV)].
  pure real(dp) function reservoir_speed_unit(electron_mass_kg) result(speed)
    real(dp), intent(in) :: electron_mass_kg
    speed = sqrt(2.0_dp*qe/electron_mass_kg)
  end function reservoir_speed_unit

  !> Reduced distribution [m^-3 per sqrt(eV)] at normal velocity u [sqrt(eV)], summed over components.
  pure real(dp) function reservoir_phase(electrons, speed_unit, u) result(value)
    type(reservoir_electrons), intent(in) :: electrons(:)
    real(dp), intent(in) :: speed_unit, u
    integer :: i
    value = 0.0_dp
    do i = 1, size(electrons)
      value = value + component_phase(electrons(i), speed_unit, u)
    end do
  end function reservoir_phase

  !> Number flux [m^-2 s^-1] toward the wall of electrons whose far normal energy exceeds depth [eV].
  pure real(dp) function reservoir_inward_flux(electrons, speed_unit, depth) result(value)
    type(reservoir_electrons), intent(in) :: electrons(:)
    real(dp), intent(in) :: speed_unit, depth
    real(dp) :: drift, thermal, cutoff, scale
    integer :: i
    value = 0.0_dp
    do i = 1, size(electrons)
      associate (c => electrons(i))
        if (c%kappa == 0.0_dp) then
          drift = c%drift_mps/speed_unit
          thermal = sqrt(c%temperature_ev)
          cutoff = (sqrt(max(depth, 0.0_dp)) - drift)/thermal
          value = value + c%density_m3*speed_unit/2.0_dp* &
              (thermal/sqrt(pi)*exp(-cutoff**2) + drift*erfc(cutoff))
        else
          scale = c%kappa*c%temperature_ev
          value = value + component_phase(c, speed_unit, 0.0_dp)*speed_unit*scale/(2.0_dp*(c%kappa - 1.0_dp))* &
              exp((1.0_dp - c%kappa)*log(1.0_dp + max(depth, 0.0_dp)/scale))
        end if
      end associate
    end do
  end function reservoir_inward_flux

  !> Density [m^-3] at a potential depth [V] below 0 V of inward electrons that pass it.
  pure real(dp) function reservoir_passing_density(electrons, speed_unit, depth) result(value)
    type(reservoir_electrons), intent(in) :: electrons(:)
    real(dp), intent(in) :: speed_unit, depth
    real(dp) :: drift, thermal, speeds(13), cuts(13), x(24), w(24), v
    integer :: i, k, j
    value = 0.0_dp
    call gauss_legendre_unit(24, x, w)
    do i = 1, size(electrons)
      associate (c => electrons(i))
        if (c%kappa /= 0.0_dp) then
          value = value + 0.5_dp*c%density_m3*exp((0.5_dp - c%kappa)*log(1.0_dp + depth/(c%kappa*c%temperature_ev)))
        else if (c%drift_mps == 0.0_dp) then
          value = value + 0.5_dp*c%density_m3*exp(-depth/c%temperature_ev)
        else
          drift = c%drift_mps/speed_unit
          thermal = sqrt(c%temperature_ev)
          do k = 1, 13
            speeds(k) = max(0.0_dp, drift + thermal*real(2*k - 14, dp))
          end do
          cuts = sqrt(max(speeds**2 - depth, 0.0_dp))
          if (cuts(13) == 0.0_dp) cycle
          do k = 1, 12
            do j = 1, 24
              v = cuts(k) + (cuts(k + 1) - cuts(k))*x(j)
              value = value + w(j)*(cuts(k + 1) - cuts(k))*component_phase(c, speed_unit, sqrt(v*v + depth))
            end do
          end do
        end if
      end associate
    end do
  end function reservoir_passing_density

  pure real(dp) function component_phase(c, speed_unit, u) result(value)
    type(reservoir_electrons), intent(in) :: c
    real(dp), intent(in) :: speed_unit, u
    real(dp) :: scale, log_beta
    if (c%kappa == 0.0_dp) then
      value = c%density_m3/sqrt(pi*c%temperature_ev)*exp(-(u - c%drift_mps/speed_unit)**2/c%temperature_ev)
    else
      scale = c%kappa*c%temperature_ev
      log_beta = log_gamma(0.5_dp) + log_gamma(c%kappa - 0.5_dp) - log_gamma(c%kappa)
      value = c%density_m3/sqrt(scale)*exp(-log_beta - c%kappa*log(1.0_dp + u*u/scale))
    end if
  end function component_phase

end module sheath_model_reservoir
