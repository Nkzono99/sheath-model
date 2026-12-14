! SPDX-License-Identifier: MIT
!> Negative wall in a wind whose normal speed is below the ion sound speed.
!! A wall that absorbs both species meets a uniform plasma at t = 0. Where the ions approach slower than
!! sound, or recede, the wall launches a quasineutral rarefaction wave into the plasma. The wave depends on
!! height / elapsed time alone and ends at the sheath edge, where the ions reach the local sound speed. The
!! Debye sheath below carries the ion flux to the wall, which floats where the electron flux equals the ion
!! flux plus the emitted flux. Electrons are at rest along the normal: each Maxwellian enters the wave from
!! above and is reflected by the falling potential or absorbed by the wall. The potential rises monotonically
!! from the wall, so every emitted electron leaves through the sheath and the wave. One factor scales the wind
!! densities so that the plasma above the wave is neutral at 0 V with the emitted electrons in it. Ions are
!! the fluid of the other models, with the pressure coefficient ion_pressure_factor * ion_temperature_ev held
!! constant.
module sheath_model_rarefaction
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use sheath_model_constants, only: dp, i32, pi, eps0, qe, electron_mass, proton_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION, &
      SHEATH_NUMERICAL_FAILURE
  use sheath_model_reservoir, only: reservoir_electrons
  use sheath_model_emission, only: emission_source, DEFAULT_EMISSION, validate_emission, emission_definition
  use sheath_model_ions, only: ion_density_ratio
  use sheath_model_quadrature, only: gauss_legendre_unit, brent_root
  implicit none
  private
  public :: rarefaction_input, rarefaction_sheath, rarefaction_profile
  public :: solve_rarefaction_sheath, solve_rarefaction_at_wall, rarefaction_sheath_profile

  integer, parameter :: wave_points = 257

  !> Plasma above an absorbing wall and the electrons the wall emits (none by default). The ion density is
  !! the sum of the electron densities. ion_speed_mps is the normal speed of the unperturbed ions, positive
  !! toward the wall and negative where the wall faces away from the flow. The electron components must be
  !! Maxwellians without drift.
  type :: rarefaction_input
    type(reservoir_electrons), allocatable :: electrons(:)
    type(emission_source) :: emission = DEFAULT_EMISSION
    real(dp) :: ion_speed_mps = 0.0_dp
    real(dp) :: ion_temperature_ev = 0.0_dp
    real(dp) :: ion_pressure_factor = 1.0_dp
    real(dp) :: ion_mass_kg = proton_mass
    real(dp) :: electron_mass_kg = electron_mass
  end type rarefaction_input

  !> Negative wall, its sheath edge and the wave above. Voltages are relative to the unperturbed plasma.
  !! normal_mach is the unperturbed normal ion speed over the sound speed there. Below one the wave exists:
  !! the four wave arrays run from the sheath edge (similarity speed zero) to the head of the wave. A state
  !! sits at the height similarity speed * elapsed time, and the unperturbed plasma lies above the last one.
  !! At or above one the arrays have size zero and the sheath edge is the unperturbed plasma. Ion speeds are
  !! positive toward the wall. electron_normalization multiplies the electron densities of the input.
  !! electron_flux_m2_s is the wind electron flux absorbed by the wall and emitted_flux_m2_s the flux leaving
  !! it, all of which escapes. net_current_a_m2 is the conventional current away from the wall, zero for a
  !! floating wall. wall_field_v_m is positive outward. ion_wall_energy_ev is the kinetic energy of the ion
  !! fluid at the wall. edge_debye_length_m uses the electron screening at the edge. After a failure the
  !! scalars are NaN and the arrays are not allocated.
  type :: rarefaction_sheath
    real(dp) :: normal_mach, wall_potential_v, edge_potential_v, edge_density_m3, edge_speed_mps
    real(dp) :: ion_flux_m2_s, electron_flux_m2_s, emitted_flux_m2_s, net_current_a_m2
    real(dp) :: electron_normalization, wall_field_v_m, ion_wall_energy_ev, edge_debye_length_m
    real(dp), allocatable :: wave_speed_mps(:), wave_potential_v(:), wave_density_m3(:), wave_ion_speed_mps(:)
  end type rarefaction_sheath

  !> Debye sheath between the wall and the sheath edge. E is positive outward.
  type :: rarefaction_profile
    real(dp), allocatable :: height_m(:), potential_v(:), electric_field_v_m(:)
    real(dp), allocatable :: electron_density_m3(:), ion_density_m3(:)
  end type rarefaction_profile

  ! Wind electrons reflected by a monotone potential or absorbed by the wall at wall_v, and the emitted
  ! electrons: a half Maxwellian of wall density emitted_half, or bins between the normal energies
  ! emitted_edges that each carry emitted_bins = flux / sqrt(2 e / m_e).
  type :: electron_state
    real(dp), allocatable :: density(:), temperature(:), flux_speed(:)
    real(dp), allocatable :: emitted_edges(:), emitted_bins(:), wall_bin_term(:), wall_boltzmann(:)
    real(dp) :: wall_v, scale, emitted_flux, emitted_half, emitted_temperature
    logical :: binned
  end type electron_state

  ! Sheath edge and the ion fluid that leaves it.
  type :: edge_state
    real(dp) :: potential_v, density, speed, flux, energy_ev, pressure_ev, mass
    real(dp) :: momentum_at_edge, pressure_at_edge
  end type edge_state

contains

  !> Floating potential of an absorbing wall and the ion rarefaction wave that feeds its sheath.
  !! Assumes a planar wall, collisionless unmagnetized fluid ions, electrons without normal drift that follow
  !! the potential at once, a quasineutral wave that depends on height / elapsed time only, and a potential
  !! that rises monotonically from the wall, so that every electron of input%emission escapes. With a normal
  !! Mach number of one or more no wave forms and the unperturbed ions enter the sheath directly.
  !! SHEATH_NO_PHYSICAL_SOLUTION is returned when the wall would not be below the plasma or the sheath edge,
  !! the ions do not reach the sound speed above the wall, the wave steepens (electron components of very
  !! different temperatures), the emitted electrons outweigh the wind or the sheath field is not real (a
  !! potential minimum in front of an emitting wall). A solution does not establish that the wave is stable.
  subroutine solve_rarefaction_sheath(input, result, status, message)
    type(rarefaction_input), intent(in) :: input
    type(rarefaction_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(electron_state) :: e
    type(edge_state) :: edge
    real(dp), allocatable :: wave(:, :)
    real(dp) :: hottest, wall, update, head
    integer :: iteration
    logical :: converged

    call clear(result)
    call validate(input, status, message)
    if (status /= SHEATH_OK) return
    hottest = maxval(input%electrons%temperature_ev)
    wall = -40.0_dp*hottest
    converged = .false.
    do iteration = 1, 60
      call make_electrons(input, wall, e, status, message)
      if (status /= SHEATH_OK) return
      call trace_wave(input, e, .false., edge, head, wave, status, message)
      if (status /= SHEATH_OK) return
      call floating_wall(e, edge%flux + e%emitted_flux, hottest, update, status, message)
      if (status /= SHEATH_OK) return
      if (.not. update < edge%potential_v) then
        status = SHEATH_NO_PHYSICAL_SOLUTION
        message = 'The floating wall is not below the sheath edge.'
        return
      end if
      converged = abs(update - wall) <= 1.0e-13_dp*max(1.0_dp, abs(update))
      wall = update
      if (converged) exit
    end do
    if (.not. converged) then
      status = SHEATH_NUMERICAL_FAILURE
      message = 'The wall potential did not converge.'
      return
    end if
    call state_at_wall(input, wall, result, status, message)
  end subroutine solve_rarefaction_sheath

  !> The same sheath and wave for a wall held at wall_potential_v [V], with the wall current left free:
  !! net_current_a_m2 of the result is the current the wall draws. The wall must lie below the plasma and the
  !! sheath edge. Statuses are those of solve_rarefaction_sheath.
  subroutine solve_rarefaction_at_wall(input, wall_potential_v, result, status, message)
    type(rarefaction_input), intent(in) :: input
    real(dp), intent(in) :: wall_potential_v
    type(rarefaction_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message

    call clear(result)
    call validate(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a finite wall potential.'
    if (.not. ieee_is_finite(wall_potential_v)) return
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'The wall is not below the plasma.'
    if (.not. wall_potential_v < 0.0_dp) return
    call state_at_wall(input, wall_potential_v, result, status, message)
  end subroutine solve_rarefaction_at_wall

  ! Sheath edge, wave and sheath field for a wall held at wall.
  subroutine state_at_wall(input, wall, result, status, message)
    type(rarefaction_input), intent(in) :: input
    real(dp), intent(in) :: wall
    type(rarefaction_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(electron_state) :: e
    type(edge_state) :: edge
    real(dp), allocatable :: wave(:, :)
    real(dp) :: head, span, field_squared, wall_field_squared, wall_density, density, slope
    integer :: j

    call clear(result)
    call make_electrons(input, wall, e, status, message)
    if (status /= SHEATH_OK) return
    call trace_wave(input, e, .true., edge, head, wave, status, message)
    if (status /= SHEATH_OK) return
    if (.not. wall < edge%potential_v) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The wall is not below the sheath edge.'
      return
    end if

    ! The field vanishes to third order at a sonic edge, where rounding hides its sign.
    call field_reference(e, edge)
    span = edge%potential_v - wall
    wall_field_squared = 0.0_dp
    do j = 0, 96
      field_squared = sheath_field_squared(e, edge, edge%potential_v - span*1.0e-3_dp**(j/96.0_dp))
      if (j == 0) wall_field_squared = field_squared
      if (.not. field_squared > 0.0_dp) then
        status = SHEATH_NO_PHYSICAL_SOLUTION
        message = 'The sheath field is not real between the wall and the edge: with emission, a potential '// &
            'minimum forms in front of the wall, which this model does not resolve.'
        return
      end if
    end do
    wall_density = edge%density*ion_ratio(edge, wall)
    result%normal_mach = input%ion_speed_mps/head
    result%wall_potential_v = wall
    result%edge_potential_v = edge%potential_v
    result%edge_density_m3 = edge%density
    result%edge_speed_mps = edge%speed
    result%ion_flux_m2_s = edge%flux
    result%electron_flux_m2_s = electron_wall_flux(e)
    result%emitted_flux_m2_s = e%emitted_flux
    result%net_current_a_m2 = qe*(result%electron_flux_m2_s - edge%flux - e%emitted_flux)
    result%electron_normalization = e%scale
    result%wall_field_v_m = -sqrt(wall_field_squared)
    result%ion_wall_energy_ev = input%ion_mass_kg*(edge%flux/wall_density)**2/(2.0_dp*qe)
    call electron_response(e, edge%potential_v, density, slope)
    result%edge_debye_length_m = sqrt(eps0/(qe*slope))
    result%wave_speed_mps = wave(:, 1)
    result%wave_potential_v = wave(:, 2)
    result%wave_density_m3 = wave(:, 3)
    result%wave_ion_speed_mps = wave(:, 4)
    status = SHEATH_OK
    message = ''
  end subroutine state_at_wall

  !> Sheath of a solution from the wall to within closest of the wall-to-edge voltage span (default 1e-3),
  !! on points potentials (default 200). The approach to a sonic edge is algebraic, so the edge has no finite
  !! height and the last point is not a fitted edge location. input must be the one the solution came from.
  subroutine rarefaction_sheath_profile(input, sheath, profile, status, message, points, closest)
    type(rarefaction_input), intent(in) :: input
    type(rarefaction_sheath), intent(in) :: sheath
    type(rarefaction_profile), intent(out) :: profile
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer, intent(in), optional :: points
    real(dp), intent(in), optional :: closest
    type(electron_state) :: e
    type(edge_state) :: edge
    real(dp), allocatable :: below(:), field_squared(:)
    real(dp) :: nodes(12), weights(12), nearest, span, log_step, inner, total
    integer :: n, i, k

    n = 200
    nearest = 1.0e-3_dp
    if (present(points)) n = points
    if (present(closest)) nearest = closest
    call validate(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require at least two points, 0 < closest < 1 and a solved sheath.'
    if (n < 2 .or. .not. (nearest > 0.0_dp .and. nearest < 1.0_dp)) return
    if (.not. (ieee_is_finite(sheath%wall_potential_v) .and. sheath%wall_potential_v < sheath%edge_potential_v)) return
    call make_electrons(input, sheath%wall_potential_v, e, status, message)
    if (status /= SHEATH_OK) return
    edge = make_edge(input, sheath%edge_potential_v, sheath%edge_density_m3, sheath%edge_speed_mps)
    call field_reference(e, edge)
    span = sheath%edge_potential_v - sheath%wall_potential_v
    allocate (below(n), field_squared(n))
    do i = 1, n
      below(i) = span*nearest**((i - 1)/real(n - 1, dp))
      field_squared(i) = sheath_field_squared(e, edge, edge%potential_v - below(i))
    end do
    if (any(.not. field_squared > 0.0_dp)) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The sheath field vanishes below the requested point.'
      return
    end if
    call gauss_legendre_unit(size(nodes), nodes, weights)
    allocate (profile%height_m(n), profile%potential_v(n), profile%electric_field_v_m(n))
    allocate (profile%electron_density_m3(n), profile%ion_density_m3(n))
    profile%height_m(1) = 0.0_dp
    do i = 1, n - 1
      log_step = log(below(i + 1)/below(i))
      total = 0.0_dp
      do k = 1, size(nodes)
        inner = below(i)*exp(log_step*nodes(k))
        total = total + weights(k)*inner/sqrt(sheath_field_squared(e, edge, edge%potential_v - inner))
      end do
      profile%height_m(i + 1) = profile%height_m(i) - log_step*total
    end do
    do i = 1, n
      profile%potential_v(i) = edge%potential_v - below(i)
      profile%electron_density_m3(i) = electron_density(e, profile%potential_v(i))
      profile%ion_density_m3(i) = edge%density*ion_ratio(edge, profile%potential_v(i))
    end do
    profile%electric_field_v_m = -sqrt(field_squared)
    status = SHEATH_OK
    message = ''
  end subroutine rarefaction_sheath_profile

  subroutine clear(result)
    type(rarefaction_sheath), intent(out) :: result
    real(dp) :: nan
    nan = ieee_value(0.0_dp, ieee_quiet_nan)
    result%normal_mach = nan
    result%wall_potential_v = nan
    result%edge_potential_v = nan
    result%edge_density_m3 = nan
    result%edge_speed_mps = nan
    result%ion_flux_m2_s = nan
    result%electron_flux_m2_s = nan
    result%emitted_flux_m2_s = nan
    result%net_current_a_m2 = nan
    result%electron_normalization = nan
    result%wall_field_v_m = nan
    result%ion_wall_energy_ev = nan
    result%edge_debye_length_m = nan
  end subroutine clear

  subroutine validate(input, status, message)
    type(rarefaction_input), intent(in) :: input
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    status = SHEATH_INVALID_ARGUMENT
    message = 'The rarefaction wind requires Maxwellian electron components without drift.'
    if (.not. allocated(input%electrons)) return
    if (size(input%electrons) == 0) return
    if (any(input%electrons%kappa /= 0.0_dp .or. input%electrons%drift_mps /= 0.0_dp)) return
    message = 'Electron densities and temperatures must be positive and finite.'
    if (.not. all(ieee_is_finite(input%electrons%density_m3) .and. input%electrons%density_m3 > 0.0_dp .and. &
        ieee_is_finite(input%electrons%temperature_ev) .and. input%electrons%temperature_ev > 0.0_dp)) return
    message = 'Require a finite ion speed, a nonnegative ion temperature and positive pressure factor and masses.'
    if (.not. all(ieee_is_finite([input%ion_speed_mps, input%ion_temperature_ev, input%ion_pressure_factor, &
        input%ion_mass_kg, input%electron_mass_kg]))) return
    if (input%ion_temperature_ev < 0.0_dp .or. &
        min(input%ion_pressure_factor, input%ion_mass_kg, input%electron_mass_kg) <= 0.0_dp) return
    call validate_emission(input%emission, status, message)
  end subroutine validate

  subroutine make_electrons(input, wall_v, e, status, message)
    type(rarefaction_input), intent(in) :: input
    real(dp), intent(in) :: wall_v
    type(electron_state), intent(out) :: e
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: flux(:)
    e%density = input%electrons%density_m3
    e%temperature = input%electrons%temperature_ev
    e%flux_speed = sqrt(qe*e%temperature/(2.0_dp*pi*input%electron_mass_kg))
    call emission_definition(input%emission, input%electron_mass_kg, e%binned, e%emitted_flux, &
        e%emitted_temperature, e%emitted_edges, flux)
    e%emitted_half = e%emitted_flux*sqrt(pi*input%electron_mass_kg/(2.0_dp*qe*e%emitted_temperature))
    e%emitted_bins = flux/sqrt(2.0_dp*qe/input%electron_mass_kg)
    call set_wall(e, wall_v)
    status = SHEATH_OK
    message = ''
    if (e%scale > 0.0_dp) return
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'The emitted electrons alone exceed the ion density above the wave.'
  end subroutine make_electrons

  ! A new trial of the wall potential changes the normalization but not the incident wind or emission bins.
  pure subroutine set_wall(e, wall_v)
    type(electron_state), intent(inout) :: e
    real(dp), intent(in) :: wall_v
    real(dp) :: wind, source
    e%wall_v = wall_v
    e%scale = 1.0_dp
    call wind_response(e, 0.0_dp, wind)
    call emission_response(e, 0.0_dp, source)
    e%scale = (sum(e%density) - source)/wind
  end subroutine set_wall

  pure function make_edge(input, potential_v, density, speed) result(edge)
    type(rarefaction_input), intent(in) :: input
    real(dp), intent(in) :: potential_v, density, speed
    type(edge_state) :: edge
    edge%potential_v = potential_v
    edge%density = density
    edge%speed = speed
    edge%flux = density*speed
    edge%mass = input%ion_mass_kg
    edge%energy_ev = input%ion_mass_kg*speed**2/(2.0_dp*qe)
    edge%pressure_ev = input%ion_pressure_factor*input%ion_temperature_ev
  end function make_edge

  ! The density and its slope use the same Maxwell factors and reflected fraction.
  pure subroutine wind_response(e, potential_v, density, slope)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp), intent(out) :: density
    real(dp), intent(out), optional :: slope
    real(dp) :: depth, amplitude, reflected, turning, temperature
    integer :: i
    density = 0
    if (present(slope)) slope = 0
    do i = 1, size(e%density)
      temperature = e%temperature(i)
      depth = max(potential_v - e%wall_v, 0.0_dp)/temperature
      amplitude = 0.5_dp*e%scale*e%density(i)*exp(potential_v/temperature)
      reflected = 1.0_dp + erf(sqrt(depth))
      density = density + amplitude*reflected
      if (present(slope)) then
        turning = huge(1.0_dp)
        if (depth > 0.0_dp) turning = exp(-depth)/sqrt(pi*depth)
        slope = slope + amplitude/temperature*(reflected + turning)
      end if
    end do
  end subroutine wind_response

  ! The emitted density and slope share one pass over the bins. The slope is infinite at the wall,
  ! where the returned value is zero as the wave never samples the wall.
  pure subroutine emission_response(e, potential_v, density, slope)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp), intent(out) :: density
    real(dp), intent(out), optional :: slope
    real(dp) :: gain, x, low, high, factor
    integer :: i
    density = 0
    if (present(slope)) slope = 0
    if (.not. e%emitted_flux > 0.0_dp) return
    gain = max(potential_v - e%wall_v, 0.0_dp)
    if (.not. e%binned) then
      x = sqrt(gain/e%emitted_temperature)
      factor = erfc_scaled(x)
      density = e%emitted_half*factor
      if (present(slope) .and. gain > 0.0_dp) &
          slope = e%emitted_half*(factor - 1.0_dp/(sqrt(pi)*x))/e%emitted_temperature
      return
    end if
    low = sqrt(e%emitted_edges(1) + gain)
    do i = 1, size(e%emitted_bins)
      high = sqrt(e%emitted_edges(i + 1) + gain)
      density = density + 2.0_dp*e%emitted_bins(i)/(low + high)
      if (present(slope) .and. gain > 0.0_dp) slope = slope - e%emitted_bins(i)/(low*high*(low + high))
      low = high
    end do
  end subroutine emission_response

  pure real(dp) function emitted_pressure(e, potential_v) result(value)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp) :: gain, x, low, high
    integer :: i
    value = 0.0_dp
    if (.not. e%emitted_flux > 0.0_dp) return
    gain = max(potential_v - e%wall_v, 0.0_dp)
    if (.not. e%binned) then
      x = sqrt(gain/e%emitted_temperature)
      value = e%emitted_temperature*e%emitted_half*(erfc_scaled(x) - 1.0_dp + 2.0_dp*x/sqrt(pi))
      return
    end if
    low = sqrt(e%emitted_edges(1) + gain)
    do i = 1, size(e%emitted_bins)
      high = sqrt(e%emitted_edges(i + 1) + gain)
      value = value + 4.0_dp/3.0_dp*e%emitted_bins(i)*((low*low + low*high + high*high)/(low + high) - &
          e%wall_bin_term(i))
      low = high
    end do
  end function emitted_pressure

  pure real(dp) function electron_density(e, potential_v) result(value)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp) :: wind, source
    call wind_response(e, potential_v, wind)
    call emission_response(e, potential_v, source)
    value = wind + source
  end function electron_density

  pure subroutine electron_response(e, potential_v, density, slope)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp), intent(out) :: density, slope
    real(dp) :: wind, source, d_wind, d_source
    call wind_response(e, potential_v, wind, d_wind)
    call emission_response(e, potential_v, source, d_source)
    density = wind + source
    slope = d_wind + d_source
  end subroutine electron_response

  ! Integral of the density over the potential [eV m^-3], up to a constant.
  pure real(dp) function electron_pressure(e, potential_v) result(value)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp) :: depth(size(e%density))
    depth = max(potential_v - e%wall_v, 0.0_dp)/e%temperature
    value = sum(0.5_dp*e%scale*e%density*e%temperature* &
        (exp(potential_v/e%temperature)*(1.0_dp + erf(sqrt(depth))) - &
        2.0_dp*e%wall_boltzmann*sqrt(depth/pi))) + emitted_pressure(e, potential_v)
  end function electron_pressure

  pure real(dp) function electron_wall_flux(e) result(value)
    type(electron_state), intent(in) :: e
    value = sum(e%scale*e%density*e%flux_speed*exp(e%wall_v/e%temperature))
  end function electron_wall_flux

  pure real(dp) function sound_speed(input, density, slope) result(value)
    type(rarefaction_input), intent(in) :: input
    real(dp), intent(in) :: density, slope
    value = sqrt(qe/input%ion_mass_kg*(density/slope + &
        input%ion_pressure_factor*input%ion_temperature_ev))
  end function sound_speed

  ! Simple wave from the unperturbed plasma down to the sonic point. Along the wave the ion speed toward the
  ! wall v and the density obey dv = -c dn / n with the electron density a function of the potential, so v is
  ! a quadrature over the potential. With sample the columns of wave are the similarity speed, potential,
  ! density and ion speed from the edge to the head; they have no rows when the flow is already sonic.
  subroutine trace_wave(input, e, sample, edge, head, wave, status, message)
    type(rarefaction_input), intent(in) :: input
    type(electron_state), intent(in) :: e
    logical, intent(in) :: sample
    type(edge_state), intent(out) :: edge
    real(dp), intent(out) :: head
    real(dp), allocatable, intent(out) :: wave(:, :)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: nodes(16), weights(16), limit, step, start, finish, speed, reached, depth, sonic
    real(dp) :: forward(wave_points, 4), density, slope
    logical :: found
    integer :: i

    status = SHEATH_OK
    message = ''
    call electron_response(e, 0.0_dp, density, slope)
    head = sound_speed(input, density, slope)
    if (input%ion_speed_mps >= head) then
      edge = make_edge(input, 0.0_dp, density, input%ion_speed_mps)
      allocate (wave(0, 4))
      return
    end if
    call gauss_legendre_unit(size(nodes), nodes, weights)
    limit = -e%wall_v*(1.0_dp - 1.0e-12_dp)
    step = 0.25_dp*minval(e%temperature)
    start = 0.0_dp
    speed = input%ion_speed_mps
    if (.not. slope > 0.0_dp) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The electron density does not rise with the potential: the emitted electrons dominate.'
      return
    end if
    forward(1, :) = [0.0_dp, input%ion_speed_mps, head, density]
    do
      finish = min(start + step, limit)
      reached = speed + gain(start, finish)
      call electron_response(e, -finish, density, slope)
      if (.not. (ieee_is_finite(reached) .and. slope > 0.0_dp)) then
        status = SHEATH_NO_PHYSICAL_SOLUTION
        message = 'The electron density does not rise with the potential: the emitted electrons dominate.'
        return
      end if
      if (reached >= sound_speed(input, density, slope)) exit
      if (finish >= limit) then
        status = SHEATH_NO_PHYSICAL_SOLUTION
        message = 'The ions do not reach the sound speed above the wall potential.'
        return
      end if
      start = finish
      speed = reached
    end do
    call brent_root(gap, start, finish, 1.0e-14_dp*step, depth, found)
    if (.not. found) then
      status = SHEATH_NUMERICAL_FAILURE
      message = 'The sonic point of the wave was not bracketed.'
      return
    end if
    call electron_response(e, -depth, density, slope)
    sonic = sound_speed(input, density, slope)
    edge = make_edge(input, -depth, density, sonic)
    if (.not. sample) return

    ! Depth, ion speed, sound speed and density from the head down to the edge.
    do i = 2, wave_points
      forward(i, 1) = depth*(i - 1)/real(wave_points - 1, dp)
      forward(i, 2) = forward(i - 1, 2) + gain(forward(i - 1, 1), forward(i, 1))
      call electron_response(e, -forward(i, 1), forward(i, 4), slope)
      forward(i, 3) = sound_speed(input, forward(i, 4), slope)
    end do
    forward(wave_points, 2) = forward(wave_points, 3)
    allocate (wave(wave_points, 4))
    do i = 1, wave_points
      associate (row => forward(wave_points + 1 - i, :))
        wave(i, :) = [row(3) - row(2), -row(1), row(4), row(2)]
      end associate
    end do
    if (any(wave(2:, 1) <= wave(:wave_points - 1, 1))) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The wave steepens into a rarefaction shock, which this model does not resolve.'
    end if

  contains

    real(dp) function gain(from, to) result(value)
      real(dp), intent(in) :: from, to
      real(dp) :: x, n, dn
      integer :: k
      value = 0.0_dp
      do k = 1, size(nodes)
        x = -(from + (to - from)*nodes(k))
        call electron_response(e, x, n, dn)
        value = value + weights(k)*sound_speed(input, n, dn)*dn/n
      end do
      value = (to - from)*value
    end function gain

    real(dp) function gap(x) result(value)
      real(dp), intent(in) :: x
      real(dp) :: n, dn
      call electron_response(e, -x, n, dn)
      value = speed + gain(start, x) - sound_speed(input, n, dn)
    end function gap

  end subroutine trace_wave

  ! Lowest wall potential at which the absorbed electron flux equals flux, the ion flux plus the emitted flux.
  subroutine floating_wall(e, flux, hottest, wall_v, status, message)
    type(electron_state), intent(inout) :: e
    real(dp), intent(in) :: flux, hottest
    real(dp), intent(out) :: wall_v
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: low, high, bottom
    logical :: found
    integer :: i

    wall_v = ieee_value(0.0_dp, ieee_quiet_nan)
    status = SHEATH_NO_PHYSICAL_SOLUTION
    low = -hottest
    do while (excess(low) > 0.0_dp)
      low = 2.0_dp*low
      message = 'No floating potential within 10^4 electron temperatures.'
      if (low < -1.0e4_dp*hottest) return
    end do
    ! The emitted electrons can leave no room for the wind near 0 V: look for the lowest crossing.
    bottom = low
    found = .false.
    do i = 1, 64
      high = bottom*(64 - i)/64.0_dp
      if (excess(high) > 0.0_dp) then
        found = .true.
        exit
      end if
      low = high
    end do
    message = 'The ion and emitted fluxes exceed the electron flux: the wall is not below the plasma.'
    if (.not. found) return
    call brent_root(excess, low, high, 1.0e-14_dp*hottest, wall_v, found)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'The floating potential was not bracketed.'
    if (.not. found) return
    status = SHEATH_OK
    message = ''

  contains

    real(dp) function excess(trial) result(value)
      real(dp), intent(in) :: trial
      call set_wall(e, trial)
      value = -huge(1.0_dp)
      if (e%scale > 0.0_dp) value = log(electron_wall_flux(e)/flux)
    end function excess

  end subroutine floating_wall

  pure real(dp) function ion_ratio(edge, potential_v) result(value)
    type(edge_state), intent(in) :: edge
    real(dp), intent(in) :: potential_v
    value = ion_density_ratio(min(potential_v - edge%potential_v, 0.0_dp), edge%energy_ev, edge%pressure_ev)
  end function ion_ratio

  ! Minus the integral of the ion density over the potential [eV m^-3], up to a constant.
  pure real(dp) function ion_momentum(edge, potential_v) result(value)
    type(edge_state), intent(in) :: edge
    real(dp), intent(in) :: potential_v
    real(dp) :: density
    density = edge%density*ion_ratio(edge, potential_v)
    value = edge%mass*edge%flux**2/(qe*density) + edge%pressure_ev*density
  end function ion_momentum

  ! Use the same reference for every field check and quadrature node in this sheath.
  pure subroutine field_reference(e, edge)
    type(electron_state), intent(inout) :: e
    type(edge_state), intent(inout) :: edge
    real(dp) :: a, b
    integer :: i
    e%wall_boltzmann = exp(e%wall_v/e%temperature)
    if (e%binned) then
      ! The lower limit of the pressure integral in each bin is independent of height.
      allocate (e%wall_bin_term(size(e%emitted_bins)))
      do i = 1, size(e%emitted_bins)
        a = e%emitted_edges(i)
        b = e%emitted_edges(i + 1)
        e%wall_bin_term(i) = (a + sqrt(a*b) + b)/(sqrt(a) + sqrt(b))
      end do
    end if
    edge%momentum_at_edge = ion_momentum(edge, edge%potential_v)
    edge%pressure_at_edge = electron_pressure(e, edge%potential_v)
  end subroutine field_reference

  ! First integral of the Poisson equation from the edge, where the field vanishes.
  pure real(dp) function sheath_field_squared(e, edge, potential_v) result(value)
    type(electron_state), intent(in) :: e
    type(edge_state), intent(in) :: edge
    real(dp), intent(in) :: potential_v
    value = 2.0_dp*qe/eps0*(ion_momentum(edge, potential_v) - edge%momentum_at_edge - &
        (edge%pressure_at_edge - electron_pressure(e, potential_v)))
  end function sheath_field_squared

end module sheath_model_rarefaction
