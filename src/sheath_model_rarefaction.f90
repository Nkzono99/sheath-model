! SPDX-License-Identifier: MIT
!> Floating dark wall in a wind whose normal speed is below the ion sound speed.
!! A wall that absorbs both species and emits nothing meets a uniform plasma at t = 0. Where the ions
!! approach slower than sound, or recede, the wall launches a quasineutral rarefaction wave into the
!! plasma. The wave depends on height / elapsed time alone and ends at the sheath edge, where the ions
!! reach the local sound speed. The Debye sheath below carries the ion flux to the wall, which floats
!! where the electron flux equals it. Electrons are at rest along the normal: each Maxwellian enters the
!! wave from above and is reflected by the falling potential or absorbed by the wall. One factor scales
!! their densities so that the plasma above the wave is neutral at 0 V. Ions are the fluid of the other
!! models, with the pressure coefficient ion_pressure_factor * ion_temperature_ev held constant.
module sheath_model_rarefaction
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use sheath_model_constants, only: dp, i32, pi, eps0, qe, electron_mass, proton_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION, &
      SHEATH_NUMERICAL_FAILURE
  use sheath_model_reservoir, only: reservoir_electrons
  use sheath_model_ions, only: ion_density_ratio
  use sheath_model_quadrature, only: gauss_legendre_unit, brent_root
  implicit none
  private
  public :: rarefaction_input, rarefaction_sheath, rarefaction_profile
  public :: solve_rarefaction_sheath, rarefaction_sheath_profile

  integer, parameter :: wave_points = 257

  !> Plasma above a dark wall. The ion density is the sum of the electron densities. ion_speed_mps is the
  !! normal speed of the unperturbed ions, positive toward the wall and negative where the wall faces away
  !! from the flow. The electron components must be Maxwellians without drift.
  type :: rarefaction_input
    type(reservoir_electrons), allocatable :: electrons(:)
    real(dp) :: ion_speed_mps = 0.0_dp
    real(dp) :: ion_temperature_ev = 0.0_dp
    real(dp) :: ion_pressure_factor = 1.0_dp
    real(dp) :: ion_mass_kg = proton_mass
    real(dp) :: electron_mass_kg = electron_mass
  end type rarefaction_input

  !> Floating dark wall, its sheath edge and the wave above. Voltages are relative to the unperturbed plasma.
  !! normal_mach is the unperturbed normal ion speed over the sound speed there. Below one the wave exists:
  !! the four wave arrays run from the sheath edge (similarity speed zero) to the head of the wave. A state
  !! sits at the height similarity speed * elapsed time, and the unperturbed plasma lies above the last one.
  !! At or above one the arrays have size zero and the sheath edge is the unperturbed plasma. Ion speeds are
  !! positive toward the wall. electron_normalization multiplies the electron densities of the input.
  !! wall_field_v_m is positive outward. ion_wall_energy_ev is the kinetic energy of the ion fluid at the
  !! wall. edge_debye_length_m uses the electron screening at the edge. After a failure the scalars are NaN
  !! and the arrays are not allocated.
  type :: rarefaction_sheath
    real(dp) :: normal_mach, wall_potential_v, edge_potential_v, edge_density_m3, edge_speed_mps
    real(dp) :: ion_flux_m2_s, electron_normalization, wall_field_v_m, ion_wall_energy_ev, edge_debye_length_m
    real(dp), allocatable :: wave_speed_mps(:), wave_potential_v(:), wave_density_m3(:), wave_ion_speed_mps(:)
  end type rarefaction_sheath

  !> Debye sheath between the wall and the sheath edge. E is positive outward.
  type :: rarefaction_profile
    real(dp), allocatable :: height_m(:), potential_v(:), electric_field_v_m(:)
    real(dp), allocatable :: electron_density_m3(:), ion_density_m3(:)
  end type rarefaction_profile

  ! Wind electrons reflected by a monotone potential or absorbed by the wall at wall_v.
  type :: electron_state
    real(dp), allocatable :: density(:), temperature(:), flux_speed(:)
    real(dp) :: wall_v, scale
  end type electron_state

  ! Sheath edge and the ion fluid that leaves it.
  type :: edge_state
    real(dp) :: potential_v, density, speed, flux, energy_ev, pressure_ev, mass
  end type edge_state

contains

  !> Floating potential of a dark absorbing wall and the ion rarefaction wave that feeds its sheath.
  !! Assumes a planar wall, collisionless unmagnetized fluid ions, electrons without normal drift that follow
  !! the potential at once, a quasineutral wave that depends on height / elapsed time only, and no emission
  !! from the wall. With a normal Mach number of one or more no wave forms and the unperturbed ions enter the
  !! sheath directly. SHEATH_NO_PHYSICAL_SOLUTION is returned when the wall would not be below the plasma or
  !! the sheath edge, the ions do not reach the sound speed above the wall, the wave steepens (electron
  !! components of very different temperatures) or the sheath field is not real. A solution does not
  !! establish that the wave is stable.
  subroutine solve_rarefaction_sheath(input, result, status, message)
    type(rarefaction_input), intent(in) :: input
    type(rarefaction_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(electron_state) :: e
    type(edge_state) :: edge
    real(dp), allocatable :: wave(:, :)
    real(dp) :: hottest, wall, update, head, span, field_squared, wall_field_squared, wall_density
    integer :: iteration, j
    logical :: converged

    call clear(result)
    call validate(input, status, message)
    if (status /= SHEATH_OK) return
    hottest = maxval(input%electrons%temperature_ev)
    wall = -40.0_dp*hottest
    converged = .false.
    do iteration = 1, 60
      call make_electrons(input, wall, e)
      call trace_wave(input, e, .false., edge, head, wave, status, message)
      if (status /= SHEATH_OK) return
      call floating_wall(input, edge%flux, hottest, update, status, message)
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
    call make_electrons(input, wall, e)
    call trace_wave(input, e, .true., edge, head, wave, status, message)
    if (status /= SHEATH_OK) return

    ! The field vanishes to third order at a sonic edge, where rounding hides its sign.
    span = edge%potential_v - wall
    wall_field_squared = 0.0_dp
    do j = 0, 96
      field_squared = sheath_field_squared(e, edge, edge%potential_v - span*1.0e-3_dp**(j/96.0_dp))
      if (j == 0) wall_field_squared = field_squared
      if (.not. field_squared > 0.0_dp) then
        status = SHEATH_NO_PHYSICAL_SOLUTION
        message = 'The sheath field is not real between the wall and the edge.'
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
    result%electron_normalization = e%scale
    result%wall_field_v_m = -sqrt(wall_field_squared)
    result%ion_wall_energy_ev = input%ion_mass_kg*(edge%flux/wall_density)**2/(2.0_dp*qe)
    result%edge_debye_length_m = sqrt(eps0/(qe*electron_slope(e, edge%potential_v)))
    result%wave_speed_mps = wave(:, 1)
    result%wave_potential_v = wave(:, 2)
    result%wave_density_m3 = wave(:, 3)
    result%wave_ion_speed_mps = wave(:, 4)
    status = SHEATH_OK
    message = ''
  end subroutine solve_rarefaction_sheath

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
    call make_electrons(input, sheath%wall_potential_v, e)
    edge = make_edge(input, sheath%edge_potential_v, sheath%edge_density_m3, sheath%edge_speed_mps)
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
    status = SHEATH_OK
    message = ''
  end subroutine validate

  subroutine make_electrons(input, wall_v, e)
    type(rarefaction_input), intent(in) :: input
    real(dp), intent(in) :: wall_v
    type(electron_state), intent(out) :: e
    e%density = input%electrons%density_m3
    e%temperature = input%electrons%temperature_ev
    e%flux_speed = sqrt(qe*e%temperature/(2.0_dp*pi*input%electron_mass_kg))
    e%wall_v = wall_v
    e%scale = 1.0_dp
    e%scale = sum(e%density)/electron_density(e, 0.0_dp)
  end subroutine make_electrons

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

  pure real(dp) function electron_density(e, potential_v) result(value)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp) :: depth(size(e%density))
    depth = max(potential_v - e%wall_v, 0.0_dp)/e%temperature
    value = sum(0.5_dp*e%scale*e%density*exp(potential_v/e%temperature)*(1.0_dp + erf(sqrt(depth))))
  end function electron_density

  ! d density / d potential. Infinite at the wall, where the reflected electrons vanish.
  pure real(dp) function electron_slope(e, potential_v) result(value)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp) :: depth(size(e%density)), turning(size(e%density))
    depth = max(potential_v - e%wall_v, 0.0_dp)/e%temperature
    where (depth > 0.0_dp)
      turning = exp(-depth)/sqrt(pi*depth)
    elsewhere
      turning = huge(1.0_dp)
    end where
    value = sum(0.5_dp*e%scale*e%density*exp(potential_v/e%temperature)/e%temperature* &
        (1.0_dp + erf(sqrt(depth)) + turning))
  end function electron_slope

  ! Integral of the density over the potential [eV m^-3], up to a constant.
  pure real(dp) function electron_pressure(e, potential_v) result(value)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp) :: depth(size(e%density))
    depth = max(potential_v - e%wall_v, 0.0_dp)/e%temperature
    value = sum(0.5_dp*e%scale*e%density*e%temperature* &
        (exp(potential_v/e%temperature)*(1.0_dp + erf(sqrt(depth))) - &
        2.0_dp*exp(e%wall_v/e%temperature)*sqrt(depth/pi)))
  end function electron_pressure

  pure real(dp) function electron_wall_flux(e) result(value)
    type(electron_state), intent(in) :: e
    value = sum(e%scale*e%density*e%flux_speed*exp(e%wall_v/e%temperature))
  end function electron_wall_flux

  pure real(dp) function sound_speed(input, e, potential_v) result(value)
    type(rarefaction_input), intent(in) :: input
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    value = sqrt(qe/input%ion_mass_kg*(electron_density(e, potential_v)/electron_slope(e, potential_v) + &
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
    real(dp) :: forward(wave_points, 3)
    logical :: found
    integer :: i

    status = SHEATH_OK
    message = ''
    head = sound_speed(input, e, 0.0_dp)
    if (input%ion_speed_mps >= head) then
      edge = make_edge(input, 0.0_dp, electron_density(e, 0.0_dp), input%ion_speed_mps)
      allocate (wave(0, 4))
      return
    end if
    call gauss_legendre_unit(size(nodes), nodes, weights)
    limit = -e%wall_v*(1.0_dp - 1.0e-12_dp)
    step = 0.25_dp*minval(e%temperature)
    start = 0.0_dp
    speed = input%ion_speed_mps
    do
      finish = min(start + step, limit)
      reached = speed + gain(start, finish)
      if (reached >= sound_speed(input, e, -finish)) exit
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
    sonic = sound_speed(input, e, -depth)
    edge = make_edge(input, -depth, electron_density(e, -depth), sonic)
    if (.not. sample) return

    ! forward: depth, ion speed and sound speed from the head down to the edge.
    forward(1, :) = [0.0_dp, input%ion_speed_mps, head]
    do i = 2, wave_points
      forward(i, 1) = depth*(i - 1)/real(wave_points - 1, dp)
      forward(i, 2) = forward(i - 1, 2) + gain(forward(i - 1, 1), forward(i, 1))
      forward(i, 3) = sound_speed(input, e, -forward(i, 1))
    end do
    forward(wave_points, 2) = forward(wave_points, 3)
    allocate (wave(wave_points, 4))
    do i = 1, wave_points
      associate (row => forward(wave_points + 1 - i, :))
        wave(i, :) = [row(3) - row(2), -row(1), electron_density(e, -row(1)), row(2)]
      end associate
    end do
    if (any(wave(2:, 1) <= wave(:wave_points - 1, 1))) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The wave steepens into a rarefaction shock, which this model does not resolve.'
    end if

  contains

    real(dp) function gain(from, to) result(value)
      real(dp), intent(in) :: from, to
      real(dp) :: x
      integer :: k
      value = 0.0_dp
      do k = 1, size(nodes)
        x = -(from + (to - from)*nodes(k))
        value = value + weights(k)*sound_speed(input, e, x)*electron_slope(e, x)/electron_density(e, x)
      end do
      value = (to - from)*value
    end function gain

    real(dp) function gap(x) result(value)
      real(dp), intent(in) :: x
      value = speed + gain(start, x) - sound_speed(input, e, -x)
    end function gap

  end subroutine trace_wave

  ! Wall potential at which the absorbed electron flux equals the ion flux.
  subroutine floating_wall(input, flux, hottest, wall_v, status, message)
    type(rarefaction_input), intent(in) :: input
    real(dp), intent(in) :: flux, hottest
    real(dp), intent(out) :: wall_v
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: low
    logical :: found

    wall_v = ieee_value(0.0_dp, ieee_quiet_nan)
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'The ion flux exceeds the electron flux: the wall is not below the plasma.'
    if (.not. excess(0.0_dp) > 0.0_dp) return
    low = -hottest
    do while (excess(low) > 0.0_dp)
      low = 2.0_dp*low
      message = 'No floating potential within 10^4 electron temperatures.'
      if (low < -1.0e4_dp*hottest) return
    end do
    call brent_root(excess, low, 0.0_dp, 1.0e-14_dp*hottest, wall_v, found)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'The floating potential was not bracketed.'
    if (.not. found) return
    status = SHEATH_OK
    message = ''

  contains

    real(dp) function excess(trial) result(value)
      real(dp), intent(in) :: trial
      type(electron_state) :: e
      call make_electrons(input, trial, e)
      value = log(electron_wall_flux(e)/flux)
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

  ! First integral of the Poisson equation from the edge, where the field vanishes.
  pure real(dp) function sheath_field_squared(e, edge, potential_v) result(value)
    type(electron_state), intent(in) :: e
    type(edge_state), intent(in) :: edge
    real(dp), intent(in) :: potential_v
    value = 2.0_dp*qe/eps0*(ion_momentum(edge, potential_v) - ion_momentum(edge, edge%potential_v) - &
        (electron_pressure(e, edge%potential_v) - electron_pressure(e, potential_v)))
  end function sheath_field_squared

end module sheath_model_rarefaction
