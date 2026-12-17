! SPDX-License-Identifier: MIT
!> Negative wall in a wind whose normal speed is below the ion sound speed.
!! A wall that absorbs both species meets a uniform plasma at t = 0. Where the ions approach slower than
!! sound, or recede, the wall launches a quasineutral rarefaction wave into the plasma. The wave depends on
!! height / elapsed time alone and ends at the sheath edge, where the ions reach the local sound speed. The
!! Debye sheath below carries the ion flux to the wall, which floats where the electron flux equals the ion
!! flux plus the emitted flux. Electrons are at rest along the normal: each Maxwellian or kappa component
!! enters the wave from above and is reflected by the falling potential or absorbed by the wall. A kappa
!! component keeps only its tail as the potential falls, so its temperature rises down the wave. The wall
!! emits the electrons of input%emission and secondary electrons in proportion to the electrons it absorbs.
!! Where the potential rises monotonically from the wall every emitted electron leaves through the sheath and
!! the wave. Where the wall emits more than such a sheath can carry, a potential minimum with zero field
!! forms in front of the wall and returns the slower emitted electrons (the space-charge-limited state). One
!! factor scales the wind densities so that the plasma above the wave is neutral at 0 V with the escaping
!! electrons in it. Ions are the fluid of the other models, with the pressure coefficient
!! ion_pressure_factor * ion_temperature_ev held constant.
module sheath_model_rarefaction
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use sheath_model_constants, only: dp, i32, pi, eps0, qe, electron_mass, proton_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION, &
      SHEATH_NUMERICAL_FAILURE
  use sheath_model_reservoir, only: reservoir_electrons
  use sheath_model_emission, only: emission_source, DEFAULT_EMISSION, validate_emission, emission_definition, &
      emitted_density, emitted_density_integral
  use sheath_model_ions, only: ion_density_ratio
  use sheath_model_quadrature, only: gauss_legendre_unit, brent_root
  implicit none
  private
  public :: rarefaction_input, rarefaction_secondaries, rarefaction_sheath, rarefaction_profile
  public :: solve_rarefaction_sheath, solve_rarefaction_at_wall, rarefaction_sheath_profile
  public :: sample_rarefaction_profile

  integer, parameter :: wave_points = 257
  ! Field squared left at the potential minimum of a space-charge-limited state, over 2 e n (edge - minimum)
  ! / eps0 at the edge density: small, and positive so that the sheath above the minimum stays real.
  real(dp), parameter :: limit_field = 1.0e-9_dp

  !> Secondary electrons per absorbed electron of energy E at the wall, the Sternglass form
  !! 7.4 peak_yield (E / peak_energy_ev) exp(-2 sqrt(E / peak_energy_ev)), which reaches peak_yield at
  !! peak_energy_ev. peak_yield is the value for the incident angles of the wind (for isotropic incidence about
  !! twice the yield at normal incidence); zero turns the secondaries off. They leave the wall as a half
  !! Maxwellian of temperature_ev.
  type :: rarefaction_secondaries
    real(dp) :: peak_yield = 0.0_dp
    real(dp) :: peak_energy_ev = 350.0_dp
    real(dp) :: temperature_ev = 3.0_dp
  end type rarefaction_secondaries

  !> Plasma above an absorbing wall and the electrons the wall emits (none by default). The ion density is
  !! the sum of the electron densities. ion_speed_mps is the normal speed of the unperturbed ions, positive
  !! toward the wall and negative where the wall faces away from the flow. The electron components are
  !! Maxwellians or kappa distributions (kappa above 1.5) without drift.
  type :: rarefaction_input
    type(reservoir_electrons), allocatable :: electrons(:)
    type(emission_source) :: emission = DEFAULT_EMISSION
    type(rarefaction_secondaries) :: secondaries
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
  !! electron_flux_m2_s is the wind electron flux absorbed by the wall, emitted_flux_m2_s the flux leaving the
  !! wall (input%emission and the secondaries) and escaping_flux_m2_s the part of it that reaches the plasma.
  !! minimum_potential_v is the lowest potential: the wall itself where the potential is monotone, and then
  !! every emitted electron escapes; in the space-charge-limited state it lies below the wall, in front of it.
  !! secondary_yield is the number of secondaries per absorbed electron. net_current_a_m2 is the conventional
  !! current away from the wall, zero for a floating wall. wall_field_v_m is positive outward.
  !! ion_wall_energy_ev is the kinetic energy of the ion fluid at the wall. edge_debye_length_m uses the
  !! electron screening at the edge. After a failure the scalars are NaN and the arrays are not allocated.
  type :: rarefaction_sheath
    real(dp) :: normal_mach, wall_potential_v, edge_potential_v, edge_density_m3, edge_speed_mps
    real(dp) :: ion_flux_m2_s, electron_flux_m2_s, emitted_flux_m2_s, net_current_a_m2
    real(dp) :: electron_normalization, wall_field_v_m, ion_wall_energy_ev, edge_debye_length_m
    real(dp) :: minimum_potential_v, escaping_flux_m2_s, secondary_yield
    real(dp), allocatable :: wave_speed_mps(:), wave_potential_v(:), wave_density_m3(:), wave_ion_speed_mps(:)
  end type rarefaction_sheath

  !> Debye sheath between the lowest potential and the sheath edge. E is positive outward.
  type :: rarefaction_profile
    real(dp), allocatable :: height_m(:), potential_v(:), electric_field_v_m(:)
    real(dp), allocatable :: electron_density_m3(:), ion_density_m3(:)
  end type rarefaction_profile

  ! Wind electrons reflected by a monotone potential or absorbed at its lowest point wall_v, and the emitted
  ! electrons that pass that point: a half Maxwellian of density emitted_half there, or bins between the
  ! normal energies emitted_edges that each carry emitted_bins = flux / sqrt(2 e / m_e). The wall itself is
  ! barrier volts above wall_v. A kappa component has kappa > 0, the energy scale spread = kappa * core
  ! temperature, beta = B(kappa - 1/2, 1/2) and floor_flux, its flux through wall_v at unit normalization
  ! over sqrt(2 e / m_e). The secondaries pass wall_v as a half Maxwellian of density secondary_half.
  type :: electron_state
    type(emission_source) :: source = DEFAULT_EMISSION
    real(dp) :: electron_mass_kg = electron_mass
    real(dp), allocatable :: density(:), temperature(:), flux_speed(:), kappa(:), spread(:), beta(:)
    real(dp), allocatable :: floor_flux(:)
    real(dp), allocatable :: emitted_edges(:), emitted_bins(:), wall_bin_term(:), wall_boltzmann(:)
    real(dp) :: wall_v, scale, emitted_flux, emitted_half, emitted_temperature, wall_emitted_flux, barrier
    real(dp) :: peak_yield, peak_energy, secondary_temperature, half_per_flux, speed_unit
    real(dp) :: secondary_flux, secondary_half, mean_yield
    real(dp) :: nodes(16), weights(16)
    logical :: binned, general
  end type electron_state

  ! Sheath edge and the ion fluid that leaves it.
  type :: edge_state
    real(dp) :: potential_v, density, speed, flux, energy_ev, pressure_ev, mass
    real(dp) :: momentum_at_edge, pressure_at_edge
  end type edge_state

contains

  !> Floating potential of an absorbing wall and the ion rarefaction wave that feeds its sheath.
  !! Assumes a planar wall, collisionless unmagnetized fluid ions, electrons without normal drift that follow
  !! the potential at once and a quasineutral wave that depends on height / elapsed time only. With a normal
  !! Mach number of one or more no wave forms and the unperturbed ions enter the sheath directly. The state
  !! in which the potential rises monotonically from the wall is taken when it exists. Otherwise, with
  !! positive emission or secondaries, the space-charge-limited state is returned: the potential minimum in
  !! front of the wall has zero field and the wall sits above it by the barrier that returns the excess
  !! emitted electrons. That state assumes that nothing fills the minimum with cold ions.
  !! SHEATH_NO_PHYSICAL_SOLUTION is returned when neither state exists: the wall would not be below the plasma
  !! or the sheath edge, the ions do not reach the sound speed above the wall, the wave steepens (electron
  !! components of very different temperatures), the emitted electrons outweigh the wind, or the field between
  !! the wall and the minimum is not real. A solution does
  !! not establish that the wave is stable, and other floating potentials can exist above the one returned.
  !! With monotone the space-charge-limited state is not looked for.
  subroutine solve_rarefaction_sheath(input, result, status, message, monotone)
    type(rarefaction_input), intent(in) :: input
    type(rarefaction_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    logical, intent(in), optional :: monotone
    type(rarefaction_input) :: base
    type(rarefaction_sheath) :: start
    real(dp), allocatable :: edges(:), flux(:)
    real(dp) :: emitted, temperature, reference, top_ev
    logical :: binned, limit, secondaries

    call clear(result)
    call validate(input, status, message)
    if (status /= SHEATH_OK) return
    limit = .true.
    if (present(monotone)) limit = .not. monotone
    call emission_definition(input%emission, input%electron_mass_kg, binned, emitted, temperature, edges, flux)
    secondaries = input%secondaries%peak_yield > 0.0_dp
    if (.not. secondaries) then
      call floating_state(input, 0.0_dp, result, status, message)
      if (status /= SHEATH_NO_PHYSICAL_SOLUTION .or. .not. limit) return
      if (.not. emitted > 0.0_dp) return
    end if

    ! The emission that a barrier can return is switched on from zero. The wall without it has a state
    ! whenever any exists, and the secondaries, which follow the absorbed electrons, cannot be traced from
    ! an arbitrary trial wall: the wave ends where they dominate the electron density.
    base = input
    base%secondaries%peak_yield = 0.0_dp
    reference = 0.0_dp
    top_ev = 0.0_dp
    if (secondaries) reference = input%secondaries%temperature_ev
    if (emitted > 0.0_dp) then
      base%emission = DEFAULT_EMISSION
      if (binned) then
        temperature = input%emission%mean_normal_energy()
        top_ev = edges(size(edges))
      end if
      reference = max(reference, temperature)
    end if
    call floating_state(base, 0.0_dp, start, status, message)
    if (status /= SHEATH_OK) return
    call follow_emission(input, base, reference, top_ev, binned .and. .not. secondaries, &
        start%minimum_potential_v, limit, result, status, message)
  end subroutine solve_rarefaction_sheath

  ! Map the continuation factor in (0, 1] to the wall-to-minimum potential barrier [V].
  ! For bounded binned emission without secondaries, map (0, 1] onto [0, top_ev) smoothly without underflow.
  pure real(dp) function trial_barrier(bounded_bins, reference, top_ev, factor) result(barrier)
    logical, intent(in) :: bounded_bins
    real(dp), intent(in) :: reference, top_ev, factor
    real(dp) :: u
    if (.not. bounded_bins) then
      barrier = -reference*log(factor)
    else
      u = reference*(1.0_dp/sqrt(factor) - 1.0_dp)
      barrier = top_ev*u/(top_ev + u)
    end if
  end function trial_barrier

  ! From the floating wall of base, without the returnable emission, to the state of input. The escape factor
  ! goes from zero to one in steps; at each the lowest potential that floats is found from the last one. If
  ! the field there stays real up to one, the wall is the lowest potential. Otherwise the field vanishes at a
  ! smaller factor, the space-charge-limited state, which the two conditions together then fix.
  subroutine follow_emission(input, base, reference, top_ev, bounded_bins, start_v, limit, result, status, message)
    type(rarefaction_input), intent(in) :: input, base
    real(dp), intent(in) :: reference, top_ev, start_v
    logical, intent(in) :: bounded_bins, limit
    type(rarefaction_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: factor, floor_v, field, trial, next_v, next_field, step, rate, x(2), high_factor, min_step
    logical :: found
    integer :: i

    call clear(result)
    factor = 0.0_dp
    high_factor = 1.0_dp
    floor_v = start_v
    field = huge(1.0_dp)
    rate = 0.0_dp
    step = 1.0_dp/16.0_dp
    do i = 1, 400
      if (factor >= 1.0_dp) exit
      trial = min(factor + step, 1.0_dp)
      call floating_floor(input, base, reference, top_ev, bounded_bins, trial, &
          floor_v + rate*(trial - factor), next_v, next_field, found)
      if (found) found = next_field > 0.0_dp
      if (found) then
        rate = (next_v - floor_v)/(trial - factor)
        factor = trial
        floor_v = next_v
        field = next_field
        step = min(2.0_dp*step, 0.125_dp)
      else
        high_factor = min(high_factor, trial)
        step = 0.5_dp*step
        min_step = merge(1.0e-6_dp, 1.0e-12_dp, factor > 0.0_dp)
        ! Close enough to the vanishing field for the refinement, or no further progress.
        if (step < min_step .or. (field < 0.05_dp .and. step < 1.0e-2_dp)) exit
      end if
    end do
    if (factor >= 1.0_dp) then
      call state_at_wall(input, floor_v, 0.0_dp, result, status, message)
      return
    end if
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'The wall emits more than a sheath that rises from it can carry: a potential minimum forms in '// &
        'front of the wall.'
    if (.not. limit .or. .not. factor > 0.0_dp) return
    message = 'The space-charge-limited state was not found.'
    call polish_limited(input, base, reference, top_ev, bounded_bins, floor_v, factor, x, found)
    if (.not. found) call brent_limited(input, base, reference, top_ev, bounded_bins, floor_v, &
        factor, high_factor, x, found)
    if (.not. found) return
    call state_at_wall(input, x(1), trial_barrier(bounded_bins, reference, top_ev, x(2)), result, status, message)
  end subroutine follow_emission

  ! Lowest potential that floats at the escape factor, by the secant method from guess, and the field there.
  subroutine floating_floor(input, base, reference, top_ev, bounded_bins, factor, guess, floor_v, field, found)
    type(rarefaction_input), intent(in) :: input, base
    real(dp), intent(in) :: reference, top_ev, factor, guess
    logical, intent(in) :: bounded_bins
    real(dp), intent(out) :: floor_v, field
    logical, intent(out) :: found
    real(dp) :: a, b, ra(2), rb(2), rn(2), next, change
    logical :: valid
    integer :: i, k

    found = .false.
    floor_v = guess
    field = 0.0_dp
    a = guess
    call limited_residual(input, base, reference, top_ev, bounded_bins, a, factor, ra, valid)
    if (.not. valid) return
    b = a + 1.0e-4_dp*max(1.0_dp, abs(a))
    call limited_residual(input, base, reference, top_ev, bounded_bins, b, factor, rb, valid)
    if (.not. valid) return
    do i = 1, 40
      if (abs(rb(1)) <= 1.0e-12_dp) then
        found = .true.
        floor_v = b
        field = rb(2) + limit_field
        return
      end if
      if (rb(1) == ra(1)) return
      change = -rb(1)*(b - a)/(rb(1) - ra(1))
      do k = 1, 8
        next = b + change
        call limited_residual(input, base, reference, top_ev, bounded_bins, next, factor, rn, valid)
        if (valid) exit
        ! Outside the model (no sonic point, or above the edge): a shorter step from the last valid point.
        change = 0.5_dp*change
      end do
      if (.not. valid) return
      a = b
      ra = rb
      b = next
      rb = rn
    end do
  end subroutine floating_floor

  ! Space-charge-limited state from a nearby valid one: the lowest potential and the escape factor that make
  ! the wall float and leave the field at the minimum at limit_field of its scale, by Newton steps on the two
  ! conditions together. Each evaluation traces one wave.
  subroutine polish_limited(input, base, reference, top_ev, bounded_bins, floor_v, factor, x, found)
    type(rarefaction_input), intent(in) :: input, base
    real(dp), intent(in) :: reference, top_ev, floor_v, factor
    logical, intent(in) :: bounded_bins
    real(dp), intent(out) :: x(2)
    logical, intent(out) :: found
    real(dp) :: trial(2), r(2), ra(2), rb(2), rt(2), h(2), jacobian(2, 2), step(2), determinant, damping
    logical :: valid
    integer :: iteration, k

    found = .false.
    x = [floor_v, factor]
    call limited_residual(input, base, reference, top_ev, bounded_bins, x(1), x(2), r, valid)
    if (.not. valid) return
    do iteration = 1, 40
      found = abs(r(1)) <= 1.0e-12_dp .and. abs(r(2)) <= 1.0e-2_dp*limit_field
      if (found) return
      h = 1.0e-6_dp*[max(1.0_dp, abs(x(1))), -x(2)]
      call limited_residual(input, base, reference, top_ev, bounded_bins, x(1) + h(1), x(2), ra, valid)
      if (.not. valid) return
      call limited_residual(input, base, reference, top_ev, bounded_bins, x(1), x(2) + h(2), rb, valid)
      if (.not. valid) return
      jacobian(:, 1) = (ra - r)/h(1)
      jacobian(:, 2) = (rb - r)/h(2)
      determinant = jacobian(1, 1)*jacobian(2, 2) - jacobian(1, 2)*jacobian(2, 1)
      if (.not. (ieee_is_finite(determinant) .and. determinant /= 0.0_dp)) return
      step = -[jacobian(2, 2)*r(1) - jacobian(1, 2)*r(2), jacobian(1, 1)*r(2) - jacobian(2, 1)*r(1)]/determinant
      damping = 1.0_dp
      do k = 1, 12
        trial = x + damping*step
        call limited_residual(input, base, reference, top_ev, bounded_bins, trial(1), trial(2), rt, valid)
        if (valid) valid = sum(rt**2) < sum(r**2)
        if (valid) exit
        damping = 0.5_dp*damping
      end do
      if (.not. valid) return
      x = trial
      r = rt
    end do
  end subroutine polish_limited

  ! Bracketed 1D fallback when the vanishing-field root crosses a sharp bin edge where the finite-difference
  ! Jacobian jumps.
  subroutine brent_limited(input, base, reference, top_ev, bounded_bins, start_v, low_in, high_in, x, found)
    type(rarefaction_input), intent(in) :: input, base
    real(dp), intent(in) :: reference, top_ev, start_v, low_in, high_in
    logical, intent(in) :: bounded_bins
    real(dp), intent(out) :: x(2)
    logical, intent(out) :: found
    real(dp) :: lo, hi, mid, v_lo, v_hi, v_mid, fld, root_f, r(2)
    logical :: ok, valid
    integer :: k

    found = .false.
    x = [start_v, low_in]
    lo = low_in
    v_lo = start_v
    do k = 1, 24
      call floating_floor(input, base, reference, top_ev, bounded_bins, lo, v_lo, v_mid, fld, ok)
      if (ok .and. fld > limit_field) then
        v_lo = v_mid
        exit
      end if
      lo = 0.5_dp*lo
    end do
    if (.not. (ok .and. fld > limit_field)) return
    hi = max(high_in, min(1.0_dp, lo*1.0625_dp))
    do k = 1, 40
      call floating_floor(input, base, reference, top_ev, bounded_bins, hi, v_lo, v_hi, fld, ok)
      if (ok .and. fld <= limit_field) exit
      mid = 0.5_dp*(lo + hi)
      call floating_floor(input, base, reference, top_ev, bounded_bins, mid, v_lo, v_mid, fld, ok)
      if (ok .and. fld > limit_field) then
        lo = mid
        v_lo = v_mid
      else
        hi = mid
      end if
    end do
    if (.not. (ok .and. fld <= limit_field)) return
    call brent_root(field_gap, lo, hi, 1.0e-14_dp*max(lo, 1.0e-12_dp), root_f, found)
    if (.not. found) return
    call floating_floor(input, base, reference, top_ev, bounded_bins, root_f, v_lo, v_mid, fld, found)
    if (.not. found) return
    call limited_residual(input, base, reference, top_ev, bounded_bins, v_mid, root_f, r, valid)
    found = valid .and. abs(r(1)) <= 1.0e-11_dp .and. abs(r(2)) <= 5.0e-2_dp*limit_field
    if (found) x = [v_mid, root_f]
  contains
    real(dp) function field_gap(trial_f) result(gap)
      real(dp), intent(in) :: trial_f
      real(dp) :: v_f, f_f
      logical :: ok_f
      call floating_floor(input, base, reference, top_ev, bounded_bins, trial_f, v_lo, v_f, f_f, ok_f)
      if (ok_f) then
        v_lo = v_f
        gap = f_f - limit_field
      else
        gap = -limit_field
      end if
    end function field_gap
  end subroutine brent_limited

  ! Floating condition and field at the lowest potential floor_v for the escape factor:
  ! the logarithm of the collected electron flux over the ion and escaping emitted
  ! flux, and the field squared over 2 e n (edge - floor) / eps0 at the edge density, less limit_field.
  ! At factor zero nothing returnable escapes and base stands for input.
  subroutine limited_residual(input, base, reference, top_ev, bounded_bins, floor_v, factor, residual, valid)
    type(rarefaction_input), intent(in) :: input, base
    real(dp), intent(in) :: reference, top_ev, floor_v, factor
    logical, intent(in) :: bounded_bins
    real(dp), intent(out) :: residual(2)
    logical, intent(out) :: valid
    type(electron_state) :: e
    type(edge_state) :: edge
    real(dp), allocatable :: wave(:, :)
    character(len=256) :: message
    integer(i32) :: status
    real(dp) :: head, net

    valid = .false.
    residual = 0.0_dp
    if (.not. (factor >= 0.0_dp .and. factor <= 1.0_dp .and. floor_v < 0.0_dp)) return
    if (factor > 0.0_dp) then
      call make_electrons(input, floor_v, trial_barrier(bounded_bins, reference, top_ev, factor), e, status, message)
    else
      call make_electrons(base, floor_v, 0.0_dp, e, status, message)
    end if
    if (status /= SHEATH_OK) return
    call trace_wave(input, e, .false., edge, head, wave, status, message)
    if (status /= SHEATH_OK) return
    if (.not. floor_v < edge%potential_v) return
    net = electron_wall_flux(e) - e%secondary_flux
    if (.not. net > 0.0_dp) return
    call field_reference(e, edge)
    residual(1) = log(net/(edge%flux + e%emitted_flux))
    residual(2) = sheath_field_squared(e, edge, floor_v)*eps0/ &
        (2.0_dp*qe*edge%density*(edge%potential_v - floor_v)) - limit_field
    valid = all(ieee_is_finite(residual))
  end subroutine limited_residual

  ! Floating state whose lowest potential lies barrier volts below the wall (zero: the wall is the lowest).
  subroutine floating_state(input, barrier, result, status, message)
    type(rarefaction_input), intent(in) :: input
    real(dp), intent(in) :: barrier
    type(rarefaction_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(electron_state) :: e
    type(edge_state) :: edge
    real(dp), allocatable :: wave(:, :)
    real(dp) :: hottest, wall, update, head
    integer :: iteration
    logical :: converged, starved, traced

    call clear(result)
    hottest = maxval(input%electrons%temperature_ev)
    wall = -40.0_dp*hottest
    converged = .false.
    traced = .false.
    do iteration = 1, 60
      call make_electrons(input, wall, barrier, e, status, message)
      if (status /= SHEATH_OK) return
      call trace_wave(input, e, .false., edge, head, wave, status, message, starved)
      ! A first trial above the sonic point of the wave (ions that recede fast, or a kappa tail): start lower.
      if (starved .and. .not. traced .and. wall > -1.0e4_dp*hottest) then
        wall = 2.0_dp*wall
        cycle
      end if
      if (status /= SHEATH_OK) return
      traced = .true.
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
    call state_at_wall(input, wall, barrier, result, status, message)
  end subroutine floating_state

  !> The same sheath and wave for a wall held at wall_potential_v [V], with the wall current left free:
  !! net_current_a_m2 of the result is the current the wall draws. The wall must lie below the plasma and the
  !! sheath edge, and only the state in which the wall is the lowest potential is solved. Statuses are those
  !! of solve_rarefaction_sheath.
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
    call state_at_wall(input, wall_potential_v, 0.0_dp, result, status, message)
  end subroutine solve_rarefaction_at_wall

  ! Sheath edge, wave and sheath field for the lowest potential held at wall, barrier volts below the wall.
  subroutine state_at_wall(input, wall, barrier, result, status, message)
    type(rarefaction_input), intent(in) :: input
    real(dp), intent(in) :: wall, barrier
    type(rarefaction_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(electron_state) :: e
    type(edge_state) :: edge
    real(dp), allocatable :: wave(:, :)
    real(dp) :: head, span, field_squared, wall_field_squared, wall_density, density, slope
    integer :: j

    call clear(result)
    call make_electrons(input, wall, barrier, e, status, message)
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
    wall_density = edge%density*ion_ratio(edge, wall + barrier)
    result%normal_mach = input%ion_speed_mps/head
    result%wall_potential_v = wall + barrier
    result%minimum_potential_v = wall
    result%edge_potential_v = edge%potential_v
    result%edge_density_m3 = edge%density
    result%edge_speed_mps = edge%speed
    result%ion_flux_m2_s = edge%flux
    result%electron_flux_m2_s = electron_wall_flux(e)
    result%secondary_yield = e%mean_yield
    result%escaping_flux_m2_s = e%emitted_flux + e%secondary_flux
    result%emitted_flux_m2_s = result%escaping_flux_m2_s
    if (barrier > 0.0_dp) result%emitted_flux_m2_s = e%wall_emitted_flux + e%mean_yield*result%electron_flux_m2_s
    result%net_current_a_m2 = qe*(result%electron_flux_m2_s - edge%flux - result%escaping_flux_m2_s)
    result%electron_normalization = e%scale
    result%wall_field_v_m = -sqrt(wall_field_squared)
    if (barrier > 0.0_dp) then
      do j = 1, 32
        field_squared = inner_field_squared(e, edge, barrier*(j/32.0_dp)**2)
        if (.not. field_squared > 0.0_dp) then
          status = SHEATH_NO_PHYSICAL_SOLUTION
          message = 'The field is not real between the wall and the minimum.'
          return
        end if
      end do
      result%wall_field_v_m = sqrt(field_squared)
    end if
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

  !> Sheath of a solution from its lowest potential to within closest of the voltage span up to the edge
  !! (default 1e-3), on points potentials (default 200). The lowest potential is the wall, except in the
  !! space-charge-limited state, where heights are measured from the potential minimum and the thin layer
  !! between the wall and the minimum is not returned. The approach to a sonic edge is algebraic, so the edge
  !! has no finite height and the last point is not a fitted edge location. input must be the one the solution
  !! came from. With wall_points > 0, prepend that many points in a return layer when present,
  !! measuring all heights from the wall even in the space-charge-limited state.
  subroutine rarefaction_sheath_profile(input, sheath, profile, status, message, points, closest, wall_points)
    type(rarefaction_input), intent(in) :: input
    type(rarefaction_sheath), intent(in) :: sheath
    type(rarefaction_profile), intent(out) :: profile
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer, intent(in), optional :: points, wall_points
    real(dp), intent(in), optional :: closest
    call sample_rarefaction_profile(input, sheath, profile, status, message, points, closest, wall_points)
  end subroutine rarefaction_sheath_profile

  ! Internal sampler. A monotone matching plane needs the same knots only through
  ! the first knot above the plane, but the field must still be real over the grid.
  subroutine sample_rarefaction_profile(input, sheath, profile, status, message, points, closest, wall_points, height_limit)
    type(rarefaction_input), intent(in) :: input
    type(rarefaction_sheath), intent(in) :: sheath
    type(rarefaction_profile), intent(out) :: profile
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer, intent(in), optional :: points, wall_points
    real(dp), intent(in), optional :: closest
    real(dp), intent(in), optional :: height_limit
    type(electron_state) :: e
    type(edge_state) :: edge
    real(dp), allocatable :: below(:), field_squared(:), height(:)
    real(dp) :: nodes(12), weights(12), nearest, span, inner
    integer :: n, i, m

    m = 0
    if (present(wall_points)) m = wall_points
    n = 200
    nearest = 1.0e-3_dp
    if (present(points)) n = points
    if (present(closest)) nearest = closest
    call validate(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require at least two points, 0 < closest < 1 and a solved sheath.'
    if (m < 0 .or. n < 2 .or. .not. (nearest > 0.0_dp .and. nearest < 1.0_dp)) return
    if (.not. (ieee_is_finite(sheath%minimum_potential_v) .and. ieee_is_finite(sheath%wall_potential_v) .and. &
        sheath%minimum_potential_v < sheath%edge_potential_v .and. &
        sheath%minimum_potential_v <= sheath%wall_potential_v)) return
    call make_electrons(input, sheath%minimum_potential_v, sheath%wall_potential_v - sheath%minimum_potential_v, &
        e, status, message)
    if (status /= SHEATH_OK) return
    edge = make_edge(input, sheath%edge_potential_v, sheath%edge_density_m3, sheath%edge_speed_mps)
    call field_reference(e, edge)
    span = sheath%edge_potential_v - sheath%minimum_potential_v
    allocate (below(n), field_squared(n))
    do i = 1, n
      inner = (i - 1)/real(n - 1, dp)
      if (m > 0 .and. e%barrier > 0) inner = inner**2
      below(i) = span*nearest**inner
      field_squared(i) = sheath_field_squared(e, edge, edge%potential_v - below(i))
    end do
    if (any(.not. field_squared > 0.0_dp)) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The sheath field vanishes below the requested point.'
      return
    end if
    call gauss_legendre_unit(size(nodes), nodes, weights)
    allocate (height(n))
    height(1) = 0.0_dp
    if (present(height_limit)) then
      do i = 1, n - 1
        height(i + 1) = height(i) + panel_height(i)
        if (height(i + 1) > height_limit) exit
      end do
      n = min(n, i + 1)
    else
      ! Quadrature on disjoint intervals is independent. Sum in the original order.
      !$omp parallel do schedule(static)
      do i = 1, n - 1
        height(i + 1) = panel_height(i)
      end do
      !$omp end parallel do
      do i = 1, n - 1
        height(i + 1) = height(i) + height(i + 1)
      end do
    end if
    allocate (profile%potential_v(n), profile%electric_field_v_m(n))
    allocate (profile%electron_density_m3(n), profile%ion_density_m3(n))
    profile%height_m = height(:n)
    do i = 1, n
      profile%potential_v(i) = edge%potential_v - below(i)
      profile%electron_density_m3(i) = electron_density(e, profile%potential_v(i))
      profile%ion_density_m3(i) = edge%density*ion_ratio(edge, profile%potential_v(i))
    end do
    profile%electric_field_v_m = -sqrt(field_squared(:n))
    status = SHEATH_OK
    message = ''
    if (m > 0 .and. e%barrier > 0) call prepend_inner_profile(e, edge, profile, m, status, message)
  contains
    pure real(dp) function panel_height(j) result(dz)
      integer, intent(in) :: j
      real(dp) :: log_step, total, offset
      integer :: k
      log_step = log(below(j + 1)/below(j))
      total = 0.0_dp
      do k = 1, size(nodes)
        offset = below(j)*exp(log_step*nodes(k))
        total = total + weights(k)*offset/sqrt(sheath_field_squared(e, edge, edge%potential_v - offset))
      end do
      dz = -log_step*total
    end function panel_height
  end subroutine sample_rarefaction_profile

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
    result%minimum_potential_v = nan
    result%escaping_flux_m2_s = nan
    result%secondary_yield = nan
  end subroutine clear

  subroutine validate(input, status, message)
    type(rarefaction_input), intent(in) :: input
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    status = SHEATH_INVALID_ARGUMENT
    message = 'The rarefaction wind requires electron components without drift: Maxwellians (kappa 0) or '// &
        'kappa distributions with kappa above 1.5.'
    if (.not. allocated(input%electrons)) return
    if (size(input%electrons) == 0) return
    if (any(input%electrons%drift_mps /= 0.0_dp)) return
    if (.not. all(input%electrons%kappa == 0.0_dp .or. &
        (ieee_is_finite(input%electrons%kappa) .and. input%electrons%kappa > 1.5_dp))) return
    message = 'Electron densities and temperatures must be positive and finite.'
    if (.not. all(ieee_is_finite(input%electrons%density_m3) .and. input%electrons%density_m3 > 0.0_dp .and. &
        ieee_is_finite(input%electrons%temperature_ev) .and. input%electrons%temperature_ev > 0.0_dp)) return
    message = 'Require a finite ion speed, a nonnegative ion temperature and positive pressure factor and masses.'
    if (.not. all(ieee_is_finite([input%ion_speed_mps, input%ion_temperature_ev, input%ion_pressure_factor, &
        input%ion_mass_kg, input%electron_mass_kg]))) return
    if (input%ion_temperature_ev < 0.0_dp .or. &
        min(input%ion_pressure_factor, input%ion_mass_kg, input%electron_mass_kg) <= 0.0_dp) return
    message = 'Secondaries require a finite nonnegative peak yield and positive peak energy and temperature.'
    associate (secondaries => input%secondaries)
      if (.not. all(ieee_is_finite([secondaries%peak_yield, secondaries%peak_energy_ev, &
          secondaries%temperature_ev]))) return
      if (secondaries%peak_yield < 0.0_dp .or. &
          min(secondaries%peak_energy_ev, secondaries%temperature_ev) <= 0.0_dp) return
    end associate
    call validate_emission(input%emission, status, message)
  end subroutine validate

  subroutine make_electrons(input, wall_v, barrier, e, status, message)
    type(rarefaction_input), intent(in) :: input
    real(dp), intent(in) :: wall_v, barrier
    type(electron_state), intent(out) :: e
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: edges(:), flux(:)
    integer :: i, first, n
    e%source = input%emission
    e%electron_mass_kg = input%electron_mass_kg
    e%density = input%electrons%density_m3
    e%temperature = input%electrons%temperature_ev
    e%kappa = input%electrons%kappa
    e%spread = e%kappa*e%temperature
    e%flux_speed = sqrt(qe*e%temperature/(2.0_dp*pi*input%electron_mass_kg))
    allocate (e%beta(size(e%kappa)), e%floor_flux(size(e%kappa)))
    e%beta = 0.0_dp
    e%speed_unit = sqrt(2.0_dp*qe/input%electron_mass_kg)
    do i = 1, size(e%kappa)
      if (e%kappa(i) == 0.0_dp) cycle
      e%beta(i) = exp(log_gamma(e%kappa(i) - 0.5_dp) + log_gamma(0.5_dp) - log_gamma(e%kappa(i)))
      e%flux_speed(i) = sqrt(2.0_dp*qe*e%spread(i)/input%electron_mass_kg)/ &
          (2.0_dp*(e%kappa(i) - 1.0_dp)*e%beta(i))
    end do
    call emission_definition(input%emission, input%electron_mass_kg, e%binned, e%emitted_flux, &
        e%emitted_temperature, edges, flux)
    e%barrier = barrier
    e%wall_emitted_flux = e%emitted_flux
    if (.not. e%binned) then
      if (barrier > 0.0_dp) e%emitted_flux = e%emitted_flux*exp(-barrier/e%emitted_temperature)
      e%emitted_half = e%emitted_flux*sqrt(pi*input%electron_mass_kg/(2.0_dp*qe*e%emitted_temperature))
      allocate (e%emitted_edges(0), e%emitted_bins(0))
    else
      e%emitted_half = 0.0_dp
      if (barrier <= 0.0_dp) then
        e%emitted_edges = edges
        e%emitted_bins = flux/e%speed_unit
      else
        n = size(flux)
        first = 1
        do while (first <= n)
          if (edges(first + 1) > barrier) exit
          first = first + 1
        end do
        if (first > n) then
          e%emitted_flux = 0.0_dp
          allocate (e%emitted_edges(1), e%emitted_bins(0))
          e%emitted_edges(1) = 0.0_dp
        else
          allocate (e%emitted_edges(n - first + 2), e%emitted_bins(n - first + 1))
          e%emitted_edges(1) = max(edges(first) - barrier, 0.0_dp)
          e%emitted_edges(2:) = edges(first + 1:) - barrier
          e%emitted_bins(1) = flux(first)*(edges(first + 1) - max(edges(first), barrier))/ &
              (edges(first + 1) - edges(first))
          if (first < n) e%emitted_bins(2:) = flux(first + 1:)
          e%emitted_flux = sum(e%emitted_bins)
          e%emitted_bins = e%emitted_bins/e%speed_unit
        end if
      end if
    end if
    e%peak_yield = input%secondaries%peak_yield
    e%peak_energy = input%secondaries%peak_energy_ev
    e%secondary_temperature = input%secondaries%temperature_ev
    e%half_per_flux = sqrt(pi*input%electron_mass_kg/(2.0_dp*qe*e%secondary_temperature))
    e%general = e%peak_yield > 0.0_dp .or. any(e%kappa /= 0.0_dp)
    call gauss_legendre_unit(size(e%nodes), e%nodes, e%weights)
    call set_wall(e, wall_v)
    status = SHEATH_OK
    message = ''
    if (e%scale > 0.0_dp) return
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'The emitted electrons alone exceed the ion density above the wave.'
  end subroutine make_electrons

  ! A new trial of the lowest potential changes the normalization and the secondaries, which follow the
  ! absorbed electrons, but not the incident wind or emission bins.
  pure subroutine set_wall(e, wall_v)
    type(electron_state), intent(inout) :: e
    real(dp), intent(in) :: wall_v
    real(dp) :: wind, source, gain, weight(size(e%density)), exponent(size(e%density))
    integer :: i
    e%wall_v = wall_v
    e%scale = 1.0_dp
    e%secondary_flux = 0.0_dp
    e%secondary_half = 0.0_dp
    e%mean_yield = 0.0_dp
    gain = 0.0_dp
    do i = 1, size(e%density)
      exponent(i) = wall_exponent(e, i)
      if (e%kappa(i) /= 0.0_dp) e%floor_flux(i) = e%density(i)*e%flux_speed(i)*exp(exponent(i))/e%speed_unit
    end do
    if (e%peak_yield > 0.0_dp) then
      ! Weights relative to the largest flux, so that the mean survives a flux that underflows.
      exponent = exponent + log(e%density*e%flux_speed)
      weight = exp(exponent - maxval(exponent))
      do i = 1, size(e%density)
        if (weight(i) > 0.0_dp) e%mean_yield = e%mean_yield + weight(i)*component_yield(e, i)
      end do
      e%mean_yield = e%mean_yield/sum(weight)
      gain = e%mean_yield*exp(-e%barrier/e%secondary_temperature)*sum(exp(exponent))
    end if
    call wind_response(e, 0.0_dp, wind)
    call emission_response(e, 0.0_dp, source)
    e%scale = (sum(e%density) - source)/ &
        (wind + gain*e%half_per_flux*erfc_scaled(sqrt(max(-wall_v, 0.0_dp)/e%secondary_temperature)))
    e%secondary_flux = e%scale*gain
    e%secondary_half = e%secondary_flux*e%half_per_flux
  end subroutine set_wall

  ! Logarithm of the absorbed flux of component i at the lowest potential over its value at 0 V.
  pure real(dp) function wall_exponent(e, i) result(value)
    type(electron_state), intent(in) :: e
    integer, intent(in) :: i
    if (e%kappa(i) == 0.0_dp) then
      value = e%wall_v/e%temperature(i)
    else
      value = (1.0_dp - e%kappa(i))*log(1.0_dp - e%wall_v/e%spread(i))
    end if
  end function wall_exponent

  ! Sternglass yield averaged over the flux of component i at the wall. The flux at the lowest potential is
  ! isotropic over the inward hemisphere, with the energy weight E exp(-E / T) or E (1 + E / s)^(-kappa - 1),
  ! s the energy scale there; the electrons gain the barrier before they reach the wall.
  pure real(dp) function component_yield(e, i) result(value)
    type(electron_state), intent(in) :: e
    integer, intent(in) :: i
    real(dp), parameter :: thermal(5) = [0.0_dp, 1.0_dp, 4.0_dp, 12.0_dp, 40.0_dp]
    real(dp), parameter :: root(6) = [0.0_dp, 0.6_dp, 1.8_dp, 2.8_dp, 3.9_dp, 6.5_dp]
    real(dp) :: x, half_log, ratio, scale, kappa
    integer :: panel, k
    value = 0.0_dp
    if (e%kappa(i) == 0.0_dp) then
      do panel = 1, size(thermal) - 1
        do k = 1, size(e%nodes)
          x = thermal(panel) + (thermal(panel + 1) - thermal(panel))*e%nodes(k)
          value = value + (thermal(panel + 1) - thermal(panel))*e%weights(k)*x*exp(-x)* &
              yield_at(e, e%temperature(i)*x + e%barrier)
        end do
      end do
    else
      kappa = e%kappa(i)
      scale = e%spread(i) - e%wall_v
      ! x**2 = (kappa - 1) log(1 + E/s) keeps the flux resolved as kappa grows. Its normalized
      ! weight is 2 x exp(-x**2) kappa E/(s + E), tending to the Maxwellian 2 x**3 exp(-x**2).
      ! The mass beyond 6.5 is bounded by 3 (1 + 6.5**2) exp(-6.5**2) for kappa > 3/2.
      do panel = 1, size(root) - 1
        do k = 1, size(e%nodes)
          x = root(panel) + (root(panel + 1) - root(panel))*e%nodes(k)
          half_log = 0.5_dp*x*x/(kappa - 1.0_dp)
          ratio = 2.0_dp*exp(half_log)*sinh(half_log)  ! E/s without subtracting two nearly equal values
          value = value + (root(panel + 1) - root(panel))*e%weights(k)*2.0_dp*x*exp(-x*x)* &
              kappa*ratio/(1.0_dp + ratio)*yield_at(e, scale*ratio + e%barrier)
        end do
      end do
    end if
  end function component_yield

  pure real(dp) function yield_at(e, energy_ev) result(value)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: energy_ev
    real(dp) :: ratio
    ratio = energy_ev/e%peak_energy
    value = 7.4_dp*e%peak_yield*ratio*exp(-2.0_dp*sqrt(ratio))
  end function yield_at

  ! Regularized incomplete beta function I_x(a, 1/2). B(a, 1/2) is constant along the wave.
  pure real(dp) function beta_share(a, normalization, x, complement) result(value)
    real(dp), intent(in) :: a, normalization, x, complement
    real(dp), parameter :: b = 0.5_dp
    real(dp) :: front
    if (x <= 0.0_dp) then
      value = 0.0_dp
    else if (complement <= 0.0_dp) then
      value = 1.0_dp
    else
      front = exp(a*log(x))*sqrt(complement)/normalization
      if (x < (a + 1.0_dp)/(a + b + 2.0_dp)) then
        value = front*beta_fraction(a, b, x)/a
      else
        value = 1.0_dp - front*beta_fraction(b, a, complement)/b
      end if
    end if
  end function beta_share

  ! Fraction reflected above the minimum, I_c(1/2, a), where c = 1 - x. For small integer
  ! and half-integer a the beta recurrence terminates at sqrt(c) or 2 asin(sqrt(c))/pi.
  ! Evaluate the remaining polynomial in x by Horner's rule, keeping both tails explicit.
  pure real(dp) function reflected_share(a, normalization, x, complement) result(value)
    real(dp), intent(in) :: a, normalization, x, complement
    real(dp) :: polynomial, power
    integer :: j
    if (a > 8.0_dp .or. 2*a /= aint(2*a)) then
      value = 1.0_dp - beta_share(a, normalization, x, complement)
      return
    end if
    polynomial = 1.0_dp
    do j = 1, int(a) - 1
      power = a - j
      polynomial = 1.0_dp + x*(power - 0.5_dp)/power*polynomial
    end do
    if (a == aint(a)) then
      value = sqrt(complement)*polynomial
    else
      value = (2.0_dp/pi)*(atan2(sqrt(complement), sqrt(x)) + sqrt(complement*x)*polynomial)
    end if
  end function reflected_share

  pure real(dp) function beta_fraction(a, b, x) result(value)
    real(dp), intent(in) :: a, b, x
    real(dp), parameter :: floor_value = 1.0e-300_dp
    real(dp) :: term, c, d, change
    integer :: m
    c = 1.0_dp
    d = 1.0_dp - (a + b)*x/(a + 1.0_dp)
    if (abs(d) < floor_value) d = floor_value
    d = 1.0_dp/d
    value = d
    do m = 1, 1000
      term = m*(b - m)*x/((a - 1.0_dp + 2*m)*(a + 2*m))
      d = 1.0_dp + term*d
      if (abs(d) < floor_value) d = floor_value
      c = 1.0_dp + term/c
      if (abs(c) < floor_value) c = floor_value
      d = 1.0_dp/d
      value = value*d*c
      term = -(a + m)*(a + b + m)*x/((a + 2*m)*(a + 1.0_dp + 2*m))
      d = 1.0_dp + term*d
      if (abs(d) < floor_value) d = floor_value
      c = 1.0_dp + term/c
      if (abs(c) < floor_value) c = floor_value
      d = 1.0_dp/d
      change = d*c
      value = value*change
      if (abs(change - 1.0_dp) <= 4.0_dp*epsilon(1.0_dp)) exit
    end do
  end function beta_fraction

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
    real(dp) :: depth, amplitude, reflected, turning, temperature, kappa, reach, gain, part
    integer :: i
    density = 0
    if (present(slope)) slope = 0
    do i = 1, size(e%density)
      if (e%kappa(i) /= 0.0_dp) then
        ! The inward half at this potential, and the fraction that returns.
        kappa = e%kappa(i)
        reach = e%spread(i) - e%wall_v
        gain = max(potential_v - e%wall_v, 0.0_dp)
        amplitude = 0.5_dp*e%scale*e%density(i)*exp((0.5_dp - kappa)*log(1.0_dp - potential_v/e%spread(i)))
        part = amplitude*(1.0_dp + reflected_share(kappa - 0.5_dp, e%beta(i), (e%spread(i) - potential_v)/reach, gain/reach))
        density = density + part
        if (present(slope)) then
          ! The electrons that turn at this potential are those that just pass the lowest one.
          turning = huge(1.0_dp)
          if (gain > 0.0_dp) turning = (kappa - 1.0_dp)*e%scale*e%floor_flux(i)/sqrt(gain)
          slope = slope + ((kappa - 0.5_dp)*part + turning)/(e%spread(i) - potential_v)
        end if
        cycle
      end if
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

  ! Secondaries above the lowest potential, a half Maxwellian there.
  pure subroutine secondary_response(e, potential_v, density, slope)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp), intent(out) :: density
    real(dp), intent(out), optional :: slope
    real(dp) :: gain, x, factor
    density = 0
    if (present(slope)) slope = 0
    if (.not. e%secondary_half > 0.0_dp) return
    gain = max(potential_v - e%wall_v, 0.0_dp)
    x = sqrt(gain/e%secondary_temperature)
    factor = erfc_scaled(x)
    density = e%secondary_half*factor
    if (present(slope) .and. gain > 0.0_dp) &
        slope = e%secondary_half*(factor - 1.0_dp/(sqrt(pi)*x))/e%secondary_temperature
  end subroutine secondary_response

  pure real(dp) function emitted_pressure(e, potential_v) result(value)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp) :: gain, x, low, high
    integer :: i
    value = 0.0_dp
    gain = max(potential_v - e%wall_v, 0.0_dp)
    if (e%secondary_half > 0.0_dp) then
      x = sqrt(gain/e%secondary_temperature)
      value = e%secondary_temperature*e%secondary_half*(erfc_scaled(x) - 1.0_dp + 2.0_dp*x/sqrt(pi))
    end if
    if (.not. e%emitted_flux > 0.0_dp) return
    if (.not. e%binned) then
      x = sqrt(gain/e%emitted_temperature)
      value = value + e%emitted_temperature*e%emitted_half*(erfc_scaled(x) - 1.0_dp + 2.0_dp*x/sqrt(pi))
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
    real(dp) :: wind, source, secondary
    call wind_response(e, potential_v, wind)
    call emission_response(e, potential_v, source)
    call secondary_response(e, potential_v, secondary)
    value = wind + source + secondary
  end function electron_density

  pure subroutine electron_response(e, potential_v, density, slope)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp), intent(out) :: density, slope
    real(dp) :: wind, source, secondary, d_wind, d_source, d_secondary
    call wind_response(e, potential_v, wind, d_wind)
    call emission_response(e, potential_v, source, d_source)
    call secondary_response(e, potential_v, secondary, d_secondary)
    density = wind + source + secondary
    slope = d_wind + d_source + d_secondary
  end subroutine electron_response

  ! Integral of the density over the potential [eV m^-3], up to a constant.
  pure real(dp) function electron_pressure(e, potential_v) result(value)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: potential_v
    real(dp) :: depth(size(e%density)), kappa, reach, gain, part
    integer :: i
    depth = max(potential_v - e%wall_v, 0.0_dp)/e%temperature
    value = sum(0.5_dp*e%scale*e%density*e%temperature* &
        (exp(potential_v/e%temperature)*(1.0_dp + erf(sqrt(depth))) - &
        2.0_dp*e%wall_boltzmann*sqrt(depth/pi)), mask=e%kappa == 0.0_dp) + emitted_pressure(e, potential_v)
    do i = 1, size(e%density)
      if (e%kappa(i) == 0.0_dp) cycle
      ! Density times the local temperature, less the momentum the absorbed electrons would have returned.
      kappa = e%kappa(i)
      reach = e%spread(i) - e%wall_v
      gain = max(potential_v - e%wall_v, 0.0_dp)
      part = 0.5_dp*e%scale*e%density(i)*exp((0.5_dp - kappa)*log(1.0_dp - potential_v/e%spread(i)))* &
          (1.0_dp + reflected_share(kappa - 0.5_dp, e%beta(i), (e%spread(i) - potential_v)/reach, gain/reach))
      value = value + ((e%spread(i) - potential_v)*part - &
          2.0_dp*(kappa - 1.0_dp)*e%scale*e%floor_flux(i)*sqrt(gain))/(kappa - 1.5_dp)
    end do
  end function electron_pressure

  pure real(dp) function electron_wall_flux(e) result(value)
    type(electron_state), intent(in) :: e
    integer :: i
    value = 0.0_dp
    do i = 1, size(e%density)
      value = value + e%scale*e%density(i)*e%flux_speed(i)*exp(wall_exponent(e, i))
    end do
  end function electron_wall_flux

  ! Smooth populations (wind, thermal primary emission and secondaries) inside the return layer.
  pure real(dp) function inner_smooth_electrons(e, gain) result(electrons)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: gain
    real(dp) :: potential_v, reach, x, complement
    integer :: i
    potential_v = e%wall_v + gain
    electrons = 0.0_dp
    do i = 1, size(e%density)
      if (e%kappa(i) == 0.0_dp) then
        electrons = electrons + 0.5_dp*e%scale*e%density(i)*exp(potential_v/e%temperature(i))* &
            erfc(sqrt(gain/e%temperature(i)))
      else
        reach = e%spread(i) - e%wall_v
        x = (e%spread(i) - potential_v)/reach
        complement = gain/reach
        electrons = electrons + 0.5_dp*e%scale*e%density(i)* &
            exp((0.5_dp - e%kappa(i))*log(1.0_dp - potential_v/e%spread(i)))* &
            beta_share(e%kappa(i) - 0.5_dp, e%beta(i), x, complement)
      end if
    end do
    if (e%emitted_half > 0.0_dp) electrons = electrons + e%emitted_half*exp(gain/e%emitted_temperature)* &
        (1.0_dp + erf(sqrt(gain/e%emitted_temperature)))
    if (e%secondary_half > 0.0_dp) electrons = electrons + e%secondary_half* &
        exp(gain/e%secondary_temperature)*(1.0_dp + erf(sqrt(gain/e%secondary_temperature)))
  end function inner_smooth_electrons

  ! Wind electrons that pass the minimum and both the escaping and returning emitted populations.
  pure real(dp) function inner_electrons(e, gain) result(electrons)
    type(electron_state), intent(in) :: e
    real(dp), intent(in) :: gain
    real(dp) :: free, captured
    electrons = inner_smooth_electrons(e, gain)
    if (e%binned .and. e%wall_emitted_flux > 0.0_dp) then
      call emitted_density(e%source, e%electron_mass_kg, e%wall_v + e%barrier, e%wall_v, e%wall_v + gain, &
          .true., free, captured)
      electrons = electrons + free + captured
    end if
  end function inner_electrons

  ! Poisson first integral from the potential minimum toward the wall.
  pure real(dp) function inner_field_squared(e, edge, rise) result(value)
    type(electron_state), intent(in) :: e
    type(edge_state), intent(in) :: edge
    real(dp), intent(in) :: rise
    real(dp) :: gain
    integer :: k
    value = 0.0_dp
    do k = 1, size(e%nodes)
      gain = rise*e%nodes(k)**2
      value = value + e%weights(k)*2.0_dp*rise*e%nodes(k)* &
          (inner_smooth_electrons(e, gain) - edge%density*ion_ratio(edge, e%wall_v + gain))
    end do
    if (e%binned .and. e%wall_emitted_flux > 0.0_dp) then
      value = value + emitted_density_integral(e%source, e%electron_mass_kg, e%wall_v + e%barrier, e%wall_v, &
          e%wall_v, e%wall_v + rise, .true.)
    end if
    value = 2.0_dp*qe/eps0*value
  end function inner_field_squared

  ! Parameterize the return layer by sqrt(phi - phi_min) so dz/dx stays finite at the minimum.
  subroutine prepend_inner_profile(e, edge, profile, m, status, message)
    type(electron_state), intent(in) :: e
    type(edge_state), intent(in) :: edge
    type(rarefaction_profile), intent(inout) :: profile
    integer, intent(in) :: m
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: height(m + 1), potential(m), field(m), electrons(m), ions(m), gain, squared, x, dx, total
    real(dp) :: nodes(4), weights(4)
    integer :: i, k
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'The field is not real between the wall and the minimum.'
    call gauss_legendre_unit(size(nodes), nodes, weights)
    height(1) = 0
    dx = sqrt(e%barrier)/m
    do i = 1, m
      gain = e%barrier*((m + 1 - i)/real(m, dp))**2
      potential(i) = e%wall_v + gain
      electrons(i) = inner_electrons(e, gain)
      ions(i) = edge%density*ion_ratio(edge, potential(i))
      squared = inner_field_squared(e, edge, gain)
      if (.not. squared > 0) return
      field(i) = sqrt(squared)
      total = 0
      do k = 1, size(nodes)
        x = dx*(m - i + nodes(k))
        squared = inner_field_squared(e, edge, x*x)
        if (.not. squared > 0) return
        total = total + weights(k)*2*x/sqrt(squared)
      end do
      height(i + 1) = height(i) + dx*total
    end do
    profile%height_m = [height(:m), height(m + 1) + profile%height_m]
    profile%potential_v = [potential, profile%potential_v]
    profile%electric_field_v_m(1) = 0
    profile%electric_field_v_m = [field, profile%electric_field_v_m]
    profile%electron_density_m3 = [electrons, profile%electron_density_m3]
    profile%ion_density_m3 = [ions, profile%ion_density_m3]
    status = SHEATH_OK
    message = ''
  end subroutine prepend_inner_profile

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
  ! starved reports that the wave met the wall potential before the ions reached the sound speed.
  subroutine trace_wave(input, e, sample, edge, head, wave, status, message, starved)
    type(rarefaction_input), intent(in) :: input
    type(electron_state), intent(in) :: e
    logical, intent(in) :: sample
    type(edge_state), intent(out) :: edge
    real(dp), intent(out) :: head
    real(dp), allocatable, intent(out) :: wave(:, :)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    logical, intent(out), optional :: starved
    real(dp) :: limit, step, initial_step, start, finish, speed, reached, depth, sonic, temperature
    real(dp) :: forward(wave_points, 4), density, slope
    logical :: found
    integer :: i

    status = SHEATH_OK
    message = ''
    if (present(starved)) starved = .false.
    call electron_response(e, 0.0_dp, density, slope)
    head = sound_speed(input, density, slope)
    if (input%ion_speed_mps >= head) then
      edge = make_edge(input, 0.0_dp, density, input%ion_speed_mps)
      allocate (wave(0, 4))
      return
    end if
    limit = -e%wall_v*(1.0_dp - 1.0e-12_dp)
    initial_step = 0.25_dp*minval(e%temperature)
    start = 0.0_dp
    speed = input%ion_speed_mps
    if (.not. slope > 0.0_dp) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The electron density does not rise with the potential: the emitted electrons dominate.'
      return
    end if
    forward(1, :) = [0.0_dp, input%ion_speed_mps, head, density]
    do
      ! Follow the coldest local core temperature. As the wave deepens the kappa tails get hotter.
      ! Near the minimum a rising sound speed can overtake the ions again. Resolve the
      ! first crossing before that turn instead of striding across both roots.
      step = max(0.1_dp*initial_step, 0.25_dp*(limit - start))
      do i = 1, size(e%temperature)
        temperature = e%temperature(i)
        if (e%kappa(i) > 0.0_dp) temperature = temperature + start/e%kappa(i)
        step = min(step, 0.25_dp*temperature)
      end do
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
        if (present(starved)) starved = .true.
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
      do k = 1, size(e%nodes)
        x = -(from + (to - from)*e%nodes(k))
        call electron_response(e, x, n, dn)
        value = value + e%weights(k)*sound_speed(input, n, dn)*dn/n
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

  ! Lowest potential at which the absorbed electron flux less the escaping secondaries equals flux, the ion
  ! flux plus the escaping flux of the emission.
  subroutine floating_wall(e, flux, hottest, wall_v, status, message)
    type(electron_state), intent(inout) :: e
    real(dp), intent(in) :: flux, hottest
    real(dp), intent(out) :: wall_v
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer, parameter :: steps = 144
    real(dp) :: low, high, bottom
    logical :: found
    integer :: i

    wall_v = ieee_value(0.0_dp, ieee_quiet_nan)
    status = SHEATH_NO_PHYSICAL_SOLUTION
    found = .false.
    if (e%general) then
      ! A kappa tail reaches far below the core temperature and the yield changes with the wall potential,
      ! so the balance can cross more than once: scan up from 10^4 temperatures for the lowest crossing.
      low = -1.0e4_dp*hottest
      message = 'No floating potential within 10^4 electron temperatures.'
      if (excess(low) > 0.0_dp) return
      do i = 1, steps
        high = -1.0e4_dp*hottest*1.0e-6_dp**(i/real(steps, dp))
        if (excess(high) > 0.0_dp) then
          found = .true.
          exit
        end if
        low = high
      end do
    else
      low = -hottest
      do while (excess(low) > 0.0_dp)
        low = 2.0_dp*low
        message = 'No floating potential within 10^4 electron temperatures.'
        if (low < -1.0e4_dp*hottest) return
      end do
      ! The emitted electrons can leave no room for the wind near 0 V: look for the lowest crossing.
      bottom = low
      do i = 1, 64
        high = bottom*(64 - i)/64.0_dp
        if (excess(high) > 0.0_dp) then
          found = .true.
          exit
        end if
        low = high
      end do
    end if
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
      real(dp) :: net
      call set_wall(e, trial)
      value = -huge(1.0_dp)
      if (.not. e%scale > 0.0_dp) return
      net = electron_wall_flux(e) - e%secondary_flux
      if (net > 0.0_dp) value = log(net/flux)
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
