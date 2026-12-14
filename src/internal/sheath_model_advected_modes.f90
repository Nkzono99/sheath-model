! SPDX-License-Identifier: MIT
!> Semi-analytic model for a field line convected past a circle.
!! X increases downwind and Y points along B, both in radii. The local
!! moving intersection sees a steady layer on the cold-ion simple wave.
!! Advect the outgoing linear spectra from earlier arcs at their launch
!! speeds. After release, continue the two ion fans independently.
!! These are frozen response approximations, not a self-consistent
!! kinetic solution in the inhomogeneous wake.
module sheath_model_advected_modes
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_quiet_nan, ieee_value
  use sheath_model_constants, only: dp, i32, pi, qe, eps0
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE, SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_field_line, only: field_line_input, validate_field_line, debye_ratio, log_density, boltzmann
  use sheath_model_reservoir, only: fixed_reservoir_input, maxwellian_electrons
  use sheath_model_emission, only: binned_emission, maxwellian_emission
  use sheath_model_projected, only: crossflow_sheath, field_line_modes
  use sheath_model_valley, only: dark_action, resample_dark_layer
  use sheath_model_sonic_transition, only: sonic_field
  use sheath_model_field_line_fan, only: field_line_fan, solve_fan
  implicit none
  private
  public :: field_line_contact, field_line_history, field_line_slice, field_line_profile
  public :: solve_field_line_contact, solve_field_line_contacts, prepare_field_line, sample_field_line

  !> Wall fluxes per material area. Source is the photo flux able to
  !! overtake the intersection, before the potential barrier. Potentials
  !! include the simple-wave offset relative to the undisturbed wind.
  type :: field_line_contact
    real(dp) :: x_r, y_r, background_v, density_m3, relative_speed_mps, debye_to_gradient
    character(len=9) :: transition = 'curvature'
    real(dp) :: edge_field_v_m = 0, curvature = 0, layer_height_m, layer_to_curvature
    real(dp) :: wall_v, minimum_v, edge_v, parallel_field_v_m, ion_density_change
    real(dp) :: ion_flux_m2_s, source_flux_m2_s, escaping_flux_m2_s, electron_flux_m2_s
    character :: branch = ''
    logical :: thin = .false., resolved = .false.
  end type

  !> Resolved part of the Debye layer above the moving contact.
  !! Heights and fields are along B. The endpoint is just inside the
  !! edge, at a residual drop of 1.e-4 of the edge-to-minimum span.
  type :: field_line_profile
    ! The outer background excludes the separately advected modes.
    type(field_line_fan) :: fan
    real(dp), allocatable :: height_m(:), potential_v(:), field_v_m(:)
    real(dp), allocatable :: ion_density_m3(:), electron_density_m3(:), photo_density_m3(:)
  end type

  !> Normalized speeds u/U in the moving frame. Row 1 transports mode
  !! voltage in V. Row 2 is a separate ballistic photoelectron tracer
  !! in units n0. Both are integrated over speed bins.
  type :: spectrum
    real(dp), allocatable :: edge(:), slope(:), area(:, :), tail(:, :), moment(:, :)
  end type

  type :: dark_reference
    logical :: ready = .false.
    type(field_line_contact) :: zero
    type(field_line_profile) :: layer
    type(dark_action) :: actions(2)
    type(spectrum) :: modes
  end type

  type :: field_line_history
    logical, private :: ready = .false.
    type(field_line_input), private :: wind
    type(spectrum), allocatable, private :: modes(:)
    real(dp), allocatable, private :: x_r(:), y_r(:)
    type(field_line_contact), allocatable :: contact(:)
    integer(i32), allocatable :: code(:)
    integer :: missed_day = 0, missed_night = 0
    ! Integrated over the half line, including all arcs up to release.
    real(dp) :: launched_column_m2 = 0, missing_source_bound_m2 = 0
  end type

  !> Cell-centred background from the tangent rays and a static
  !! Poisson-Boltzmann inversion. The separate mode voltage is the
  !! mean over each cell. The photo tracer is part of the electrons,
  !! never an extra charge in the Poisson solve.
  type :: field_line_slice
    real(dp) :: x_r, time_s, y0_r, dy_r, launched_column_m2, missing_source_bound_m2
    integer :: missed_day, missed_night
    real(dp), allocatable :: y_r(:), ion_density_m3(:), opposite_density_m3(:), electron_density_m3(:)
    real(dp), allocatable :: background_v(:), mode_v(:), photo_density_m3(:), parallel_flux_m2_s(:)
  end type

contains

  !> Surface-rest Maxwellian crossing a point moving at b thermal
  !! speeds. Integrate u exp(-(u+b)^2/2) from threshold z to infinity.
  pure elemental real(dp) function tail_flux(b, z) result(g)
    real(dp), intent(in) :: b, z
    g = max(0._dp, exp(-0.5_dp*(z + b)**2) - b*sqrt(pi/2)*erfc((z + b)/sqrt(2._dp)))
  end function

  subroutine contact_geometry(input, x, p, status, message, transition, outer)
    type(field_line_fan), optional, intent(out) :: outer
    type(field_line_fan) :: fan
    character(*), optional, intent(in) :: transition
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x
    type(field_line_contact), intent(out) :: p
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: cs, w, s, ln, lambda_r, sigma, nan, lambda_m, chi
    nan = ieee_value(0._dp, ieee_quiet_nan)
    p%layer_height_m = nan
    p%layer_to_curvature = nan
    p%wall_v = nan
    p%edge_v = nan
    p%minimum_v = nan
    p%parallel_field_v_m = nan
    p%ion_density_change = nan
    p%escaping_flux_m2_s = nan
    p%electron_flux_m2_s = nan
    p%debye_to_gradient = huge(1._dp)
    status = SHEATH_INVALID_ARGUMENT
    message = 'A moving surface contact requires -1 < X < 1 and supersonic cross flow.'
    cs = sqrt(qe*input%electron_temperature_ev/input%ion_mass_kg)
    if (abs(x) >= 1 .or. input%speed_mps <= cs) return
    s = sqrt((1 - x)*(1 + x))
    w = -input%speed_mps*x/s
    ln = min(0._dp, w/cs - 1)
    p%x_r = x
    p%y_r = s
    p%background_v = input%electron_temperature_ev*ln
    p%density_m3 = input%density_m3*exp(ln)
    p%relative_speed_mps = max(cs, w)
    p%ion_flux_m2_s = p%density_m3*p%relative_speed_mps*s
    if (present(transition)) then
      message = 'Expected a curvature, fan or frozen transition.'
      if (transition /= 'curvature' .and. transition /= 'fan' .and. transition /= 'frozen') return
      p%transition = transition
    end if
    sigma = sqrt(qe*input%photo_temperature_ev/input%electron_mass_kg)
    p%source_flux_m2_s = s*input%zenith_photo_flux_m2_s*max(0._dp, -x)*tail_flux(max(0._dp, w/sigma), 0._dp)
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'No thin-layer scale separation on the rarefaction fan.'
    if (ln <= log(tiny(1._dp))) return
    lambda_r = sqrt(eps0*input%electron_temperature_ev/(qe*input%density_m3))/input%radius_m
    p%debye_to_gradient = debye_ratio(x, s, input%speed_mps/cs, lambda_r/sqrt(p%density_m3/input%density_m3))
    p%thin = p%debye_to_gradient < 1
    if (.not. p%thin) return
    if (p%transition /= 'frozen') then
      ! Relative change of the speed squared during transit of one
      ! Debye length. The circular intersection accelerates at
      ! U**2/(R*S**3) towards the body. Keep the simple-wave flux.
      lambda_m = lambda_r*input%radius_m/sqrt(p%density_m3/input%density_m3)
      chi = (cs/p%relative_speed_mps)**2
      p%curvature = 2*(input%speed_mps/p%relative_speed_mps)**2*lambda_m/(s**3*input%radius_m)
      p%thin = p%curvature < 1
      if (.not. p%thin) return
      if (p%transition == 'fan') then
        call solve_fan(input, x, fan, status, message)
        if (status /= SHEATH_OK) return
        p%edge_field_v_m = fan%field_v_m(0)
        if (present(outer)) outer = fan
      else
        p%edge_field_v_m = -sonic_field(p%curvature, chi)*input%electron_temperature_ev/lambda_m
      end if
    end if
    status = SHEATH_OK
    message = ''
  end subroutine

  subroutine check_width(input, p, height_m, status, message)
    type(field_line_input), intent(in) :: input
    type(field_line_contact), intent(inout) :: p
    real(dp), intent(in) :: height_m
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: field_unit
    status = SHEATH_OK
    message = ''
    p%layer_height_m = height_m
    if (p%transition == 'frozen') return
    field_unit = sqrt(qe*p%density_m3*input%electron_temperature_ev/eps0)
    p%layer_to_curvature = p%curvature*(field_unit/input%electron_temperature_ev)*height_m
    p%thin = p%layer_to_curvature < 1
    if (.not. p%thin) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'Resolved layer exceeds the local curvature length.'
    end if
  end subroutine

  subroutine launch(input, p, bins, o, status, message, actions)
    type(dark_action), optional, intent(out) :: actions(2)
    type(field_line_input), intent(in) :: input
    type(field_line_contact), intent(inout) :: p
    integer, intent(in) :: bins
    type(crossflow_sheath), intent(out) :: o
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(fixed_reservoir_input) :: v
    real(dp), allocatable :: z(:), tail(:), flux(:)
    real(dp) :: b, d, cut, field_unit
    integer :: j
    d = p%relative_speed_mps
    b = d/sqrt(qe*input%electron_temperature_ev/input%electron_mass_kg)
    ! A nonzero but negligible photo tail cannot resolve a floating
    ! voltage when both counter-fluxes are below one ulp of the beam.
    if (tail_flux(b, 0._dp) <= sqrt(2*pi)*b*epsilon(1._dp) .and. &
        p%source_flux_m2_s <= epsilon(1._dp)*p%ion_flux_m2_s) then
      status = SHEATH_NUMERICAL_FAILURE
      message = 'Unresolvable return current at the leading tangent.'
      return
    end if
    v%electrons = [maxwellian_electrons(p%density_m3, input%electron_temperature_ev, d)]
    v%ion_density_m3 = p%density_m3
    v%ion_mass_kg = input%ion_mass_kg
    v%electron_mass_kg = input%electron_mass_kg
    v%ion_entry_speed_mps = d
    if (p%source_flux_m2_s > 0) then
      b = -input%speed_mps*p%x_r/(p%y_r*sqrt(qe*input%photo_temperature_ev/input%electron_mass_kg))
      z = [(8._dp*j/bins, j=0, bins)]
      tail = -p%x_r*input%zenith_photo_flux_m2_s*tail_flux(b, z)
      flux = max(0._dp, tail(:bins) - tail(2:))
      v%emission = binned_emission(input%photo_temperature_ev*z**2/2, flux)
    else
      v%emission = maxwellian_emission(0._dp, input%photo_temperature_ev)
    end if
    field_unit = sqrt(qe*p%density_m3*input%electron_temperature_ev/eps0)
    call field_line_modes(v, o, status, message, p%transition /= 'frozen', -p%edge_field_v_m/field_unit, actions)
    if (status /= SHEATH_OK) return
    associate (l => o%layer)
      call check_width(input, p, l%z_m(size(l%z_m)), status, message)
      if (status /= SHEATH_OK) return
      cut = 2*qe*(l%edge_potential_v - l%minimum_potential_v)/input%electron_mass_kg
      p%electron_flux_m2_s = p%y_r*sum(l%inward_speed_mps*l%inward_vdf_s_m4*l%speed_weights_mps, &
          mask=l%inward_speed_mps**2 >= cut)
      p%escaping_flux_m2_s = p%y_r*l%escaping_flux_m2_s
      p%edge_v = p%background_v + l%edge_potential_v
      p%minimum_v = p%background_v + l%minimum_potential_v
      p%wall_v = p%background_v + l%wall_potential_v
      p%parallel_field_v_m = l%electric_field_v_m(1)
      p%ion_density_change = l%ion_density_change
      p%branch = l%branch
      p%resolved = .true.
    end associate
  end subroutine

  !> Floating sheath on the upper intersection at X in (-1,1).
  !! 'curvature' estimates the sonic field. 'fan' obtains a field
  !! from the tangent ion response. Both accelerate the cold ions.
  !! 'frozen' holds their density constant in the inner layer.
  subroutine solve_field_line_contact(input, x_r, point, status, message, bins, &
      transition, profile)
    character(*), optional, intent(in) :: transition
    type(field_line_profile), optional, intent(out) :: profile
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x_r
    type(field_line_contact), intent(out) :: point
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    integer, optional, intent(in) :: bins
    integer :: m
    call validate_field_line(input, [x_r], status, message)
    if (status /= SHEATH_OK) return
    m = 32
    if (present(bins)) m = bins
    if (m < 1 .or. m > huge(m)/64) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'Expected a positive, representable emission bin count.'
      return
    end if
    call one(input, x_r, m, transition, point, status, message, profile=profile)
  end subroutine

  subroutine copy_profile(input, point, o, profile)
    type(field_line_input), intent(in) :: input
    type(field_line_contact), intent(in) :: point
    type(crossflow_sheath), intent(in) :: o
    type(field_line_profile), intent(out) :: profile
    associate (l => o%layer)
      profile%height_m = l%z_m
      profile%potential_v = point%background_v + l%potential_v
      profile%field_v_m = l%electric_field_v_m
      profile%electron_density_m3 = l%electron_density_m3
      profile%photo_density_m3 = l%emitted_electron_density_m3
      allocate (profile%ion_density_m3(size(l%z_m)))
      profile%ion_density_m3 = point%density_m3
      if (point%transition /= 'frozen') then
        profile%ion_density_m3 = point%density_m3/sqrt(1 + 2*qe*(l%edge_potential_v - l%potential_v)/ &
            (input%ion_mass_kg*point%relative_speed_mps**2))
      end if
    end associate
  end subroutine

  !> Solve independent positions in input order. A failed layer leaves
  !! its code and no profile. Invalid input fails the entire request.
  subroutine solve_field_line_contacts(input, x_r, points, codes, status, message, bins, transition, profiles)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x_r(:)
    type(field_line_contact), intent(out) :: points(:)
    integer(i32), intent(out) :: codes(:), status
    character(*), intent(out) :: message
    integer, optional, intent(in) :: bins
    character(*), optional, intent(in) :: transition
    type(field_line_profile), optional, intent(out) :: profiles(:)
    integer :: m
    call validate_field_line(input, x_r, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected one field-line contact, code and optional profile per position.'
    if (size(points) /= size(x_r) .or. size(codes) /= size(x_r)) return
    if (present(profiles)) then
      if (size(profiles) /= size(x_r)) return
    end if
    m = 32
    if (present(bins)) m = bins
    call contacts(input, x_r, m, transition, points, codes, status, message, .false., profiles)
  end subroutine

  !> Dispatch independent contacts and retain input order. Strict
  !! histories report the first failure in angular order, irrespective
  !! of the order in which workers completed their panels.
  subroutine contacts(input, x, bins, transition, points, codes, status, message, strict, profiles, modes)
!$  use omp_lib, only: omp_get_max_threads, omp_in_parallel
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x(:)
    integer, intent(in) :: bins
    character(*), optional, intent(in) :: transition
    type(field_line_contact), intent(out) :: points(:)
    integer(i32), intent(out) :: codes(:), status
    character(*), intent(out) :: message
    logical, intent(in) :: strict
    type(field_line_profile), optional, intent(out) :: profiles(:)
    type(spectrum), optional, intent(out) :: modes(:)
    type(dark_reference) :: dark
    logical, allocatable :: fatal(:)
    character(256), allocatable :: detail(:)
    integer :: i, workers

    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected a positive, representable emission bin count.'
    if (bins < 1 .or. bins > huge(bins)/64) return
    if (count(x >= 0) > 1) call prepare_dark(input, bins, transition, dark)
    allocate (detail(size(x)), fatal(size(x)))
    workers = 1
!$  if (.not. omp_in_parallel()) workers = min(omp_get_max_threads(), size(x))
    !$omp parallel do schedule(dynamic, 1) if(workers > 1) num_threads(workers) default(none) &
    !$omp& shared(input, x, bins, transition, points, codes, detail, fatal, profiles, modes, dark)
    do i = 1, size(x)
      fatal(i) = .false.
      if (present(profiles)) then
        call one(input, x(i), bins, transition, points(i), codes(i), detail(i), dark, profiles(i))
      else if (present(modes)) then
        call one(input, x(i), bins, transition, points(i), codes(i), detail(i), dark, mode=modes(i))
        fatal(i) = points(i)%resolved .and. codes(i) /= SHEATH_OK
      else
        call one(input, x(i), bins, transition, points(i), codes(i), detail(i), dark)
      end if
    end do
    !$omp end parallel do
    do i = 1, size(x)
      if (codes(i) == SHEATH_OK) cycle
      if (strict .or. fatal(i) .or. codes(i) == SHEATH_INVALID_ARGUMENT) then
        status = codes(i)
        message = detail(i)
        return
      end if
    end do
    status = SHEATH_OK
    message = ''
    if (any(codes /= SHEATH_OK)) message = 'Some contacts were unresolved. Check individual codes.'
  end subroutine

  subroutine one(input, x, bins, transition, point, status, message, dark, profile, mode)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x
    integer, intent(in) :: bins
    character(*), optional, intent(in) :: transition
    type(field_line_contact), intent(out) :: point
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(dark_reference), optional, intent(in) :: dark
    type(field_line_profile), optional, intent(out) :: profile
    type(spectrum), optional, intent(out) :: mode
    type(crossflow_sheath) :: o
    type(field_line_fan) :: fan
    logical :: reused

    call contact_geometry(input, x, point, status, message, transition, fan)
    if (status /= SHEATH_OK) return
    reused = .false.
    if (x >= 0 .and. present(dark)) then
      if (dark%ready) call scale_dark(input, point, dark, reused, status, message, profile)
    end if
    if (status /= SHEATH_OK) return
    if (reused) then
      if (present(mode)) mode = dark%modes
    else
      call launch(input, point, bins, o, status, message)
      if (status /= SHEATH_OK) return
      if (present(mode)) call make_spectrum(input, o, mode, status, message)
      if (present(profile)) call copy_profile(input, point, o, profile)
    end if
    if (present(profile)) profile%fan = fan
  end subroutine

  !> Replace each Gauss weight by a speed interval of the same width
  !! with linear density of the same mass and centroid. This integrates
  !! narrow moving packets instead of sampling discrete delta fronts.
  subroutine make_spectrum(input, o, s, status, message)
    type(field_line_input), intent(in) :: input
    type(crossflow_sheath), intent(in) :: o
    type(spectrum), intent(out) :: s
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    integer :: i, n
    real(dp) :: v, h, cut
    n = size(o%mode_voltage_v)
    allocate (s%edge(0:n), s%slope(n), s%area(2, n), s%tail(2, n + 1), s%moment(2, 0:n))
    s%area(1, :) = o%mode_voltage_v
    cut = 2*qe*(o%layer%edge_potential_v - o%layer%minimum_potential_v)/input%electron_mass_kg
    ! Below cut the outward distribution is the reflected wind.
    s%area(2, :) = merge(o%outward_weights_mps*o%outward_vdf_s_m4/input%density_m3, 0._dp, o%outward_speed_mps**2 >= cut)
    s%edge(0) = 0
    s%moment(:, 0) = 0
    s%tail(:, n + 1) = 0
    do i = 1, n
      v = o%outward_speed_mps(i)/input%speed_mps
      h = o%outward_weights_mps(i)/input%speed_mps
      s%edge(i) = s%edge(i - 1) + h
      s%slope(i) = 12*((v - s%edge(i - 1))/h - 0.5_dp)
      s%moment(:, i) = s%moment(:, i - 1) + s%area(:, i)*v
      s%tail(:, n + 1 - i) = s%tail(:, n + 2 - i) + s%area(:, n + 1 - i)
    end do
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Velocity reconstruction lost positivity or photoelectron flux.'
    if (.not. all(ieee_is_finite(s%slope)) .or. any(abs(s%slope) > 2)) return
    if (abs(s%moment(2, n) - o%layer%escaping_flux_m2_s/(input%density_m3*input%speed_mps)) > 1.e-7_dp) return
    status = SHEATH_OK
    message = ''
  end subroutine

  !> On the dark side the relative speed is cs and the source is zero.
  !! The normalized VDF and barrier are then common to all positions.
  !! The reference lives only for the duration of this batch.
  subroutine prepare_dark(input, bins, transition, dark)
    type(field_line_input), intent(in) :: input
    integer, intent(in) :: bins
    character(*), optional, intent(in) :: transition
    type(dark_reference), intent(out) :: dark
    type(crossflow_sheath) :: o
    integer(i32) :: status
    character(256) :: message
    call contact_geometry(input, 0._dp, dark%zero, status, message, transition)
    if (status /= SHEATH_OK) return
    call launch(input, dark%zero, bins, o, status, message, dark%actions)
    if (status /= SHEATH_OK .or. dark%zero%branch /= 'C') return
    call make_spectrum(input, o, dark%modes, status, message)
    if (status /= SHEATH_OK) return
    call copy_profile(input, dark%zero, o, dark%layer)
    dark%ready = .true.
  end subroutine

  subroutine scale_dark(input, p, dark, reused, status, message, profile)
    type(field_line_input), intent(in) :: input
    type(field_line_contact), intent(inout) :: p
    type(dark_reference), intent(in) :: dark
    logical, intent(out) :: reused
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(field_line_profile), optional, intent(out) :: profile
    real(dp), allocatable :: z(:), field(:)
    real(dp) :: factor, delta
    status = SHEATH_OK
    message = ''
    call resample_dark_layer(dark%actions, input%electron_temperature_ev, p%density_m3, p%edge_field_v_m, z, field, reused)
    if (.not. reused) return
    call check_width(input, p, z(size(z)), status, message)
    if (status /= SHEATH_OK) return
    associate (zero => dark%zero)
      factor = p%density_m3/zero%density_m3
      delta = p%background_v - zero%background_v
      p%edge_v = zero%edge_v + delta
      p%wall_v = zero%wall_v + delta
      p%minimum_v = zero%minimum_v + delta
      p%parallel_field_v_m = field(1)
      p%escaping_flux_m2_s = 0
      p%electron_flux_m2_s = zero%electron_flux_m2_s*factor*p%y_r
      p%ion_density_change = zero%ion_density_change
      p%branch = zero%branch
      p%resolved = .true.
    end associate
    if (.not. present(profile)) return
    call move_alloc(z, profile%height_m)
    call move_alloc(field, profile%field_v_m)
    profile%potential_v = dark%layer%potential_v + delta
    profile%electron_density_m3 = dark%layer%electron_density_m3*factor
    profile%ion_density_m3 = dark%layer%ion_density_m3*factor
    profile%photo_density_m3 = dark%layer%photo_density_m3
  end subroutine

  !> Uniform angular panels. Missing launches require an explicit
  !! opt-in on either side. Count the depleted wake separately.
  subroutine prepare_field_line(input, panels_per_quadrant, history, status, message, bins, allow_partial, &
      transition)
    character(*), optional, intent(in) :: transition
    type(field_line_input), intent(in) :: input
    integer, intent(in) :: panels_per_quadrant
    type(field_line_history), intent(out) :: history
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    integer, optional, intent(in) :: bins
    logical, optional, intent(in) :: allow_partial
    real(dp), allocatable :: x(:)
    integer :: i, m, n
    real(dp) :: dt
    logical :: partial
    call validate_field_line(input, [0._dp], status, message)
    if (status /= SHEATH_OK) return
    m = 32
    if (present(bins)) m = bins
    n = panels_per_quadrant
    partial = .false.
    if (present(allow_partial)) partial = allow_partial
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected positive angular and emission bin counts.'
    if (n < 1 .or. n > huge(n)/2 .or. m < 1 .or. m > huge(m)/64) return
    history%wind = input
    allocate (history%modes(2*n), history%contact(2*n), history%code(2*n), history%x_r(0:2*n), history%y_r(0:2*n))
    history%x_r = [(sin((i - n)*(pi/2)/n), i=0, 2*n)]
    history%x_r(0) = -1
    history%x_r(2*n) = 1
    history%y_r = sqrt((1 - history%x_r)*(1 + history%x_r))
    x = [(sin((i - n - 0.5_dp)*(pi/2)/n), i=1, 2*n)]
    call contacts(input, x, m, transition, history%contact, history%code, status, message,.not. partial, modes=history%modes)
    if (status /= SHEATH_OK) return
    do i = 1, 2*n
      dt = (history%x_r(i) - history%x_r(i - 1))*input%radius_m/input%speed_mps
      associate (p => history%contact(i))
        if (history%code(i) == SHEATH_OK) then
          history%launched_column_m2 = history%launched_column_m2 + dt*p%escaping_flux_m2_s/p%y_r
        else if (i <= n) then
          history%missed_day = history%missed_day + 1
          history%missing_source_bound_m2 = history%missing_source_bound_m2 + dt*p%source_flux_m2_s/p%y_r
        else
          history%missed_night = history%missed_night + 1
        end if
      end associate
    end do
    if (all(history%code /= SHEATH_OK)) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'No launch panel could be resolved.'
      return
    end if
    status = SHEATH_OK
    message = ''
    history%ready = .true.
    if (history%missed_day > 0 .or. history%missed_night > 0) message = 'Partial spectrum. Check contact codes and omissions.'
  end subroutine

  !> At age a = X-X_launch a front of relative speed u/U contributes
  !! between h=0 and h=a*u/U, where h is measured from the extrapolated
  !! moving contact. Its integral up to H is min(max(H,0), a*u/U).
  !! Use the two spectral primitives to integrate all fronts in a
  !! single forward sweep. sign=+1 turns a source on, -1 turns it off.
  subroutine fronts(s, h0, dy, age, sign, cumulative)
    type(spectrum), intent(in) :: s
    real(dp), intent(in) :: h0, dy, age, sign
    real(dp), intent(inout) :: cumulative(:, 0:)
    integer :: i, j, n, k, last, top
    real(dp) :: h, z, t, d, left, right, inv_width
    if (age <= 0) return
    top = ubound(cumulative, 2)
    if (h0 + dy*top <= 0) return
    n = size(s%slope)
    i = 1
    j = 0
    if (h0 <= 0) j = min(top, floor(-h0/dy) + 1)
    do while (j <= top)
      h = h0 + dy*j
      do while (i <= n)
        if (h < age*s%edge(i)) exit
        i = i + 1
      end do
      if (i > n) then
        do k = j, top
          cumulative(:, k) = cumulative(:, k) + sign*age*s%moment(:, n)
        end do
        return
      end if
      ! All cell faces in this interval use the same two spectral
      ! primitives. Advance a whole run of faces with one reciprocal.
      left = age*s%edge(i - 1)
      right = age*s%edge(i)
      last = top
      if (right < h0 + dy*top) last = min(top, max(j, ceiling((right - h0)/dy) - 1))
      inv_width = 1/(age*(s%edge(i) - s%edge(i - 1)))
      !$omp simd private(h,z,t,d)
      do k = j, last
        h = h0 + dy*k
        z = h - left
        t = z*inv_width
        d = z*t*(0.5_dp + s%slope(i)*(t/6 - 0.25_dp))
        cumulative(:, k) = cumulative(:, k) + sign*(age*s%moment(:, i - 1) + h*s%tail(:, i) - d*s%area(:, i))
      end do
      j = last + 1
    end do
  end subroutine

  !> Evaluate a single cross section in any order without time steps.
  !! The arc source is constant at its midpoint. Use the chord up to
  !! the evaluation point, so that even partial arcs end at the surface.
  subroutine sample_field_line(history, x_r, dy_r, cells, result, status, message)
    type(field_line_history), intent(in) :: history
    real(dp), intent(in) :: x_r, dy_r
    integer, intent(in) :: cells
    type(field_line_slice), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp), allocatable :: psi(:), density(:), acc(:, :), column(:, :)
    real(dp) :: m, cs, lambda_r, ln, lp, nu, nl, xa, xb, ya, yb, rate, h0, ymin, dt, scale
    integer :: i, j, n, k
    logical :: ok
    status = SHEATH_INVALID_ARGUMENT
    message = 'Expected a prepared field line and a positive grid starting at the wall or axis.'
    if (.not. history%ready) return
    if (.not. all(ieee_is_finite([x_r, dy_r]))) return
    if (x_r < -1 .or. dy_r <= 0 .or. cells < 4 .or. cells > (huge(n) - 1)/2) return
    n = cells
    associate (w => history%wind)
      cs = sqrt(qe*w%electron_temperature_ev/w%ion_mass_kg)
      m = w%speed_mps/cs
      lambda_r = sqrt(eps0*w%electron_temperature_ev/(qe*w%density_m3))/w%radius_m
      result%y0_r = sqrt(max(0._dp, (1 - x_r)*(1 + x_r)))
      message = 'The outer boundary must extend beyond the rarefaction head.'
      if (result%y0_r + n*dy_r <= sqrt(1 + 1/m**2) + x_r/m) return
      result%x_r = x_r
      result%dy_r = dy_r
      result%time_s = (1 + x_r)*w%radius_m/w%speed_mps
      result%y_r = [(result%y0_r + dy_r*(j - 0.5_dp), j=1, n)]
      allocate (psi(n), density(n), result%opposite_density_m3(n), result%parallel_flux_m2_s(n))
      do j = 1, n
        ln = log_density(m, x_r, result%y_r(j))
        lp = 0
        nl = 0
        nu = exp(ln)
        if (x_r > 1) then
          lp = log_density(m, x_r, -result%y_r(j))
          nl = exp(lp)
        end if
        density(j) = nu + nl
        result%opposite_density_m3(j) = nl*w%density_m3
        result%parallel_flux_m2_s(j) = w%density_m3*cs*(nu*ln - nl*lp)
      end do
      psi = 0
      call boltzmann(density, lambda_r/dy_r, psi, ok)
      status = SHEATH_NUMERICAL_FAILURE
      message = 'The characteristic background potential did not converge.'
      if (.not. ok) return
      result%ion_density_m3 = w%density_m3*density
      result%electron_density_m3 = w%density_m3*exp(psi)
      result%background_v = w%electron_temperature_ev*psi
      ! For an open line integrate one launch history on both halves,
      ! then reflect the negative half. While the circle separates them,
      ! the opposite half cannot contribute.
      k = merge(n, 0, x_r > 1)
      ymin = result%y0_r - k*dy_r
      allocate (acc(2, 0:n + k), column(2, n))
      acc = 0
      result%missed_day = 0
      result%missed_night = 0
      result%launched_column_m2 = 0
      result%missing_source_bound_m2 = 0
      do i = 1, size(history%code)
        xa = history%x_r(i - 1)
        if (x_r <= xa) exit
        xb = min(x_r, history%x_r(i))
        dt = (xb - xa)*w%radius_m/w%speed_mps
        associate (p => history%contact(i))
          if (history%code(i) /= SHEATH_OK) then
            if (xa < 0) then
              result%missed_day = result%missed_day + 1
              result%missing_source_bound_m2 = result%missing_source_bound_m2 + dt*p%source_flux_m2_s/p%y_r
            else
              result%missed_night = result%missed_night + 1
            end if
            cycle
          end if
          result%launched_column_m2 = result%launched_column_m2 + dt*p%escaping_flux_m2_s/p%y_r
        end associate
        ya = history%y_r(i - 1)
        yb = merge(result%y0_r, history%y_r(i), xb == x_r)
        rate = -(xa + xb)/(ya + yb)
        h0 = ymin - yb - rate*(x_r - xb)
        call fronts(history%modes(i), h0, dy_r, x_r - xa, 1._dp, acc)
        call fronts(history%modes(i), h0, dy_r, x_r - xb, -1._dp, acc)
      end do
      column = acc(:, k + 1:k + n) - acc(:, k:k + n - 1)
      if (k > 0) column = column + (acc(:, k:1:-1) - acc(:, k - 1:0:-1))
      message = 'The transported spectrum lost positivity or a finite moment.'
      if (.not. all(ieee_is_finite(column))) return
      scale = max(1._dp, result%launched_column_m2/(w%density_m3*w%radius_m))
      if (minval(column(2, :)) < -1.e-11_dp*scale) return
      result%mode_v = column(1, :)/dy_r
      result%photo_density_m3 = w%density_m3*max(column(2, :), 0._dp)/dy_r
    end associate
    status = SHEATH_OK
    message = ''
    if (result%missed_day > 0 .or. result%missed_night > 0) message = 'Partial spectrum. See omitted arc counts.'
  end subroutine

end module sheath_model_advected_modes
