! SPDX-License-Identifier: MIT
!> Quasi-static day/night sequence at a plane. The wind and the photons arrive from the same direction.
!! Each point is a fresh floating solution. No charge, hysteresis or propagation time is carried between points.
module sheath_model_diurnal
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, pi, qe, electron_mass, proton_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT
  use sheath_model_emission, only: emission_source, maxwellian_emission
  use sheath_model_ions, only: ion_density_ratio
  use sheath_model_quadrature, only: gauss_legendre_unit
  use sheath_model_reservoir, only: reservoir_electrons, maxwellian_electrons, kappa_electrons, fixed_reservoir_input
  use sheath_model_rarefaction, only: rarefaction_input, rarefaction_secondaries, rarefaction_sheath, &
      solve_rarefaction_sheath, rarefaction_profile, rarefaction_sheath_profile
  use sheath_model_valley, only: inner_layer, valley_model, fit_valley, crossflow_secondaries
  use sheath_model_steady_exterior, only: crossflow_exterior, exterior_of_layer
  use sheath_model_projected, only: crossflow_sheath, solve_crossflow_disk
  implicit none
  private
  public :: diurnal_input, diurnal_boundary, diurnal_sheath, solve_diurnal_sheath, solve_diurnal_cycle

  !> Upstream kinetic temperatures in eV. The cross-flow wind defaults to a drifting Maxwellian with
  !! frozen sheath ions; crossflow_kappa represents a drifting kappa distribution by a scale mixture of
  !! Maxwellians, and crossflow_mobile_ions enables cold-ion acceleration in the cross-flow Debye layer.
  type :: diurnal_input
    real(dp) :: density_m3 = 0.0_dp, electron_temperature_ev = 0.0_dp, speed_mps = 0.0_dp
    real(dp) :: zenith_photo_flux_m2_s = 0.0_dp, photo_temperature_ev = 2.2_dp
    real(dp) :: ion_temperature_ev = 0.0_dp, ion_pressure_factor = 1.0_dp
    real(dp) :: ion_mass_kg = proton_mass, electron_mass_kg = electron_mass
    real(dp) :: rarefaction_kappa = 0.0_dp
    type(rarefaction_secondaries) :: rarefaction_secondaries
    real(dp) :: mach_half_width = 0.25_dp
    type(crossflow_secondaries) :: crossflow_secondaries
    logical :: crossflow_kappa = .false.
    logical :: crossflow_mobile_ions = .false.
  end type diurnal_input

  !> Voltages relative to the undisturbed wind, field positive outward. Fluxes count absorbed ions,
  !! absorbed wind electrons, all emission and net escaping emission (after any exterior return).
  type :: diurnal_boundary
    real(dp) :: wall_potential_v, edge_potential_v, minimum_potential_v, wall_field_v_m
    real(dp) :: ion_flux_m2_s, electron_flux_m2_s, emitted_flux_m2_s, escaping_flux_m2_s
  contains
    procedure :: net_current_a_m2
  end type diurnal_boundary

  !> A candidate is defined only for status SHEATH_OK (-1 means not attempted). selected() returns
  !! one such solution. estimate is a smooth interpolation of scalar diagnostics where both exist,
  !! not a solution of the field equations. crossflow_weight is its weight on crossflow.
  type :: diurnal_sheath
    real(dp) :: solar_elevation_deg, ion_speed_mps, photo_flux_m2_s, nominal_mach, crossflow_weight
    character(11) :: model = ''
    character(1) :: branch = ''
    integer(i32) :: rarefaction_status = -1, crossflow_status = -1
    type(diurnal_boundary) :: rarefaction, crossflow, estimate
    ! Same five physical columns on either branch. Only the selected profile is returned.
    type(rarefaction_profile) :: profile
    ! Quasineutral exterior on z/t knots. A failed exterior fit leaves the inner solution intact.
    integer(i32) :: exterior_status = -1
    logical :: linear_exterior = .false.
    real(dp), allocatable :: exterior_speed_mps(:), exterior_potential_v(:), exterior_density_m3(:)
  contains
    procedure :: selected
  end type diurnal_sheath

contains

  pure real(dp) function net_current_a_m2(self)
    class(diurnal_boundary), intent(in) :: self
    net_current_a_m2 = qe*(self%electron_flux_m2_s - self%ion_flux_m2_s - self%escaping_flux_m2_s)
  end function net_current_a_m2

  pure function selected(self) result(boundary)
    class(diurnal_sheath), intent(in) :: self
    type(diurnal_boundary) :: boundary
    if (self%model == 'crossflow') then
      boundary = self%crossflow
    else
      boundary = self%rarefaction
    end if
  end function selected

  subroutine validate(w, status, message)
    type(diurnal_input), intent(in) :: w
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp) :: positive(9)
    status = SHEATH_INVALID_ARGUMENT
    associate (s => w%rarefaction_secondaries)
      positive = [w%density_m3, w%electron_temperature_ev, w%speed_mps, w%photo_temperature_ev, &
          w%ion_pressure_factor, w%ion_mass_kg, w%electron_mass_kg, s%peak_energy_ev, s%temperature_ev]
      message = 'Diurnal wind and emission parameters must be finite.'
      if (.not. all(ieee_is_finite([positive, w%zenith_photo_flux_m2_s, w%ion_temperature_ev, &
          w%rarefaction_kappa, s%peak_yield, w%mach_half_width]))) return
      message = 'Require positive wind and source scales, nonnegative ion temperature, photo flux and yield.'
      if (minval(positive) <= 0 .or. min(w%zenith_photo_flux_m2_s, w%ion_temperature_ev, s%peak_yield) < 0) return
    end associate
    message = 'Invalid cross-flow secondary yield, peak energy or temperature.'
    if (.not. w%crossflow_secondaries%valid()) return
    message = 'rarefaction_kappa must be zero or above 1.5.'
    if (w%rarefaction_kappa /= 0 .and. w%rarefaction_kappa <= 1.5_dp) return
    message = 'mach_half_width must lie in [0, 1).'
    if (w%mach_half_width < 0 .or. w%mach_half_width >= 1) return
    message = 'crossflow_mobile_ions requires zero ion_temperature_ev.'
    if (w%crossflow_mobile_ions .and. w%ion_temperature_ev /= 0) return
    status = SHEATH_OK
    message = ''
  end subroutine validate

  !> Use the signed normal speed and the positive part of the incidence cosine. The switch uses
  !! the same reference speed sqrt(e (Te + gamma Ti) / mi) on both sides, independent of the
  !! local screening in the rarefaction solution. Without light only rarefaction is applicable.
  subroutine solve_diurnal_sheath(input, solar_elevation_deg, result, status, message, with_profile)
    type(diurnal_input), intent(in) :: input
    real(dp), intent(in) :: solar_elevation_deg
    type(diurnal_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    logical, intent(in), optional :: with_profile
    type(rarefaction_input) :: wind
    type(rarefaction_sheath) :: root
    type(crossflow_exterior) :: outer
    type(fixed_reservoir_input) :: reservoir
    type(valley_model) :: valley
    real(dp) :: sine, pressure, energy, width, mach, x
    type(emission_source) :: photo
    character(256) :: rare_message, cross_message
    character(1) :: rare_branch, cross_branch
    logical :: day, overlap, profiles

    profiles = .false.
    if (present(with_profile)) profiles = with_profile

    call validate(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Solar elevation must lie in [-90, 90] degrees.'
    if (.not. ieee_is_finite(solar_elevation_deg)) return
    if (abs(solar_elevation_deg) > 90) return

    sine = sin(solar_elevation_deg*(pi/180))
    result%solar_elevation_deg = solar_elevation_deg
    result%ion_speed_mps = input%speed_mps*sine
    result%photo_flux_m2_s = input%zenith_photo_flux_m2_s*max(0.0_dp, sine)
    if (result%photo_flux_m2_s > 0) then
      photo = maxwellian_emission(1.0_dp, input%photo_temperature_ev)
      photo = photo%with_outward_flux(result%photo_flux_m2_s, input%electron_mass_kg)
    end if
    pressure = input%ion_pressure_factor*input%ion_temperature_ev
    energy = input%electron_temperature_ev + pressure
    mach = result%ion_speed_mps/sqrt(qe*energy/input%ion_mass_kg)
    result%nominal_mach = mach
    ! Keep the overlap above the warm-ion inlet cutoff of the cross-flow model.
    width = min(input%mach_half_width, 1 - sqrt(pressure/energy))
    day = result%photo_flux_m2_s > 0 .and. mach >= 1
    overlap = result%photo_flux_m2_s > 0 .and. abs(mach - 1) < width
    if (.not. day .or. overlap) call rarefaction_point(input, photo, result%ion_speed_mps, &
        result%rarefaction, rare_branch, result%rarefaction_status, rare_message, wind, root)
    if (day .or. overlap) call crossflow_point(input, photo, result%ion_speed_mps, result%photo_flux_m2_s, &
        result%crossflow, cross_branch, result%crossflow_status, cross_message, outer%layer, valley, reservoir)

    ! Keep an available candidate in the overlap, with both statuses visible to the caller.
    if (day) then
      status = result%crossflow_status
      message = cross_message
    else
      status = result%rarefaction_status
      message = rare_message
    end if
    if (status /= SHEATH_OK) then
      if (.not. overlap .or. min(result%rarefaction_status, result%crossflow_status) /= SHEATH_OK) return
      day = .not. day
    end if
    ! Evaluate the same cross-flow candidate on both sides of the switch for the estimate.
    if (profiles .and. result%crossflow_status == SHEATH_OK) then
      call exterior_of_layer(valley, outer, result%exterior_status, cross_message)
      if (result%exterior_status /= SHEATH_OK) then
        ! Recompute the layer too. A linear exterior cannot be attached to a nonlinear layer.
        call linear_profile(reservoir, input%crossflow_secondaries, input%crossflow_mobile_ions, outer, &
            result%linear_exterior)
        if (result%linear_exterior) then
          result%exterior_status = SHEATH_OK
          cross_branch = outer%layer%branch
          call layer_boundary(reservoir, outer%layer, result%photo_flux_m2_s, result%crossflow)
        end if
      end if
    end if
    if (day) then
      result%model = 'crossflow'
      result%branch = cross_branch
      result%crossflow_weight = 1
    else
      result%model = 'rarefaction'
      result%branch = rare_branch
      result%crossflow_weight = 0
    end if
    if (result%rarefaction_status == SHEATH_OK .and. result%crossflow_status == SHEATH_OK) then
      x = 0.5_dp*(1 + (mach - 1)/width)
      result%crossflow_weight = x*x*(3 - 2*x)
      result%estimate = interpolate(result%rarefaction, result%crossflow, result%crossflow_weight)
    else
      result%estimate = result%selected()
    end if
    status = SHEATH_OK
    message = ''
    if (.not. profiles) return
    if (day) then
      if (result%exterior_status == SHEATH_OK) then
        call move_alloc(outer%speed_mps, result%exterior_speed_mps)
        call move_alloc(outer%potential_v, result%exterior_potential_v)
        allocate (result%exterior_density_m3(size(result%exterior_speed_mps)), source=input%density_m3)
      end if
      associate (p => result%profile, layer => outer%layer)
        call move_alloc(layer%z_m, p%height_m)
        call move_alloc(layer%potential_v, p%potential_v)
        call move_alloc(layer%electric_field_v_m, p%electric_field_v_m)
        call move_alloc(layer%electron_density_m3, p%electron_density_m3)
        allocate (p%ion_density_m3(size(p%height_m)), source=input%density_m3)
        if (input%crossflow_mobile_ions) then
          p%ion_density_m3 = input%density_m3/sqrt(max(1.0_dp - &
              2.0_dp*qe*(p%potential_v - layer%edge_potential_v)/(input%ion_mass_kg*result%ion_speed_mps**2), &
              tiny(1.0_dp)))
        end if
      end associate
    else
      call rarefaction_sheath_profile(wind, root, result%profile, status, message, points=321, wall_points=64)
      if (status /= SHEATH_OK) return
      result%exterior_status = SHEATH_OK
      call move_alloc(root%wave_speed_mps, result%exterior_speed_mps)
      call move_alloc(root%wave_potential_v, result%exterior_potential_v)
      call move_alloc(root%wave_density_m3, result%exterior_density_m3)
    end if
  end subroutine solve_diurnal_sheath

  subroutine rarefaction_point(w, photo, speed, point, branch, status, message, wind, root)
    type(diurnal_input), intent(in) :: w
    type(emission_source), intent(in) :: photo
    real(dp), intent(in) :: speed
    type(diurnal_boundary), intent(out) :: point
    character(1), intent(out) :: branch
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(rarefaction_input), intent(out) :: wind
    type(rarefaction_sheath), intent(out) :: root
    real(dp) :: k
    k = w%rarefaction_kappa
    if (k > 0) then
      wind%electrons = [kappa_electrons(w%density_m3, w%electron_temperature_ev*(1 - 1.5_dp/k), k)]
    else
      wind%electrons = [maxwellian_electrons(w%density_m3, w%electron_temperature_ev)]
    end if
    wind%emission = photo
    wind%secondaries = w%rarefaction_secondaries
    wind%ion_speed_mps = speed
    wind%ion_temperature_ev = w%ion_temperature_ev
    wind%ion_pressure_factor = w%ion_pressure_factor
    wind%ion_mass_kg = w%ion_mass_kg
    wind%electron_mass_kg = w%electron_mass_kg
    call solve_rarefaction_sheath(wind, root, status, message)
    if (status /= SHEATH_OK) return
    branch = merge('A', 'C', root%minimum_potential_v < root%wall_potential_v)
    point = diurnal_boundary(root%wall_potential_v, root%edge_potential_v, root%minimum_potential_v, &
        root%wall_field_v_m, root%ion_flux_m2_s, root%electron_flux_m2_s, root%emitted_flux_m2_s, &
        root%escaping_flux_m2_s)
  end subroutine rarefaction_point

  pure function drifting_kappa_mixture(density_m3, kinetic_temperature_ev, kappa, speed) result(components)
    real(dp), intent(in) :: density_m3, kinetic_temperature_ev, kappa, speed
    integer, parameter :: m = 10
    type(reservoir_electrons) :: components(m)
    real(dp), parameter :: u_min = -log(80.0_dp), u_max = log(4.0_dp)
    real(dp) :: x(m), wt(m), weights(m), core_ev, s, u
    integer :: j
    core_ev = kinetic_temperature_ev*(1.0_dp - 1.5_dp/kappa)
    call gauss_legendre_unit(m, x, wt)
    do j = 1, m
      u = u_min + (u_max - u_min)*x(j)
      s = kappa*exp(u)
      weights(j) = wt(j)*exp((kappa - 0.5_dp)*log(s) - s)
      components(j) = maxwellian_electrons(1.0_dp, kappa*core_ev/s, speed)
    end do
    weights = weights/sum(weights)
    do j = 1, m
      components(j)%density_m3 = density_m3*weights(j)
    end do
  end function drifting_kappa_mixture

  subroutine crossflow_point(w, photo, speed, emitted, point, branch, status, message, layer, valley, wind)
    type(diurnal_input), intent(in) :: w
    type(emission_source), intent(in) :: photo
    real(dp), intent(in) :: speed, emitted
    type(diurnal_boundary), intent(out) :: point
    character(1), intent(out) :: branch
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(inner_layer), intent(out) :: layer
    type(valley_model), intent(out) :: valley
    type(fixed_reservoir_input), intent(out) :: wind

    if (w%crossflow_kappa .and. w%rarefaction_kappa > 0) then
      wind%electrons = drifting_kappa_mixture(w%density_m3, w%electron_temperature_ev, w%rarefaction_kappa, speed)
    else
      wind%electrons = [maxwellian_electrons(w%density_m3, w%electron_temperature_ev, speed)]
    end if
    wind%emission = photo
    wind%ion_density_m3 = w%density_m3
    wind%ion_entry_speed_mps = speed
    wind%ion_temperature_ev = w%ion_temperature_ev
    wind%ion_pressure_factor = w%ion_pressure_factor
    wind%ion_mass_kg = w%ion_mass_kg
    wind%electron_mass_kg = w%electron_mass_kg
    call fit_valley(wind, .false., valley, layer, status, message, secondaries=w%crossflow_secondaries, &
        mobile_ions=w%crossflow_mobile_ions)
    if (status /= SHEATH_OK) return
    branch = layer%branch
    call layer_boundary(wind, layer, emitted, point)
  end subroutine crossflow_point

  subroutine layer_boundary(wind, layer, emitted, point)
    type(fixed_reservoir_input), intent(in) :: wind
    type(inner_layer), intent(in) :: layer
    real(dp), intent(in) :: emitted
    type(diurnal_boundary), intent(out) :: point
    real(dp) :: threshold, absorbed
    ! The barrier is a quadrature panel boundary. Count only wind electrons reaching the wall,
    ! removing any return through the exterior on branch B from both incident and escaping flux.
    threshold = 2*qe*(layer%edge_potential_v - layer%minimum_potential_v)/wind%electron_mass_kg
    absorbed = sum(layer%inward_speed_mps*layer%inward_vdf_s_m4*layer%speed_weights_mps, &
        mask=layer%inward_speed_mps**2 >= threshold) - layer%returned_flux_m2_s
    point = diurnal_boundary(layer%wall_potential_v, layer%edge_potential_v, layer%minimum_potential_v, &
        layer%electric_field_v_m(1), wind%ion_density_m3*wind%ion_entry_speed_mps, absorbed, &
        emitted + layer%secondary_flux_m2_s, &
        layer%escaping_flux_m2_s - layer%returned_flux_m2_s)
  end subroutine layer_boundary

  ! Use the planar phase speeds and mode voltages before the disk area projection. At z/t only
  ! faster modes have arrived. Sum their voltages at midpoints between quadrature nodes.
  subroutine linear_profile(wind, secondaries, mobile_ions, outer, found)
    type(crossflow_secondaries), intent(in) :: secondaries
    logical, intent(in) :: mobile_ions
    type(fixed_reservoir_input), intent(in) :: wind
    type(crossflow_exterior), intent(inout) :: outer
    logical, intent(out) :: found
    type(crossflow_sheath) :: linear
    integer(i32) :: status
    integer :: n, j
    character(256) :: message
    call solve_crossflow_disk(wind, linear, status, message, exterior='linear', secondaries=secondaries, &
        mobile_ions=mobile_ions)
    found = status == SHEATH_OK
    if (.not. found) return
    outer%layer = linear%layer
    associate (v => linear%outward_speed_mps, step => linear%mode_voltage_v)
      n = size(v)
      outer%speed_mps = [0.0_dp, 0.5_dp*(v(:n - 1) + v(2:)), v(n)]
      allocate (outer%potential_v(n + 1))
      outer%potential_v(n + 1) = 0
      do j = n, 2, -1
        outer%potential_v(j) = outer%potential_v(j + 1) + step(j)
      end do
      outer%potential_v(1) = linear%layer%edge_potential_v
    end associate
  end subroutine linear_profile

  pure function interpolate(a, b, weight) result(c)
    type(diurnal_boundary), intent(in) :: a, b
    real(dp), intent(in) :: weight
    type(diurnal_boundary) :: c
    real(dp) :: r
    r = 1 - weight
    c%wall_potential_v = r*a%wall_potential_v + weight*b%wall_potential_v
    c%edge_potential_v = r*a%edge_potential_v + weight*b%edge_potential_v
    c%minimum_potential_v = r*a%minimum_potential_v + weight*b%minimum_potential_v
    c%wall_field_v_m = r*a%wall_field_v_m + weight*b%wall_field_v_m
    c%ion_flux_m2_s = r*a%ion_flux_m2_s + weight*b%ion_flux_m2_s
    c%electron_flux_m2_s = r*a%electron_flux_m2_s + weight*b%electron_flux_m2_s
    c%emitted_flux_m2_s = r*a%emitted_flux_m2_s + weight*b%emitted_flux_m2_s
    c%escaping_flux_m2_s = r*a%escaping_flux_m2_s + weight*b%escaping_flux_m2_s
  end function interpolate

  !> Local solar hours, with noon at 12 and both 0 and 24 at midnight. Latitude and solar
  !! declination are in degrees and default to zero. Solve each distinct elevation once,
  !! including on grids without a repeated midnight. Results and failures follow the caller's order.
  subroutine solve_diurnal_cycle(input, hours, results, status, message, latitude_deg, declination_deg, with_profile)
!$  use omp_lib, only: omp_get_max_threads, omp_set_num_threads, omp_in_parallel
    type(diurnal_input), intent(in) :: input
    real(dp), intent(in) :: hours(:)
    type(diurnal_sheath), intent(out) :: results(size(hours))
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp), intent(in), optional :: latitude_deg, declination_deg
    logical, intent(in), optional :: with_profile
    real(dp) :: lat, dec, sine
    real(dp), allocatable :: elevation(:)
    integer, allocatable :: owner(:), jobs(:), head(:), link(:)
    integer(i32), allocatable :: codes(:)
    character(256), allocatable :: reasons(:)
    integer :: i, j, k, bin, n, count, sunlit, threads
    logical :: profiles
    character(32) :: index
    lat = 0
    dec = 0
    if (present(latitude_deg)) lat = latitude_deg
    if (present(declination_deg)) dec = declination_deg
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require local hours in [0, 24] and latitude and declination in [-90, 90] degrees.'
    if (size(hours) == 0 .or. .not. all(ieee_is_finite(hours)) .or. .not. all(ieee_is_finite([lat, dec]))) return
    if (any(hours < 0 .or. hours > 24) .or. max(abs(lat), abs(dec)) > 90) return
    lat = lat*(pi/180)
    dec = dec*(pi/180)
    profiles = .false.
    if (present(with_profile)) profiles = with_profile
    n = size(hours)
    allocate (elevation(n), owner(n), jobs(n), head(n), link(n), codes(n), reasons(n))
    head = 0
    count = 0
    sunlit = 0
    do i = 1, n
      sine = sin(lat)*sin(dec) + cos(lat)*cos(dec)*cos(abs(hours(i) - 12)*(pi/12))
      if (abs(sine) < 8*epsilon(sine)) sine = 0
      elevation(i) = asin(max(-1.0_dp, min(1.0_dp, sine)))*(180/pi)
      ! The bin only narrows the search. Never merge nearby angles, even at the switch.
      bin = min(n, 1 + int(n*((90 + elevation(i))/180)))
      j = head(bin)
      do while (j /= 0)
        if (elevation(j) == elevation(i)) exit
        j = link(j)
      end do
      if (j /= 0) then
        owner(i) = j
        cycle
      end if
      owner(i) = i
      link(i) = head(bin)
      head(bin) = i
      count = count + 1
      jobs(count) = i
      if (elevation(i) > 0) sunlit = sunlit + 1
    end do

    ! A single illuminated column can use all workers in its own exterior fit. With
    ! independent columns, limit inner teams in this region only, as for crossflow batches.
    threads = 1
!$  if (.not. omp_in_parallel()) threads = min(count, omp_get_max_threads())
    if (sunlit == 1 .and. profiles) threads = 1
    if (threads > 1) then
      !$omp parallel default(none) num_threads(threads) private(i) &
      !$omp& shared(count, jobs, input, elevation, results, codes, reasons, profiles)
!$    call omp_set_num_threads(1)
      !$omp do schedule(dynamic, 1)
      do k = 1, count
        i = jobs(k)
        call solve_diurnal_sheath(input, elevation(i), results(i), codes(i), reasons(i), profiles)
      end do
      !$omp end do
      !$omp end parallel
    end if
    do i = 1, n
      if (owner(i) /= i) then
        results(i) = results(owner(i))
        cycle
      end if
      if (threads == 1) call solve_diurnal_sheath(input, elevation(i), results(i), codes(i), reasons(i), profiles)
      status = codes(i)
      if (status /= SHEATH_OK) then
        write (index, '(i0)') i
        message = 'Local time sample '//trim(index)//': '//trim(reasons(i))
        return
      end if
    end do
    message = ''
  end subroutine solve_diurnal_cycle
end module sheath_model_diurnal
