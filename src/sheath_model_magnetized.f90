! SPDX-License-Identifier: MIT
!> Floating plane in a uniform magnetic field. Initially neutral and current free.
!! Ions stream at fixed density and velocity in this high-Mach limit. The
!! potential excludes the uniform convection field -U x B.
module sheath_model_magnetized
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe, electron_mass, eps0, pi
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  use sheath_model_vectors, only: cross
  use sheath_model_emission, only: emission_source, binned_emission, validate_emission, emission_definition
  use sheath_model_characteristics, only: velocity_rule, start_rule, source_rule, sample_wind, rotation, move, inject
  implicit none
  private
  public :: gyrotropic_electrons, gyrotropic_wind, lambertian_spectrum, magnetized_options, magnetized_result
  public :: return_response, solve_magnetized_connection

  type :: gyrotropic_electrons
    real(dp) :: density_m3 = 0
    real(dp) :: parallel_temperature_ev = 0
    real(dp) :: perpendicular_temperature_ev = 0
    real(dp) :: parallel_drift_mps = 0   ! Along axis in the wind frame
  end type

  type :: gyrotropic_wind
    real(dp) :: velocity_mps(3) = 0
    real(dp) :: axis(3) = 0
    type(gyrotropic_electrons), allocatable :: electrons(:)
  end type

  !> Hemispheric number flux in total energy shells, with constant phase
  !! density per shell. Normal energy alone does not determine gyro motion.
  type :: lambertian_spectrum
    real(dp), allocatable :: total_energy_edges_ev(:), bin_flux_m2_s(:)
  end type

  type :: magnetized_options
    integer :: cells_per_debye = 8
    integer :: samples_per_cell = 64
    real(dp) :: max_step_omega_pe_t = .0625_dp
    real(dp) :: average_fraction = .4_dp
    real(dp) :: reference_speed = 5._dp
    real(dp) :: guard_sigma = 5.5_dp
    integer :: sequence = 1
  end type

  type :: return_response
    real(dp) :: outgoing_m2 = 0, returned_m2 = 0, reabsorbed_m2 = 0, lost_m2 = 0
    complex(dp) :: kernel = 0
    real(dp) :: mean_delay_s = 0, rms_displacement_m = 0
  end type

  !> Profiles are averaged in time. Charge and number integrals are
  !! cumulative to the end. Use the reference spread and convergence
  !! under changes in resolution, region and sequence to assess noise.
  type :: magnetized_result
    real(dp) :: end_time_s = 0, mean_time_s = 0, plasma_frequency_rad_s = 0
    real(dp) :: reference_length_m = 0, monitor_height_m = 0
    ! Integrals of the face field (Gauss law) and the linear field
    ! interpolated along characteristics. Compare at fixed reference.
    real(dp), allocatable :: height_m(:), potential_v(:), force_potential_v(:)
    real(dp), allocatable :: field_v_m(:), wind_density_m3(:), emitted_density_m3(:)
    real(dp) :: surface_charge_c_m2 = 0, ion_inflow_m2 = 0, emitted_m2 = 0, wind_absorbed_m2 = 0, reabsorbed_m2 = 0
    real(dp) :: reference_rms_v = 0, reference_emitted_fraction = 0
    real(dp), private :: axes(3, 3) = 0, fluence = 0
    real(dp), allocatable, private :: events(:, :)
  contains
    procedure :: return_response => response
  end type

  interface solve_magnetized_connection
    module procedure solve_thermal, solve_spectral
  end interface
contains

  !> First passages out through the monitor in [start,stop), each
  !! followed for delay_s. Each first return contributes exp(i*w*t-i*k.r)
  !! to the kernel normalized by all departures. RMS displacement and
  !! mean delay are conditional on a return. Both are zero if none return.
  subroutine response(self, start_s, stop_s, delay_s, result, status, message, wavevector_rad_m, angular_frequency_rad_s)
    class(magnetized_result), intent(in) :: self
    real(dp), intent(in) :: start_s, stop_s, delay_s
    type(return_response), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: wavevector_rad_m(3), angular_frequency_rad_s
    real(dp) :: k(3), w, dt, finish, phase
    integer :: i, n, r, cut, wall
    status = SHEATH_INVALID_ARGUMENT
    k = 0
    w = 0
    if (present(wavevector_rad_m)) k = wavevector_rad_m
    if (present(angular_frequency_rad_s)) w = angular_frequency_rad_s
    message = 'Require finite input and a nonempty observation interval followed through the delay.'
    if (.not. allocated(self%events)) return
    if (.not. all(ieee_is_finite([start_s, stop_s, delay_s, k, w]))) return
    if (start_s < 0 .or. stop_s <= start_s .or. delay_s < 0 .or. stop_s + delay_s > self%end_time_s*(1 + 1.e-12_dp)) return
    message = 'The wavevector must be tangential.'
    k = matmul(self%axes, k)
    if (abs(k(1)) > 1.e-10_dp*norm2(k)) return
    n = 0
    r = 0
    cut = 0
    wall = 0
    do i = 1, size(self%events, 2)
      associate (e => self%events(:, i))
        if (e(1) < start_s .or. e(1) >= stop_s) cycle
        n = n + 1
        finish = e(1) + delay_s
        if (e(2) >= 0 .and. e(2) <= finish) then
          r = r + 1
          dt = e(2) - e(1)
          result%mean_delay_s = result%mean_delay_s + dt
          result%rms_displacement_m = result%rms_displacement_m + sum(e(5:6)**2)
          phase = w*dt - dot_product(k(2:3), e(5:6))
          result%kernel = result%kernel + cmplx(cos(phase), sin(phase), dp)
        else if (e(4) >= 0 .and. e(4) <= finish) then
          cut = cut + 1
        end if
        if (e(3) >= 0 .and. e(3) <= finish) wall = wall + 1
      end associate
    end do
    message = 'No first outward passages in the selected window.'
    if (n == 0) return
    result%kernel = result%kernel/n
    result%outgoing_m2 = self%fluence*n
    result%returned_m2 = self%fluence*r
    result%reabsorbed_m2 = self%fluence*wall
    result%lost_m2 = self%fluence*cut
    if (r > 0) then
      result%mean_delay_s = result%mean_delay_s/r
      result%rms_displacement_m = sqrt(result%rms_displacement_m/r)
    end if
    status = SHEATH_OK
    message = ''
  end subroutine

  subroutine solve_thermal(wind, emission, normal, axial_field_t, end_omega_pe_t, monitor_height_m, &
      result, status, message, options)
    type(gyrotropic_wind), intent(in) :: wind
    type(emission_source), intent(in) :: emission
    real(dp), intent(in) :: normal(3), axial_field_t, end_omega_pe_t, monitor_height_m
    type(magnetized_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(magnetized_options), intent(in), optional :: options
    type(source_rule) :: source
    real(dp), allocatable :: edges(:), bins(:)
    real(dp) :: flux
    logical :: binned
    call validate_emission(emission, status, message)
    if (status /= SHEATH_OK) return
    if (emission%is_binned()) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'Supply total energy bins as a lambertian_spectrum instead of a normal spectrum.'
      return
    end if
    call emission_definition(emission, electron_mass, binned, flux, source%temperature, edges, bins)
    call solve(wind, source, flux, normal, axial_field_t, end_omega_pe_t, monitor_height_m, &
        result, status, message, options)
  end subroutine

  subroutine solve_spectral(wind, emission, normal, axial_field_t, end_omega_pe_t, monitor_height_m, &
      result, status, message, options)
    type(gyrotropic_wind), intent(in) :: wind
    type(lambertian_spectrum), intent(in) :: emission
    real(dp), intent(in) :: normal(3), axial_field_t, end_omega_pe_t, monitor_height_m
    type(magnetized_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(magnetized_options), intent(in), optional :: options
    type(source_rule) :: source
    real(dp) :: flux
    integer :: i
    status = SHEATH_INVALID_ARGUMENT
    message = 'Specify total energy bands and integrated number fluxes.'
    if (.not. allocated(emission%total_energy_edges_ev) .or. .not. allocated(emission%bin_flux_m2_s)) return
    call validate_emission(binned_emission(emission%total_energy_edges_ev, emission%bin_flux_m2_s), status, message)
    if (status /= SHEATH_OK) return
    source%temperature = 0
    ! A caller can store its first energy edge at index zero.
    ! The quadrature indexes both arrays from one, independent of input bounds.
    source%edges = emission%total_energy_edges_ev(:)
    source%cdf = emission%bin_flux_m2_s(:)
    do i = 2, size(source%cdf)
      source%cdf(i) = source%cdf(i) + source%cdf(i - 1)
    end do
    flux = source%cdf(size(source%cdf))
    if (flux > 0) source%cdf = source%cdf/flux
    call solve(wind, source, flux, normal, axial_field_t, end_omega_pe_t, monitor_height_m, &
        result, status, message, options)
  end subroutine

  subroutine solve(wind, source, flux, normal, axial_field_t, age, monitor_height_m, result, status, message, options)
    type(gyrotropic_wind), intent(in) :: wind
    type(source_rule), intent(inout) :: source
    real(dp), intent(in) :: flux, normal(3), axial_field_t, age, monitor_height_m
    type(magnetized_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(magnetized_options), intent(in), optional :: options
    type(magnetized_options) :: o
    type(velocity_rule) :: rule
    real(dp), allocatable :: comp(:, :), ambient(:, :), wall(:, :), nodes(:), counts(:), photo(:), faces(:), phi(:), mean(:, :)
    integer, allocatable :: ids(:)
    real(dp) :: b(3), n(3), u(3), tangent(3), c, s, r(3, 3), kick(3), temp, density, v0, wp, omega, length
    real(dp) :: time, dt, h, rate, guard, scale, outer, steps_real, height, thermal, previous, charge, surface
    real(dp) :: duration, weight, far_m2, wsum, center_time, fluence
    integer :: nw, np, steps, last, total, first_ref, initial, cells, grid, per_cell, it, j, i, ier
    integer :: outgoing, returned, absorbed, after
    status = SHEATH_INVALID_ARGUMENT
    o = magnetized_options()
    if (present(options)) o = options
    grid = o%cells_per_debye
    per_cell = o%samples_per_cell
    message = 'Require finite wind, axis and normal, field, positive monitor height and positive age.'
    if (.not. all(ieee_is_finite([normal, wind%velocity_mps, wind%axis, axial_field_t, age, monitor_height_m, flux]))) return
    if (age <= 0 .or. monitor_height_m <= 0 .or. norm2(normal) <= 0 .or. norm2(wind%axis) <= 0) return
    message = 'Invalid resolution, sequence, averaging or cutoff settings.'
    if (.not. all(ieee_is_finite([o%max_step_omega_pe_t, o%average_fraction, o%guard_sigma, o%reference_speed]))) return
    if (min(grid, per_cell, o%sequence) < 1 .or. min(o%guard_sigma, o%reference_speed, o%max_step_omega_pe_t) <= 0) return
    if (o%average_fraction < 0 .or. o%average_fraction > 1 .or. o%max_step_omega_pe_t > 1) return
    message = 'Specify gyrotropic components with positive densities and temperatures and finite drifts.'
    if (.not. allocated(wind%electrons)) return
    if (size(wind%electrons) == 0) return
    allocate (comp(4, size(wind%electrons)))
    do j = 1, size(comp, 2)
      associate (e => wind%electrons(j + lbound(wind%electrons, 1) - 1))
        comp(:, j) = [e%density_m3, e%parallel_temperature_ev, e%perpendicular_temperature_ev, e%parallel_drift_mps]
      end associate
    end do
    if (.not. all(ieee_is_finite(comp))) return
    if (any(comp(1:3, :) <= 0)) return
    message = 'Require the density-weighted mean drift relative to the wind to vanish.'
    if (abs(sum(comp(1, :)*comp(4, :))) > 1.e-10_dp*max(1._dp, sum(abs(comp(1, :)*comp(4, :))))) return
    n = normal/norm2(normal)
    b = wind%axis/norm2(wind%axis)
    tangent = b - n*dot_product(n, b)
    if (norm2(tangent) < 1.e-12_dp) then
      j = minloc(abs(n), dim=1)
      tangent = -n*n(j)
      tangent(j) = tangent(j) + 1
    end if
    tangent = tangent/norm2(tangent)
    result%axes(1, :) = n
    result%axes(2, :) = tangent
    result%axes(3, :) = cross(n, tangent)
    c = min(1._dp, max(-1._dp, dot_product(n, b)))
    s = min(1._dp, max(-1._dp, dot_product(tangent, b)))
    density = sum(comp(1, :))
    temp = comp(2, maxloc(comp(1, :), dim=1))
    v0 = sqrt(qe*temp/electron_mass)
    wp = sqrt(density*qe**2/(electron_mass*eps0))
    message = 'Wind outside representable scales.'
    if (.not. all(ieee_is_finite([v0, wp])) .or. min(wp, v0) <= 0) return
    omega = qe*axial_field_t/(electron_mass*wp)
    length = v0/wp
    u = matmul(result%axes, wind%velocity_mps)/v0
    message = 'Require wind incident on the plane.'
    if (u(1) >= 0) return
    comp(1, :) = comp(1, :)/density
    comp(2:3, :) = comp(2:3, :)/temp
    comp(4, :) = comp(4, :)/v0
    source%temperature = source%temperature/temp
    if (allocated(source%edges)) source%edges = source%edges/temp
    h = 1._dp/grid
    scale = real(grid, dp)*per_cell
    rate = flux/(density*v0)*scale
    height = monitor_height_m/length*grid
    ! The retreating outer boundary removes characteristics in the
    ! extra incoming buffer. It never sets a voltage or resets a current.
    guard = 0
    do j = 1, size(comp, 2)
      thermal = sqrt(c*c*comp(2, j) + s*s*comp(3, j))
      guard = max(guard, abs(u(1) + c*comp(4, j)) + o%guard_sigma*thermal)
    end do
    outer = max((20 + o%reference_speed*age)*grid, (height + 4._dp*grid)/.8_dp)
    steps_real = age*max(1/o%max_step_omega_pe_t, abs(omega)*8)
    message = 'Requested integration exceeds index range.'
    if (.not. all(ieee_is_finite([steps_real, rate, outer, guard]))) return
    if (max(steps_real, age*rate, (outer + guard*age*grid + 2)*per_cell) >= huge(last)) return
    steps = max(1, ceiling(steps_real))
    dt = age/steps
    last = ceiling(outer)
    first_ref = int(.8_dp*last)
    cells = last + ceiling(guard*age*grid)
    initial = cells*per_cell
    total = int(age*rate + .5_dp)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Unable to allocate integration arrays.'
    allocate (ambient(4, initial), wall(4, total), ids(total), result%events(6, total), nodes(0:cells), faces(0:cells), &
        counts(0:cells), photo(0:cells), phi(0:last), mean(5, 0:last), stat=ier)
    if (ier /= 0) return
    call start_rule(rule, o%sequence, .false.)
    call rotation(c, s, omega, -.5_dp*dt, r, kick)
    call sample_wind(rule, comp, c, s, per_cell, r, ambient)
    call start_rule(rule, o%sequence, .true.)
    call rotation(c, s, omega, dt, r, kick)
    nw = initial
    np = 0
    result%events(1:4, :) = -1
    result%events(5:6, :) = 0
    surface = 0
    nodes = 0
    outgoing = 0
    absorbed = 0
    returned = 0
    mean = 0
    center_time = 0
    wsum = 0
    far_m2 = 0
    duration = o%average_fraction*age
    do it = 1, steps
      time = it*dt
      if (it == steps) time = age
      cells = last + ceiling(guard*(age - time)*grid)
      counts(:cells) = 0
      photo(:cells) = 0
      call move(ambient, nw, r, kick, u, time, dt, grid, cells, nodes, counts, absorbed, height)
      call move(wall, np, r, kick, u, time, dt, grid, cells, nodes, photo, returned, height, result%events, ids)
      after = int(time*rate + .5_dp)
      call inject(rule, source, wall, np, ids, result%events, outgoing + 1, after, rate, surface, u, c, s, &
          omega, time, dt, grid, cells, height, photo, returned)
      outgoing = after
      surface = (real(outgoing, dp) - absorbed - returned)/scale - time*u(1)
      previous = 0
      do i = 0, cells
        charge = 1 - (counts(i) + photo(i))/per_cell
        if (i == 0 .or. i == cells) charge = charge - .5_dp
        previous = previous + charge*h
        faces(i) = surface + previous
        nodes(i) = faces(i) - .5_dp*h*charge
      end do
      if (duration <= dt) then
        if (it /= steps) cycle
        weight = 1
      else if (age - time > 0 .and. age - time < duration) then
        weight = sin(pi*(age - time)/duration)**2
      else
        cycle
      end if
      phi(0) = 0
      do i = 1, last
        phi(i) = phi(i - 1) - h*faces(i - 1)
      end do
      phi = phi - sum(phi(first_ref:))/(last - first_ref + 1)
      far_m2 = far_m2 + weight*sum(phi(first_ref:)**2)/(last - first_ref + 1)
      mean(1, :) = mean(1, :) + weight*phi
      ! Integrating the interpolated force changes phi by -h Q_i/4
      ! plus a constant from the new choice of zero.
      phi = phi + .5_dp*h*(nodes(:last) - faces(:last))
      phi = phi - sum(phi(first_ref:))/(last - first_ref + 1)
      mean(5, :) = mean(5, :) + weight*phi
      mean(2, 0) = mean(2, 0) + weight*surface
      mean(2, 1:) = mean(2, 1:) + weight*nodes(1:last)
      mean(3, :) = mean(3, :) + weight*counts(:last)/per_cell
      mean(4, :) = mean(4, :) + weight*photo(:last)/per_cell
      if (cells == last) mean(3:4, last) = mean(3:4, last) + weight*[counts(last), photo(last)]/per_cell
      wsum = wsum + weight
      center_time = center_time + weight*time
    end do
    message = 'Invalid magnetized time average.'
    if (wsum <= 0 .or. .not. all(ieee_is_finite(mean))) return
    mean = mean/wsum
    mean(3:4, 0) = 2*mean(3:4, 0)
    result%events(1:4, :) = result%events(1:4, :)/wp
    result%events(5:6, :) = result%events(5:6, :)*length
    fluence = density*length/scale
    result%fluence = fluence
    result%end_time_s = age/wp
    result%mean_time_s = center_time/(wp*wsum)
    result%plasma_frequency_rad_s = wp
    result%reference_length_m = length
    result%monitor_height_m = monitor_height_m
    allocate (result%height_m(last + 1))
    do i = 0, last
      result%height_m(i + 1) = i*(h*length)
    end do
    result%potential_v = temp*mean(1, :)
    result%force_potential_v = temp*mean(5, :)
    result%field_v_m = (temp/length)*mean(2, :)
    result%wind_density_m3 = density*mean(3, :)
    result%emitted_density_m3 = density*mean(4, :)
    result%surface_charge_c_m2 = qe*density*length*surface
    result%ion_inflow_m2 = -u(1)*age*density*length
    result%emitted_m2 = outgoing*fluence
    result%wind_absorbed_m2 = absorbed*fluence
    result%reabsorbed_m2 = returned*fluence
    result%reference_rms_v = temp*sqrt(far_m2/wsum)
    result%reference_emitted_fraction = sum(mean(4, first_ref:))/(last - first_ref + 1)
    status = SHEATH_OK
    message = ''
  end subroutine
end module sheath_model_magnetized
