! SPDX-License-Identifier: MIT
!> Finite-age contact between a floating plane and an initially undisturbed wind.
!! Vlasov electrons with kinetic or isothermal fluid ions. Only the
!! inflow is prescribed at each boundary.
module sheath_model_connection
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe, eps0, pi
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  use sheath_model_reservoir, only: fixed_reservoir_input, reservoir_electrons, validate_connection_wind, &
      kinetic_wind_input, validate_kinetic_wind
  use sheath_model_emission, only: emission_source
  use sheath_model_fixed_emission, only: fixed_emission
  use sheath_model_transport, only: streaming, accelerate, ion_stream
  implicit none
  private
  public :: connection_options, connection_result, energy_barriers, solve_connection
  public :: kinetic_energy_budget

  interface solve_connection
    module procedure solve_fluid_connection, solve_kinetic_connection
  end interface

  !> Resolution in units of 1/omega_pe and v_ref/omega_pe. v_ref is the
  !! thermal speed sqrt(e*T_ref/m_e) of the densest Maxwellian (T_ref in eV).
  !! Each kinetic velocity grid uses velocity_cells bins.
  !! A Hann average covers the last average_fraction of the evolution.
  !! Zero selects just the midpoint of the last step.
  !! track_emission follows the wall contribution through the same remaps.
  type :: connection_options
    integer :: velocity_cells = 384
    real(dp) :: wall_step_debye = 0.06_dp
    real(dp) :: outer_step_debye = 2.0_dp
    real(dp) :: grid_growth = 1.04_dp
    real(dp) :: max_step_omega_pe_t = 0.05_dp
    real(dp) :: average_fraction = 0.4_dp
    logical :: track_emission = .false.
  end type connection_options

  !> Normal energy thresholds on the frozen mean potential. The voltage
  !! at height is relative to the far wind, wall_relative_v to that height.
  !! Energy need not be conserved during a time-dependent flight.
  type :: energy_barriers
    real(dp) :: height_potential_v, wall_relative_v
    real(dp) :: wall_to_height_ev, height_to_wall_ev, height_to_wind_ev, wind_to_height_ev
  end type energy_barriers

  !> Normal kinetic energy per area from the start through end_time_s.
  !! Inflow is net at both ends. Positive work accelerates this population.
  !! Positive residual means numerical heating.
  type :: kinetic_energy_budget
    real(dp) :: change_j_m2, net_inflow_j_m2, electric_work_j_m2, residual_j_m2
  end type kinetic_energy_budget

  !> Finite-time averages. Positive velocities, number fluxes and currents
  !! point away from the wall. Fields, fluxes and currents live on z_m faces.
  !! Densities and distributions (velocity, cell) live between faces.
  !! The ion velocity grid and distribution are unallocated for fluid ions.
  !! potential_std_v and wall_relative_std_v give temporal standard
  !! deviations of the local potential and wall minus local potential.
  !! The net wall electron flux includes emission. Surface charge per area
  !! is eps0*electric_field_v_m(1). No stationary branch is assumed.
  !! If track_emission, the emitted_electron arrays isolate electrons
  !! from the wall including returns. The flux is a signed face flux.
  !! Otherwise both arrays are unallocated.
  !! Energies cover the whole interval independently of the averaging.
  !! field_energy_j_m2 is the final electrostatic energy. The injected
  !! emission_energy_j_m2 is already included in the net electron inflow.
  !! ion_energy is unallocated for isothermal fluid ions.
  type :: connection_result
    real(dp) :: plasma_frequency_rad_s, thermal_speed_mps, debye_length_m
    real(dp) :: mean_time_s, end_time_s
    real(dp) :: wall_potential_v, minimum_potential_v, minimum_height_m
    real(dp), allocatable :: z_m(:), potential_v(:), potential_std_v(:), wall_relative_std_v(:), electric_field_v_m(:)
    real(dp), allocatable :: electron_flux_m2_s(:), ion_flux_m2_s(:), current_a_m2(:), displacement_current_a_m2(:)
    real(dp), allocatable :: electron_velocity_mps(:), electron_vdf_s_m4(:, :), electron_density_m3(:)
    real(dp), allocatable :: emitted_electron_vdf_s_m4(:, :), emitted_electron_flux_m2_s(:)
    real(dp), allocatable :: ion_velocity_mps(:), ion_vdf_s_m4(:, :), ion_density_m3(:)
    type(kinetic_energy_budget) :: electron_energy
    type(kinetic_energy_budget), allocatable :: ion_energy
    real(dp) :: field_energy_j_m2, emission_energy_j_m2
  contains
    procedure :: barriers_at => evaluate_barriers
  end type connection_result

contains

  !> Interpolate the voltage linearly and include only extrema on the
  !! specified path. charge_number is q/e (electron -1, proton +1).
  subroutine evaluate_barriers(self, height_m, charge_number, barriers, status, message)
    class(connection_result), intent(in) :: self
    real(dp), intent(in) :: height_m
    integer, intent(in) :: charge_number
    type(energy_barriers), intent(out) :: barriers
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer :: k
    real(dp) :: local, inner, outer, q
    status = SHEATH_INVALID_ARGUMENT
    message = 'charge_number must be nonzero.'
    if (charge_number == 0) return
    message = 'height_m must be in a solved column.'
    if (.not. allocated(self%potential_v) .or. .not. ieee_is_finite(height_m)) return
    if (height_m < 0 .or. height_m > self%z_m(size(self%z_m))) return
    k = 1 + count(self%z_m < height_m)
    local = self%potential_v(k)
    if (k > 1) then
      q = (self%z_m(k) - height_m)/(self%z_m(k) - self%z_m(k - 1))
      local = local + q*(self%potential_v(k - 1) - local)
    end if
    inner = max(charge_number*local, maxval(charge_number*self%potential_v(:k - 1)))
    outer = max(charge_number*local, maxval(charge_number*self%potential_v(k:)))
    barriers%height_potential_v = local
    barriers%wall_relative_v = self%wall_potential_v - local
    barriers%wall_to_height_ev = inner - charge_number*self%wall_potential_v
    barriers%height_to_wall_ev = inner - charge_number*local
    barriers%height_to_wind_ev = outer - charge_number*local
    barriers%wind_to_height_ev = outer
    status = SHEATH_OK
    message = ''
  end subroutine evaluate_barriers

  !> Evolve to end_omega_pe_t in inverse electron plasma frequencies from
  !! the onset of absorption and emission. The far wind must already be
  !! neutral and current free. Set the potential to zero in that distant wind.
  subroutine solve_fluid_connection(input, end_omega_pe_t, result, status, message, options)
    type(fixed_reservoir_input), intent(in) :: input
    real(dp), intent(in) :: end_omega_pe_t
    type(connection_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(connection_options), intent(in), optional :: options
    call validate_connection_wind(input, status, message)
    if (status /= SHEATH_OK) return
    call solve_column(input%electrons, input%emission, input%ion_density_m3, input%ion_entry_speed_mps, &
        input%electron_mass_kg, input%ion_mass_kg, &
        input%ion_temperature_ev*input%ion_pressure_factor, .false., end_omega_pe_t, result, status, message, options)
  end subroutine solve_fluid_connection

  subroutine solve_kinetic_connection(input, end_omega_pe_t, result, status, message, options)
    type(kinetic_wind_input), intent(in) :: input
    real(dp), intent(in) :: end_omega_pe_t
    type(connection_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(connection_options), intent(in), optional :: options
    real(dp) :: n0, inlet

    call validate_kinetic_wind(input, n0, inlet, status, message)
    if (status /= SHEATH_OK) return
    call solve_column(input%electrons, input%emission, n0, inlet, input%electron_mass_kg, input%ion_mass_kg, &
        input%ion_temperature_ev, .true., end_omega_pe_t, result, status, message, options)
  end subroutine solve_kinetic_connection

  subroutine solve_column(electrons, source, n0, speed, me, mi, ion_temp, kinetic, end_omega_pe_t, &
      result, status, message, options)
    type(reservoir_electrons), intent(in) :: electrons(:)
    type(emission_source), intent(in) :: source
    real(dp), intent(in) :: n0, speed, me, mi, ion_temp, end_omega_pe_t
    logical, intent(in) :: kinetic
    type(connection_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(connection_options), intent(in), optional :: options
    type(connection_options) :: opt
    type(fixed_emission) :: emission
    real(dp) :: temperature, v0, omega, inlet, mu, sound2, flux_unit
    real(dp) :: dt, dv, vmax, extent, imax, sigma, di
    real(dp), allocatable :: velocity(:), wind(:), emitted(:), z(:)
    integer :: nv, steps, window
    logical :: ok

    if (present(options)) opt = options
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a positive finite end_omega_pe_t and valid connection resolution and averaging options.'
    if (.not. all(ieee_is_finite([end_omega_pe_t, opt%wall_step_debye, opt%outer_step_debye, opt%grid_growth, &
        opt%max_step_omega_pe_t, opt%average_fraction]))) return
    if (end_omega_pe_t <= 0 .or. opt%wall_step_debye <= 0 .or. opt%wall_step_debye > min(1.0_dp, opt%outer_step_debye) &
        .or. opt%grid_growth < 1 .or. opt%max_step_omega_pe_t <= 0 .or. opt%max_step_omega_pe_t > 1 &
        .or. opt%average_fraction < 0 .or. opt%average_fraction > 1) return
    nv = opt%velocity_cells
    if (nv < 2 .or. mod(nv, 2) /= 0) return

    temperature = electrons(maxloc(electrons%density_m3, dim=1))%temperature_ev
    v0 = sqrt(qe*temperature/me)
    omega = sqrt(n0*qe**2/(eps0*me))
    flux_unit = n0*v0
    inlet = speed/v0
    mu = mi/me
    sound2 = ion_temp/(temperature*mu)
    ! The shortest wave has upwind eigenvalue -4*speed/dx. RK2 needs
    ! a Courant number below 1/2, including both ion characteristics.
    dt = opt%max_step_omega_pe_t
    if (.not. kinetic) dt = min(dt, 0.45_dp*opt%wall_step_debye/(inlet + sqrt(sound2)))
    message = 'The requested age or resolution exceeds the grid index range.'
    if (end_omega_pe_t/dt >= huge(steps) .or. 4/opt%wall_step_debye + 1 >= huge(steps)/nv) return
    steps = ceiling(end_omega_pe_t/dt)
    window = max(1, ceiling(steps*opt%average_fraction))
    dt = end_omega_pe_t/steps

    call emission%initialize(source, me, flux_unit)
    allocate (velocity(nv), wind(nv), emitted(nv))
    call velocity_grid(electrons, n0, emission, temperature, v0, velocity, dv, vmax, wind, emitted, ok)
    message = 'Increase velocity_cells to resolve the coldest Maxwellian.'
    if (.not. ok) return
    di = 0
    if (kinetic) then
      sigma = sqrt(sound2)
      ! Leave at least 8 T_ref of kinetic energy beyond the 6-sigma tail.
      imax = max(abs(inlet) + 8.5_dp*sigma, sqrt((abs(inlet) + 6*sigma)**2 + 16/mu))
      vmax = max(imax, vmax)
      di = 2*imax/nv
      message = 'Increase velocity_cells to resolve the ion Maxwellian.'
      if (di > sigma/3) return
    end if
    extent = 4 + end_omega_pe_t*vmax
    message = 'The requested age or resolution exceeds the grid index range.'
    call make_faces(opt, extent, z)
    if (.not. allocated(z)) return

    result%thermal_speed_mps = v0
    result%plasma_frequency_rad_s = omega
    result%debye_length_m = v0/omega
    result%mean_time_s = dt*(steps - 0.5_dp*window)/omega
    result%end_time_s = end_omega_pe_t/omega
    result%z_m = z*result%debye_length_m
    result%electron_velocity_mps = velocity*v0
    call evolve(z, velocity, wind, emitted, steps, window, dt, dv, di, inlet, mu, sound2, n0*qe*temperature*result%debye_length_m, &
        opt%track_emission, result, status, message)
    if (status /= SHEATH_OK) return
    result%potential_v = result%potential_v*temperature
    result%potential_std_v = result%potential_std_v*temperature
    result%wall_relative_std_v = result%wall_relative_std_v*temperature
    result%electric_field_v_m = result%electric_field_v_m*(temperature/result%debye_length_m)
    result%wall_potential_v = result%potential_v(1)
    result%minimum_potential_v = minval(result%potential_v)
    result%minimum_height_m = result%z_m(minloc(result%potential_v, dim=1))
    result%electron_flux_m2_s = result%electron_flux_m2_s*flux_unit
    result%ion_flux_m2_s = result%ion_flux_m2_s*flux_unit
    result%current_a_m2 = qe*(result%ion_flux_m2_s - result%electron_flux_m2_s)
    result%displacement_current_a_m2 = result%displacement_current_a_m2*(qe*flux_unit)
    result%electron_density_m3 = result%electron_density_m3*n0
    result%ion_density_m3 = result%ion_density_m3*n0
    result%electron_vdf_s_m4 = result%electron_vdf_s_m4*(n0/(dv*v0))
    if (opt%track_emission) then
      result%emitted_electron_vdf_s_m4 = result%emitted_electron_vdf_s_m4*(n0/(dv*v0))
      result%emitted_electron_flux_m2_s = result%emitted_electron_flux_m2_s*flux_unit
    end if
    if (kinetic) then
      result%ion_velocity_mps = result%ion_velocity_mps*v0
      result%ion_vdf_s_m4 = result%ion_vdf_s_m4*(n0/(di*v0))
    end if
  end subroutine solve_column

  pure function maxwellian(velocity, u, sigma) result(w)
    real(dp), intent(in) :: velocity(:), u, sigma
    real(dp) :: w(size(velocity)), mean, variance
    w = exp(-0.5_dp*((velocity - u)/sigma)**2)
    w = w/sum(w)
    ! Remove only the quadrature error in the first moment.
    mean = dot_product(w, velocity)
    variance = dot_product(w, (velocity - mean)**2)
    w = w*(1 + (u - mean)*(velocity - mean)/variance)
  end function maxwellian

  subroutine velocity_grid(electrons, n0, emission, temperature, v0, velocity, dv, vmax, wind, emitted, ok)
    type(reservoir_electrons), intent(in) :: electrons(:)
    real(dp), intent(in) :: n0
    type(fixed_emission), intent(in) :: emission
    real(dp), intent(in) :: temperature, v0
    real(dp), intent(out) :: velocity(:), dv, vmax, wind(:), emitted(:)
    logical, intent(out) :: ok
    real(dp) :: u, sigma, narrowest, tail, next
    integer :: nv, i, j
    nv = size(velocity)
    narrowest = minval(sqrt(electrons%temperature_ev/temperature))
    vmax = maxval(abs(electrons%drift_mps)/v0 + 8.5_dp*sqrt(electrons%temperature_ev/temperature))
    if (emission%total > 0) then
      if (emission%binned) then
        vmax = max(vmax, sqrt(2*emission%edges(emission%last + 1)/temperature + 16))
      else
        sigma = sqrt(emission%temperature/temperature)
        vmax = max(vmax, 8.5_dp*sigma)
        narrowest = min(narrowest, sigma)
      end if
    end if
    dv = 2*vmax/nv
    ok = dv <= narrowest/3
    if (.not. ok) return
    do j = 1, nv
      velocity(j) = (j - 0.5_dp*(nv + 1))*dv
    end do
    wind = 0.0_dp
    do i = 1, size(electrons)
      associate (c => electrons(i))
        u = -c%drift_mps/v0
        sigma = sqrt(c%temperature_ev/temperature)
        wind = wind + (c%density_m3/n0)*maxwellian(velocity, u, sigma)
      end associate
    end do
    emitted = 0.0_dp
    if (emission%total > 0) then
      tail = emission%total
      do j = nv/2 + 1, nv
        next = emission%flux_above(0.5_dp*temperature*((j - nv/2)*dv)**2)
        emitted(j) = max(tail - next, 0.0_dp)/velocity(j)
        tail = next
      end do
      emitted = emitted*(emission%total/dot_product(velocity, emitted))
    end if
  end subroutine velocity_grid

  subroutine make_faces(opt, extent, z)
    type(connection_options), intent(in) :: opt
    real(dp), intent(in) :: extent
    real(dp), allocatable, intent(out) :: z(:)
    integer :: first, n, i
    real(dp) :: h, x
    first = ceiling(4/opt%wall_step_debye)
    h = opt%wall_step_debye
    n = first
    x = n*h
    if ((extent - x)/opt%outer_step_debye >= huge(n)/opt%velocity_cells - n - 1) return
    do while (x < extent)
      h = min(opt%outer_step_debye, h*opt%grid_growth)
      x = x + h
      n = n + 1
      if (n + 1 >= huge(n)/opt%velocity_cells) return
    end do
    allocate (z(n + 1))
    h = opt%wall_step_debye
    do i = 1, first + 1
      z(i) = (i - 1)*h
    end do
    do i = first + 2, n + 1
      h = min(opt%outer_step_debye, h*opt%grid_growth)
      z(i) = z(i - 1) + h
    end do
  end subroutine make_faces

  pure real(dp) function work(dx, mid, transfer)
    !! Integrate the product of two linear interpolants between faces.
    real(dp), intent(in) :: dx(:), mid(:), transfer(:)
    integer :: n
    n = size(dx)
    work = dot_product(dx, (2*mid(:n) + mid(2:))*transfer(:n) + (mid(:n) + 2*mid(2:))*transfer(2:))/6
  end function work

  pure function budget(stream, f, velocity, mass, half_kick, electric_work, unit) result(b)
    type(streaming), intent(in) :: stream
    real(dp), intent(in) :: f(:, :), velocity(:), mass, half_kick(:), electric_work, unit
    type(kinetic_energy_budget) :: b
    real(dp) :: delta(size(f, 2)), v2(size(velocity)), scale
    integer :: i
    ! Translate the last second moment by the remaining half kick
    ! without remapping the distribution or changing the solution.
    v2 = velocity**2
    do i = 1, size(f, 2)
      delta(i) = dot_product(v2, f(:, i) - stream%wind) + 2*half_kick(i)*dot_product(velocity, f(:, i)) &
          + half_kick(i)**2*sum(f(:, i))
    end do
    scale = 0.5_dp*mass*unit
    b%change_j_m2 = scale*dot_product(stream%dx, delta)
    b%net_inflow_j_m2 = scale*dot_product(v2, stream%net_inflow)
    b%electric_work_j_m2 = unit*electric_work
    b%residual_j_m2 = b%change_j_m2 - b%net_inflow_j_m2 - b%electric_work_j_m2
  end function budget

  subroutine evolve(z, velocity, wind, emitted, steps, window, dt, dv, di, inlet, mu, sound2, energy_unit, &
      track, result, status, message)
    real(dp), intent(in) :: z(:), velocity(:), wind(:), emitted(:), dt, dv, di, inlet, mu, sound2, energy_unit
    integer, intent(in) :: steps, window
    logical, intent(in) :: track
    type(connection_result), intent(inout) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(streaming) :: stream, ion_transport
    real(dp), allocatable :: f(:, :), moved(:, :), ni(:), ni1(:), momentum(:), center(:), field(:), field1(:)
    real(dp), allocatable :: transfer(:), ji(:), dx(:), phi(:), mid(:)
    real(dp), allocatable :: fi(:, :), fi1(:, :), ion_wind(:)
    real(dp), allocatable :: wall(:, :), wall1(:, :), net(:)
    integer :: n, m, step, i
    real(dp) :: w, norm, overflow, ion_overflow, factor, inventory, electron_work, ion_work
    logical :: ok, kinetic

    n = size(z) - 1
    m = size(velocity)
    allocate (f(m, n), moved(m, n), ni(n), ni1(n), momentum(n), center(n), field(n + 1), field1(n + 1), &
        transfer(n + 1), ji(n + 1), phi(n + 1), mid(n + 1))
    dx = z(2:) - z(:n)
    call stream%initialize(z, velocity, dt, wind, emitted)
    if (track) then
      allocate (wall(m, n), wall1(m, n), net(n + 1), result%emitted_electron_vdf_s_m4(m, n), &
          result%emitted_electron_flux_m2_s(n + 1), source=0.0_dp)
      inventory = 0.0_dp
    end if
    do i = 1, n
      f(:, i) = wind
    end do
    ni = 1.0_dp
    kinetic = di > 0
    if (kinetic) then
      allocate (fi(m, n), fi1(m, n), result%ion_vdf_s_m4(m, n), source=0.0_dp)
      result%ion_velocity_mps = [(di*(i - 0.5_dp*(m + 1)), i=1, m)]
      ion_wind = maxwellian(result%ion_velocity_mps, -inlet, sqrt(sound2))
      call ion_transport%initialize(z, result%ion_velocity_mps, dt, ion_wind, 0.0_dp*ion_wind)
      do i = 1, n
        fi(:, i) = ion_wind
      end do
      ion_overflow = 0.0_dp
    else
      momentum = -inlet
    end if
    field = 0.0_dp
    phi(n + 1) = 0.0_dp
    norm = 0.0_dp
    overflow = 0.0_dp
    electron_work = 0.0_dp
    ion_work = 0.0_dp
    allocate (result%potential_v(n + 1), result%potential_std_v(n + 1), result%wall_relative_std_v(n + 1), &
        result%electric_field_v_m(n + 1), &
        result%ion_flux_m2_s(n + 1), result%electron_flux_m2_s(n + 1), result%displacement_current_a_m2(n + 1), &
        result%electron_vdf_s_m4(m, n), result%ion_density_m3(n), source=0.0_dp)

    status = SHEATH_NUMERICAL_FAILURE
    do step = 1, steps
      ! Leapfrog with the charge and field at integer times. The initial
      ! half kick vanishes since the initial electric field is zero.
      center = 0.5_dp*(field(:n) + field(2:))
      ! Unallocated arrays below mean the optional tracer is absent.
      call accelerate(f, -dt*center/dv, overflow, wall)
      if (overflow > 1.e-7_dp) then
        message = 'Electron transport reached the velocity cutoff.'
        return
      end if
      call stream%advance(f, moved, transfer, wall, wall1, net)
      if (track) inventory = inventory + (net(1) - net(n + 1))
      if (kinetic) then
        call accelerate(fi, dt*center/(mu*di), ion_overflow)
        if (ion_overflow > 1.e-7_dp) then
          message = 'Ion transport reached the velocity cutoff.'
          return
        end if
        call ion_transport%advance(fi, fi1, ji)
        ni1 = sum(fi1, dim=1)
        ji = ji/dt
      else
        momentum = momentum + dt*ni*center/mu
        call ion_stream(ni, momentum, dx, dt, inlet, sound2, ni1, ji, ok)
        if (.not. ok) then
          message = 'Ion transport lost the inward supersonic branch or exceeded its time step.'
          return
        end if
      end if
      ! Ampere's law with zero external current, including at the wall.
      ! Use the same face transfers as in the two continuity equations.
      field1 = field + (transfer - dt*ji)
      mid = 0.5_dp*(field + field1)
      electron_work = electron_work - work(dx, mid, transfer)
      if (kinetic) ion_work = ion_work + dt*work(dx, mid, ji)
      if (step > steps - window) then
        w = sin(pi*(step - 0.5_dp - steps + window)/window)**2
        do i = n, 1, -1
          phi(i) = phi(i + 1) + 0.5_dp*dx(i)*(mid(i + 1) + mid(i))
        end do
        ! Weighted running variance, including the covariance between
        ! the local and wall voltages in the wall-relative measurement.
        phi = phi - result%potential_v
        factor = norm*w/(norm + w)
        result%potential_std_v = result%potential_std_v + factor*phi**2
        result%wall_relative_std_v = result%wall_relative_std_v + factor*(phi(1) - phi)**2
        norm = norm + w
        result%potential_v = result%potential_v + (w/norm)*phi
        result%electric_field_v_m = result%electric_field_v_m + w*mid
        result%electron_flux_m2_s = result%electron_flux_m2_s + w*transfer/dt
        result%ion_flux_m2_s = result%ion_flux_m2_s + w*ji
        result%displacement_current_a_m2 = result%displacement_current_a_m2 + w*(field1 - field)/dt
        result%ion_density_m3 = result%ion_density_m3 + (0.5_dp*w)*(ni + ni1)
        result%electron_vdf_s_m4 = result%electron_vdf_s_m4 + (0.5_dp*w)*(f + moved)
        if (track) then
          result%emitted_electron_vdf_s_m4 = result%emitted_electron_vdf_s_m4 + (0.5_dp*w)*(wall + wall1)
          result%emitted_electron_flux_m2_s = result%emitted_electron_flux_m2_s + w*net/dt
        end if
        if (kinetic) result%ion_vdf_s_m4 = result%ion_vdf_s_m4 + (0.5_dp*w)*(fi + fi1)
      end if
      if (kinetic) fi = fi1
      if (track) wall = wall1
      field = field1
      ni = ni1
      f = moved
    end do

    result%electron_vdf_s_m4 = result%electron_vdf_s_m4/norm
    if (track) then
      message = 'Emitted electron balance lost.'
      if (.not. (abs(dot_product(dx, sum(wall, dim=1)) - inventory) < 1.e-7_dp*max(1.0_dp, abs(inventory)))) return
      result%emitted_electron_vdf_s_m4 = result%emitted_electron_vdf_s_m4/norm
      result%emitted_electron_flux_m2_s = result%emitted_electron_flux_m2_s/norm
    end if
    if (kinetic) result%ion_vdf_s_m4 = result%ion_vdf_s_m4/norm
    result%electron_density_m3 = sum(result%electron_vdf_s_m4, dim=1)
    result%ion_density_m3 = result%ion_density_m3/norm
    result%electric_field_v_m = result%electric_field_v_m/norm
    center = (result%electric_field_v_m(2:) - result%electric_field_v_m(:n))/dx &
        - (result%ion_density_m3 - result%electron_density_m3)
    message = 'Charge balance or unperturbed far boundary lost.'
    if (.not. (all(abs(center) < 1.e-7_dp) .and. abs(field(n + 1)) < 1.e-7_dp)) return
    center = 0.25_dp*dt*(field(:n) + field(2:))
    result%electron_energy = budget(stream, f, velocity, 1.0_dp, -center, electron_work, energy_unit)
    if (kinetic) result%ion_energy = budget(ion_transport, fi, result%ion_velocity_mps, mu, center/mu, ion_work, energy_unit)
    result%field_energy_j_m2 = energy_unit*dot_product(dx, field(:n)**2 + field(:n)*field(2:) + field(2:)**2)/6
    result%emission_energy_j_m2 = 0.5_dp*energy_unit*steps*dt*dot_product(velocity**3, emitted)
    result%potential_std_v = sqrt(result%potential_std_v/norm)
    result%wall_relative_std_v = sqrt(result%wall_relative_std_v/norm)
    result%ion_flux_m2_s = result%ion_flux_m2_s/norm
    result%electron_flux_m2_s = result%electron_flux_m2_s/norm
    result%displacement_current_a_m2 = result%displacement_current_a_m2/norm
    status = SHEATH_OK
    message = ''
  end subroutine evolve

end module sheath_model_connection
