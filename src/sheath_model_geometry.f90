! SPDX-License-Identifier: MIT
!> Magnetic contact, electron orbits and a local sheath in a body-centred frame.
module sheath_model_geometry
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_positive_inf
  use sheath_model_constants, only: dp, i32, electron_mass, qe, pi
  use sheath_model_connection, only: connection_result, energy_barriers
  use sheath_model_reservoir, only: reservoir_electrons, maxwellian_electrons, reservoir_inward_flux, reservoir_speed_unit
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  use sheath_model_vectors, only: cross
  implicit none
  private
  public :: magnetic_connection, ballistic_source, electron_projection, trace_magnetic_connection
  public :: electron_crossing, trace_electron_orbit, sheath_transit

  !> Flight through the layer only, ending at the wall or back at
  !! the matching height. Displacement follows the tracing direction.
  !! Velocity at the end keeps its physical sign.
  type :: sheath_transit
    logical :: reaches_wall
    real(dp) :: closest_height_m, flight_time_s, displacement_m(3), velocity_mps(3)
  end type sheath_transit

  !> First encounter. Velocity retains its physical sign even in
  !! backward tracing. Compare normal_energy_ev to a local thin barrier.
  type :: electron_crossing
    logical :: hit = .false.
    real(dp) :: position_m(3), velocity_mps(3), flight_time_s, normal_energy_ev
  contains
    procedure :: through_sheath
  end type electron_crossing

  !> Marginal along the surface normal and two fluxes per surface area.
  !! The direct inward flux counts crossings in the undisturbed distribution.
  !! The other counts incoming guiding centres in the footpoint frame.
  !! Neither includes reflection or an electric barrier.
  type :: electron_projection
    type(reservoir_electrons) :: normal
    real(dp) :: inward_flux_m2_s, guiding_center_flux_m2_s
  end type electron_projection

  !> First surface intersection along a backward guiding-centre trajectory.
  type :: ballistic_source
    logical :: hit = .false.
    real(dp) :: position_m(3), flight_time_s
  end type ballistic_source

  !> outward is a unit vector along the field from the surface towards
  !! the observer. field_polarity is +1 for B along outward, -1 otherwise.
  !! The parallel inflow
  !! is measured in the moving footpoint frame, positive towards the surface.
  !! age_s since first tangency is infinite for a stationary line.
  !! Use geometric fields only when connected is true.
  type :: magnetic_connection
    logical :: connected = .false.
    integer(i32) :: field_polarity
    real(dp) :: footpoint_m(3), outward(3), normal(3), distance_m
    real(dp) :: convection_mps(3), footpoint_velocity_mps(3)
    real(dp) :: normal_inflow_mps, parallel_inflow_mps, age_s
  contains
    procedure :: ballistic_source => backtrace
    procedure :: project_electrons
  end type magnetic_connection

contains

  !> Continue inward from a sphere at height_m above the wall. Use the
  !! local frozen profile at the actual encounter. A positive physical
  !! normal velocity means backtracing. Check that the flight time and
  !! displacement permit neglecting curvature, gyromotion, tangential
  !! forces and time dependence within the layer.
  subroutine through_sheath(self, profile, height_m, transit, status, message)
    class(electron_crossing), intent(in) :: self
    type(connection_result), intent(in) :: profile
    real(dp), intent(in) :: height_m
    type(sheath_transit), intent(out) :: transit
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(energy_barriers) :: barriers
    real(dp) :: local, radius, vn, normal(3), tangent(3), speed, time, z, energy
    real(dp) :: target, delta, next_energy, tol, path, next_speed
    integer :: j
    call profile%barriers_at(height_m, -1, barriers, status, message)
    if (status /= SHEATH_OK) return
    local = barriers%height_potential_v
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a nontangential crossing with positive normal energy and positive wall radius.'
    if (.not. self%hit) return
    if (.not. all(ieee_is_finite([self%position_m, self%velocity_mps, self%normal_energy_ev]))) return
    radius = norm2(self%position_m)
    if (radius <= height_m .or. .not. ieee_is_finite(radius) .or. self%normal_energy_ev <= 0) return
    normal = self%position_m/radius
    vn = dot_product(self%velocity_mps, normal)
    if (vn == 0 .or. .not. ieee_is_finite(vn)) return
    tangent = self%velocity_mps - vn*normal
    speed = abs(vn)
    time = 0
    z = height_m
    energy = self%normal_energy_ev
    status = SHEATH_OK
    message = ''
    do j = count(profile%z_m < height_m), 1, -1
      target = profile%z_m(j)
      delta = profile%potential_v(j) - local
      next_energy = self%normal_energy_ev + delta
      tol = 32*epsilon(1.0_dp)*(self%normal_energy_ev + abs(local) + abs(delta))
      if (abs(next_energy) <= tol) then
        ! A rounded sign at the top of a barrier cannot decide transmission.
        if (profile%potential_v(max(1, j - 1)) >= profile%potential_v(j)) then
          status = SHEATH_NUMERICAL_FAILURE
          message = 'Normal energy is indistinguishable from the barrier.'
          return
        end if
      end if
      if (next_energy <= 0) then
        path = (z - target)*energy/(energy - next_energy)
        time = 2*(time + 2*path/speed)
        transit = sheath_transit(.false., z - path, time, -sign(time, vn)*tangent, tangent - vn*normal)
        return
      end if
      ! The acceleration on each linear potential segment is constant.
      next_speed = abs(vn)*sqrt(next_energy/self%normal_energy_ev)
      time = time + 2*(z - target)/(speed + next_speed)
      z = target
      speed = next_speed
      energy = next_energy
    end do
    transit = sheath_transit(.true., 0.0_dp, time, -sign(time, vn)*tangent - height_m*normal, &
        tangent + sign(speed, vn)*normal)
  end subroutine through_sheath

  !> Instantaneous line through an observer on or outside a sphere. A miss
  !! or tangency gives SHEATH_OK with connected false. The straight line
  !! convects at constant perpendicular wind speed. Only for a normal field
  !! do the normal and parallel speeds coincide for a one-dimensional wind.
  subroutine trace_magnetic_connection(observer_position_m, wind_velocity_mps, magnetic_field_t, body_radius_m, &
      line, status, message)
    real(dp), intent(in) :: observer_position_m(3), wind_velocity_mps(3), magnetic_field_t(3), body_radius_m
    type(magnetic_connection), intent(out) :: line
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: b(3), rho(3), strength, half2, half, a, root, speed
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require finite vectors, a magnetic direction, a positive radius and an observer on or outside the body.'
    if (.not. all(ieee_is_finite([observer_position_m, wind_velocity_mps, magnetic_field_t, body_radius_m]))) return
    if (body_radius_m <= 0 .or. norm2(observer_position_m) < body_radius_m*(1 - 8*epsilon(1.0_dp))) return
    strength = norm2(magnetic_field_t)
    if (strength <= 0 .or. .not. ieee_is_finite(strength)) return
    b = magnetic_field_t/strength
    line%field_polarity = merge(-1, 1, dot_product(observer_position_m, b) < 0)
    b = line%field_polarity*b
    rho = observer_position_m - dot_product(observer_position_m, b)*b
    half2 = body_radius_m**2 - dot_product(rho, rho)
    status = SHEATH_OK
    message = ''
    if (half2 <= 0) return
    half = sqrt(half2)
    line%connected = .true.
    line%outward = b
    line%footpoint_m = rho + half*b
    line%normal = line%footpoint_m/body_radius_m
    line%distance_m = max(0.0_dp, dot_product(observer_position_m, b) - half)
    line%convection_mps = wind_velocity_mps - dot_product(wind_velocity_mps, b)*b
    speed = norm2(line%convection_mps)
    if (speed > 8*epsilon(1.0_dp)*norm2(wind_velocity_mps)) then
      ! |rho - convection*age| = radius at first tangency.
      a = dot_product(rho, line%convection_mps)/speed
      root = sqrt(a**2 + half2)
      if (a >= 0) then
        line%age_s = (a + root)/speed
      else
        line%age_s = half2/((root - a)*speed)
      end if
    else
      line%age_s = ieee_value(0.0_dp, ieee_positive_inf)
    end if
    line%normal_inflow_mps = -dot_product(wind_velocity_mps, line%normal)
    line%parallel_inflow_mps = line%normal_inflow_mps*body_radius_m/half
    line%footpoint_velocity_mps = wind_velocity_mps + line%parallel_inflow_mps*b
  end subroutine trace_magnetic_connection

  !> Project a gyrotropic Gaussian. The parallel drift is relative to the
  !! wind and positive along -outward. A flux mismatch diagnoses the limits
  !! of a local unmagnetized approximation to the oblique-field problem.
  subroutine project_electrons(self, density_m3, parallel_temperature_ev, perpendicular_temperature_ev, &
      projection, status, message, inward_drift_mps, electron_mass_kg)
    class(magnetic_connection), intent(in) :: self
    real(dp), intent(in) :: density_m3, parallel_temperature_ev, perpendicular_temperature_ev
    type(electron_projection), intent(out) :: projection
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: inward_drift_mps, electron_mass_kg
    type(reservoir_electrons) :: parallel
    real(dp) :: drift, mass, cosine, temperature, unit
    drift = 0.0_dp
    if (present(inward_drift_mps)) drift = inward_drift_mps
    mass = electron_mass
    if (present(electron_mass_kg)) mass = electron_mass_kg
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a connected line, positive density, temperatures and mass, and a finite drift.'
    if (.not. self%connected) return
    if (.not. all(ieee_is_finite([density_m3, parallel_temperature_ev, perpendicular_temperature_ev, drift, mass]))) return
    if (min(density_m3, parallel_temperature_ev, perpendicular_temperature_ev, mass) <= 0) return
    cosine = min(1.0_dp, dot_product(self%normal, self%outward))
    parallel = maxwellian_electrons(density_m3, parallel_temperature_ev, self%parallel_inflow_mps + drift)
    temperature = cosine**2*parallel_temperature_ev + (1 - cosine**2)*perpendicular_temperature_ev
    projection%normal = maxwellian_electrons(density_m3, temperature, self%normal_inflow_mps + cosine*drift)
    unit = reservoir_speed_unit(mass)
    projection%inward_flux_m2_s = reservoir_inward_flux([projection%normal], unit, 0.0_dp)
    projection%guiding_center_flux_m2_s = cosine*reservoir_inward_flux([parallel], unit, 0.0_dp)
    status = SHEATH_OK
    message = ''
  end subroutine project_electrons

  !> Outward parallel speed in the body frame. Transverse velocity is
  !! E x B / B^2. Omit parallel fields, scattering and gyromotion. Check
  !! source%hit before using position or time, also on connected lines.
  subroutine backtrace(self, parallel_velocity_mps, source, status, message)
    class(magnetic_connection), intent(in) :: self
    real(dp), intent(in) :: parallel_velocity_mps
    type(ballistic_source), intent(out) :: source
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: velocity(3), observer(3), height2, rv, discriminant
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a connected line and positive finite outward parallel speed.'
    if (.not. self%connected .or. .not. ieee_is_finite(parallel_velocity_mps) .or. parallel_velocity_mps <= 0) return
    velocity = self%convection_mps + parallel_velocity_mps*self%outward
    observer = self%footpoint_m + self%distance_m*self%outward
    height2 = self%distance_m*(self%distance_m + 2*dot_product(self%footpoint_m, self%outward))
    rv = dot_product(observer, velocity)
    discriminant = rv**2 - dot_product(velocity, velocity)*height2
    status = SHEATH_OK
    message = ''
    if (rv <= 0 .or. discriminant <= 0) return
    source%hit = .true.
    source%flight_time_s = height2/(rv + sqrt(discriminant))
    source%position_m = observer - source%flight_time_s*velocity
  end subroutine backtrace

  !> Constant B and E = -wind x B. Backtrace to a possible source,
  !! or trace forward from the surface with backward=.false. Departures
  !! do not count. This omits polarization, the sheath and scattering.
  !! A miss gives SHEATH_OK and crossing%hit = .false.
  subroutine trace_electron_orbit(position_m, velocity_mps, wind_velocity_mps, magnetic_field_t, body_radius_m, &
      crossing, status, message, backward, electron_mass_kg)
    real(dp), intent(in) :: position_m(3), velocity_mps(3), wind_velocity_mps(3), magnetic_field_t(3), body_radius_m
    type(electron_crossing), intent(out) :: crossing
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    logical, intent(in), optional :: backward
    real(dp), intent(in), optional :: electron_mass_kg
    real(dp) :: mass, direction, radius, start, strength, speed, height2, inward, disc, time, omega, bulk, rho
    real(dp) :: acceleration, limit, tol, phase, sine, versine, length, height, radial, root, gap, step, along, clearance, margin
    real(dp) :: b(3), gyration(3), drift(3), turn(3), centre(3), x(3), velocity(3)
    integer :: i
    mass = electron_mass
    if (present(electron_mass_kg)) mass = electron_mass_kg
    direction = -1
    if (present(backward)) direction = merge(-1, 1, backward)
    radius = body_radius_m
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require finite vectors, positive radius and mass and a start on or outside the body.'
    if (.not. all(ieee_is_finite([position_m, velocity_mps, wind_velocity_mps, magnetic_field_t, radius, mass]))) return
    start = norm2(position_m)
    if (min(radius, mass) <= 0 .or. start < radius*(1 - 8*epsilon(radius))) return
    status = SHEATH_OK
    message = ''
    strength = norm2(magnetic_field_t)
    speed = 0
    if (strength > 0) then
      b = magnetic_field_t/strength
      gyration = velocity_mps - wind_velocity_mps
      gyration = gyration - dot_product(gyration, b)*b
      speed = norm2(gyration)
    end if
    if (speed <= 8*epsilon(speed)*norm2(velocity_mps - wind_velocity_mps)) then
      ! Straight flight, including the zero-field limit.
      height2 = max(0.0_dp, (start - radius)*(start + radius))
      inward = -direction*dot_product(position_m, velocity_mps)
      disc = inward**2 - dot_product(velocity_mps, velocity_mps)*height2
      if (inward <= 0 .or. disc <= 0) return
      time = height2/(inward + sqrt(disc))
      velocity = velocity_mps
      x = position_m + direction*time*velocity
      call record_hit()
      return
    end if
    omega = qe*strength/mass
    turn = cross(b, gyration)
    drift = velocity_mps - gyration
    bulk = norm2(drift)
    rho = speed/omega
    acceleration = omega*speed
    ! Beyond this bound the translating gyro circle cannot reach the
    ! body. For a stationary centre one period suffices.
    if (bulk > 0) then
      limit = (start + radius + 2*rho)/bulk
    else
      limit = 2*pi/omega
    end if
    time = 0
    tol = 1.e-12_dp*radius
    do i = 1, 4096
      phase = direction*omega*time
      sine = sin(phase)
      versine = 2*sin(0.5_dp*phase)**2
      x = position_m + direction*time*drift + (sine*gyration + versine*turn)/omega
      velocity = velocity_mps - versine*gyration + sine*turn
      length = norm2(x)
      height = length - radius
      radial = direction*dot_product(x, velocity)/length
      if (height <= tol .and. radial < 0) then
        call record_hit()
        return
      end if
      ! Radial acceleration is bounded below by -|a|. Jump to the
      ! first positive root of height + radial*t - |a|*t^2/2.
      gap = max(height, 0.0_dp)
      root = sqrt(radial**2 + 2*acceleration*gap)
      if (radial >= 0) then
        step = (root + radial)/acceleration
      else
        step = 2*gap/(root - radial)
      end if
      ! The minimum distance over all gyro phases changes at most
      ! at the speed of the translating centre.
      centre = position_m + turn/omega + direction*time*drift
      along = dot_product(centre, b)
      clearance = hypot(along, norm2(centre - along*b) - rho) - radius
      margin = tol + 32*epsilon(tol)*(start + rho + bulk*time)
      if (clearance > margin) then
        if (bulk == 0) return
        step = max(step, (clearance - margin)/bulk)
      end if
      if (time + step <= time) exit
      time = time + step
      if (time > limit) return
    end do
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Electron orbit did not resolve a crossing or escape.'
  contains
    subroutine record_hit()
      crossing%hit = .true.
      crossing%position_m = x
      crossing%velocity_mps = velocity
      crossing%flight_time_s = time
      crossing%normal_energy_ev = mass*(dot_product(x, velocity)/radius)**2/(2*qe)
    end subroutine record_hit
  end subroutine trace_electron_orbit
end module sheath_model_geometry
