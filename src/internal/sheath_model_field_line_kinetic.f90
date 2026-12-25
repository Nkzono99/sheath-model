! SPDX-License-Identifier: MIT
!> Experimental kinetic field line in a uniform wind perpendicular to B.
!! X increases with time. Before the rear tangent there are two disjoint
!! half-lines, afterwards the mirror population streams across the centre.
!! The unresolved Debye layer is a floating energy filter in the frame of
!! the intersection. No charge is carried from one surface site to another.
module sheath_model_field_line_kinetic
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use, intrinsic :: iso_fortran_env, only: int64
  use sheath_model_constants, only: dp, i32, qe, eps0, pi
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  use sheath_model_transport, only: accelerate
  use sheath_model_field_line, only: field_line_input, validate_field_wind, debye_ratio
  implicit none
  private
  public :: kinetic_line_options, kinetic_line_result, kinetic_line_wall, solve_kinetic_line

  ! IEEE binary64 quiet NaN for unavailable diagnostics. In libgfortran 8
  ! ieee_value itself can raise invalid when exception traps are enabled.
  real(dp), parameter :: missing = transfer(int(z'7FF8000000000000', int64), 0._dp)

  !> Velocity grids include zero, with half_bins intervals on either side.
  !! The height grid is radial above the solid, fixed in the open wake.
  type :: kinetic_line_options
    integer :: half_bins = 64
    real(dp) :: first_height_r = 0.002_dp, max_height_step_r = 0.25_dp, growth = 1.07_dp
    real(dp) :: extent_r = 65, courant = 0.8_dp
    real(dp) :: electron_limit_thermal = 7, ion_limit_cs = 24
    ! Kappa is the index of the 1D marginal, zero selects Maxwell.
    real(dp) :: ion_temperature_ev = 0, electron_kappa = 0
    ! Multiplier on the cell area in the implicit current weight.
    real(dp) :: correction_scale = 1
    ! An isotropic thermal wall, with the guiding centre required to
    ! outrun the intersection. False supplies the entire prescribed
    ! flux in the intersection frame, a useful upper-emission control.
    logical :: surface_frame_emission = .true.
    ! False collects only the resolved incoming ion velocity bins.
    logical :: sonic_estimate = .true.
  end type kinetic_line_options

  !> Fluxes per actual surface area. Electron flux includes reabsorbed
  !! photoelectrons. Emission is the part crossing the unresolved layer.
  !! No wall voltage is reported without a resolved floating current.
  type :: kinetic_line_wall
    logical :: present = .false., resolved = .false.
    real(dp) :: wall_potential_v, debye_to_gradient
    real(dp) :: ion_flux_m2_s = 0, electron_flux_m2_s = 0, escaping_flux_m2_s = 0
    real(dp) :: sonic_fraction = 0
  end type kinetic_line_wall

  !> Positive side. Face coordinates, potential and parallel field,
  !! cell-averaged densities and signed ion flux. Opposite denotes ions
  !! originating on the other side. The photo population includes only
  !! electrons emitted at the wall, including those still returning to it.
  type :: kinetic_line_result
    real(dp), allocatable :: x_r(:), time_s(:), y_r(:, :), potential_v(:, :), field_v_m(:, :)
    real(dp), allocatable :: ion_density_m3(:, :), electron_density_m3(:, :), photo_density_m3(:, :)
    real(dp), allocatable :: opposite_density_m3(:, :), ion_flux_m2_s(:, :), opposite_flux_m2_s(:, :)
    ! Spectra contain bin densities, indexed by velocity, cell, position.
    real(dp), allocatable :: electron_velocity_mps(:), ion_velocity_mps(:)
    real(dp), allocatable :: wind_bins_m3(:, :, :), ion_bins_m3(:, :, :), photo_bins_m3(:, :, :)
    real(dp), allocatable :: electron_temperature_ev(:, :), ion_temperature_ev(:, :), trapped_electron_m3(:, :)
    real(dp) :: corrected_column = 0, crossing_column = 0
    type(kinetic_line_wall), allocatable :: surface(:)
    ! Maximum relative inventory error and absolute residuals in units
    ! of n0*(vte+abs(w)) for current/e, n0 for Gauss, Te/R at the last interior face.
    real(dp) :: max_current_error = 0, max_inventory_error = 0, max_gauss_error = 0, max_outer_field = 0
    real(dp) :: ion_overflow = 0, electron_overflow = 0
  end type kinetic_line_result

  !> Units of n0, vte, R, R/vte, Te/e. f contains the density in each
  !! velocity bin. part is the signed column crossing a moving face.
  type :: population
    real(dp) :: dv, overflow = 0, inventory = 0
    real(dp), allocatable :: v(:), wind(:), hit(:), returned(:), f(:, :), part(:, :)
  end type population

  ! Conservative output data at the two ends of one regular step.
  ! Each moment and the first-cell spectra are columns per unit tube area.
  type :: frame
    real(dp) :: x, inventory(3)
    real(dp), allocatable :: disp(:), column(:, :), bins(:, :, :)
  end type frame

contains
  subroutine initialize(a, n, m, limit, widths, cold)
    type(population), intent(out) :: a
    integer, intent(in) :: n, m
    real(dp), intent(in) :: limit, widths(:)
    logical, intent(in), optional :: cold
    integer :: j
    a%dv = limit/m
    a%v = [(j*a%dv, j=-m, m)]
    allocate (a%wind(2*m + 1), a%hit(2*m + 1), a%returned(2*m + 1), a%f(2*m + 1, n), a%part(2*m + 1, n + 1))
    a%wind = 0
    if (present(cold)) then
      if (cold) then
        a%wind(m + 1) = 1
      else
        a%wind = exp(-0.5_dp*a%v**2)
        a%wind = a%wind/sum(a%wind)
      end if
      a%inventory = sum(widths)
    end if
    a%f = spread(a%wind, 2, n)
  end subroutine initialize

  !> Signed columns crossing each moving face. A limited linear
  !! reconstruction supplies the outgoing part from the upwind cell.
  subroutine drift(a, dt, ds, h)
    type(population), intent(inout) :: a
    real(dp), intent(in) :: dt, ds(:), h(:)
    integer :: i, n
    real(dp) :: dl(size(a%v)), dr(size(a%v)), slope(size(a%v)), travel(size(a%v)), prev(size(a%v))
    n = size(h)
    a%hit = max(0._dp, ds(1) - dt*a%v)*a%f(:, 1)
    a%returned = 0
    a%part(:, 1) = -a%hit
    prev = 0
    do i = 1, n - 1
      travel = dt*a%v - ds(i + 1)
      if (i < n - 1) then
        dl = a%f(:, i + 1) - a%f(:, i)
        dr = a%f(:, i + 2) - a%f(:, i + 1)
        slope = sign(min(abs(dl), abs(dr), abs(dl + dr)*h(i + 1)/(h(i) + 2*h(i + 1) + h(i + 2))), dl)
        where (dl*dr <= 0) slope = 0
      else
        slope = 0
      end if
      where (travel > 0)
        a%part(:, i + 1) = travel*(a%f(:, i) + (1 - travel/h(i))*prev)
      elsewhere
        a%part(:, i + 1) = travel*(a%f(:, i + 1) - (1 + travel/h(i + 1))*slope)
      end where
      prev = slope
    end do
    travel = dt*a%v - ds(n + 1)
    a%part(:, n + 1) = max(0._dp, travel)*a%f(:, n) + min(0._dp, travel)*a%wind
  end subroutine drift

  subroutine finish(a, h, h1)
    type(population), intent(inout) :: a
    real(dp), intent(in) :: h(:), h1(:)
    integer :: i, n
    n = size(h)
    a%inventory = a%inventory - sum(a%hit) - sum(a%part(:, n + 1))
    do i = 1, n
      a%f(:, i) = (h(i)*a%f(:, i) + a%part(:, i) - a%part(:, i + 1))/h1(i)
    end do
  end subroutine finish

  !> Specular reflection in the frame moving at speed w. Split the
  !! reflected counts between the bracketing outgoing velocities.
  subroutine reflect(a, j, w, fraction)
    type(population), intent(inout) :: a
    integer, intent(in) :: j
    real(dp), intent(in) :: w, fraction
    integer :: k, n
    real(dp) :: index, amount, q
    amount = a%hit(j)*fraction
    if (amount <= 0) return
    n = size(a%v)
    index = n + 1 - j + 2*w/a%dv
    if (index > n) a%overflow = a%overflow + amount*min(1.0_dp, index - n)
    k = int(max(1.0_dp, min(real(n - 1, dp), index)))
    q = min(1.0_dp, max(0.0_dp, index - k))
    if (a%v(k) <= w) q = 1
    a%returned(k) = a%returned(k) + (1 - q)*amount
    a%returned(k + 1) = a%returned(k + 1) + q*amount
  end subroutine reflect

  !> Fraction of incident flux reflected by a barrier in relative
  !! parallel energy. The measure within a bin is uniform in energy.
  pure elemental function blocked(speed, dv, limit2) result(q)
    real(dp), intent(in) :: speed, dv, limit2
    real(dp) :: q, low, high
    q = 0
    if (speed <= 0) return
    low = max(0.0_dp, speed - dv/2)**2
    high = (speed + dv/2)**2
    q = min(1.0_dp, max(0.0_dp, (limit2 - low)/(high - low)))
  end function blocked

  !> Fraction of the Maxwellian flux with u = v-w > sqrt(2*barrier).
  !! The distribution in u is centred at minus offset. For emission
  !! at rest with the surface, offset=w and the surface-area projection
  !! is applied separately. offset=0 is the moving-footpoint control.
  pure real(dp) function transmitted(offset, temp, barrier) result(fraction)
    real(dp), intent(in) :: offset, temp, barrier
    real(dp) :: z
    z = (sqrt(2*max(0.0_dp, barrier)) + offset)/sqrt(2*temp)
    fraction = max(0.0_dp, exp(-z*z) - offset*sqrt(pi/(2*temp))*erfc(z))
  end function transmitted

  !> Energy mapping across the monotone layer. At an outgoing bin edge
  !! u the corresponding launch energy is u**2/2 + drop. Differencing
  !! the integrated tails includes acceleration at a negative wall and
  !! avoids placing electrons below the minimum transmitted energy.
  subroutine emit(photo, w, source, offset, temp, drop, escape)
    type(population), intent(inout) :: photo
    real(dp), intent(in) :: w, source, offset, temp, drop, escape
    real(dp) :: tail, remainder, edge
    integer :: j, m
    m = size(photo%v)
    tail = escape
    do j = 1, m
      if (photo%v(j) <= w) cycle
      edge = photo%v(j) + 0.5_dp*photo%dv - w
      remainder = min(tail, source*transmitted(offset, temp, 0.5_dp*edge**2 + drop))
      photo%returned(j) = photo%returned(j) + (tail - remainder)
      tail = remainder
      if (tail == 0) exit
    end do
    photo%overflow = photo%overflow + tail
    photo%returned(m) = photo%returned(m) + tail
  end subroutine emit

  !> Determine the drop from the flux spectra removed by the spatial
  !! remap. For a negative wall reflect the slowest incident electrons.
  !! For a positive wall reflect ions and attenuate photoemission.
  subroutine filter(ions, wind, photo, w, s, source, temp, mu, opt, drop, escape)
    type(population), intent(inout) :: ions, wind, photo
    type(kinetic_line_options), intent(in) :: opt
    real(dp), intent(in) :: w, s, source, temp, mu
    real(dp), intent(out) :: drop, escape
    real(dp) :: ion, electron, excess, speed, lo, hi, portion, q, incoming, offset, projected
    real(dp) :: blocked_i(size(ions%v))
    integer :: j, k

    ion = sum(ions%hit)
    electron = sum(wind%hit) + sum(photo%hit)
    drop = missing
    escape = 0
    if (max(ion, electron) <= 0) return
    excess = electron - ion
    offset = merge(max(0.0_dp, w), 0.0_dp, opt%surface_frame_emission)
    projected = source*merge(s, 1.0_dp, opt%surface_frame_emission)
    escape = projected*transmitted(offset, temp, 0.0_dp)
    if (excess >= escape) then
      excess = excess - escape
      drop = 0
      do j = size(wind%v), 1, -1
        if (excess <= 0) exit
        incoming = wind%hit(j) + photo%hit(j)
        if (incoming <= 0) cycle
        q = min(excess, incoming)/incoming
        call reflect(wind, j, w, q)
        call reflect(photo, j, w, q)
        speed = w - wind%v(j)
        lo = max(0.0_dp, speed - wind%dv/2)**2
        hi = (speed + wind%dv/2)**2
        drop = -0.5_dp*(lo + q*(hi - lo))
        excess = excess - incoming
      end do
    else
      ! In the initial sweep the boundary can overtake the entire
      ! velocity grid. There is then no escaping current to resolve.
      if (abs(excess) <= 1.e-13_dp*ion .and. w >= wind%v(size(wind%v))) return
      lo = 0
      hi = max(100*temp, 0.5_dp*mu*max(0.0_dp, w - ions%v(1) + ions%dv)**2)
      do k = 1, 64
        drop = 0.5_dp*(lo + hi)
        blocked_i = blocked(w - ions%v, ions%dv, 2*drop/mu)
        portion = dot_product(ions%hit, blocked_i)
        if (projected*transmitted(offset, temp, drop) > excess + portion) then
          lo = drop
        else
          hi = drop
        end if
      end do
      do j = 1, size(ions%v)
        call reflect(ions, j, w, blocked_i(j))
      end do
      escape = projected*transmitted(offset, temp, drop)
    end if
    if (escape > 0) call emit(photo, w, projected, offset, temp, drop, escape)
  end subroutine filter

  subroutine deposit(a, h)
    type(population), intent(inout) :: a
    real(dp), intent(in) :: h
    a%inventory = a%inventory + sum(a%returned)
    a%f(:, 1) = a%f(:, 1) + a%returned/h
  end subroutine deposit

  !> The intersection sweeps over stationary ions on the front and
  !! recedes on the back. Supply the unresolved part of the subsonic
  !! incident flux from a local isothermal simple wave. The estimate is
  !! an extra removal, never a source of ions. Report its fractional use.
  subroutine sonic_outflow(ions, w, dt, cs, fraction)
    type(population), intent(inout) :: ions
    real(dp), intent(in) :: w, dt, cs
    real(dp), intent(out) :: fraction
    real(dp) :: n, relative, target, extra
    fraction = 0
    n = sum(ions%f(:, 1))
    if (n <= tiny(1.0_dp)) return
    relative = (w - dot_product(ions%f(:, 1), ions%v)/n)/cs
    if (relative >= 1) return
    target = n*dt*cs*exp(relative - 1)
    extra = target - sum(ions%hit)
    if (extra <= 0) return
    fraction = extra/target
    ions%hit = ions%hit + ions%f(:, 1)*(extra/n)
  end subroutine sonic_outflow

  !> Current at the requested point, using the instantaneous relative
  !! velocity. A time-averaged crossing velocity would bias the answer at
  !! a change in illumination. The probe leaves all distributions intact.
  subroutine probe(ions, wind, photo, x, s, c, source, temp, mu, epsilon_r, unit, te, phi, opt, wall)
    type(kinetic_line_options), intent(in) :: opt
    type(population), intent(inout) :: ions, wind, photo
    real(dp), intent(in) :: x, s, c, source, temp, mu, epsilon_r, unit, te, phi
    type(kinetic_line_wall), intent(out) :: wall
    real(dp) :: w, drop, incident, escape, n, cut, saved(3)
    wall%present = x < 1
    wall%wall_potential_v = missing
    wall%debye_to_gradient = wall%wall_potential_v
    if (s <= 0) return
    w = -c*x/s
    n = sum(wind%f(:, 1)) + sum(photo%f(:, 1))
    if (n <= tiny(1.0_dp)) return
    wall%debye_to_gradient = debye_ratio(x, s, c*sqrt(mu), epsilon_r/sqrt(n))
    if (wall%debye_to_gradient >= 1 .or. abs(w) >= wind%v(size(wind%v))) return
    ions%hit = max(0.0_dp, w - ions%v)*ions%f(:, 1)
    wind%hit = max(0.0_dp, w - wind%v)*wind%f(:, 1)
    photo%hit = max(0.0_dp, w - photo%v)*photo%f(:, 1)
    ions%returned = 0
    wind%returned = 0
    photo%returned = 0
    if (opt%sonic_estimate) call sonic_outflow(ions, w, 1.0_dp, 1/sqrt(mu), wall%sonic_fraction)
    incident = source*max(0.0_dp, -x)/s
    saved = [ions%overflow, wind%overflow, photo%overflow]
    call filter(ions, wind, photo, w, s, incident, temp, mu, opt, drop, escape)
    ions%overflow = saved(1)
    wind%overflow = saved(2)
    photo%overflow = saved(3)
    if (.not. ieee_is_finite(drop)) return
    cut = w - sqrt(max(0.0_dp, -2*drop))
    if (cut <= wind%v(1) + wind%dv) return
    wall%ion_flux_m2_s = unit*s*sum(ions%hit - ions%returned)
    wall%escaping_flux_m2_s = unit*s*escape
    wall%electron_flux_m2_s = unit*s*(sum(wind%hit + photo%hit - wind%returned - photo%returned) + escape)
    wall%wall_potential_v = te*(phi + drop)
    wall%resolved = .true.
  end subroutine probe

  !> D = (lambda_D/R)**2 E. Predict its change from the first
  !! velocity moment with an implicit electric impulse. In the dilute
  !! limit use the ballistic face currents directly. The weight is the
  !! ratio lambda_local**2/(lambda_local**2 + dy_left*dy_right).
  !! Limit the excess signed charge crossing each face, retaining
  !! nonnegative outgoing spectra. Update D by the limited transfer,
  !! so the finite-volume Gauss constraint is conserved cell by cell.
  subroutine ambipolar_flux(ions, wind, photo, h, h1, dt, move, eps2, mu, disp, scale, result)
    type(population), intent(inout) :: ions, wind, photo
    real(dp), intent(in) :: h(:), h1(:), dt, move(:), eps2, mu
    real(dp), intent(inout) :: disp(:)
    real(dp), intent(in) :: scale
    type(kinetic_line_result), intent(inout) :: result
    real(dp) :: raw(size(disp)), stress(size(disp)), pred(size(h)), response(size(h))
    real(dp) :: current, old, weight, target, excess, limit, factor, amount
    integer :: i, n
    n = size(h)
    do i = 1, n + 1
      raw(i) = sum(wind%part(:, i) + photo%part(:, i) - ions%part(:, i))
      stress(i) = dot_product(wind%v, wind%part(:, i) + photo%part(:, i)) - dot_product(ions%v, ions%part(:, i))
    end do
    stress(1) = stress(1) + dot_product(wind%v, wind%returned + photo%returned) - dot_product(ions%v, ions%returned)
    do i = 1, n
      response(i) = sum(wind%f(:, i)) + sum(photo%f(:, i)) + sum(ions%f(:, i))/mu
      current = dot_product(wind%v, wind%f(:, i) + photo%f(:, i)) - dot_product(ions%v, ions%f(:, i))
      old = 0.5_dp*(disp(i) + disp(i + 1) + (move(i) + move(i + 1))*(disp(i + 1) - disp(i))/h(i))
      pred(i) = (old + dt*(current*h(i) + stress(i) - stress(i + 1))/h1(i))/(1 + dt**2*response(i)/eps2)
    end do
    do i = 2, n + 1
      if (i == n + 1) then
        ! Current-free undisturbed reservoir at the far face.
        target = 0
      else
        weight = 1/(1 + scale*0.5_dp*(response(i - 1) + response(i))*h(i)*h(i - 1)/eps2)
        target = weight*raw(i) + (1 - weight)*(0.5_dp*(pred(i - 1) + pred(i)) - disp(i))
      end if
      ! Sum absolute columns over internal faces and steps, in n0 R.
      if (i <= n) result%crossing_column = result%crossing_column + &
          sum(abs(wind%part(:, i)) + abs(photo%part(:, i)) + abs(ions%part(:, i)))
      ! Both signs are handled by reducing first the electron flux
      ! in the excess direction, then the opposite ion flux if needed.
      excess = sign(1.0_dp, raw(i) - target)
      amount = abs(raw(i) - target)
      limit = sum(max(excess*wind%part(:, i), 0.0_dp) + max(excess*photo%part(:, i), 0.0_dp))
      if (limit > 0) then
        factor = max(0.0_dp, 1 - min(amount, limit)/limit)
        where (excess*wind%part(:, i) > 0) wind%part(:, i) = factor*wind%part(:, i)
        where (excess*photo%part(:, i) > 0) photo%part(:, i) = factor*photo%part(:, i)
      end if
      if (amount > limit) then
        amount = amount - limit
        limit = sum(max(-excess*ions%part(:, i), 0.0_dp))
        if (limit > 0) then
          factor = max(0.0_dp, 1 - min(amount, limit)/limit)
          where (excess*ions%part(:, i) < 0) ions%part(:, i) = factor*ions%part(:, i)
        end if
        target = target + excess*max(0.0_dp, amount - limit)
      end if
      if (i <= n) result%corrected_column = result%corrected_column + abs(raw(i) - target)
      disp(i) = disp(i) + target
    end do
  end subroutine ambipolar_flux

  !> A passive origin tag on the open half-line. On an inward
  !! crossing the neighbouring half-line supplies the opposite tag.
  !! Transport the same fraction of each velocity bin as for the total.
  subroutine track_origin(ions, tag, h)
    type(population), intent(in) :: ions
    real(dp), intent(inout) :: tag(:, :)
    real(dp), intent(in) :: h(:)
    real(dp) :: fraction(size(tag, 1)), left(size(tag, 1)), right(size(tag, 1)), previous(size(tag, 1))
    integer :: i, m
    m = size(tag, 1)
    previous = 0
    do i = 1, size(h)
      fraction = tag(:, i)/max(tiny(1.0_dp), ions%f(:, i))
      left = max(0.0_dp, -ions%part(:, i))*fraction
      right = max(0.0_dp, ions%part(:, i + 1))*fraction
      if (i == 1) then
        previous = ions%returned - left(m:1:-1)
      else
        tag(:, i - 1) = tag(:, i - 1) + left/h(i - 1)
      end if
      tag(:, i) = max(0.0_dp, tag(:, i) + (previous - left - right)/h(i))
      previous = right
    end do
  end subroutine track_origin

  !> Kick all three populations
  !! with the same face field. Positive values point towards positive Y.
  subroutine force(ions, wind, photo, tag, h, dt, mu, eps2, disp, open, emitting)
    type(population), intent(inout) :: ions, wind, photo
    real(dp), intent(inout) :: tag(:, :)
    real(dp), intent(in) :: h(:), dt, mu, eps2, disp(:)
    logical, intent(in) :: open, emitting
    real(dp) :: field(size(h))
    integer :: n
    n = size(h)
    field = (0.5_dp/eps2)*(disp(:n) + disp(2:))
    call accelerate(wind%f, -dt*field/wind%dv, wind%overflow)
    if (emitting) call accelerate(photo%f, -dt*field/photo%dv, photo%overflow)
    if (open) then
      call accelerate(ions%f, dt*field/(ions%dv*mu), ions%overflow, tag)
    else
      call accelerate(ions%f, dt*field/(ions%dv*mu), ions%overflow)
    end if
  end subroutine force

  !> One convective step. The spatial grid follows fixed radial heights
  !! until X=1. Its face velocities stay finite off the surface even
  !! at the leading and trailing tangencies. After X=1 it stays fixed.
  subroutine advance(ions, wind, photo, tag, x, next, c, mu, eps2, source, temp, rad, face, h, disp, opt, result, status, message)
    type(kinetic_line_options), intent(in) :: opt
    type(population), intent(inout) :: ions, wind, photo
    real(dp), intent(inout) :: tag(:, :), face(:), h(:), disp(:)
    real(dp), intent(in) :: x, next, c, mu, eps2, source, temp, rad(:)
    type(kinetic_line_result), intent(inout) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message

    real(dp) :: escape
    real(dp) :: move(size(face)), new_face(size(face)), h1(size(h)), dt, ds, w, drop, fraction, charge
    integer :: m, n
    logical :: open
    character(200) :: detail
    n = size(h)
    m = size(ions%v)
    open = x >= 1
    dt = (next - x)/c
    new_face = sqrt(rad + max(0.0_dp, (1 - next)*(1 + next)))
    move = new_face - face
    ds = move(1)
    h1 = new_face(2:) - new_face(:n)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Invalid moving-grid step.'
    if (dt <= 0 .or. any(dt*max(ions%v(m), wind%v(m)) + max(abs(move(2:)), abs(move(:n))) > h)) return
    call drift(ions, dt, move, h)
    call drift(wind, dt, move, h)
    call drift(photo, dt, move, h)
    if (open) then
      ions%returned = ions%hit(m:1:-1)
      wind%returned = wind%hit(m:1:-1)
      photo%returned = photo%hit(m:1:-1)
    else
      w = ds/dt
      if (opt%sonic_estimate) call sonic_outflow(ions, w, dt, 1/sqrt(mu), fraction)
      ions%part(:, 1) = -ions%hit
      ! Integrate the cosine source over actual surface area per
      ! flux tube. The caller ends a step exactly at the terminator.
      call filter(ions, wind, photo, w, 0.5_dp*(face(1) + new_face(1)), source*max(0.0_dp, ds)/c, temp, mu, opt, drop, escape)
    end if
    call ambipolar_flux(ions, wind, photo, h, h1, dt, move, eps2, mu, disp, opt%correction_scale, result)
    if (open) call track_origin(ions, tag, h)
    call finish(ions, h, h1)
    call finish(wind, h, h1)
    call finish(photo, h, h1)
    h = h1
    face = new_face
    call deposit(ions, h(1))
    call deposit(wind, h(1))
    call deposit(photo, h(1))
    charge = sum(ions%hit - ions%returned - wind%hit + wind%returned - photo%hit + photo%returned)
    result%max_current_error = max(result%max_current_error, abs(charge)/(dt + abs(ds)))
    message = 'The discrete surface current does not balance.'
    if (result%max_current_error > 1.e-9_dp) return
    call force(ions, wind, photo, tag, h, dt, mu, eps2, disp, open, source > 0)
    result%max_outer_field = max(result%max_outer_field, abs(disp(n))/eps2)
    result%ion_overflow = ions%overflow
    result%electron_overflow = max(wind%overflow, photo%overflow)
    if (.not. all(ieee_is_finite(disp))) then
      write (detail, '(a,f13.8)') 'Nonfinite displacement field at X=', next
      message = detail
      return
    end if
    if (max(result%ion_overflow, result%electron_overflow) > 1.e-5_dp) then
      write (detail, '(a,f13.8,3(a,es12.4e3))') 'Velocity grid overflow at X=', next, &
          ' wind=', wind%overflow, ' photo=', photo%overflow, ' ions=', ions%overflow
      message = detail
      return
    end if
    status = SHEATH_OK
    message = ''
  end subroutine advance

  subroutine capture(ions, wind, photo, tag, h, disp, x, state)
    type(population), intent(in) :: ions, wind, photo
    real(dp), intent(in) :: tag(:, :), h(:), disp(:), x
    type(frame), intent(inout) :: state
    integer :: j
    if (.not. allocated(state%column)) allocate (state%column(size(h), 6))
    if (.not. allocated(state%bins)) allocate (state%bins(size(ions%v), size(h), 3))
    do j = 1, size(h)
      state%bins(:, j, 1) = ions%f(:, j)*h(j)
      state%bins(:, j, 2) = wind%f(:, j)*h(j)
      state%bins(:, j, 3) = photo%f(:, j)*h(j)
    end do
    state%x = x
    state%disp = disp
    state%inventory = [ions%inventory, wind%inventory, photo%inventory]
    state%column(:, 1) = sum(ions%f, dim=1)*h
    state%column(:, 2) = sum(wind%f, dim=1)*h
    state%column(:, 3) = sum(photo%f, dim=1)*h
    state%column(:, 4) = sum(tag, dim=1)*h
    do j = 1, size(h)
      state%column(j, 5) = dot_product(ions%v, ions%f(:, j))*h(j)
      state%column(j, 6) = dot_product(ions%v, tag(:, j))*h(j)
    end do
  end subroutine capture

  !> Dense output inside one integrator step. Reconstruct conserved
  !! columns and displacement with the same weights, preserving Gauss.
  !! Use arc length on the circle (regular even at a tangent), then X.
  !! Recompute the potential and the instantaneous wall current from
  !! this state. These observations never feed back on the trajectory.
  subroutine record(a, b, ions, wind, photo, rad, eps2, input, thermal, cs, source, temp, opt, result, i)
    type(kinetic_line_options), intent(in) :: opt
    type(frame), intent(in) :: a, b
    type(population), intent(inout) :: ions, wind, photo
    real(dp), intent(in) :: rad(:), eps2, thermal, cs, source, temp
    type(field_line_input), intent(in) :: input
    type(kinetic_line_result), intent(inout) :: result
    integer, intent(in) :: i
    real(dp) :: x, t, v, unit, error, inventory(3), disp(size(rad)), face(size(rad)), h(size(rad) - 1)
    real(dp) :: column(size(rad) - 1, 6), phi(size(rad)), barrier, electrons(size(wind%v))
    integer :: j, n
    n = size(h)
    x = result%x_r(i)
    if (x == a%x) then
      t = 0
    else if (x == b%x) then
      t = 1
    else if (b%x <= 1) then
      t = (asin(x) - asin(a%x))/(asin(b%x) - asin(a%x))
    else
      t = (x - a%x)/(b%x - a%x)
    end if
    v = 1 - t
    face = sqrt(rad + max(0.0_dp, (1 - x)*(1 + x)))
    h = face(2:) - face(:n)
    disp = v*a%disp + t*b%disp
    inventory = v*a%inventory + t*b%inventory
    column = v*a%column + t*b%column
    error = maxval(abs(sum(column(:, :3), dim=1) - inventory))
    result%max_inventory_error = max(result%max_inventory_error, error/sum(h))
    error = maxval(abs(column(:, 1) - column(:, 2) - column(:, 3) - disp(2:) + disp(:n))/h)
    result%max_gauss_error = max(result%max_gauss_error, error)
    phi(n + 1) = 0
    do j = n, 1, -1
      phi(j) = phi(j + 1) + h(j)*(0.5_dp/eps2)*(disp(j) + disp(j + 1))
    end do
    unit = input%density_m3*thermal
    result%y_r(:, i) = face
    result%potential_v(:, i) = input%electron_temperature_ev*phi
    result%field_v_m(:, i) = disp*input%electron_temperature_ev/(input%radius_m*eps2)
    result%ion_density_m3(:, i) = column(:, 1)*input%density_m3/h
    result%electron_density_m3(:, i) = (column(:, 2) + column(:, 3))*input%density_m3/h
    result%photo_density_m3(:, i) = column(:, 3)*input%density_m3/h
    result%opposite_density_m3(:, i) = column(:, 4)*input%density_m3/h
    result%ion_flux_m2_s(:, i) = unit*column(:, 5)/h
    result%opposite_flux_m2_s(:, i) = unit*column(:, 6)/h
    ! After opening, the negative half is a mirror image. The lower
    ! escape barrier is on the outward path. Count instantaneously
    ! bound bins in a static snapshot, not a conserved trapped species.
    barrier = 0
    do j = n, 1, -1
      associate (fi => result%ion_bins_m3(:, j, i), fw => result%wind_bins_m3(:, j, i), &
          fp => result%photo_bins_m3(:, j, i))
        fi = (v*a%bins(:, j, 1) + t*b%bins(:, j, 1))*input%density_m3/h(j)
        fw = (v*a%bins(:, j, 2) + t*b%bins(:, j, 2))*input%density_m3/h(j)
        fp = (v*a%bins(:, j, 3) + t*b%bins(:, j, 3))*input%density_m3/h(j)
        electrons = fw + fp
        result%electron_temperature_ev(j, i) = input%electron_temperature_ev*variance(wind%v, electrons)
        result%ion_temperature_ev(j, i) = input%electron_temperature_ev*variance(ions%v/cs, fi)
        barrier = min(barrier, phi(j + 1))
        result%trapped_electron_m3(j, i) = missing
        if (x > 1) result%trapped_electron_m3(j, i) = sum(electrons, &
            mask=wind%v**2 < phi(j) + phi(j + 1) - 2*barrier)
      end associate
    end do
    ions%f(:, 1) = (v*a%bins(:, 1, 1) + t*b%bins(:, 1, 1))/h(1)
    wind%f(:, 1) = (v*a%bins(:, 1, 2) + t*b%bins(:, 1, 2))/h(1)
    photo%f(:, 1) = (v*a%bins(:, 1, 3) + t*b%bins(:, 1, 3))/h(1)
    call probe(ions, wind, photo, x, face(1), input%speed_mps/thermal, source, temp, 1/cs**2, sqrt(eps2), unit, &
        input%electron_temperature_ev, phi(1), opt, result%surface(i))
  end subroutine record

  pure function variance(v, f) result(value)
    real(dp), intent(in) :: v(:), f(:)
    real(dp) :: value, density
    density = sum(f)
    value = missing
    if (density > tiny(1._dp)) value = dot_product(f, (v - dot_product(v, f)/density)**2)/density
  end function variance

  !> Evolve one line through all requested positions in order. A
  !! downstream-only request still starts in the undisturbed wind.
  subroutine solve_kinetic_line(input, x_r, result, status, message, options)
    type(field_line_input), intent(in) :: input
    real(dp), intent(in) :: x_r(:)
    type(kinetic_line_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    type(kinetic_line_options), intent(in), optional :: options
    type(kinetic_line_options) :: opt
    type(population) :: ions, wind, photo, ti, tw, tp
    type(frame) :: a, b
    logical :: output
    real(dp) :: thermal, c, mu, cs, eps2, source, temp, dh, extent, limit, step, x, begin, next
    real(dp), allocatable :: h(:), rad(:), face(:), disp(:), tag(:, :)
    integer :: j, k, n, m, i, steps
    if (present(options)) opt = options
    call validate_field_wind(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'The kinetic field line takes a smooth absorbing surface, Maxwellian photoelectrons and the linear exterior.'
    if (input%reflection%active() .or. input%photo_kappa /= 0 .or. allocated(input%shadow_fraction) .or. &
        input%secondaries%peak_yield > 0 .or. input%exterior /= 'linear') return
    message = 'Expected increasing finite positions from X = -1 or later.'
    k = size(x_r)
    if (k == 0 .or. .not. all(ieee_is_finite(x_r))) return
    if (x_r(1) < -1 .or. any(x_r(2:) <= x_r(:k - 1))) return
    message = 'Expected Ti >= 0, Maxwell or kappa > 1.5 and positive correction scale.'
    if (.not. all(ieee_is_finite([opt%ion_temperature_ev, opt%electron_kappa, opt%correction_scale]))) return
    if (opt%ion_temperature_ev < 0 .or. opt%correction_scale <= 0) return
    if (opt%electron_kappa /= 0 .and. opt%electron_kappa <= 1.5_dp) return
    message = 'Cold sonic estimate requires cold ions and Maxwell electrons.'
    if (opt%sonic_estimate .and. (opt%ion_temperature_ev > 0 .or. opt%electron_kappa > 0)) return
    message = 'Invalid field line grid or scales.'
    thermal = sqrt(qe*input%electron_temperature_ev/input%electron_mass_kg)
    eps2 = eps0*input%electron_temperature_ev/(qe*input%density_m3*input%radius_m**2)
    c = input%speed_mps/thermal
    mu = input%ion_mass_kg/input%electron_mass_kg
    cs = 1/sqrt(mu)
    temp = input%photo_temperature_ev/input%electron_temperature_ev
    source = input%zenith_photo_flux_m2_s/(thermal*input%density_m3)
    if (.not. all(ieee_is_finite([opt%first_height_r, opt%max_height_step_r, opt%growth, opt%extent_r, opt%courant, &
        opt%electron_limit_thermal, opt%ion_limit_cs, c, eps2, mu, temp, source]))) return
    m = opt%half_bins
    if (c <= cs .or. eps2 <= 0 .or. temp <= 0 .or. mu <= 1 .or. m < 4 .or. m > (huge(m) - 1)/2) return
    if (opt%first_height_r <= 0 .or. opt%max_height_step_r < opt%first_height_r .or. opt%growth < 1 .or. &
        opt%extent_r <= 1 .or. opt%courant <= 0 .or. opt%courant > 0.9_dp .or. &
        min(opt%electron_limit_thermal, opt%ion_limit_cs) <= 0) return
    limit = max(opt%electron_limit_thermal, opt%ion_limit_cs*cs)
    step = opt%courant*opt%first_height_r*c/(limit + c)
    if (step <= 0 .or. .not. ieee_is_finite(step)) return
    if (1/step >= huge(steps) .or. (1 + x_r(k))/step >= huge(steps)) return
    n = 0
    extent = 0
    dh = opt%first_height_r
    do while (extent < opt%extent_r)
      if (extent + dh <= extent .or. n >= huge(n)/max(2*m + 1, k) - 1) return
      n = n + 1
      extent = extent + dh
      dh = min(opt%max_height_step_r, dh*opt%growth)
    end do
    if (n < 3 .or. n + 1 > huge(n)/k) return
    if (n > huge(n)/(2*m + 1)/k) return
    allocate (result%wind_bins_m3(2*m + 1, n, k), result%ion_bins_m3(2*m + 1, n, k), result%photo_bins_m3(2*m + 1, n, k))
    allocate (result%electron_temperature_ev(n, k), result%ion_temperature_ev(n, k), result%trapped_electron_m3(n, k))
    allocate (h(n), rad(n + 1), face(n + 1), disp(n + 1), tag(2*m + 1, n))
    allocate (result%surface(k), result%potential_v(n + 1, k), result%field_v_m(n + 1, k), result%y_r(n + 1, k))
    allocate (result%ion_density_m3(n, k), result%electron_density_m3(n, k), result%photo_density_m3(n, k))
    allocate (result%ion_flux_m2_s(n, k), result%opposite_density_m3(n, k), result%opposite_flux_m2_s(n, k))
    result%x_r = x_r
    result%time_s = (1 + x_r)*input%radius_m/input%speed_mps
    ! At height q the positive face is sqrt((1+q)**2-X**2).
    extent = 0
    rad(1) = 0
    dh = opt%first_height_r
    do i = 1, n
      extent = extent + dh
      rad(i + 1) = extent*(2 + extent)
      dh = min(opt%max_height_step_r, dh*opt%growth)
    end do
    face = sqrt(rad)
    h = face(2:) - face(:n)
    call initialize(ions, n, m, opt%ion_limit_cs*cs, h, .true.)
    call initialize(wind, n, m, opt%electron_limit_thermal, h, .false.)
    call initialize(photo, n, m, opt%electron_limit_thermal, h)
    message = 'Insufficient velocity resolution for a thermal population.'
    if (opt%ion_temperature_ev > 0) then
      if (ions%dv/cs > sqrt(opt%ion_temperature_ev/input%electron_temperature_ev)) return
      ions%wind = exp(-0.5_dp*(ions%v/cs)**2*input%electron_temperature_ev/opt%ion_temperature_ev)
      ions%wind = ions%wind/sum(ions%wind)
      ions%f = spread(ions%wind, 2, n)
    end if
    if (opt%electron_kappa > 0) then
      wind%wind = (1 + wind%v**2/(2*opt%electron_kappa - 3))**(-opt%electron_kappa)
      wind%wind = wind%wind/sum(wind%wind)
      wind%f = spread(wind%wind, 2, n)
    end if
    ! Reject gross under-resolution or truncation of a reservoir.
    if (abs(dot_product(wind%wind, wind%v**2) - 1) > .02_dp) return
    if (opt%ion_temperature_ev > 0) then
      if (abs(dot_product(ions%wind, (ions%v/cs)**2)*input%electron_temperature_ev/opt%ion_temperature_ev - 1) > .02_dp) return
    end if
    result%electron_velocity_mps = thermal*wind%v
    result%ion_velocity_mps = thermal*ions%v
    x = -1
    disp = 0
    tag = 0
    ! Anchor the integrator to the two tangencies and the terminator,
    ! never to a requested output. This avoids spurious field impulses
    ! at very short sampling intervals in the stiff plasma limit.
    call initialize(ti, 1, m, opt%ion_limit_cs*cs, h(:1))
    call initialize(tw, 1, m, opt%electron_limit_thermal, h(:1))
    call initialize(tp, 1, m, opt%electron_limit_thermal, h(:1))
    i = 1
    if (x_r(1) == x) then
      call capture(ions, wind, photo, tag, h, disp, x, a)
      call record(a, a, ti, tw, tp, rad, eps2, input, thermal, cs, source, temp, opt, result, i)
      i = i + 1
    end if
    ! Keep the step when the conductor disappears. A sudden change
    ! of step changes the implicit electron response in the dilute core.
    steps = max(1, ceiling(1/step))
    do while (i <= k)
      begin = x
      do j = 1, steps
        next = begin + real(j, dp)/steps
        output = x_r(i) <= next
        if (output) call capture(ions, wind, photo, tag, h, disp, x, a)
        call advance(ions, wind, photo, tag, x, next, c, mu, eps2, source, temp, rad, face, h, disp, opt, result, status, message)
        if (status /= SHEATH_OK) return
        x = next
        if (.not. output) cycle
        call capture(ions, wind, photo, tag, h, disp, x, b)
        do while (i <= k)
          if (x_r(i) > x) exit
          call record(a, b, ti, tw, tp, rad, eps2, input, thermal, cs, source, temp, opt, result, i)
          i = i + 1
        end do
        if (i > k) exit
      end do
    end do
    if (.not. all(ieee_is_finite(result%potential_v))) then
      status = SHEATH_NUMERICAL_FAILURE
      message = 'Nonfinite potential.'
      return
    end if
    status = SHEATH_OK
    message = ''
  end subroutine solve_kinetic_line
end module sheath_model_field_line_kinetic
