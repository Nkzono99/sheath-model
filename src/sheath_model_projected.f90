! SPDX-License-Identifier: MIT
!> A nonlinear Debye layer matched to a steady, magnetized exterior: its linear
!! response, or the planar solution that depends on height over elapsed time.
!! Transverse advection is reduced to a flux weighting for each outgoing
!! mode over a finite illuminated disk or a curved dayside cap.
module sheath_model_projected
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use sheath_model_constants, only: dp, i32, pi, qe, eps0
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE, &
      SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_reservoir, only: fixed_reservoir_input
  use sheath_model_valley, only: inner_layer, valley_model, fit_valley, incident, panels, dark_action, &
      crossflow_secondaries, crossflow_reflection, reflected_wind, reflection_breaks, fed_breaks, set_reflection, merged
  use sheath_model_quadrature, only: gauss_legendre_unit
  use sheath_model_steady_exterior, only: crossflow_exterior, exterior_of_layer, similarity_modes
  use sheath_model_mirror, only: magnetic_mirror
  use sheath_model_joint_layer, only: joint_state, joint_solve, joint_modes
  implicit none
  private
  public :: crossflow_sheath, crossflow_profile, exterior_plane, solve_crossflow_disk, solve_crossflow_sphere

  public :: field_line_modes
  public :: projection_weights, disk_projection_weights, sphere_projection_weights

  !> Defaults of the steady geometry: the lunar radius [m], and a 468 km/s solar wind from the Sun at 45 degrees to
  !! the field (a typical Parker angle at 1 au). Its E cross B drift is 468 km/s sin 45 [m/s], and the representative
  !! point, whose normal is along the field, sees the Sun 45 degrees from the zenith (cosine).
  real(dp), parameter, public :: CROSSFLOW_DEFAULT_RADIUS_M = 1737.4e3_dp
  real(dp), parameter, public :: CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS = 468.0e3_dp*0.70710678118654752_dp
  real(dp), parameter, public :: CROSSFLOW_DEFAULT_SOLAR_COSINE = 0.70710678118654752_dp

  !> For n positive front speeds, n+1 states from the edge to the wind.
  !! Dot mean with a piecewise constant planar similarity solution to
  !! obtain the projected value. Dot field_per_m with potential in V to
  !! obtain the outward normal electric field in V/m.
  type :: projection_weights
    real(dp), allocatable :: mean(:), field_per_m(:)
  end type

  !> Faces start at user-specified heights above the wall. Cell
  !! averages have one fewer entry and use the reduced 1D Gauss law.
  type :: crossflow_profile
    real(dp), allocatable :: z_m(:), potential_v(:), electric_field_v_m(:)
    real(dp), allocatable :: cell_charge_c_m3(:), cell_electron_density_m3(:)
  end type

  !> Both half axes use positive speeds. Integrate the inward VDF with
  !! layer%speed_weights_mps and the outward one with outward_weights_mps.
  !! mismatch_fraction is half the integrated absolute difference from
  !! the undisturbed wind, divided by the ambient number density.
  type :: exterior_plane
    real(dp) :: potential_v = 0, field_v_m = 0, mismatch_fraction = 0
    real(dp), allocatable :: inward_vdf_s_m4(:), outward_vdf_s_m4(:)
  end type

  !> Use profile_at for the composite solution starting at the wall.
  !! layer and exterior_at are the separate scale limits. Voltages
  !! exclude the background convection field and use the wind reference.
  !! Each outward phase speed has a signed mode voltage (including the
  !! quadrature weight) and a height up to which the mode can contribute.
  !! With the nonlinear exterior the modes are the fronts of the profile in
  !! similarity (height over elapsed time). The outward arrays are then
  !! empty, distribution_fraction_lower_bound is NaN and exterior_at is
  !! not available.
  type :: crossflow_sheath
    ! Geometry of the solve; solar_cosine is 0 for a disk.
    real(dp) :: radius_m = 0, transverse_speed_mps = 0, solar_cosine = 0
    ! Signed integral of exterior potential from the edge to infinity [V m].
    real(dp) :: potential_integral_vm = 0
    ! Bounds at all heights of the exterior velocity quadrature.
    ! F >= distribution_fraction_lower_bound * (P F_edge + (1-P) M).
    ! M is the wind and P is zero on the incoming side.
    real(dp) :: field_bounds_v_m(2) = 0, distribution_fraction_lower_bound = 0
    type(inner_layer) :: layer
    ! The planar profile behind the modes of the nonlinear exterior; not set for the linear one.
    type(crossflow_exterior) :: similarity
    real(dp), allocatable :: outward_speed_mps(:), outward_weights_mps(:), outward_vdf_s_m4(:)
    ! The part of outward_vdf_s_m4 that is wind electrons a reflecting wall sent back (zero without one).
    real(dp), allocatable :: reflected_vdf_s_m4(:)
    real(dp), allocatable :: mode_voltage_v(:), mode_reach_m(:)
    ! Speeds and voltage jumps of nonlinear similarity fronts are independent of geometry.
    real(dp), allocatable, private :: front_speed_mps(:)
    real(dp), allocatable, private :: wind(:), gradient(:), reach_derivative(:)
    real(dp), private :: density = 0, speed = 0
  contains
    procedure :: reproject
    procedure :: profile_at
    procedure :: exterior_voltage_at
    procedure :: exterior_at
  end type

contains

  !> High Mach wind. Field normal to a uniformly lit disk. Supply the
  !! parallel electron distribution and the common transverse speed
  !! from the E cross B drift. The exterior is a disk-area average.
  !! radius_m and transverse_speed_mps default to the STEADY_DEFAULT_* values.
  !! exterior is 'linear' (default) or 'nonlinear': the edge condition of the
  !! layer and the exterior that goes with it.
  !! reflection is the fraction of the wind electrons the wall sends back (solve_crossflow_layer); the
  !! outgoing modes then carry them with the emission. It requires the linear exterior.
  subroutine solve_crossflow_disk(input, result, status, message, radius_m, transverse_speed_mps, exterior, secondaries, &
      mobile_ions, reflection)
    type(crossflow_secondaries), intent(in), optional :: secondaries
    type(crossflow_reflection), intent(in), optional :: reflection
    logical, intent(in), optional :: mobile_ions
    type(fixed_reservoir_input), intent(in) :: input
    type(crossflow_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: radius_m, transverse_speed_mps
    character(len=*), intent(in), optional :: exterior
    type(crossflow_sheath) :: blank
    real(dp) :: radius, flow
    radius = CROSSFLOW_DEFAULT_RADIUS_M
    flow = CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS
    if (present(radius_m)) radius = radius_m
    if (present(transverse_speed_mps)) flow = transverse_speed_mps
    call solve(input, radius, flow, result, status, message, exterior=exterior, secondaries=secondaries, &
        mobile_ions=mobile_ions, reflection=reflection)
    ! A failed solve leaves no arrays behind.
    if (status /= SHEATH_OK) result = blank
  end subroutine

  !> Keep curvature and the terminator for a spherical dayside. The
  !! representative normal is along the field toward the wind. The
  !! projected sunlight comes from upwind. Supply the local emission
  !! with incidence already included. Freeze the outgoing spectrum over
  !! the cap and reduce each mode by its flux across the translated cap.
  !! The geometry defaults to the STEADY_DEFAULT_* values; exterior is as
  !! for solve_crossflow_disk. A wind from the Sun at speed V and angle theta
  !! to the field has the transverse speed V sin(theta), the normal speed
  !! V cos(theta) and solar_cosine cos(theta); the three inputs are not
  !! tied to each other here. reflection is as for solve_crossflow_disk.
  subroutine solve_crossflow_sphere(input, result, status, message, radius_m, &
      transverse_speed_mps, solar_cosine, exterior, secondaries, reflection)
    type(crossflow_secondaries), intent(in), optional :: secondaries
    type(crossflow_reflection), intent(in), optional :: reflection
    type(fixed_reservoir_input), intent(in) :: input
    type(crossflow_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: radius_m, transverse_speed_mps, solar_cosine
    character(len=*), intent(in), optional :: exterior
    type(crossflow_sheath) :: blank
    real(dp) :: radius, flow, mu
    radius = CROSSFLOW_DEFAULT_RADIUS_M
    flow = CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS
    mu = CROSSFLOW_DEFAULT_SOLAR_COSINE
    if (present(radius_m)) radius = radius_m
    if (present(transverse_speed_mps)) flow = transverse_speed_mps
    if (present(solar_cosine)) mu = solar_cosine
    call solve(input, radius, flow, result, status, message, mu, exterior, secondaries, reflection=reflection)
    if (status /= SHEATH_OK) result = blank
  end subroutine

  subroutine solve(input, radius_m, transverse_speed_mps, result, status, message, mu, exterior, secondaries, mobile_ions, &
      reflection)
    type(crossflow_secondaries), intent(in), optional :: secondaries
    type(crossflow_reflection), intent(in), optional :: reflection
    logical, intent(in), optional :: mobile_ions
    type(fixed_reservoir_input), intent(in) :: input
    real(dp), intent(in) :: radius_m, transverse_speed_mps
    type(crossflow_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), optional, intent(in) :: mu
    character(len=*), optional, intent(in) :: exterior

    call check_geometry(radius_m, transverse_speed_mps, status, message, mu)
    if (status /= SHEATH_OK) return
    if (present(exterior)) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'exterior must be nonlinear or linear.'
      if (trim(exterior) /= 'nonlinear' .and. trim(exterior) /= 'linear') return
      if (trim(exterior) == 'nonlinear') then
        if (present(reflection)) then
          message = 'Wall reflection requires the linear exterior.'
          if (reflection%active()) return
        end if
        call solve_similar(input, radius_m, transverse_speed_mps, result, status, message, mu, secondaries, mobile_ions)
        return
      end if
    end if
    call linear_modes(input, result, status, message, radius_m, transverse_speed_mps, mu, secondaries=secondaries, &
        mobile_ions=mobile_ions, reflection=reflection)
  end subroutine solve

  !> Unprojected spectrum of an element of a moving field line. Zero
  !! emission is allowed for the thermal, purely absorbing limit.
  !! line_field is the magnitude in Te/lambda_D of a finite edge field.
  !> With nonlinear the layer is solved together with the exterior that depends on height over elapsed time, and the
  !! modes are the steps of that potential (sheath_model_joint_layer). Only then the field lines may narrow (mirror).
  subroutine field_line_modes(input, result, status, message, mobile_ions, line_field, actions, reflection, secondaries, &
      nonlinear, mirror)
    logical, intent(in), optional :: nonlinear
    type(magnetic_mirror), intent(in), optional :: mirror
    type(crossflow_reflection), intent(in), optional :: reflection
    type(crossflow_secondaries), intent(in), optional :: secondaries
    type(dark_action), optional, intent(out) :: actions(2)
    real(dp), intent(in), optional :: line_field
    logical, intent(in) :: mobile_ions
    type(fixed_reservoir_input), intent(in) :: input
    type(crossflow_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    if (present(nonlinear)) then
      if (nonlinear) then
        call nonlinear_modes(input, result, status, message, mobile_ions, line_field, reflection, mirror)
        return
      end if
    end if
    call linear_modes(input, result, status, message, line_mobile_ions=mobile_ions, line_field=line_field, actions=actions, &
        reflection=reflection, secondaries=secondaries)
  end subroutine field_line_modes

  !> The layer of an absorbing wall with the linear exterior is the start. The modes are ordered by speed like those of
  !! the linear exterior; the outgoing distribution is on the same speeds.
  subroutine nonlinear_modes(input, result, status, message, mobile_ions, line_field, reflection, mirror)
    type(fixed_reservoir_input), intent(in) :: input
    type(crossflow_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    logical, intent(in) :: mobile_ions
    real(dp), intent(in), optional :: line_field
    type(crossflow_reflection), intent(in), optional :: reflection
    type(magnetic_mirror), intent(in), optional :: mirror
    type(valley_model) :: m
    type(inner_layer) :: start
    type(joint_state) :: e
    real(dp), allocatable :: v(:), w(:), steps(:), g(:), back(:)

    call fit_valley(input, .true., m, start, status, message, line_mobile_ions=mobile_ions, line_field=line_field)
    if (status /= SHEATH_OK) return
    m%linear_exterior = .false.
    if (present(reflection)) then
      call set_reflection(m, reflection)
    end if
    if (present(mirror)) m%mirror = mirror
    call joint_solve(m, start, e, result%layer, status, message)
    if (status /= SHEATH_OK) return
    call joint_modes(m, e, v, w, steps, g, back)
    ! The flux from the wall in the same quadrature as the modes that carry it.
    if (m%mirror%active()) result%layer%escaping_flux_m2_s = sum(w*v*(g - back), mask=v > e%b)*m%n0*m%v0
    result%outward_speed_mps = v*m%v0
    result%outward_weights_mps = w*m%v0
    result%outward_vdf_s_m4 = g*(m%n0/m%v0)
    result%reflected_vdf_s_m4 = back*(m%n0/m%v0)
    result%mode_voltage_v = steps*m%temp
    status = SHEATH_NUMERICAL_FAILURE
    message = 'The fronts of the exterior do not add up to the edge potential.'
    if (abs(sum(result%mode_voltage_v) - result%layer%edge_potential_v) > 1.e-6_dp*m%temp) return
    status = SHEATH_OK
    message = ''
  end subroutine nonlinear_modes

  subroutine linear_modes(input, result, status, message, radius_m, transverse_speed_mps, mu, line_mobile_ions, &
      line_field, actions, secondaries, mobile_ions, reflection)
    type(crossflow_reflection), intent(in), optional :: reflection
    type(dark_action), optional, intent(out) :: actions(2)
    real(dp), intent(in), optional :: line_field
    logical, optional, intent(in) :: line_mobile_ions, mobile_ions
    type(crossflow_secondaries), intent(in), optional :: secondaries
    type(fixed_reservoir_input), intent(in) :: input
    type(crossflow_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp), optional, intent(in) :: radius_m, transverse_speed_mps, mu
    real(dp) :: unit
    type(valley_model) :: m
    real(dp), allocatable :: u(:), w(:), f(:), v(:), wt(:), g(:), coeff(:), far(:), df(:), h(:), dr(:), back(:)
    real(dp) :: a, b, last, recovered, moment, far_third, edge_third, flux
    integer :: n, k, j
    integer, parameter :: order = 12

    call fit_valley(input, .true., m, result%layer, status, message, secondaries=secondaries, &
        line_mobile_ions=line_mobile_ions, line_field=line_field, actions=actions, mobile_ions=mobile_ions, &
        reflection=reflection)
    if (status /= SHEATH_OK) return
    associate (l => result%layer)
      u = l%inward_speed_mps/m%v0
      w = l%speed_weights_mps/m%v0
      f = l%inward_vdf_s_m4*(m%v0/m%n0)
      a = (l%wall_potential_v - l%minimum_potential_v)/m%temp
      b = sqrt(2*(l%edge_potential_v - l%minimum_potential_v)/m%temp)
    end associate
    call tail(m, a, b, order, v, wt, g, last)
    ! The outgoing half above b is the emission and the wind electrons the wall reflects.
    back = reflected_wind(m, a, b, u, f, v)
    g = g + back
    k = count(u < b)
    back = [(0._dp, j=1, k), back]
    v = [u(:k), v]
    wt = [w(:k), wt]
    g = [f(:k), g]
    n = size(u)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Unresolved velocity panels in the exterior response.'
    if (v(1) <= 0 .or. any(v(2:) <= v(:size(v) - 1))) return
    allocate (far(n + size(v)), df(n + size(v)), h(n + size(v)), dr(n + size(v)), coeff(size(v)))
    call incident(m, [u, -v], far, df, h, dr)
    call transform(m, order, k, a, b, last, u, w, f, v, wt, g, h(n + 1:))
    coeff = wt*(-dr(n + 1:)*(g - far(n + 1:)) - df(n + 1:)*h(n + 1:))/(dr(n + 1:)**2 + (pi*df(n + 1:))**2)

    ! Reconstruct the other half axis and the normal pressure. This
    ! tests the adequacy of an outgoing continuum for the supplied wind.
    message = 'Outgoing exterior modes do not reconstruct the inner solution.'
    if (.not. all(ieee_is_finite(coeff))) return
    if (abs(sum(coeff) - result%layer%edge_potential_v/m%temp) > 3.e-6_dp) return
    do j = 1, n
      recovered = far(j) - df(j)*sum(coeff/(v + u(j)))
      if (abs(recovered - f(j)) > 3.e-5_dp) return
    end do
    ! The first spectral moment is common to both geometries.
    ! Independently check the first spectral moment by normal energy balance.
    moment = dot_product(v, coeff)
    far_third = -sum(m%fraction*m%mean*(m%mean**2 + 3*m%sigma**2))
    edge_third = sum(wt*g*v**3) - sum(w*f*u**3)
    flux = edge_third - far_third + 2*m%drift*result%layer%edge_potential_v/m%temp
    message = 'Exterior modes do not recover the normal energy flux.'
    if (.not. ieee_is_finite(moment - flux)) return
    if (abs(moment - flux) > 3.e-6_dp*max(1._dp, abs(flux))) return
    result%outward_speed_mps = v*m%v0
    result%outward_weights_mps = wt*m%v0
    result%outward_vdf_s_m4 = g*(m%n0/m%v0)
    result%reflected_vdf_s_m4 = back*(m%n0/m%v0)
    result%mode_voltage_v = coeff*m%temp
    if (.not. present(radius_m)) then
      status = SHEATH_OK
      message = ''
      return
    end if
    result%radius_m = radius_m
    result%transverse_speed_mps = transverse_speed_mps
    if (present(mu)) result%solar_cosine = mu
    result%wind = far*(m%n0/m%v0)
    result%gradient = -df*(m%n0/m%temp)
    result%density = m%n0
    result%speed = m%v0
    call characteristic_reach(result%outward_speed_mps, radius_m, transverse_speed_mps, result%mode_reach_m, &
        mu, result%reach_derivative, unit)
    unit = unit*m%v0
    message = 'Unresolved characteristic heights.'
    if (.not. all(ieee_is_finite(result%mode_reach_m)) .or. .not. ieee_is_finite(unit)) return
    if (result%mode_reach_m(1) <= 0 .or. unit <= 0) return
    result%potential_integral_vm = (4/(3*pi))*m%temp*dot_product(result%mode_reach_m, coeff)
    call bounds(u, v, coeff, far, df, f, g, result%mode_reach_m/unit, (4/pi)*m%temp/unit, &
        result%field_bounds_v_m, result%distribution_fraction_lower_bound)
    message = ''
    status = SHEATH_OK
  end subroutine

  !> The layer of the nonlinear edge condition under the area average of its planar exterior. At a point of
  !! the surface the plasma has been over the lit area for the time the transverse flow took to bring it there,
  !! so a front of the planar profile with speed v has passed the height v times that time. Averaged over the
  !! area, the fraction it has passed is the same remaining fraction P as for a linear mode of phase speed v.
  subroutine solve_similar(input, radius_m, transverse_speed_mps, result, status, message, mu, secondaries, mobile_ions)
    type(crossflow_secondaries), intent(in), optional :: secondaries
    logical, intent(in), optional :: mobile_ions
    type(fixed_reservoir_input), intent(in) :: input
    real(dp), intent(in) :: radius_m, transverse_speed_mps
    type(crossflow_sheath), intent(inout) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), optional, intent(in) :: mu
    integer, parameter :: order = 4
    type(valley_model) :: m

    call fit_valley(input, .false., m, result%similarity%layer, status, message, secondaries=secondaries, &
        mobile_ions=mobile_ions)
    if (status /= SHEATH_OK) return
    result%layer = result%similarity%layer
    call exterior_of_layer(m, result%similarity, status, message)
    if (status /= SHEATH_OK) return
    call similarity_modes(result%similarity, order, result%front_speed_mps, result%mode_voltage_v)
    allocate (result%outward_speed_mps(0), result%outward_weights_mps(0), result%outward_vdf_s_m4(0), &
        result%reflected_vdf_s_m4(0))
    result%density = m%n0
    result%speed = m%v0
    call project_similar(result, radius_m, transverse_speed_mps, status, message, mu)
  end subroutine

  !> Project a solved nonlinear sheath onto another disk or spherical cap.
  !! Keep the parallel wind and the supplied emission fixed, including any incidence correction.
  !! Omit solar_cosine for a disk. Supply a distinct result for the new geometry.
  subroutine reproject(self, result, status, message, radius_m, transverse_speed_mps, solar_cosine)
    class(crossflow_sheath), intent(in) :: self
    type(crossflow_sheath), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in) :: radius_m, transverse_speed_mps
    real(dp), intent(in), optional :: solar_cosine
    type(crossflow_sheath) :: blank

    call check_geometry(radius_m, transverse_speed_mps, status, message, solar_cosine)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Reprojection requires a solved nonlinear exterior.'
    if (.not. allocated(self%front_speed_mps) .or. .not. allocated(self%mode_voltage_v)) return
    if (size(self%front_speed_mps) /= size(self%mode_voltage_v)) return
    result = self
    call project_similar(result, radius_m, transverse_speed_mps, status, message, solar_cosine)
    if (status /= SHEATH_OK) result = blank
  end subroutine

  subroutine project_similar(result, radius_m, transverse_speed_mps, status, message, mu)
    type(crossflow_sheath), intent(inout) :: result
    real(dp), intent(in) :: radius_m, transverse_speed_mps
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: mu
    real(dp), allocatable :: ratio(:)
    real(dp) :: tail, lo, hi
    integer :: i

    call characteristic_reach(result%front_speed_mps, radius_m, transverse_speed_mps, result%mode_reach_m, mu)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Unresolved characteristic heights.'
    if (.not. all(ieee_is_finite(result%mode_reach_m))) return
    if (result%mode_reach_m(1) <= 0) return
    result%radius_m = radius_m
    result%transverse_speed_mps = transverse_speed_mps
    result%solar_cosine = 0
    if (present(mu)) result%solar_cosine = mu
    result%potential_integral_vm = (4/(3*pi))*dot_product(result%mode_reach_m, result%mode_voltage_v)
    ! The field is (4/pi) sum_j V_j y_j/L_j with 0 <= y_j <= 1 nondecreasing in j: bounded by the tail sums.
    ratio = result%mode_voltage_v/result%mode_reach_m
    lo = 0
    hi = 0
    tail = 0
    do i = size(ratio), 1, -1
      tail = tail + ratio(i)
      lo = min(lo, tail)
      hi = max(hi, tail)
    end do
    result%field_bounds_v_m = (4/pi)*[lo, hi]
    result%distribution_fraction_lower_bound = ieee_value(1.0_dp, ieee_quiet_nan)
    message = ''
    status = SHEATH_OK
  end subroutine

  ! In units of its asymptotic slope the reach is convex, with slopes
  ! in [0,1]. The outgoing divided difference, times reach(s)/(1-P(v)),
  ! is a nondecreasing multiplier in [0,1] by concavity of L*(1-P(h/L)).
  ! The field obeys the same tail bound. Use P(s)/(s+u) for incoming u.
  subroutine bounds(u, v, wt, far, df, f, g, reach, scale, limits, lower)
    real(dp), intent(in) :: u(:), v(:), wt(:), far(:), df(:), f(:), g(:), reach(:), scale
    real(dp), intent(out) :: limits(2), lower
    real(dp) :: tail, lo, hi, grad, k, b, d, mix
    integer :: i, j, l
    lo = 0
    hi = 0
    tail = 0
    do i = size(v), 1, -1
      tail = tail + wt(i)/reach(i)
      lo = min(lo, tail)
      hi = max(hi, tail)
    end do
    limits = scale*[lo, hi]
    lower = 1
    do i = 1, size(far)
      if (far(i) <= 0) cycle
      grad = -df(i)/far(i)
      if (i <= size(u)) then
        lower = min(lower, f(i)/far(i))
        tail = 0
        do j = size(v), 1, -1
          tail = tail + wt(j)/(v(j) + u(i))
          lower = min(lower, 1 + grad*tail)
        end do
      else
        k = -min(grad*lo, grad*hi)
        if (k >= 1) then
          ! The divided difference is at most (4/pi)/(reach(s)+reach(v)).
          ! Combine with the tail bound: the adverse term divided by M is
          ! <= min(k*(1-P), b). Relative to the full mixture the largest
          ! ratio occurs at the intersection or at the far endpoint.
          l = i - size(u)
          b = (4/pi)*sum(max(-grad*wt, 0._dp)/(reach(l) + reach))
          if (b < k) then
            d = b/k
            mix = d*far(i) + (1 - d)*g(l)
            if (mix >= far(i)) then
              k = b*(far(i)/mix)
            else if (mix > 0) then
              k = b/(mix/far(i))
            end if
          end if
        end if
        lower = min(lower, 1 - k)
      end if
    end do
  end subroutine

  ! Integrate above b, resolving the cusp from the change of origin,
  ! the source's spectral edges and the higher velocities in the wind.
  subroutine tail(m, a, b, order, x, w, g, last)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a, b
    integer, intent(in) :: order
    real(dp), allocatable, intent(out) :: x(:), w(:), g(:)
    real(dp), intent(out) :: last
    real(dp), parameter :: thermal(*) = [.1_dp, .5_dp, 1._dp, 2._dp, 4._dp, 6._dp, 9._dp, 11._dp]
    real(dp), parameter :: delta(*) = [0._dp, 1.e-6_dp, 1.e-5_dp, .0001_dp, .001_dp, .01_dp, .04_dp, .1_dp, .2_dp, &
        .4_dp, .7_dp, 1._dp, 1.5_dp, 2._dp, 3._dp, 4._dp]
    real(dp), allocatable :: e(:), extra(:), cuts(:)
    real(dp) :: v, upper, energy
    integer :: i, j, k, n
    upper = maxval(-m%mean + 10*m%sigma)
    if (m%source%binned) then
      e = m%source%edges/m%temp - a
      extra = sqrt(b*b + 2*pack(e, e > 0))
      if (m%source%secondary > 0) extra = merged(extra, sqrt(b*b + thermal**2*(m%source%law%temperature_ev/m%temp)))
    else
      extra = sqrt(b*b + thermal**2*(m%source%tail_temperature()/m%temp))
    end if
    ! The reflected wind is not smooth where the wall energy passes an entry of the reflection table.
    extra = merged(merged(extra, reflection_breaks(m, a, b)), fed_breaks(m, a, b))
    ! Merge two sorted lists; keep the same breakpoints in both languages.
    n = max(0, ceiling(upper - b - 4))
    allocate (cuts(size(extra) + size(delta) + n))
    k = 0
    j = 1
    do i = 1, size(delta) + n
      if (i <= size(delta)) then
        v = b + delta(i)
      else
        v = b + 4 + (i - size(delta))
      end if
      do while (j <= size(extra))
        if (extra(j) >= v) exit
        k = k + 1
        cuts(k) = extra(j)
        j = j + 1
      end do
      k = k + 1
      cuts(k) = v
    end do
    cuts(k + 1:) = extra(j:)
    k = 1
    last = cuts(1)
    do i = 2, size(cuts)
      if (cuts(i) - last > 1.e-10_dp*max(1._dp, cuts(i))) then
        k = k + 1
        cuts(k) = cuts(i)
      end if
      last = cuts(i)
    end do
    last = cuts(k)
    call panels(cuts(:k), order, x, w)
    allocate (g(size(x)))
    ! The wind grid can be much wider than the thermal emission.
    ! Reserve half the exponent range for products in the modal integrals.
    g = 0
    do i = 1, size(g)
      energy = m%temp*(a + .5_dp*(x(i)**2 - b*b))
      if (.not. m%source%binned) then
        if (energy > -.5_dp*log(tiny(1._dp))*m%source%tail_temperature()) exit
      end if
      g(i) = m%temp*m%source%differential(energy)
    end do
  end subroutine

  subroutine panel_derivative(x, f, order, y)
    real(dp), intent(in) :: x(:), f(:)
    integer, intent(in) :: order
    real(dp), intent(out) :: y(:)
    real(dp) :: t(order), w(order), bary(order), width
    integer :: k, i, j
    call gauss_legendre_unit(order, t, w)
    bary = sqrt(t*(1 - t)*w)
    bary(2 :: 2) = -bary(2 :: 2)
    do k = 0, size(x) - 1, order
      width = (x(k + order) - x(k + 1))/(t(order) - t(1))
      do i = 1, order
        y(k + i) = 0
        do j = 1, order
          if (i /= j) y(k + i) = y(k + i) + (f(k + j) - f(k + i))*bary(j)/(bary(i)*(t(i) - t(j))*width)
        end do
      end do
    end do
  end subroutine

  ! Compute the principal value at negative inward speeds by subtracting
  ! a constant separately on each side of b. The logarithm there is
  ! integrable. At zero the two mirror logarithms cancel.
  subroutine transform(m, order, k, a, b, last, u, w, f, v, wt, g, h)
    type(valley_model), intent(in) :: m
    integer, intent(in) :: order, k
    real(dp), intent(in) :: a, b, last, u(:), w(:), f(:), v(:), wt(:), g(:)
    real(dp), intent(inout) :: h(:)
    real(dp) :: grad(size(v)), p, r, s, term, first
    integer :: i, j
    call panel_derivative(v(:k), g(:k), m%order, grad(:k))
    call panel_derivative(v(k + 1:), g(k + 1:), order, grad(k + 1:))
    first = m%temp*m%source%differential(a*m%temp) + sum(reflected_wind(m, a, b, u, f, [b]))
    do i = 1, size(v)
      p = v(i)
      ! A valley too shallow for the precision of the potentials has b = 0 and no returning speeds below it:
      ! the logarithm that r multiplies is then zero.
      r = 0
      if (i <= k) then
        r = g(i)
      else if (k > 0) then
        r = f(k)
      end if
      s = merge(first, g(i), i <= k)
      term = sum((f(:k) - r)*w(:k)/(p + u(:k))) + sum(f(k + 1:)*w(k + 1:)/(p + u(k + 1:)))
      do j = 1, size(v)
        if (i == j) then
          term = term - wt(j)*grad(i)
        else
          term = term - wt(j)*(g(j) - merge(r, s, j <= k))/(v(j) - p)
        end if
      end do
      h(i) = h(i) + term + r*log((b + p)/abs(b - p)) - s*log((last - p)/abs(b - p))
    end do
  end subroutine

  ! Hermite interpolation matches phi, -E and e*(ne-ni)/eps0. Beyond the
  ! table continue the small remainder at its last logarithmic slope.
  subroutine inner_correction(l, z, density, i, potential, electric)
    type(inner_layer), intent(in) :: l
    real(dp), intent(in) :: z, density
    integer, intent(inout) :: i
    real(dp), intent(out) :: potential, electric
    real(dp) :: drop, rate, width, t, a, b, c, d, f, value, slope, second
    integer :: n
    n = size(l%z_m)
    if (z >= l%z_m(n)) then
      drop = l%edge_potential_v - l%potential_v(n)
      rate = -l%electric_field_v_m(n)/drop
      potential = 0
      if (z - l%z_m(n) < 500/rate) potential = -drop*exp(-rate*(z - l%z_m(n)))
      electric = rate*potential
      return
    end if
    do while (z >= l%z_m(i + 1))
      i = i + 1
    end do
    width = l%z_m(i + 1) - l%z_m(i)
    t = (z - l%z_m(i))/width
    a = -width*l%electric_field_v_m(i)
    b = 0.5_dp*width**2*(qe/eps0)*(l%electron_density_m3(i) - density)
    value = l%potential_v(i + 1) - l%potential_v(i) - a - b
    slope = -width*l%electric_field_v_m(i + 1) - a - 2*b
    second = width**2*(qe/eps0)*(l%electron_density_m3(i + 1) - density) - 2*b
    c = 10*value - 4*slope + 0.5_dp*second
    d = -15*value + 7*slope - second
    f = 6*value - 3*slope + 0.5_dp*second
    potential = l%potential_v(i) - l%edge_potential_v + t*(a + t*(b + t*(c + t*(d + t*f))))
    electric = -(a + t*(2*b + t*(3*c + t*(4*d + 5*t*f))))/width
  end subroutine

  !> Add the two expansions and subtract their overlap potential once.
  !! The exterior must change little across the inner layer. The zero
  !! of the total field can shift slightly from the inner minimum.
  subroutine profile_at(self, z_m, result, status, message)
    class(crossflow_sheath), intent(in) :: self
    real(dp), intent(in) :: z_m(:)
    type(crossflow_profile), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer :: i, j, n
    real(dp) :: potential, electric
    real(dp), allocatable :: p(:), slope(:)
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a solved sheath and finite nonnegative increasing wall heights.'
    n = size(z_m)
    if (.not. allocated(self%mode_voltage_v) .or. n == 0) return
    if (.not. all(ieee_is_finite(z_m))) return
    if (z_m(1) < 0 .or. any(z_m(2:) <= z_m(:n - 1))) return
    result%z_m = z_m
    allocate (result%potential_v(n), result%electric_field_v_m(n))
    i = 1
    do j = 1, n
      call geometry(self, z_m(j), p, slope, status, message)
      if (status /= SHEATH_OK) return
      call inner_correction(self%layer, z_m(j), self%density, i, potential, electric)
      result%potential_v(j) = potential + dot_product(p, self%mode_voltage_v)
      result%electric_field_v_m(j) = electric + dot_product(slope, self%mode_voltage_v)
    end do
    result%cell_charge_c_m3 = eps0*(result%electric_field_v_m(2:) - result%electric_field_v_m(:n - 1))/ &
        (z_m(2:) - z_m(:n - 1))
    result%cell_electron_density_m3 = self%density - result%cell_charge_c_m3/qe
    if (.not. all(ieee_is_finite(result%cell_electron_density_m3)) .or. any(result%cell_electron_density_m3 < 0)) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The projected field requires an invalid cell density.'
    end if
  end subroutine

  !> Speed boundaries are strictly positive and increasing. The states
  !! span similarity speeds C*h/l from zero through the wind at infinity.
  !! Here l is the downstream distance from the upstream rim.
  subroutine disk_projection_weights(speed_edges_mps, height_m, radius_m, transverse_speed_mps, result, status, message)
    real(dp), intent(in) :: speed_edges_mps(:), height_m, radius_m, transverse_speed_mps
    type(projection_weights), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    call projection(speed_edges_mps, height_m, radius_m, transverse_speed_mps, result, status, message)
  end subroutine

  !> As for a disk, with each front projected across the illuminated
  !! cap in the same geometry as solve_crossflow_sphere.
  subroutine sphere_projection_weights(speed_edges_mps, height_m, radius_m, transverse_speed_mps, solar_cosine, &
      result, status, message)
    real(dp), intent(in) :: speed_edges_mps(:), height_m, radius_m, transverse_speed_mps, solar_cosine
    type(projection_weights), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    call projection(speed_edges_mps, height_m, radius_m, transverse_speed_mps, result, status, message, solar_cosine)
  end subroutine

  subroutine projection(speed, height, radius, flow, result, status, message, mu)
    real(dp), intent(in) :: speed(:), height, radius, flow
    type(projection_weights), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), optional, intent(in) :: mu
    real(dp), allocatable :: reach(:), p(:), slope(:)
    integer :: i, n

    call check_geometry(radius, flow, status, message, mu)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require a finite nonnegative height.'
    if (.not. ieee_is_finite(height)) return
    if (height < 0) return
    message = 'Require positive finite increasing interior speed boundaries.'
    n = size(speed)
    if (n == 0 .or. .not. all(ieee_is_finite(speed))) return
    if (speed(1) <= 0 .or. any(speed(2:) <= speed(:n - 1))) return
    call characteristic_reach(speed, radius, flow, reach, mu)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Unresolved projection length or field.'
    if (.not. all(ieee_is_finite(reach))) return
    if (reach(1) <= 0) return
    call survival(reach, height, p, slope)
    if (.not. all(ieee_is_finite(slope))) return
    ! P is a cumulative probability in similarity speed. Preserve
    ! monotonicity at roundoff for nearly coincident speed boundaries.
    do i = 2, n
      p(i) = max(p(i), p(i - 1))
    end do
    result%mean = [p(1), p(2:) - p(:n - 1), 1 - p(n)]
    result%field_per_m = [slope(1), slope(2:) - slope(:n - 1), -slope(n)]
    status = SHEATH_OK
    message = ''
  end subroutine

  subroutine check_geometry(radius, flow, status, message, mu)
    real(dp), intent(in) :: radius, flow
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), optional, intent(in) :: mu
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require positive finite radius and transverse speed.'
    if (.not. all(ieee_is_finite([radius, flow]))) return
    if (min(radius, flow) <= 0) return
    if (present(mu)) then
      message = 'Require the cosine of a dayside solar zenith angle in (0, 1].'
      if (.not. ieee_is_finite(mu)) return
      if (mu <= 0 .or. mu > 1) return
    end if
    status = SHEATH_OK
    message = ''
  end subroutine

  ! Project z - k*x along each outgoing ray, k = phase speed / drift.
  ! For a sphere the accessible span in a meridional section is the
  ! distance from tangency to the terminator in this projection.
  subroutine characteristic_reach(speed, radius, flow, reach, mu, derivative, limit)
    real(dp), intent(in) :: speed(:), radius, flow
    real(dp), allocatable, intent(out) :: reach(:)
    real(dp), optional, intent(in) :: mu
    real(dp), allocatable, optional, intent(out) :: derivative(:)
    real(dp), optional, intent(out) :: limit
    real(dp), allocatable :: k(:), t(:)
    real(dp) :: limb

    k = speed/flow
    if (present(mu)) then
      t = hypot(1._dp, k)
      limb = sqrt((1 - mu)*(1 + mu))
      reach = radius*(mu*k + (k*(k/t) + mu*(mu/t))/(1 + limb/t))
      if (present(derivative)) derivative = (radius/flow)*(mu + k/t)
      if (present(limit)) limit = (radius/flow)*(1 + mu)
    else
      reach = 2*radius*k
      if (present(derivative)) allocate (derivative(size(speed)), source=2*radius/flow)
      if (present(limit)) limit = 2*radius/flow
    end if
  end subroutine

  ! Projected flux fraction per phase speed. Its height derivative is -slope.
  subroutine survival(reach, height, p, slope)
    real(dp), intent(in) :: reach(:), height
    real(dp), allocatable, intent(out) :: p(:), slope(:)
    real(dp), allocatable :: x(:), y(:)
    x = min(height, reach)/reach
    y = sqrt((1 - x)*(1 + x))
    p = (2/pi)*(atan2(y, x) - x*y)
    slope = (4/pi)*y/reach
  end subroutine

  subroutine geometry(self, height_m, p, slope, status, message)
    class(crossflow_sheath), intent(in) :: self
    real(dp), intent(in) :: height_m
    real(dp), allocatable, intent(out) :: p(:), slope(:)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    message = 'Require a solved sheath and nonnegative finite height above the sheath edge.'
    status = SHEATH_INVALID_ARGUMENT
    if (.not. allocated(self%mode_voltage_v)) return
    if (.not. ieee_is_finite(height_m) .or. height_m < 0) return
    call survival(self%mode_reach_m, height_m, p, slope)
    status = SHEATH_OK
    message = ''
  end subroutine

  subroutine exterior_voltage_at(self, height_m, potential_v, status, message)
    class(crossflow_sheath), intent(in) :: self
    real(dp), intent(in) :: height_m
    real(dp), intent(out) :: potential_v
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: p(:), slope(:)
    potential_v = 0
    call geometry(self, height_m, p, slope, status, message)
    if (status /= SHEATH_OK) return
    potential_v = dot_product(p, self%mode_voltage_v)
  end subroutine

  subroutine exterior_at(self, height_m, result, status, message)
    class(crossflow_sheath), intent(in) :: self
    real(dp), intent(in) :: height_m
    type(exterior_plane), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: p(:), slope(:), velocity(:), weight(:), edge(:), c(:), f(:)
    real(dp) :: diff, term
    integer :: i, j, n
    call geometry(self, height_m, p, slope, status, message)
    if (status /= SHEATH_OK) return
    if (.not. allocated(self%wind)) then
      status = SHEATH_INVALID_ARGUMENT
      message = 'The exterior distribution is available for the linear exterior only.'
      return
    end if
    result%potential_v = dot_product(p, self%mode_voltage_v)
    result%field_v_m = dot_product(slope, self%mode_voltage_v)
    n = size(self%layer%inward_speed_mps)
    velocity = [-self%layer%inward_speed_mps, self%outward_speed_mps]
    weight = [self%layer%speed_weights_mps, self%outward_weights_mps]
    edge = [self%layer%inward_vdf_s_m4, self%outward_vdf_s_m4]
    if (height_m == 0) then
      f = edge
    else if (all(p == 0)) then
      f = self%wind
    else
      ! Subtract P(v) times the known edge solution to remove the pole.
      allocate (c(size(edge)))
      c(:n) = 0
      c(n + 1:) = p
      f = self%wind + (edge - self%wind)*c
      do i = 1, size(velocity)
        term = 0
        do j = 1, size(p)
          if (i == n + j) then
            diff = slope(j)*(height_m/self%mode_reach_m(j))*self%reach_derivative(j)
          else
            diff = (p(j) - c(i))/(self%outward_speed_mps(j) - velocity(i))
          end if
          term = term + diff*self%mode_voltage_v(j)
        end do
        f(i) = f(i) + self%gradient(i)*term
      end do
    end if
    if (.not. all(ieee_is_finite(f)) .or. minval(f) < -1.e-11_dp*self%density/self%speed) then
      message = 'Projected linear response gives a negative or nonfinite distribution.'
      status = SHEATH_NO_PHYSICAL_SOLUTION
      return
    end if
    f = max(f, 0._dp)
    result%inward_vdf_s_m4 = f(:n)
    result%outward_vdf_s_m4 = f(n + 1:)
    result%mismatch_fraction = dot_product(weight, abs(f - self%wind))/(2*self%density)
  end subroutine
end module sheath_model_projected
