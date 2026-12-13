! SPDX-License-Identifier: MIT
!> Large ion Mach number limit of a collisionless connection with an inner
!! minimum. At constant ion density the Cauchy transform of the electron
!! VDF is transported along the same characteristics as f. Match both
!! parts of its boundary value on each incident orbit.
module sheath_model_valley
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, pi, eps0, qe, electron_mass
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE, &
      SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_reservoir, only: fixed_reservoir_input, validate_connection_wind
  use sheath_model_fixed_emission, only: fixed_emission
  use sheath_model_similarity, only: excludes_minimum
  use sheath_model_ions, only: ion_density_ratio
  use sheath_model_quadrature, only: gauss_legendre_unit, dawson
  use sheath_model_numerics, only: solve_guarded_linear_system
  implicit none
  private
  public :: inner_layer, high_mach_valley, estimate_high_mach_valley, similarity_drop_lower_bound
  ! Shared internally with the projected steady sheath.
  public :: valley_model, fit_valley, incident, panels

  !> Voltages relative to the unperturbed wind. Speeds are positive
  !! inward. The nodes and weights integrate over speed at the edge.
  !! ion_density_change is the largest |n_i/n_0 - 1| the steady ion
  !! law would give at these voltages, a check on assuming n_i constant.
  !! The minimum belongs to the inner layer, so it can be above
  !! the undisturbed wind. A minimum at height zero means a rising
  !! layer with no returning emission. The grid covers the wall to within 1.e-4
  !! of the edge-to-minimum voltage span. E is positive outward.
  type :: inner_layer
    real(dp) :: edge_potential_v, minimum_potential_v, wall_potential_v, minimum_height_m
    real(dp) :: escaping_flux_m2_s, ion_density_change
    real(dp), allocatable :: inward_speed_mps(:), speed_weights_mps(:), inward_vdf_s_m4(:)
    real(dp), allocatable :: z_m(:), potential_v(:), electric_field_v_m(:)
    real(dp), allocatable :: electron_density_m3(:), emitted_electron_density_m3(:)
  end type inner_layer

  !> Nonlinear incident-orbit constraint.
  !! similarity_minimum_excluded tests the additional hypothesis of a
  !! smooth constant-density exterior depending only on z/t. True rules
  !! out matching at an interior global minimum under these assumptions.
  !! False gives no conclusion. This test is numerical and specific to
  !! this candidate. It does not apply to finite Debye length.
  type, extends(inner_layer) :: high_mach_valley
    real(dp), allocatable :: wind_inward_speed_mps(:)
    logical :: similarity_minimum_excluded
  end type high_mach_valley

  type :: valley_model
    integer :: order
    logical :: linear_exterior
    real(dp), allocatable :: inner(:)
    real(dp) :: n0, v0, temp, drift, far_stress
    real(dp), allocatable :: fraction(:), mean(:), sigma(:), tail(:)
    type(fixed_emission) :: source
  end type valley_model

  type :: trial
    ! a = wall minus minimum, b^2/2 = edge minus minimum.
    real(dp) :: a, b, edge
    real(dp), allocatable :: u(:), w(:), initial(:), f(:), q(:), flux(:)
  end type trial

  integer, parameter :: intervals = 128
  real(dp), parameter :: inner(*) = [0.0_dp, 0.0001_dp, 0.003_dp, 0.04_dp, 0.2_dp, 0.6_dp, 1.0_dp]

contains

  !> Necessary edge-to-exterior drop in V. The potential depends only
  !! on z/t and the incident orbits lead directly to the initial wind.
  !! Both velocity axes are positive inward. Test two, three or four
  !! well-separated pairs using the separation, fraction or cross ratio.
  !! Hold the edge speeds fixed. Allow independent absolute errors in
  !! the corresponding wind speeds. A zero bound gives no exclusion.
  subroutine similarity_drop_lower_bound(inward_speed_mps, wind_inward_speed_mps, wind_speed_error_mps, &
      drop_v, status, message, electron_mass_kg)
    real(dp), intent(in) :: inward_speed_mps(:), wind_inward_speed_mps(:), wind_speed_error_mps
    real(dp), intent(out) :: drop_v
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: electron_mass_kg
    real(dp) :: me, err, target, du(3), r(4), lo, hi, x
    integer :: n, j
    drop_v = 0.0_dp
    status = SHEATH_INVALID_ARGUMENT
    me = electron_mass
    if (present(electron_mass_kg)) me = electron_mass_kg
    message = 'Require finite nonnegative wind speed error and positive electron mass.'
    if (.not. ieee_is_finite(wind_speed_error_mps) .or. .not. ieee_is_finite(me)) return
    if (wind_speed_error_mps < 0 .or. me <= 0) return
    message = 'Supply two to four increasing pairs of finite velocities with positive edge speeds.'
    n = size(inward_speed_mps)
    if (n < 2 .or. n > 4 .or. size(wind_inward_speed_mps) /= n) return
    associate (u => inward_speed_mps, w => wind_inward_speed_mps)
      if (.not. all(ieee_is_finite(u)) .or. .not. all(ieee_is_finite(w))) return
      if (u(1) <= 0 .or. any(u(2:) <= u(:n - 1)) .or. any(w(2:) <= w(:n - 1))) return
      status = SHEATH_OK
      message = ''
      err = wind_speed_error_mps + 16*epsilon(me)*max(u(n), abs(w(1)), abs(w(n)))
      target = comparison(w(2:) - w(:n - 1), err)
      du(:n - 1) = u(2:) - u(:n - 1)
      if (target <= comparison(du(:n - 1), 0.0_dp)) return
      ! For any lower voltage phi_b, r^2 = (z/t+u)^2 - 2e(phi-phi_b)/m.
      ! The comparison at the edge increases with the trial drop. Use
      ! the slowest kinetic energy as unit, rationalizing root differences.
      lo = 0.0_dp
      hi = 1.0_dp
      do j = 1, 52
        x = 0.5_dp*(lo + hi)
        r(:n) = u*sqrt(1 - x*(u(1)/u)**2)
        if (target > comparison(du(:n - 1)*((u(2:) + u(:n - 1))/(r(2:n) + r(:n - 1))), 0.0_dp)) then
          lo = x
        else
          hi = x
        end if
      end do
      drop_v = 0.5_dp*(me/qe)*u(1)*u(1)*lo
    end associate
  end subroutine similarity_drop_lower_bound

  pure real(dp) function comparison(d, error)
    !! The minimum cross ratio occurs for the shifts (+,-,+,-) times
    !! the uncertainty, leaving both denominators unchanged.
    real(dp), intent(in) :: d(:), error
    comparison = max(0.0_dp, d(1) - 2*error)
    if (size(d) >= 2) comparison = comparison/(d(1) + d(2))
    if (size(d) == 3) comparison = comparison*(max(0.0_dp, d(3) - 2*error)/(d(2) + d(3)))
  end function comparison

  !> Estimate a separated valley for a locally stationary Debye layer.
  !! Assumes normal or negligible B, a quasineutral exterior, and no
  !! returning exterior orbits on the incident side. Integrate Poisson
  !! on both sides of the minimum. This cannot establish existence of
  !! the exterior profile or its stability.
  subroutine estimate_high_mach_valley(input, result, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    type(high_mach_valley), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(valley_model) :: m
    call fit_valley(input, m, result, status, message)
  end subroutine estimate_high_mach_valley

  subroutine fit_valley(input, m, result, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    type(valley_model), intent(out) :: m
    class(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    class(inner_layer), allocatable :: coarse
    real(dp) :: cutoff, r(3), energy, pressure, ratio(3), field_unit
    integer :: j

    call validate_connection_wind(input, status, message)
    if (status /= SHEATH_OK) return
    m%n0 = input%ion_density_m3
    j = lbound(input%electrons, 1) + maxloc(input%electrons%density_m3, dim=1) - 1
    m%temp = input%electrons(j)%temperature_ev
    allocate (coarse, mold=result)
    select type (result)
    type is (inner_layer)
      m%linear_exterior = .true.
      ! Resolve the integrable logarithm at the change of origin.
      m%inner = [inner(:size(inner) - 1), .92_dp, .99_dp, .999_dp, .9999_dp, .99999_dp, .999999_dp, 1._dp]
    type is (high_mach_valley)
      m%linear_exterior = .false.
      m%inner = inner
    end select
    m%v0 = sqrt(qe*m%temp/input%electron_mass_kg)
    m%drift = input%ion_entry_speed_mps/m%v0
    m%fraction = input%electrons%density_m3/m%n0
    m%mean = input%electrons%drift_mps/m%v0
    m%sigma = sqrt(input%electrons%temperature_ev/m%temp)
    m%far_stress = dot_product(m%fraction, m%mean**2 + m%sigma**2)
    call m%source%initialize(input%emission, input%electron_mass_kg, m%n0*m%v0)
    status = SHEATH_INVALID_ARGUMENT
    message = 'A high Mach valley requires positive emission.'
    if (m%source%total <= 0) return
    cutoff = maxval(m%mean + 8.5_dp*m%sigma)
    m%tail = [0.0003_dp, 0.01_dp, 0.08_dp, 0.25_dp, 0.75_dp, 1.5_dp, 3.0_dp, 5.0_dp, 8.0_dp]
    do while (m%tail(size(m%tail)) < cutoff)
      m%tail = [m%tail, 1.5_dp*m%tail(size(m%tail))]
    end do
    call resolve_beams(m)
    m%order = 12
    call solve(m, coarse, status, message)
    if (status /= SHEATH_OK) return
    m%order = 16
    call solve(m, result, status, message)
    if (status /= SHEATH_OK) return
    r = [result%edge_potential_v, result%minimum_potential_v, result%wall_potential_v]
    field_unit = sqrt(m%temp*qe*m%n0/eps0)
    if (.not. (abs(coarse%edge_potential_v - r(1)) <= 1.e-5_dp + 5.e-4_dp*abs(r(1)) .and. &
        agree(coarse%potential_v, result%potential_v, 1.e-5_dp) .and. agree(coarse%z_m, result%z_m, 1.e-5_dp) .and. &
        agree(coarse%electric_field_v_m, result%electric_field_v_m, 5.e-4_dp*field_unit) .and. &
        agree(coarse%electron_density_m3, result%electron_density_m3, 5.e-4_dp*m%n0) .and. &
        agree(coarse%emitted_electron_density_m3, result%emitted_electron_density_m3, 5.e-4_dp*m%n0))) then
      status = SHEATH_NUMERICAL_FAILURE
      message = 'High Mach valley is sensitive to velocity quadrature.'
      return
    end if
    energy = input%ion_mass_kg*input%ion_entry_speed_mps**2/(2*qe)
    pressure = input%ion_temperature_ev*input%ion_pressure_factor
    do j = 1, 3
      ratio(j) = ion_density_ratio(r(j), energy, pressure)
    end do
    if (.not. all(ieee_is_finite(ratio))) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'Inner voltages block the assumed ion beam.'
      return
    end if
    result%ion_density_change = maxval(abs(ratio - 1))
    select type (result)
    type is (high_mach_valley)
      select type (coarse)
      type is (high_mach_valley)
        result%similarity_minimum_excluded = coarse%similarity_minimum_excluded .and. result%similarity_minimum_excluded
      end select
    end select
  end subroutine fit_valley

  pure logical function agree(coarse, fine, atol)
    real(dp), intent(in) :: coarse(:), fine(:), atol
    agree = size(coarse) == size(fine)
    if (agree) agree = all(abs(coarse - fine) <= atol + 5.e-4_dp*abs(fine))
  end function agree

  !> Refine near narrow components such as the strahl. Allow for the
  !! shift between the upstream and edge speeds. Check two quadrature
  !! orders separately, including when the subdivision limit is reached.
  subroutine resolve_beams(m)
    type(valley_model), intent(inout) :: m
    real(dp) :: low, high, refined(5*size(m%tail))
    integer :: i, j, k, n, parts
    n = 0
    low = 0
    do i = 1, size(m%tail)
      high = m%tail(i)
      parts = 1
      do j = 1, size(m%mean)
        associate (d => m%mean(j), sigma => m%sigma(j))
          if (d + 8.5_dp*sigma > low .and. d - 8.5_dp*sigma - 2 < high) &
              parts = max(parts, ceiling(min(5.0_dp, (high - low)/(3.5_dp*sigma))))
        end associate
      end do
      do k = 1, parts
        n = n + 1
        refined(n) = low + (high - low)*k/parts
      end do
      low = high
    end do
    m%tail = refined(:n)
  end subroutine resolve_beams

  !> Real and imaginary boundary values for the initial Gaussian mixture.
  subroutine incident(m, speed, f, df, re, dr)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: speed(:)
    real(dp), intent(out) :: f(:), df(:), re(:), dr(:)
    real(dp) :: y(size(speed)), g(size(speed)), r(size(speed))
    integer :: j
    f = 0
    df = 0
    re = 0
    dr = 0
    do j = 1, size(m%mean)
      associate (p => m%fraction(j), sigma => m%sigma(j))
        y = (speed - m%mean(j))/sigma
        g = p/(sigma*sqrt(2*pi))*exp(-0.5_dp*y*y)
        r = p/sigma*sqrt(2.0_dp)*dawson(y/sqrt(2.0_dp))
        f = f + g
        df = df - y*g/sigma
        re = re + r
        dr = dr + (p/sigma - y*r)/sigma
      end associate
    end do
  end subroutine incident

  subroutine panels(edges, order, u, w)
    real(dp), intent(in) :: edges(:)
    integer, intent(in) :: order
    real(dp), allocatable, intent(out) :: u(:), w(:)
    real(dp) :: x(order), wt(order), h
    integer :: i, k
    allocate (u((size(edges) - 1)*order), w((size(edges) - 1)*order))
    call gauss_legendre_unit(order, x, wt)
    do i = 1, size(edges) - 1
      k = (i - 1)*order
      h = edges(i + 1) - edges(i)
      u(k + 1:k + order) = edges(i) + h*x
      w(k + 1:k + order) = h*wt
    end do
  end subroutine panels

  !> PV integral f(t)/(t-u) over incident t, minus the mirror on [0,b].
  !! Subtract f(u), differentiate the Gauss panel interpolant at the pole,
  !! then integrate the subtracted constant analytically.
  subroutine principal_value(u, w, b, order, h)
    real(dp), intent(in) :: u(:), w(:), b
    integer, intent(in) :: order
    real(dp), intent(out) :: h(:, :)
    real(dp) :: x(order), wt(order), bary(order), last
    integer :: i, j, k, l
    call gauss_legendre_unit(order, x, wt)
    bary = sqrt(x*(1 - x)*wt)
    bary(2 :: 2) = -bary(2 :: 2)
    last = u(size(u)) + (1 - x(order))*w(size(w))/wt(order)
    do j = 1, size(u)
      l = 1 + mod(j - 1, order)
      do i = 1, size(u)
        h(i, j) = 0
        if (i /= j) then
          h(i, j) = w(j)
          if ((i - 1)/order == (j - 1)/order) then
            k = 1 + mod(i - 1, order)
            h(i, j) = h(i, j) - w(i)*bary(l)/bary(k)
          end if
          h(i, j) = h(i, j)/(u(j) - u(i))
        end if
        if (u(j) < b) h(i, j) = h(i, j) - w(j)/(u(i) + u(j))
      end do
    end do
    do i = 1, size(u)
      h(i, i) = h(i, i) + log((last - u(i))/(u(i) + b)) - sum(h(i, :))
    end do
  end subroutine principal_value

  !> Quadrature in the speed at the minimum. q and flux are independent
  !! of the incident mesh, with a panel boundary at each emitted bin edge.
  subroutine emitted(m, a, q, flux)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a
    real(dp), allocatable, intent(out) :: q(:), flux(:)
    real(dp), parameter :: cuts(*) = [0.006_dp, 0.02_dp, 0.06_dp, 0.15_dp, 0.33_dp, 0.72_dp, 1.5_dp, 3.0_dp]
    real(dp), allocatable :: energy(:), edges(:)
    integer :: i, j
    if (m%source%binned) then
      energy = m%source%edges/m%temp - a
      edges = [0.0_dp, sqrt(2*pack(energy, energy > 0))]
      ! Broad bins across the barrier can give a spurious near-zero root.
      ! Resolve q/hypot(q,b) also for small passing speeds and small b.
      do i = 1, size(cuts)
        j = count(edges < cuts(i))
        if (j == size(edges)) exit
        if (edges(j + 1) /= cuts(i)) edges = [edges(:j), cuts(i), edges(j + 1:)]
      end do
      call panels(edges, m%order/2, q, flux)
    else
      edges = [0.0_dp, 0.1_dp, 0.5_dp, 1.5_dp, 3.0_dp, 6.0_dp, 10.0_dp]*sqrt(m%source%temperature/m%temp)
      call panels(edges, m%order, q, flux)
    end if
    do j = 1, size(q)
      flux(j) = flux(j)*q(j)*m%temp*m%source%differential(m%temp*(a + 0.5_dp*q(j)**2))
    end do
  end subroutine emitted

  !> The PV invariant at each incoming speed, neutrality, zero current and
  !! vanishing field at the minimum. The last condition is a stress balance.
  subroutine evaluate(m, x, wall_minimum, s, r, jac)
    logical, intent(in) :: wall_minimum
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: x(:)
    type(trial), intent(out) :: s
    real(dp), intent(out) :: r(:)
    real(dp), intent(out), optional :: jac(:, :)
    real(dp), allocatable :: h(:, :), df(:), re(:), dr(:), v(:), density(:), current(:), stress(:), at_min(:)
    integer :: j, k, n

    n = size(x) - merge(1, 2, wall_minimum)
    s%a = 0
    if (.not. wall_minimum) s%a = exp(x(n + 1))
    s%b = exp(x(size(x)))
    allocate (h(n, n), s%f(n), df(n), re(n), dr(n))
    call panels([s%b*m%inner, s%b + m%tail], m%order, s%u, s%w)
    s%initial = s%u + x(:n)
    if (m%linear_exterior) then
      ! The incoming perturbation is tangent to the complex Cauchy
      ! transform of the wind. x(:n) is not a finite orbit shift.
      call incident(m, s%u, s%f, df, re, dr)
      s%f = s%f + df*x(:n)
      re = re + dr*x(:n)
    else
      call incident(m, s%initial, s%f, df, re, dr)
    end if
    call emitted(m, s%a, s%q, s%flux)
    associate (u => s%u, w => s%w, b => s%b, f => s%f)
      call principal_value(u, w, b, m%order, h)
      v = sqrt(s%q**2 + b*b)
      density = merge(2*w, w, u < b)
      current = merge(w*u, 0.0_dp, u > b)
      stress = density*u*u
      ! Reflected particles never reach the minimum. Limit the square
      ! root to the transmitted panels, even under vectorization.
      k = count(u <= b) + 1
      allocate (at_min(n))
      at_min(:k - 1) = 0.0_dp
      at_min(k:) = current(k:)*sqrt(u(k:)**2 - b*b)
      s%edge = dot_product(stress, f) + dot_product(s%flux, v) - m%far_stress
      r(:n) = matmul(h, f) + re
      do j = 1, size(v)
        r(:n) = r(:n) - (s%flux(j)/v(j))/(u + v(j))
      end do
      r(n + 1) = dot_product(density, f) + sum(s%flux/v) - 1
      r(n + 2) = dot_product(current, f) - m%drift - sum(s%flux)
      ! At a wall minimum a=0 replaces the zero-field stress constraint.
      if (.not. wall_minimum) r(n + 3) = (dot_product(stress - at_min, f) + dot_product(s%flux, v - s%q))/(b*b) - 0.5_dp
      if (present(jac)) then
        do j = 1, n
          jac(:n, j) = h(:, j)*df(j)
          jac(j, j) = jac(j, j) + dr(j)
        end do
        jac(n + 1, :n) = density*df
        jac(n + 2, :n) = current*df
        if (.not. wall_minimum) jac(n + 3, :n) = (stress - at_min)*df/(b*b)
      end if
    end associate
  end subroutine evaluate

  subroutine solve(m, result, status, message)
    type(valley_model), intent(in) :: m
    class(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(trial) :: s
    logical :: converged

    ! Retry a smaller incident speed shift if a narrow beam defeats
    ! the first iteration. Test admissibility only after convergence.
    call iterate(m, 0.3_dp, 0.25_dp, 0.4_dp, s, converged)
    if (.not. converged) call iterate(m, 0.1_dp, 0.4_dp, 0.5_dp, s, converged)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'No resolved high Mach inner valley from the incident characteristic equations.'
    if (m%linear_exterior .and. .not. converged) then
      message = 'No resolved rising layer or inner valley in the linear exterior model.'
      call iterate(m, 0.15_dp, 0.0_dp, 1.35_dp, s, converged)
      if (.not. converged) call iterate(m, 0.05_dp, 0.0_dp, 0.55_dp, s, converged)
    end if
    if (converged) call candidate(m, s, result, status, message)
  end subroutine solve

  subroutine iterate(m, shift, a, b, s, converged)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: shift, a, b
    type(trial), intent(out) :: s
    logical, intent(out) :: converged
    type(trial) :: test
    real(dp), allocatable :: x(:), r(:), rp(:), rm(:), jac(:, :), h(:), scale(:), step(:), u(:), w(:)
    integer :: j, n, iter, k
    logical :: ok, wall_minimum

    wall_minimum = a <= 0
    converged = .false.
    call panels([b*m%inner, b + m%tail], m%order, u, w)
    if (wall_minimum) then
      x = [shift/(u + 0.85_dp), log(b)]
    else
      x = [shift/(u + 0.85_dp), log(a), log(b)]
    end if
    n = size(x)
    allocate (r(n + 1), rp(n + 1), rm(n + 1), jac(n + 1, n), h(n), scale(n), step(n))
    do iter = 1, 24
      call evaluate(m, x, wall_minimum, s, r, jac)
      if (.not. all(ieee_is_finite(r))) return
      if (maxval(abs(r)) < 1.e-8_dp) then
        converged = .true.
        return
      end if
      ! Only barrier columns require numerical derivatives.
      do j = size(u) + 1, n
        h = 0
        h(j) = 1.e-5_dp
        call evaluate(m, x + h, wall_minimum, test, rp)
        call evaluate(m, x - h, wall_minimum, test, rm)
        jac(:, j) = (rp - rm)/2.e-5_dp
      end do
      do j = 1, n
        scale(j) = norm2(jac(:, j))
        if (.not. (scale(j) > 0)) return
        jac(:, j) = jac(:, j)/scale(j)
      end do
      ! One redundant continuum constraint. Minimize the discrete residual.
      call solve_guarded_linear_system(n, matmul(transpose(jac), jac), -matmul(transpose(jac), r), step, ok)
      if (.not. ok) return
      step = step/scale
      do k = 1, 16
        h = x + step
        if ((wall_minimum .or. (h(n - 1) > -10 .and. h(n - 1) < 3)) .and. h(n) > -6 .and. h(n) < 2) then
          call evaluate(m, h, wall_minimum, test, rp)
          if (norm2(rp) < norm2(r)) exit
        end if
        step = 0.5_dp*step
      end do
      if (k > 16) return
      x = h
    end do
  end subroutine iterate

  subroutine candidate(m, s, result, status, message)
    type(valley_model), intent(in) :: m
    type(trial), intent(in) :: s
    class(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer :: n
    logical :: ok
    real(dp) :: escaping, low

    n = size(s%u)
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'Negative incident electron distribution at the sheath edge.'
    if (any(s%f < 0)) return
    if (.not. m%linear_exterior) then
      message = 'The incident branch folds or contains returning orbits.'
      if (s%initial(1) <= 0 .or. any(s%initial(2:) <= s%initial(:n - 1))) return
    end if
    escaping = m%source%flux_above(s%a*m%temp)
    if (abs(escaping - sum(s%flux)) > 1.e-7_dp) then
      status = SHEATH_NUMERICAL_FAILURE
      message = 'Unresolved escape flux.'
      return
    end if
    message = 'The inner profile requires a positive Poisson first integral.'
    call inner_profile(m, s, result, ok)
    if (.not. ok) return

    low = s%edge - 0.5_dp*s%b**2
    result%edge_potential_v = s%edge*m%temp
    result%minimum_potential_v = low*m%temp
    result%wall_potential_v = (low + s%a)*m%temp
    result%minimum_height_m = result%z_m(merge(intervals + 1, 1, s%a > 0))
    result%escaping_flux_m2_s = escaping*m%n0*m%v0
    result%inward_speed_mps = s%u*m%v0
    result%speed_weights_mps = s%w*m%v0
    result%inward_vdf_s_m4 = s%f*(m%n0/m%v0)
    select type (result)
    type is (high_mach_valley)
      result%wind_inward_speed_mps = s%initial*m%v0
      result%similarity_minimum_excluded = excludes_minimum(m%fraction, m%mean, m%sigma, m%source, m%temp, &
          s%u, s%w, s%initial, s%f, s%q, s%flux, s%a, s%b)
    end select
    message = ''
    status = SHEATH_OK
  end subroutine candidate

  !> Integrate Poisson from the minimum on both sides. h is the speed
  !! gained since the minimum, y=h^2/2. Use h towards the wall, and
  !! h=b*tanh(x) on the other side to resolve both zeros of the field.
  subroutine inner_profile(m, s, result, ok)
    type(valley_model), intent(in) :: m
    type(trial), intent(in) :: s
    class(inner_layer), intent(inout) :: result
    logical, intent(out) :: ok
    integer, parameter :: n = 2*intervals
    real(dp) :: h(-n:n), y(-n:n), c(0:n), sw(-n:n), ph(-n:n), root(-n:n), field(-n:n), dz(0:n), z(0:n)
    real(dp) :: xmax, top, step, cut, t, span, rise, returned, pressure, drop, length
    real(dp) :: x(32), wt(32), node(m%order), w(m%order), bary(m%order), sx(m%order), ws(m%order)
    real(dp), allocatable :: speed(:), current(:)
    integer :: i, j, k, r, first, last
    ok = .false.
    first = merge(-n, 0, s%a > 0)
    last = (n - first)/2
    xmax = acosh(100.0_dp)
    top = sqrt(2*s%a)
    length = sqrt(eps0*m%temp/(qe*m%n0))
    k = count(s%u < s%b) + 1
    speed = sqrt(s%u(k:)**2 - s%b**2)
    current = s%u(k:)*s%w(k:)*s%f(k:)
    call gauss_legendre_unit(size(x), x, wt)
    call gauss_legendre_unit(m%order, node, w)
    bary = [((-1.0_dp)**(j - 1)*sqrt(w(j)*node(j)*(1 - node(j))), j=1, m%order)]
    r = merge(m%order/2, m%order, m%source%binned)
    call gauss_legendre_unit(r, sx(:r), ws(:r))
    do i = first, n
      t = real(i, dp)/n
      if (i < 0) then
        h(i) = -top*t
      else
        if (first == 0) t = t*t
        h(i) = s%b*tanh(xmax*t)
        c(i) = s%b/cosh(xmax*t)
        dz(i) = xmax*s%b/cosh(xmax*t)**2
      end if
      y(i) = 0.5_dp*h(i)**2
      call passing(h(i), speed, current, sw(i), rise)
      span = sqrt(m%tail(1)*(2*s%b + m%tail(1)))
      j = k + m%order - 1
      call correct_threshold(h(i), speed(:m%order), s%w(k:j)*s%u(k:j), span, s%f(k), sw(i), rise)
      call passing(h(i), s%q, s%flux, ph(i), step)
      if (size(s%q) > 0) then
        span = s%q(1)/sx(1)
        call correct_threshold(h(i), s%q(:r), span*ws(:r)*s%q(:r), span, &
            s%flux(1)/(span*ws(1)*s%q(1)), ph(i), step)
      end if
      rise = rise + step - 1
      if (i < 0) then
        cut = max(0.0_dp, s%a - y(i))
        if (m%source%binned) then
          call returning(m, h(i), cut, s%a, sx(:r), ws(:r), returned, pressure)
        else
          call returning(m, h(i), cut, s%a, x, wt, returned, pressure)
        end if
        ph(i) = ph(i) + returned
        rise = rise + pressure/y(i)
      else
        call reflected(s, m%inner, c(i), x, wt, node, bary, returned, pressure)
        if (returned < 0) return
        sw(i) = sw(i) + returned
        if (first == 0) then
          ! The wall field can be nonzero. Use x = xmax*(i/n)^2
          ! and integrate the stress difference from the neutral edge.
          rise = edge_action(s, k - 1, c(i), pressure)
          if (.not. (rise > 0 .and. sw(i) >= 0 .and. ph(i) >= 0)) return
          field(i) = -0.5_dp*c(i)**2*sqrt(2*rise)
          dz(i) = 2*xmax*real(i, dp)/n*tanh(xmax*t)*sqrt(2/rise)
          cycle
        else if (h(i) >= 0.5_dp*s%b) then
          ! Near the edge subtract the neutral state before integration.
          drop = 0.5_dp*c(i)**2
          rise = edge_action(s, k - 1, c(i), pressure)*drop**2/y(i)
        else if (i > 0) then
          rise = rise + pressure/y(i)
        end if
      end if
      if (.not. (rise > 0 .and. sw(i) >= 0 .and. ph(i) >= 0)) return
      root(i) = sqrt(rise)
      field(i) = merge(1.0_dp, -1.0_dp, i < 0)*h(i)*root(i)
    end do
    ! On each side the integrand is smooth through h=0. Integrate
    ! outwards from there, then measure all heights from the wall.
    if (first == 0) then
      z(:last) = distance(dz)
    else
      z(intervals:0:-1) = distance(top/root(0:-n:-1))
      z(:intervals) = z(0) - z(:intervals)
      z(intervals:) = z(intervals) + distance(dz(0:n)/root(0:n))
    end if
    if (.not. all(z(1:last) > z(:last - 1))) return
    result%z_m = z(:last)*length
    result%potential_v = (s%edge - 0.5_dp*s%b**2 + y(first:n:2))*m%temp
    result%electric_field_v_m = field(first:n:2)*(m%temp/length)
    result%electron_density_m3 = (sw(first:n:2) + ph(first:n:2))*m%n0
    result%emitted_electron_density_m3 = ph(first:n:2)*m%n0
    ok = .true.
  end subroutine inner_profile

  pure function distance(integrand) result(z)
    real(dp), intent(in) :: integrand(0:2*intervals)
    real(dp) :: z(0:intervals)
    integer :: i
    z(0) = 0
    do i = 1, intervals
      z(i) = z(i - 1) + (integrand(2*i - 2) + 4*integrand(2*i - 1) + integrand(2*i))/(6*intervals)
    end do
  end function distance

  !> Each passing flux contributes dJ/v_local to density and
  !! 2*dJ/(v_local+v_min) to the pressure rise divided by y.
  subroutine passing(h, v, flux, density, action)
    real(dp), intent(in) :: h, v(:), flux(:)
    real(dp), intent(out) :: density, action
    real(dp) :: local
    integer :: j
    action = 0
    density = 0
    do j = 1, size(v)
      local = sqrt(h*h + v(j)**2)
      density = density + flux(j)/local
      action = action + 2*flux(j)/(v(j) + local)
    end do
  end subroutine passing

  !> Integrate the constant part of the first panel analytically to
  !! control the square-root singularity at the threshold.
  subroutine correct_threshold(h, v, weights, span, value, density, action)
    real(dp), intent(in) :: h, v(:), weights(:), span, value
    real(dp), intent(inout) :: density, action
    real(dp) :: high, number, press
    call passing(h, v, weights, number, press)
    high = sqrt(h*h + span*span)
    density = density + value*(high - h - number)
    action = action + value*((2.0_dp/3)*(high - h + span**2/(high + span)) - press)
  end subroutine correct_threshold

  !> Wall electrons which turn before the minimum. Split the local
  !! velocity integral at every boundary in the source spectrum.
  subroutine returning(m, h, cut, a, x, w, density, pressure)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: h, cut, a, x(:), w(:)
    real(dp), intent(out) :: density, pressure
    real(dp) :: left, right, p, part, edge
    integer :: i, j, n
    density = 0
    pressure = 0
    n = 0
    if (m%source%binned) n = size(m%source%edges)
    left = 0
    do i = 1, n + 1
      if (.not. m%source%binned) then
        right = min(h, 12*sqrt(m%source%temperature/m%temp))
      else if (i > n) then
        right = h
      else
        edge = m%source%edges(i)/m%temp
        if (edge <= cut .or. edge >= a) cycle
        right = sqrt(2*(edge - cut))
      end if
      do j = 1, size(x)
        p = left + (right - left)*x(j)
        part = 2*(right - left)*w(j)*m%temp*m%source%differential(m%temp*(cut + 0.5_dp*p*p))
        density = density + part
        pressure = pressure + part*p*p
      end do
      left = right
    end do
  end subroutine returning

  !> For reflected wind electrons, integrate in local speed p to avoid
  !! a singular Jacobian. Interpolate at u=sqrt(c^2+p^2) on the original
  !! Gauss panels, reproducing their neutral moments as c approaches zero.
  subroutine reflected(s, breaks, c, x, w, node, bary, density, pressure)
    type(trial), intent(in) :: s
    real(dp), intent(in) :: breaks(:), c, x(:), w(:), node(:), bary(:)
    real(dp), intent(out) :: density, pressure
    real(dp) :: lo, hi, left, width, p, d(size(node)), part, f
    integer :: i, j, k, r
    density = 0
    pressure = 0
    r = size(node)
    do i = 1, size(breaks) - 1
      lo = breaks(i)*s%b
      hi = breaks(i + 1)*s%b
      if (c >= hi) cycle
      left = sqrt(max(lo*lo - c*c, 0.0_dp))
      width = sqrt(hi*hi - c*c) - left
      do j = 1, size(x)
        p = left + width*x(j)
        d = (sqrt(p*p + c*c) - lo)/(hi - lo) - node
        k = minloc(abs(d), dim=1)
        if (abs(d(k)) < 1.e-14_dp) then
          f = s%f((i - 1)*r + k)
        else
          d = bary/d
          f = dot_product(d, s%f((i - 1)*r + 1:i*r))/sum(d)
        end if
        if (f < -1.e-12_dp) then
          density = -1
          return
        end if
        part = 2*width*w(j)*max(f, 0.0_dp)
        density = density + part
        pressure = pressure + part*p*p
      end do
    end do
  end subroutine reflected

  !> First integral divided by the square of the drop from the edge.
  !! Subtract constant and linear pressure terms before quadrature.
  real(dp) function edge_action(s, n, c, reflected_pressure) result(value)
    type(trial), intent(in) :: s
    integer, intent(in) :: n
    real(dp), intent(in) :: c, reflected_pressure
    real(dp) :: y, v
    integer :: j
    y = 0.5_dp*c*c
    value = (reflected_pressure - dot_product(2*s%w(:n)*s%f(:n), s%u(:n)**2 - y))/y**2
    do j = n + 1, size(s%u)
      v = s%u(j)
      value = value - 2*s%w(j)*s%f(j)/(v + sqrt(v*v - c*c))**2
    end do
    do j = 1, size(s%q)
      v = sqrt(s%b**2 + s%q(j)**2)
      value = value - 2*s%flux(j)/v/(v + sqrt(v*v - c*c))**2
    end do
  end function edge_action

end module sheath_model_valley
