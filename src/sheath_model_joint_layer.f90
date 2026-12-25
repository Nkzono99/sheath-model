! SPDX-License-Identifier: MIT
!> Floating layer solved together with the exterior above it. The exterior potential depends only on height over
!! elapsed time (sheath_model_steady_exterior), and every electron is followed along its orbit to the wind, or to
!! the wall, which emits and reflects. No closure of the edge distribution is needed, so that electrons the
!! exterior returns and electrons the wall reflects may come back any number of times.
!!
!! Unknown are the steps of the exterior potential between its knots, a = wall minus minimum and the speed b of an
!! electron that climbs from the minimum to the edge. Three layers share the equations: a valley (A: a, b > 0), a
!! layer rising from the wall (C: a = 0) and one falling to the edge (B: b = 0).
module sheath_model_joint_layer
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, qe, eps0
  use sheath_model_ions, only: polytropic_ion_action, polytropic_ion_density_ratio
  use sheath_model_quadrature, only: gauss_legendre_unit
  use sheath_model_steady_exterior, only: similarity, similarity_setup, similarity_moments, population, critical, &
      emission_cuts, side, insert_cuts, solve_positive
  use sheath_model_valley, only: valley_model, inner_layer, panels, emitted_vdf
  implicit none
  private
  public :: joint_state, joint_fit, joint_profile, joint_potential, joint_knots, with_low, last_low
  ! The equations, for tests.
  public :: joint_moments, joint_grids, evaluate

  !> A solution or a trial. drop are the potential steps between the knots, counted downwards up to the knot low and
  !! upwards above it. low is zero where the exterior rises from the edge and last_low where it falls from there.
  !! Below the height free the steps are positive; above it the potential may turn. The edge distribution is on the nodes u (inward) and q
  !! (outward); limit is the speed below which the incident electrons come back from the exterior.
  type :: joint_state
    integer :: low = 0
    real(dp) :: a = 0, b = 0, limit = 0
    real(dp), allocatable :: drop(:)
    real(dp), allocatable :: u(:), wu(:), incoming(:), q(:), wq(:), outgoing(:), u_edges(:), q_edges(:)
    ! Residuals: of the density and of the pressure [T_e] at the knots, of the wall current [n0 v0] and of the
    ! field at the minimum.
    real(dp) :: density_error = huge(1.0_dp), pressure_error = huge(1.0_dp), current_error = huge(1.0_dp)
    real(dp) :: valley_error = 0, response = 0, cost = huge(1.0_dp)
    integer :: iterations = 0
  end type joint_state

  real(dp), parameter :: joint_knots(*) = [0.0_dp, 0.01_dp, 0.02_dp, 0.035_dp, 0.05_dp, 0.075_dp, 0.1_dp, &
      0.13_dp, 0.16_dp, 0.2_dp, 0.25_dp, 0.3_dp, 0.36_dp, 0.43_dp, 0.5_dp, 0.6_dp, 0.7_dp, 0.8_dp, 0.9_dp, 1.0_dp, &
      1.15_dp, 1.3_dp, 1.5_dp, 1.75_dp, 2.0_dp, 2.25_dp, 2.5_dp, 2.75_dp, 3.0_dp, 3.25_dp, 3.5_dp, 4.0_dp, 4.5_dp, &
      5.5_dp, 6.5_dp]
  integer, parameter :: order = 12
  ! Height over elapsed time above which a step may have either sign, and the knot there.
  real(dp), parameter :: free = 0.1_dp
  integer, parameter :: last_low = count(joint_knots <= free) - 1
  ! Weight of the pressure balance against the density at the knots above the edge.
  real(dp), parameter :: weight = 0.03_dp
  ! Weight of the response of the density at the edge.
  real(dp), parameter :: response = 0.1_dp
  ! Weight of the change of slope between neighbouring cells. The density barely responds to a potential that
  ! alternates from knot to knot; without this term the fit can end at a staircase. A fit goes through the
  ! weights in turn, and lets an exterior that rises from the edge turn from the second on.
  real(dp), parameter :: smoothing(*) = [3.e-2_dp, 3.e-3_dp, 3.e-4_dp]

contains

  !> Potential at the knots 0..n from the steps.
  pure function joint_potential(e) result(phi)
    type(joint_state), intent(in) :: e
    real(dp) :: phi(0:size(e%drop))
    integer :: k, n
    n = size(e%drop)
    phi(n) = 0
    do k = n, 1, -1
      phi(k - 1) = phi(k) + merge(e%drop(k), -e%drop(k), k <= e%low)
    end do
  end function joint_potential

  !> Grids for the trial e.
  subroutine grids(m, e, phi, s)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(in) :: e
    real(dp), intent(in) :: phi(0:)
    type(similarity), intent(out) :: s
    type(inner_layer) :: layer
    layer%edge_potential_v = phi(0)*m%temp
    layer%minimum_potential_v = layer%edge_potential_v - 0.5_dp*e%b**2*m%temp
    layer%wall_potential_v = layer%minimum_potential_v + e%a*m%temp
    call similarity_setup(m, layer, joint_knots, minloc(phi, dim=1) - 1, s)
    s%a = e%a
    s%b = e%b
  end subroutine grids

  function joint_grids(m, e, phi) result(s)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(in) :: e
    real(dp), intent(in) :: phi(0:)
    type(similarity) :: s
    call grids(m, e, phi, s)
  end function

  !> Edge distribution of the trial e, and its residuals: density - 1, phi - (P - P_far), wall current and field
  !! energy at the minimum over b**2 (zero without a valley), and the response of the density to the potential at
  !! the edge where the exterior falls from there.
  !!
  !! Quasi-neutrality alone leaves a falling exterior undetermined: a uniform region of any width may lie between
  !! the edge and the fall. Next to the edge the electrons are steady, so that a potential that varies there leaves
  !! the density unchanged only if int (F(v) - F(0))/v**2 dv = 0. Where the uniform region has a width this
  !! integral is negative, and so is the first integral of Poisson's equation in the layer (joint_first_integral):
  !! no potential of the layer leads to that edge.
  subroutine joint_moments(m, e, s, phi, rows, ok)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(inout) :: e
    type(similarity), intent(in) :: s
    real(dp), intent(in) :: phi(0:)
    real(dp), intent(out) :: rows(5)
    logical, intent(out) :: ok
    integer, parameter :: images = 4
    real(dp) :: g(s%n), down(0:s%n), ddown(0:s%n, s%n), cut(0:s%n, 2), dcut(0:s%n, s%n, 2), image(2, images)
    real(dp) :: breaks(2), none(0, 2), pressure, at_minimum, action, rest, end_in, end_out
    real(dp), allocatable :: edges(:), dedges(:, :)
    integer :: hi, j, nb
    logical :: ion_ok

    ok = .false.
    rows = 0
    g = (phi(1:s%n) - phi(0:s%n - 1))/(s%xi(1:s%n) - s%xi(0:s%n - 1))
    e%limit = 0
    image = 0
    if (s%low > 0) then
      hi = s%low
      do while (hi < s%n)
        if (phi(hi + 1) > phi(hi)) exit
        hi = hi + 1
      end do
      call critical(s, g, hi, 0, tiny(1.0_dp), down, ddown)
      if (down(0) > 1.e-11_dp) then
        e%limit = down(0)
        image(1, 1) = e%limit
        do j = 1, images
          if (image(1, j) <= 0) exit
          call emission_cuts(s, g, image(1, j), cut, dcut)
          image(2, j) = cut(0, 2)
          if (j < images) image(1, j + 1) = cut(0, 2)
        end do
      end if
    end if
    nb = 0
    if (e%b > 1.e-11_dp) then
      nb = 1
      breaks(1) = e%b
    end if
    if (e%limit > 0) then
      nb = nb + 1
      breaks(nb) = e%limit
      if (nb == 2) breaks = [minval(breaks), maxval(breaks)]
    end if
    call side(breaks(:nb), none(:, :nb), s%tail_in, edges, dedges)
    do j = images, 1, -1
      call insert_cuts(edges, dedges, image(2, j:j), none(:, 1:1))
    end do
    end_in = edges(size(edges))
    e%u_edges = edges
    call panels(edges, order, e%u, e%wu)
    call side(breaks(:nb), none(:, :nb), s%tail_out, edges, dedges)
    do j = 1, size(s%launch)
      call insert_cuts(edges, dedges, s%launch(j:j), none(:, 1:1))
    end do
    do j = images, 1, -1
      call insert_cuts(edges, dedges, image(1, j:j), none(:, 1:1))
    end do
    end_out = edges(size(edges))
    e%q_edges = edges
    call panels(edges, order, e%q, e%wq)
    if (allocated(e%incoming)) deallocate (e%incoming, e%outgoing)
    allocate (e%incoming(size(e%u)), e%outgoing(size(e%q)))
    do j = 1, size(e%u)
      call population(s, g, e%u(j), 0, e%incoming(j), ok)
      if (.not. ok) return
    end do
    do j = 1, size(e%q)
      call population(s, g, -e%q(j), 0, e%outgoing(j), ok)
      if (.not. ok) return
    end do
    associate (fi => e%wu*e%incoming, fo => e%wq*e%outgoing, u => e%u, q => e%q, b => e%b)
      pressure = dot_product(fi, u*u) + dot_product(fo, q*q)
      rows(1) = sum(fi) + sum(fo) - 1
      rows(2) = phi(0) - (pressure - m%far_stress)
      rows(3) = dot_product(fi, u) - dot_product(fo, q) - m%drift
      if (e%a > 0 .and. b > 0) then
        at_minimum = dot_product(fi*u, sqrt(max(0.0_dp, u*u - b*b))) + dot_product(fo*q, sqrt(max(0.0_dp, q*q - b*b)))
        call polytropic_ion_action(0.5_dp*b*b, m%ion_response, m%ion_tau, m%ion_gamma, action, ion_ok)
        ok = ion_ok
        if (.not. ok) return
        rows(4) = (pressure - at_minimum - action - m%edge_energy)/(b*b)
      end if
      rest = e%incoming(1)
      e%response = dot_product(e%wu, (e%incoming - rest)/u**2) + dot_product(e%wq, (e%outgoing - rest)/q**2) &
          - rest*(1/end_in + 1/end_out)
      if (e%low > 0 .and. .not. b > 0) rows(5) = e%response
    end associate
    ok = all(ieee_is_finite(rows))
  end subroutine joint_moments

  !> Least-squares fit of the trial e (projected Levenberg-Marquardt). branch says which of a and b are unknown.
  subroutine joint_fit(m, branch, e, ok, verbose, limit)
    type(valley_model), intent(in) :: m
    character(1), intent(in) :: branch
    type(joint_state), intent(inout) :: e
    logical, intent(out) :: ok
    logical, intent(in), optional :: verbose
    integer, intent(in), optional :: limit
    logical :: talk
    integer :: k, total, most
    talk = .false.
    if (present(verbose)) talk = verbose
    most = 60
    if (present(limit)) most = limit
    total = 0
    do k = 1, size(smoothing)
      call relax(m, branch, e, ok, talk, most, smoothing(k))
      total = total + e%iterations
      if (.not. ok) exit
    end do
    e%iterations = total
  end subroutine joint_fit

  !> The potential of e with its first steps counted for an exterior that falls from the edge (low = last_low) or
  !! rises from it (0). The steps below the height free that this makes negative start from zero.
  function with_low(e, low) result(t)
    type(joint_state), intent(in) :: e
    integer, intent(in) :: low
    type(joint_state) :: t
    integer :: k
    t = e
    t%low = low
    do k = min(low, e%low) + 1, max(low, e%low)
      t%drop(k) = -e%drop(k)
      if (joint_knots(k) < free) t%drop(k) = max(t%drop(k), 1.e-5_dp)
    end do
  end function with_low

  subroutine relax(m, branch, e, ok, talk, most, smooth)
    type(valley_model), intent(in) :: m
    character(1), intent(in) :: branch
    type(joint_state), intent(inout) :: e
    logical, intent(out) :: ok
    logical, intent(in) :: talk
    integer, intent(in) :: most
    real(dp), intent(in) :: smooth
    real(dp), parameter :: small = 1.e-8_dp
    type(joint_state) :: test
    integer :: n, nx, nr, iter, k, j, nf
    real(dp), allocatable :: x(:), xt(:), r(:), rt(:), jac(:, :), normal(:, :), damped(:, :), gradient(:), step(:)
    integer, allocatable :: moving(:)
    real(dp) :: damping, cost, new, change
    real(dp) :: full(size(e%drop) + 2)
    logical, dimension(size(e%drop) + 2) :: usable, held, low_side, signed

    n = size(e%drop)
    nx = n + 2
    nr = 3*n + 2
    if (branch == 'B') e%b = 0
    if (branch == 'C') e%a = 0
    signed = .false.
    signed(:n) = joint_knots(:n) >= free .and. (e%low > 0 .or. smooth < smoothing(1) .or. any(e%drop < 0))
    where (.not. signed(:n)) e%drop = max(e%drop, 1.e-7_dp)
    usable = .true.
    usable(n + 1) = branch == 'A' .or. branch == 'B'
    usable(n + 2) = branch == 'A' .or. branch == 'C' .or. branch == 'G'
    allocate (r(nr), rt(nr), jac(nr, nx), gradient(nx))
    x = [e%drop, e%a, e%b]
    call evaluate(m, e, smooth, r, ok, jac, usable)
    if (.not. ok) return
    cost = dot_product(r, r)
    damping = 1.e-3_dp
    ok = .false.
    do iter = 1, most
      e%iterations = iter
      gradient = matmul(transpose(jac), r)
      normal = matmul(transpose(jac), jac)
      do k = 1, 30
        ! The response to a step is not smooth where its cell becomes flat: a step approaches that limit by no more
        ! than nine tenths in one iteration. The others are solved again beside those that are held there.
        held = .not. usable
        full = 0
        do
          moving = pack([(j, j=1, nx)],.not. held)
          nf = size(moving)
          if (nf == 0) exit
          damped = normal(moving, moving)
          do j = 1, nf
            damped(j, j) = damped(j, j)*(1 + damping) + 1.e-300_dp
          end do
          if (allocated(step)) deallocate (step)
          allocate (step(nf))
          call solve_positive(damped, -gradient(moving) - matmul(normal(moving, :), merge(full, 0.0_dp, held)), step, ok)
          if (.not. ok) exit
          full(moving) = step
          low_side = .not. held .and. .not. signed .and. x + full < 0.1_dp*x
          if (.not. any(low_side)) exit
          where (low_side) full = -0.9_dp*x
          held = held .or. low_side
        end do
        if (ok) then
          xt = x + full
          ! The barriers move by no more than half of themselves and a quarter.
          do j = n + 1, n + 2
            if (usable(j)) xt(j) = min(xt(j), 1.5_dp*x(j) + 0.25_dp)
          end do
          test = e
          test%drop = xt(:n)
          test%a = xt(n + 1)
          test%b = xt(n + 2)
          call evaluate(m, test, smooth, rt, ok)
          if (ok) then
            new = dot_product(rt, rt)
            change = maxval(abs(xt - x))
            if (new < cost) exit
            if (change < small) then
              e%cost = cost
              ok = .true.
              return
            end if
          end if
        end if
        damping = 8*damping
      end do
      if (k > 30) then
        ok = .false.
        return
      end if
      x = xt
      test%iterations = iter
      e = test
      r = rt
      damping = max(damping/6, 1.e-9_dp)
      if (talk) print '(a,i3,a,es10.3,a,es9.2,a,es9.2,a,3f10.5,a,i3)', '   it ', iter, ' cost ', new, ' change ', change, &
          ' damping ', damping, ' edge, a, b ', edge_of(e), e%a, e%b, ' low ', e%low
      if (change < small .or. cost - new < merge(1.e-4_dp, 1.e-2_dp, smooth <= minval(smoothing))*cost) then
        e%cost = new
        ok = .true.
        return
      end if
      cost = new
      call evaluate(m, e, smooth, r, ok, jac, usable)
      if (.not. ok) return
      ok = .false.
    end do
  end subroutine relax

  pure real(dp) function edge_of(e)
    type(joint_state), intent(in) :: e
    real(dp) :: phi(0:size(e%drop))
    phi = joint_potential(e)
    edge_of = phi(0)
  end function edge_of

  !> Residuals of a trial and their derivatives with respect to the steps, a and b: the density and the weighted
  !! pressure at the knots 1..n-1, then the four rows of the edge.
  subroutine evaluate(m, e, smooth, r, ok, jac, usable)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(inout) :: e
    real(dp), intent(in) :: smooth
    real(dp), intent(out) :: r(:)
    logical, intent(out) :: ok
    real(dp), intent(out), optional :: jac(:, :)
    logical, intent(in), optional :: usable(:)
    type(similarity) :: s
    type(joint_state) :: near
    real(dp) :: phi(0:size(e%drop)), density(0:size(e%drop)), flux(0:size(e%drop)), stress(0:size(e%drop))
    real(dp) :: dd(0:size(e%drop), size(e%drop) - 1), ds(0:size(e%drop), size(e%drop) - 1)
    real(dp) :: density_slope(0:size(e%drop), size(e%drop)), stress_slope(0:size(e%drop), size(e%drop))
    real(dp) :: rows(5), other(5), sense, h
    real(dp) :: shifted(size(r))
    integer :: n, k

    n = size(e%drop)
    phi = joint_potential(e)
    call grids(m, e, phi, s)
    if (present(jac)) then
      call similarity_moments(s, phi, 1, n - 1, density, flux, stress, ok, dd, ds, density_slope=density_slope, &
          stress_slope=stress_slope)
    else
      call similarity_moments(s, phi, 1, n - 1, density, flux, stress, ok)
    end if
    if (.not. ok) return
    call joint_moments(m, e, s, phi, rows, ok)
    if (.not. ok) return
    r(:n - 1) = density(1:n - 1) - 1
    r(n:2*n - 2) = weight*(phi(1:n - 1) - (stress(1:n - 1) - m%far_stress))
    r(2*n - 1:2*n + 3) = rows*[1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp, response]
    r(2*n + 4:) = smooth*((phi(2:n) - phi(1:n - 1))/(joint_knots(3:) - joint_knots(2:n)) &
        - (phi(1:n - 1) - phi(0:n - 2))/(joint_knots(2:n) - joint_knots(:n - 1)))
    e%density_error = maxval(abs(r(:n - 1)))
    e%density_error = max(e%density_error, abs(rows(1)))
    e%pressure_error = max(maxval(abs(r(n:2*n - 2)))/weight, abs(rows(2)))
    e%current_error = abs(rows(3))
    e%valley_error = abs(rows(4))
    ok = all(ieee_is_finite(r))
    if (.not. ok .or. .not. present(jac)) return
    jac = 0
    h = 1.e-6_dp
    do k = 1, n
      ! A step of cell k moves its slope and every potential below it.
      sense = merge(1.0_dp, -1.0_dp, k <= e%low)
      associate (width => joint_knots(k + 1) - joint_knots(k))
        jac(:n - 1, k) = -sense*density_slope(1:n - 1, k)/width
        jac(n:2*n - 2, k) = weight*sense*stress_slope(1:n - 1, k)/width
      end associate
      jac(n:n + k - 2, k) = jac(n:n + k - 2, k) + weight*sense
      associate (width => joint_knots(k + 1) - joint_knots(k))
        if (k > 1) jac(2*n + 2 + k, k) = -smooth*sense/width
        if (k < n) jac(2*n + 3 + k, k) = smooth*sense/width
      end associate
      near = e
      near%drop(k) = e%drop(k) + h
      phi = joint_potential(near)
      call joint_moments(m, near, s, phi, other, ok)
      if (.not. ok) return
      jac(2*n - 1:2*n + 3, k) = (other - rows)*[1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp, response]/h
    end do
    do k = n + 1, n + 2
      if (.not. usable(k)) cycle
      near = e
      if (k == n + 1) near%a = e%a + h
      if (k == n + 2) near%b = e%b + h
      call evaluate(m, near, smooth, shifted, ok)
      if (.not. ok) return
      jac(:, k) = (shifted - r)/h
    end do
    ok = all(ieee_is_finite(jac))
  end subroutine evaluate

  !> Potential, field and densities of the layer from the wall to the edge, by integrating Poisson's equation with the
  !! electrons of the edge distribution and the wall. ok is false where the square of the field would be negative:
  !! the edge distribution then belongs to no layer. least is the smallest value of that square between the edge and
  !! the minimum (or the wall), and between the minimum and the wall, over the potential difference from there.
  !! Above a valley c is the speed lost since the edge, below it h the speed gained since the minimum. The edge is
  !! approached exponentially or slower: the profile ends where a hundredth of b (a thousandth of a) is left, or before
  !! where the square of the field is below the residual of the density.
  subroutine joint_profile(m, e, result, least, ok)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(in) :: e
    type(inner_layer), intent(out) :: result
    real(dp), intent(out) :: least(2)
    logical, intent(out) :: ok
    integer, parameter :: n = 128, sub = 4
    real(dp) :: h(0:n), c(0:n), low(0:n), high(0:n), square(0:n), electrons(0:n), emission(0:n), root(0:n), z(0:n)
    real(dp) :: x(sub), w(sub), node(order), wn(order), bary(order), x32(32), w32(32)
    real(dp) :: phi(0:size(e%drop)), length, field, top, total, wall, residual
    real(dp), allocatable :: height(:), potential(:), e_field(:), density(:), emitted(:)
    integer :: i, j, last
    logical :: wall_side

    wall_side = .false.
    residual = max(e%density_error, 1.e-6_dp)
    call gauss_legendre_unit(sub, x, w)
    call gauss_legendre_unit(32, x32, w32)
    call gauss_legendre_unit(order, node, wn)
    bary = [((-1.0_dp)**(j - 1)*sqrt(wn(j)*node(j)*(1 - node(j))), j=1, order)]
    phi = joint_potential(e)
    length = sqrt(eps0*m%temp/(qe*m%n0))
    field = m%temp/length
    least = huge(1.0_dp)
    ok = .false.
    allocate (height(0), potential(0), e_field(0), density(0), emitted(0))
    if (e%b > 0) then
      ! From the minimum (0) to the edge (n): h = b*tanh, c = b/cosh.
      do i = 0, n
        h(i) = e%b*tanh(acosh(100.0_dp)*real(i, dp)/n)
        c(i) = e%b/cosh(acosh(100.0_dp)*real(i, dp)/n)
      end do
      ! The square of the field over two from either end; they agree to the residual of the valley.
      low(0) = 0
      do i = 1, n
        total = 0
        do j = 1, sub
          top = h(i - 1) + (h(i) - h(i - 1))*x(j)
          total = total + (h(i) - h(i - 1))*w(j)*top*charge(-0.5_dp*(e%b**2 - top**2))
        end do
        low(i) = low(i - 1) + total
      end do
      high(n) = m%edge_energy + drop_integral(0.0_dp, c(n))
      do i = n - 1, 0, -1
        high(i) = high(i + 1) + drop_integral(c(i + 1), c(i))
      end do
      if (e%a > 0) then
        square = merge(low, high, h < 0.5_dp*e%b)
      else
        square = high
      end if
      least(1) = minval(2*square(1:)/merge(h(1:), c(1:), h(1:) < 0.5_dp*e%b .and. e%a > 0)**2)
      last = n
      do i = n, 1, -1
        if (square(i) > 0) cycle
        if (2*square(i) < -residual*c(i)**2 .or. h(i) < 0.5_dp*e%b) return
        last = i - 1
      end do
      do i = 0, n
        call local(-0.5_dp*c(i)**2, electrons(i), emission(i))
      end do
      if (e%a > 0) then
        root(1:last) = sqrt(2*square(1:last))/h(1:last)
        root(0) = sqrt(charge(-0.5_dp*e%b**2))
        z(1:last) = [(0.5_dp*(h(i) - h(i - 1))*(1/root(i) + 1/root(i - 1)), i=1, last)]
      else
        if (.not. square(0) > 0) return
        z(1:last) = [((c(i - 1)**2 - c(i)**2)/(sqrt(2*square(i)) + sqrt(2*square(i - 1))), i=1, last)]
      end if
      z(0) = 0
      do i = 1, last
        z(i) = z(i) + z(i - 1)
      end do
      height = z(:last)
      potential = phi(0) - 0.5_dp*c(:last)**2
      e_field = -sqrt(2*max(square(:last), 0.0_dp))
      if (e%a > 0) e_field(1) = 0
      density = electrons(:last)
      emitted = emission(:last)
    end if
    if (e%a > 0) then
      ! From the minimum, or a thousandth of a above the edge, to the wall.
      wall_side = .true.
      top = sqrt(2*e%a)
      do i = 0, n
        if (e%b > 0) then
          h(i) = top*real(i, dp)/n
        else
          h(i) = top*sqrt(1.e-3_dp)**(1 - real(i, dp)/n)
        end if
      end do
      square(0) = 0
      if (.not. e%b > 0) square(0) = m%edge_energy + rise_integral(0.0_dp, h(0))
      do i = 1, n
        square(i) = square(i - 1) + rise_integral(h(i - 1), h(i))
      end do
      least(2) = minval(2*square(1:)/h(1:)**2)
      if (.not. e%b > 0) least(2) = min(least(2), 2*square(0)/h(0)**2)
      last = merge(1, 0, e%b > 0)
      do i = last, n
        if (square(i) > 0) cycle
        if (2*square(i) < -residual*h(i)**2 .or. e%b > 0) return
        last = i + 1
      end do
      if (last > n) return
      root(last:) = sqrt(2*square(last:))/h(last:)
      if (e%b > 0) then
        last = 0
        root(0) = sqrt(charge(-0.5_dp*e%b**2))
      end if
      do i = 0, n
        call local(0.5_dp*(h(i)**2 - e%b**2), electrons(i), emission(i))
      end do
      z(last) = 0
      do i = last + 1, n
        z(i) = z(i - 1) + 0.5_dp*(h(i) - h(i - 1))*(1/root(i) + 1/root(i - 1))
      end do
      if (size(height) > 0) then
        height = [z(n) - z(n:1:-1), z(n) + height]
      else
        height = z(n) - z(n:last:-1)
      end if
      ! The minimum is in the part above it already.
      j = merge(1, last, e%b > 0)
      potential = [phi(0) + 0.5_dp*(h(n:j:-1)**2 - e%b**2), potential]
      e_field = [h(n:j:-1)*root(n:j:-1), e_field]
      density = [electrons(n:j:-1), density]
      emitted = [emission(n:j:-1), emitted]
    end if
    if (.not. all(height(2:) > height(:size(height) - 1))) return
    wall = phi(0) + e%a - 0.5_dp*e%b**2
    result%branch = merge(merge('A', 'B', e%b > 0), 'C', e%a > 0)
    result%edge_potential_v = phi(0)*m%temp
    result%minimum_potential_v = (phi(0) - 0.5_dp*e%b**2)*m%temp
    result%wall_potential_v = wall*m%temp
    result%z_m = height*length
    result%potential_v = potential*m%temp
    result%electric_field_v_m = e_field*field
    result%electron_density_m3 = density*m%n0
    result%emitted_electron_density_m3 = emitted*m%n0
    result%minimum_height_m = 0
    if (result%branch == 'A') result%minimum_height_m = result%z_m(n + 1)
    if (result%branch == 'B') result%minimum_height_m = result%z_m(size(height))
    ok = .true.

  contains

    !> Electrons minus ions at the potential psi (T_e) above the edge.
    real(dp) function charge(psi)
      real(dp), intent(in) :: psi
      real(dp) :: electrons, emission
      call local(psi, electrons, emission)
      charge = electrons - polytropic_ion_density_ratio(-psi, m%ion_response, m%ion_tau, m%ion_gamma)
    end function charge

    !> Integral of the charge over the potential between the speeds from and to gained since the minimum.
    real(dp) function rise_integral(from, to) result(value)
      real(dp), intent(in) :: from, to
      real(dp) :: speed
      integer :: k
      value = 0
      do k = 1, sub
        speed = from + (to - from)*x(k)
        value = value + (to - from)*w(k)*speed*charge(0.5_dp*(speed**2 - e%b**2))
      end do
    end function rise_integral

    !> The same down from the edge, between the speeds lost since the edge.
    real(dp) function drop_integral(from, to) result(value)
      real(dp), intent(in) :: from, to
      real(dp) :: speed
      integer :: k
      value = 0
      do k = 1, sub
        speed = from + (to - from)*x(k)
        value = value - (to - from)*w(k)*speed*charge(-0.5_dp*speed**2)
      end do
    end function drop_integral

    !> Density of all the electrons, and of those moving outwards or emitted and turned, at the potential psi.
    subroutine local(psi, electrons, emission)
      real(dp), intent(in) :: psi
      real(dp), intent(out) :: electrons, emission
      real(dp) :: part
      ! On the wall side of a valley only the electrons that pass it (faster than b at the edge) come from the edge.
      if (wall_side) then
        call crossing(e%u_edges, e%incoming, psi, e%b, electrons)
        call crossing(e%q_edges, e%outgoing, psi, e%b, emission)
        call trapped(0.5_dp*e%b**2 + psi, part)
        emission = emission + part
      else
        call crossing(e%u_edges, e%incoming, psi, sqrt(max(0.0_dp, -2*psi)), electrons)
        call crossing(e%q_edges, e%outgoing, psi, sqrt(max(0.0_dp, -2*psi)), emission)
      end if
      electrons = electrons + emission
    end subroutine local

    !> Density at psi of the electrons with a speed above cut at the edge, where their distribution f is given on
    !! Gauss nodes in the panels between edges. The local speed is the variable: no root is left at the cut.
    subroutine crossing(edges, f, psi, cut, value)
      real(dp), intent(in) :: edges(:), f(:), psi, cut
      real(dp), intent(out) :: value
      real(dp) :: from, to, v, t, numerator, denominator, part
      integer :: k, l, j
      value = 0
      do k = 1, size(edges) - 1
        if (edges(k + 1) <= cut) cycle
        from = sqrt(max(0.0_dp, max(edges(k), cut)**2 + 2*psi))
        to = sqrt(max(0.0_dp, edges(k + 1)**2 + 2*psi))
        do l = 1, order
          v = from + (to - from)*node(l)
          t = (sqrt(max(0.0_dp, v*v - 2*psi)) - edges(k))/(edges(k + 1) - edges(k))
          numerator = 0
          denominator = 0
          do j = 1, order
            if (abs(t - node(j)) < 1.e-14_dp) then
              numerator = f((k - 1)*order + j)
              denominator = 1
              exit
            end if
            part = bary(j)/(t - node(j))
            numerator = numerator + part*f((k - 1)*order + j)
            denominator = denominator + part
          end do
          value = value + (to - from)*wn(l)*numerator/denominator
        end do
      end do
    end subroutine crossing

    !> Density of the emitted electrons that turn before the minimum, y above it, with all their reflections.
    subroutine trapped(y, value)
      real(dp), intent(in) :: y
      real(dp), intent(out) :: value
      real(dp) :: from, to, energy, cut, p
      integer :: k, l, count
      value = 0
      cut = max(0.0_dp, e%a - y)
      count = 0
      if (m%source%binned) count = size(m%source%edges)
      from = 0
      do k = 1, count + 1
        if (k <= count) then
          energy = m%source%edges(k)/m%temp
          if (energy <= cut .or. energy >= e%a) cycle
          to = sqrt(2*(energy - cut))
        else
          to = sqrt(2*max(0.0_dp, y))
        end if
        do l = 1, 32
          p = from + (to - from)*x32(l)
          energy = cut + 0.5_dp*p*p
          value = value + 2*(to - from)*w32(l)*emitted_vdf(m, energy)/(1 - m%reflection%at(m%temp*energy))
        end do
        from = to
      end do
    end subroutine trapped
  end subroutine joint_profile
end module sheath_model_joint_layer
