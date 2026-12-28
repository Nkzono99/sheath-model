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
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_quiet_nan, ieee_value
  use sheath_model_constants, only: dp, i32, qe, eps0
  use sheath_model_status, only: SHEATH_OK, SHEATH_NO_PHYSICAL_SOLUTION
  use sheath_model_ions, only: polytropic_ion_action, polytropic_ion_density_ratio
  use sheath_model_quadrature, only: gauss_legendre_unit
  use sheath_model_steady_exterior, only: similarity, similarity_setup, similarity_moments, population, critical, first_minimum, &
      emission_cuts, side, insert_cuts, solve_positive, leaving_speed
  use sheath_model_valley, only: valley_model, inner_layer, panels, emitted_vdf, panel_values, turned_breaks, &
      turned_electrons
  implicit none
  private
  public :: joint_state, joint_solve, joint_modes, joint_potential, joint_knots

  ! Heights over elapsed time [v_0] of the knots. Where an exterior falls, quasi-neutrality may ask for a step of the
  ! potential that moves at a speed of its own: a thin cell around that speed, the front, takes the place of a knot.
  real(dp), parameter :: standard(*) = [0.0_dp, 0.01_dp, 0.02_dp, 0.035_dp, 0.05_dp, 0.07_dp, 0.1_dp, 0.135_dp, 0.165_dp, &
      0.2_dp, 0.25_dp, 0.3_dp, 0.36_dp, 0.43_dp, 0.5_dp, 0.6_dp, 0.7_dp, 0.8_dp, 0.9_dp, 1.0_dp, 1.15_dp, 1.3_dp, 1.5_dp, &
      1.75_dp, 2.0_dp, 2.25_dp, 2.5_dp, 2.75_dp, 3.0_dp, 3.25_dp, 3.5_dp, 4.0_dp, 4.5_dp, 5.5_dp, 6.5_dp]
  ! The knot that the thin cell replaces at first, half the width of the cell, and the first knot that does not move with
  ! the front.
  integer, parameter :: usual = 7, fixed = 22
  real(dp), parameter :: half = 0.01_dp
  ! The front stays between these speeds.
  real(dp), parameter :: slow_front = 0.025_dp, fast_front = 1.0_dp
  ! Weights of the pressure balance and of the wall current that a fit starts with, against that of the density.
  real(dp), parameter :: weights(2) = [0.03_dp, 10.0_dp]

  !> A solution or a trial. drop are the potential steps between the knots, counted downwards up to the knot low and
  !! upwards above it. low is zero where the exterior rises from the edge and one where it falls from there: only the
  !! first step has a given sign, the potential may turn above it. The edge distribution is on the nodes u (inward) and q
  !! (outward); limit is the speed below which the incident electrons come back from the exterior. foot is the outgoing
  !! distribution below a magnetic mirror, just above the layer, and that at the edge without one. The thin cell is the
  !! one number cell and moves at the speed front. stepped tells that the exterior of a layer that rises to the edge has
  !! a step there. errors are the residuals of the density and of the pressure balance at the knots above the edge,
  !! emphasis their weights in the fit, and balance that of the wall current. A search starts at the share of the
  !! reflection of its first trial.
  type :: joint_state
    integer :: low = 0, cell = usual
    logical :: stepped = .false.
    real(dp) :: a = 0, b = 0, limit = 0
    real(dp) :: front = standard(usual), balance = weights(2), share = 0
    real(dp), allocatable :: drop(:), errors(:, :), emphasis(:, :)
    real(dp), allocatable :: u(:), wu(:), incoming(:), q(:), wq(:), outgoing(:), foot(:), u_edges(:), q_edges(:)
    ! Residuals: of the density and of the pressure [T_e] at the knots, of the wall current [n0 v0] and of the
    ! field at the minimum.
    real(dp) :: density_error = huge(1.0_dp), pressure_error = huge(1.0_dp), current_error = huge(1.0_dp)
    real(dp) :: valley_error = 0, response = 0, cost = huge(1.0_dp)
    integer :: iterations = 0
  end type joint_state

  integer, parameter :: order = 12
  ! Weight of the response of the density at the edge. The response depends on the slowest electrons and thus on every
  ! detail of the exterior next to the edge: with a large weight the front cannot move.
  real(dp), parameter :: response = 0.03_dp
  ! Residuals a solution may have: of the density, of the pressure [T_e] and of the wall current. On the way to the wall
  ! asked for they may be larger by the factors loose.
  real(dp), parameter :: allowed(3) = [5.e-3_dp, 1.e-2_dp, 1.e-4_dp], loose(3) = [3.0_dp, 3.0_dp, 10.0_dp]
  ! The current has to fix the barrier of the wall within settled [T_e]. Where hardly an electron passes the barrier, any
  ! higher one balances the current as well.
  real(dp), parameter :: settled = 0.1_dp
  ! The charge at a potential close to that of the edge (this far [T_e]) is known no better than the density.
  real(dp), parameter :: close_by = 0.03_dp
  ! Weight of the change of slope between neighbouring cells. The density barely responds to a potential that
  ! alternates from knot to knot; without this term the fit can end at a staircase. A fit goes through the
  ! weights in turn, and lets an exterior that rises from the edge turn from the second on.
  real(dp), parameter :: smoothing(*) = [3.e-2_dp, 3.e-3_dp, 3.e-4_dp]

contains

  !> The knots of e: the standard ones, stretched so that the thin cell keeps its width around the front.
  pure function joint_knots(e) result(xi)
    type(joint_state), intent(in) :: e
    real(dp) :: xi(0:size(standard))
    real(dp) :: above, below
    integer :: k
    below = (e%front - half)/(standard(e%cell) - half)
    above = (standard(fixed) - e%front - half)/(standard(fixed) - standard(e%cell) - half)
    do k = 0, size(standard)
      if (k < e%cell - 1) then
        xi(k) = standard(k + 1)*below
      else if (k <= e%cell) then
        xi(k) = e%front + merge(half, -half, k == e%cell)
      else if (k < fixed) then
        xi(k) = standard(fixed) - (standard(fixed) - standard(k))*above
      else
        xi(k) = standard(k)
      end if
    end do
  end function joint_knots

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

  !> Grids for the trial e, whose potential at the knots xi is phi.
  subroutine grids(m, e, xi, phi, s)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(in) :: e
    real(dp), intent(in) :: xi(0:), phi(0:)
    type(similarity), intent(out) :: s
    type(inner_layer) :: layer
    layer%edge_potential_v = phi(0)*m%temp
    layer%minimum_potential_v = layer%edge_potential_v - 0.5_dp*e%b**2*m%temp
    layer%wall_potential_v = layer%minimum_potential_v + e%a*m%temp
    call similarity_setup(m, layer, xi, minloc(phi, dim=1) - 1, s)
    s%a = e%a
    s%b = e%b
  end subroutine grids

  !> Edge distribution of the trial e, and its residuals: density - 1, phi - (P - P_far), wall current and field
  !! energy at the minimum over b**2 (zero without a valley), and the response of the density to the potential at
  !! the edge where the exterior falls from there.
  !!
  !! Quasi-neutrality alone leaves a falling exterior undetermined: a uniform region of any width may lie between
  !! the edge and the fall. Next to the edge the electrons are steady, so that a potential that varies there leaves
  !! the density unchanged only if int (F(v) - F(0))/v**2 dv = 0. Where the uniform region has a width this
  !! integral is positive: the density falls with the potential, the square of the field that Poisson's equation gives
  !! next to the edge is negative, and no potential of the layer leads to that edge.
  subroutine joint_moments(m, e, s, phi, rows, ok)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(inout) :: e
    type(similarity), intent(in) :: s
    real(dp), intent(in) :: phi(0:)
    real(dp), intent(out) :: rows(5)
    logical, intent(out) :: ok
    integer, parameter :: images = 4
    real(dp) :: g(s%n), down(0:s%n), far(0:s%n), beyond, ddown(0:s%n, s%n), cut(0:s%n, 2), dcut(0:s%n, s%n, 2), image(2, images)
    real(dp) :: breaks(2), none(0, 2), pressure, at_minimum, action, rest, end_in, end_out, below, excess, rate
    real(dp), allocatable :: edges(:), dedges(:, :)
    integer :: lo, hi, j, nb
    logical :: ion_ok, mirrored

    ok = .false.
    rows = 0
    mirrored = m%mirror%active()
    g = (phi(1:s%n) - phi(0:s%n - 1))/(s%xi(1:s%n) - s%xi(0:s%n - 1))
    e%limit = 0
    image = 0
    beyond = 0
    call first_minimum(phi, lo, hi)
    if (hi > 0) then
      call critical(s, g, hi, 0, tiny(1.0_dp), down, ddown)
      ! The electrons at rest at a lower minimum farther out may reach the edge too.
      if (s%low > hi) then
        call critical(s, g, s%low, 0, tiny(1.0_dp), far, ddown)
        beyond = far(0)
      end if
      if (down(0) > 1.e-11_dp) then
        e%limit = down(0)
        call leaving_speed(s, e%limit, image(1, 1), rate)
        do j = 1, images
          if (image(1, j) <= 0) exit
          call emission_cuts(s, g, image(1, j), cut, dcut)
          image(2, j) = cut(0, 2)
          if (j < images) call leaving_speed(s, cut(0, 2), image(1, j + 1), rate)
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
    call insert_cuts(edges, dedges, [beyond], none(:, 1:1))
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
    e%foot = e%outgoing
    if (mirrored) then
      ! Below the mirror everything the wall sends up is there, and all of the electrons that arrive.
      do j = 1, size(e%q)
        if (e%q(j) < e%b) cycle
        e%foot(j) = emitted_vdf(m, e%a + 0.5_dp*(e%q(j)**2 - e%b**2))
        if (.not. m%reflection%active()) cycle
        if (m%climb /= 0) then
          call sent_back_below(e%q(j), below, ok)
        else
          call population(s, g, e%q(j), 0, below, ok)
          below = m%reflection%at(0.0_dp)*below
        end if
        if (.not. ok) return
        e%foot(j) = e%foot(j) + below
      end do
    end if
    associate (fi => e%wu*e%incoming, fo => e%wq*e%outgoing, ff => e%wq*e%foot, u => e%u, q => e%q, b => e%b)
      pressure = dot_product(fi, u*u) + dot_product(fo, q*q)
      rows(1) = sum(fi) + sum(fo) - 1
      rows(2) = phi(0) - (pressure - m%far_stress)
      rows(3) = dot_product(fi, u) - dot_product(fo, q) - m%drift
      if (e%a > 0 .and. b > 0) then
        excess = 0
        if (mirrored) then
          ! The small potential that would make the foot of the mirror neutral is left out: its charge is taken off.
          pressure = dot_product(fi, u*u) + dot_product(ff, q*q)
          excess = sum(fi) + sum(ff) - 1
        end if
        at_minimum = dot_product(fi*u, sqrt(max(0.0_dp, u*u - b*b))) + dot_product(ff*q, sqrt(max(0.0_dp, q*q - b*b)))
        call polytropic_ion_action(0.5_dp*b*b, m%ion_response, m%ion_tau, m%ion_gamma, action, ion_ok)
        ok = ion_ok
        if (.not. ok) return
        rows(4) = (pressure - at_minimum - action - m%edge_energy)/(b*b) - 0.5_dp*excess
      end if
      rest = e%incoming(1)
      if (mirrored) then
        ! Field lines of ratio one absorb the slowest electrons: the two sides need not meet at rest.
        e%response = dot_product(e%wu, (e%incoming - rest)/u**2) - rest/end_in + &
            dot_product(e%wq, (e%outgoing - e%outgoing(1))/q**2) - e%outgoing(1)/end_out
        if (phi(0) > 0) rows(5) = max(0.0_dp, e%response)
      else
        e%response = dot_product(e%wu, (e%incoming - rest)/u**2) + dot_product(e%wq, (e%outgoing - rest)/q**2) &
            - rest*(1/end_in + 1/end_out)
        if (e%low > 0 .and. .not. b > 0) rows(5) = e%response
      end if
    end associate
    ok = all(ieee_is_finite(rows))

  contains

    !> Below the mirror, the electrons that leave with the speed q at the edge after the wall of a moving layer has sent
    !! them back. They struck the wall with another speed, or had turned in the layer and left it before.
    subroutine sent_back_below(q, value, ok)
      real(dp), intent(in) :: q
      real(dp), intent(out) :: value
      logical, intent(out) :: ok
      real(dp), parameter :: negligible = 1.e-10_dp
      real(dp) :: share, speed, arriving
      ok = .true.
      value = 0
      share = 1
      speed = sqrt(2*e%a + q**2 - e%b**2)
      do
        share = share*m%reflection%at(0.0_dp)
        speed = speed + 2*m%climb
        if (.not. speed > 0 .or. share < negligible) return
        if (speed**2 > 2*e%a) exit
        value = value + share*emitted_vdf(m, 0.5_dp*speed**2)
      end do
      call population(s, g, sqrt(e%b**2 + speed**2 - 2*e%a), 0, arriving, ok)
      value = value + share*arriving
    end subroutine sent_back_below
  end subroutine joint_moments

  !> The floating layer of m and the exterior above it. start is the layer of the same contact over an absorbing wall
  !! (with the linear exterior). It is followed to the wall of m by raising the reflected fraction, and that of the
  !! field lines that have their mirror, from zero (follow). Where a layer that rises to the edge is refused, it goes on
  !! from there with a step in the exterior (with_step). If none of the steps leads to the wall of m, a layer that falls to
  !! the edge is followed all the way. part is the share of the reflection that was reached.
  subroutine joint_solve(m, start, e, result, status, message, part)
    type(valley_model), intent(in) :: m
    type(inner_layer), intent(in) :: start
    type(joint_state), intent(out) :: e
    type(inner_layer), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp), intent(out), optional :: part
    ! The steps to start from, the ones closest to a smooth exterior first: their speed in terms of that of the slowest
    ! electrons that leave, and their depth in terms of the one that stops these.
    real(dp), parameter :: speed(*) = [0.0_dp, 0.75_dp, 0.85_dp, 0.43_dp, 0.43_dp]
    real(dp), parameter :: depth(*) = [0.0_dp, 1.0_dp, 1.0_dp, 0.6_dp, 1.4_dp]
    ! Iterations of the fits, all together.
    integer, parameter :: most = 600
    type(joint_state) :: missed, first
    real(dp) :: phi(0:size(standard)), reached
    integer :: n, k, left
    logical :: ok

    n = size(standard)
    phi = start%edge_potential_v/m%temp*exp(-(joint_knots(e)/1.245_dp)**1.41_dp)
    phi(n) = 0
    e%a = (start%wall_potential_v - start%minimum_potential_v)/m%temp
    e%b = sqrt(2*(start%edge_potential_v - start%minimum_potential_v)/m%temp)
    e%drop = phi(1:n) - phi(0:n - 1)
    if (phi(0) > 0) then
      e%drop(1) = -e%drop(1)
      e%low = 1
    end if
    first = e
    left = most
    call follow(m, start%branch, e, result, reached, ok, left, missed)
    do k = 1, size(speed)
      if (ok .or. .not. allocated(missed%drop)) exit
      e = with_step(missed, speed(k), depth(k))
      call follow(m, merge('A', 'C', missed%a > 0), e, result, reached, ok, left)
    end do
    if (.not. ok .and. start%branch /= 'B') then
      e = first
      call follow(m, 'B', e, result, reached, ok, left)
    end if
    if (present(part)) part = reached
    status = SHEATH_OK
    message = ''
    if (ok) return
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'No layer under the nonlinear exterior was found at this reflected fraction.'
  end subroutine joint_solve

  !> Follow the layer of the shape first from the trial e, at its share of the reflection, to the wall of m. A valley, or
  !! a rise from the wall, is kept as long as there is one. Where the rise from the wall ends, the minimum leaves the wall.
  !! A valley whose minimum is back at the wall is taken for a rise from there if that has a real field.
  !! Where a valley or a rise closes, the layer falls to the edge, under an exterior that falls from there or, next to the
  !! transition, still rises. A point needs small residuals and a real electric field from the wall to the edge. What a
  !! solution needs is asked for at the end only. left counts the iterations that remain. If a layer that rises
  !! to the edge is refused, and is not about to close, missed is the state to go on from: the refused one if all it lacks
  !! are smaller residuals or if there is no point yet, otherwise the last point; with the share where it was refused. Its
  !! drop is not allocated if there is none.
  subroutine follow(m, first, e, result, reached, ok, left, missed)
    type(valley_model), intent(in) :: m
    character(1), intent(in) :: first
    type(joint_state), intent(inout) :: e
    type(inner_layer), intent(out) :: result
    real(dp), intent(out) :: reached
    logical, intent(out) :: ok
    integer, intent(inout) :: left
    type(joint_state), intent(out), optional :: missed
    ! Below the speed closed the valley is about to close. A minimum leaves the wall with the barrier off [T_e], and is
    ! back at it below the barrier back.
    real(dp), parameter :: closed = 0.1_dp, off = 0.01_dp, back = 1.e-4_dp
    type(valley_model) :: trial
    type(joint_state) :: test, guess, before, onward, flat
    type(inner_layer) :: layer, flat_layer
    real(dp) :: phi(0:size(e%drop)), scale, step, least(2), previous, tolerance(3)
    character(1) :: branch, shape
    integer :: j, low
    logical :: solved, returning, final, nearly, sound, turned

    branch = first
    trial = m
    returning = m%reflection%active() .or. m%mirror%active()
    scale = e%share
    step = 0.25_dp
    reached = -1
    previous = -1
    before = e
    ok = .false.
    do while (left > 0)
      if (m%reflection%active()) trial%reflection%fraction = scale*m%reflection%fraction
      trial%mirror%raised = scale
      final = scale >= 1 .or. .not. returning
      tolerance = allowed
      if (.not. final) tolerance = loose*allowed
      ok = .false.
      guess = e
      if (previous >= 0) call extrapolate(guess, before, (scale - reached)/(reached - previous))
      onward = guess
      solved = .false.
      nearly = .false.
      turned = .false.
      if (allocated(flat%drop)) deallocate (flat%drop)
      ! In turn: the shape of the last point by a fit close to where the last points lead, by one that starts smooth, and for
      ! the solution close to there again; a valley where the field of a rise is not real, or a rise where the minimum of a
      ! valley is back at the wall, close to it and by a fit that starts smooth; the falling layer under a rising exterior,
      ! and from there under a falling one.
      do j = 1, 7
        if (j == 1 .and. (reached < 0 .or. final)) cycle
        if (j == 2 .and. solved) cycle
        if (j == 3 .and. (reached < 0 .or. .not. final)) cycle
        if (j > 3 .and. nearly) exit
        if ((j == 4 .or. j == 5) .and. .not. turned) cycle
        if (j == 6 .and. allocated(flat%drop)) exit
        if (j == 6 .and. branch == 'B' .and. e%low == 0) cycle
        ! A falling layer may exist beside a valley that is still open. If a step was too long for the valley, a shorter
        ! one finds it again.
        if (j == 6 .and. branch /= 'B' .and. .not. (solved .and. guess%b < closed)) exit
        shape = branch
        if (j == 4 .or. j == 5) shape = merge('A', 'C', branch == 'C')
        if (j > 5) shape = 'B'
        low = merge(e%low, merge(0, 1, j == 6), j < 6)
        test = guess
        if (j == 3) test = onward
        if (j == 4 .or. j == 5) test%a = off
        if (shape == 'B') then
          if (test%stepped) call place_cell(test, standard(usual))
          test%stepped = .false.
          test%b = 0
          test%a = max(test%a, 1.e-3_dp)
        end if
        test = with_low(test, low)
        if (j == 7) call place_cell(test, standard(usual))
        call joint_fit(trial, shape, test, ok, tolerance, near=j == 1 .or. j == 3 .or. j == 4)
        left = left - test%iterations
        if (.not. ok) cycle
        sound = .false.
        if (all(misses(test, loose*allowed) < 1)) then
          ! It solves the equations, or nearly: the next shape starts from it.
          solved = .true.
          guess = test
          sound = shape == 'B' .or. test%b > 3.e-3_dp
          if (shape /= 'C') sound = sound .and. passes(trial, test%a)
          ! A layer below a mirror does not see the edge: where that is above the wind and keeps slow electrons, they
          ! must respond to the potential themselves.
          phi = joint_potential(test)
          if (m%mirror%active() .and. phi(0) > 0) sound = sound .and. &
              0.5_dp*close_by*test%response < max(1.e-3_dp, test%density_error)
          if (sound) call joint_profile(trial, test, layer, least, sound, loosely=.not. final)
          turned = shape == 'C' .and. .not. sound
        end if
        ok = sound .and. all(misses(test, tolerance) < 1)
        if (branch == 'A' .and. shape == 'A' .and. .not. test%a > back) then
          turned = .true.
          if (ok) then
            flat = test
            flat_layer = layer
          end if
          cycle
        end if
        if (ok) exit
        if (nearly .or. .not. present(missed) .or. shape == 'B' .or. .not. test%b > closed) cycle
        nearly = sound
        missed = test
        if (reached >= 0 .and. .not. nearly) missed = e
        missed%share = scale
      end do
      if (.not. ok .and. allocated(flat%drop)) then
        ok = .true.
        shape = 'A'
        test = flat
        layer = flat_layer
      end if
      if (ok) then
        previous = -1
        if (reached >= 0 .and. shape == branch .and. test%low == e%low .and. (test%stepped .eqv. e%stepped)) previous = reached
        before = e
        e = test
        branch = shape
        reached = scale
        if (present(missed)) then
          if (allocated(missed%drop)) deallocate (missed%drop)
        end if
        if (final) exit
        step = min(0.25_dp, 2*step)
      else
        if (nearly) exit
        if (reached < 0) then
          ! No point yet: a wall that returns some electrons may have a layer where an absorbing one has none.
          if (final) exit
        else
          scale = reached
          step = step/3
          if (step < 0.01_dp) exit
        end if
      end if
      scale = min(1.0_dp, scale + step)
    end do
    ok = ok .and. (reached >= 1 .or. .not. returning)
    if (ok) result = layer
  end subroutine follow

  !> Whether enough electrons pass the barrier a [T_e] of the wall for the current to fix it. The current counts them
  !! above the mirror, where the field lines are wider than at the wall.
  logical function passes(m, a)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: a
    real(dp) :: area
    area = 1
    if (m%mirror%active()) area = 1 - m%mirror%raised*(1 - sum(1/m%mirror%ratio)/size(m%mirror%ratio))
    passes = settled*area*emitted_vdf(m, a) > allowed(3)
  end function passes

  !> Move e on by the share t of its change since the solution before.
  subroutine extrapolate(e, before, t)
    type(joint_state), intent(inout) :: e
    type(joint_state), intent(in) :: before
    real(dp), intent(in) :: t
    real(dp) :: drop(size(e%drop))
    drop = e%drop + t*(e%drop - before%drop)
    ! A step that keeps its sign, and the barriers, lose no more than half of themselves.
    drop(1) = max(drop(1), 0.5_dp*e%drop(1))
    e%drop = drop
    e%a = max(e%a + t*(e%a - before%a), 0.5_dp*e%a)
    e%b = max(e%b + t*(e%b - before%b), 0.5_dp*e%b)
  end subroutine extrapolate

  !> What the solution e sends out, on n speeds with their weights [v_0]: the steps of the potential [T_e] that travel
  !! at them, the outgoing distribution at the edge and its part that the wall reflected [n_0/v_0]. The speeds are the
  !! Gauss nodes of the panels between the knots and the edges of the outgoing distribution.
  subroutine joint_modes(m, e, speed, weights, steps, outgoing, reflected)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(in) :: e
    real(dp), allocatable, intent(out) :: speed(:), weights(:), steps(:), outgoing(:), reflected(:)
    real(dp), parameter :: thin = 1.e-9_dp
    real(dp) :: phi(0:size(e%drop)), xi(0:size(e%drop)), x(order), w(order), bary(order), next
    real(dp), allocatable :: edges(:)
    integer :: i, j, k, n

    phi = joint_potential(e)
    xi = joint_knots(e)
    n = size(e%drop)
    call gauss_legendre_unit(order, x, w)
    bary = [((-1.0_dp)**(j - 1)*sqrt(w(j)*x(j)*(1 - x(j))), j=1, order)]
    allocate (edges(1), source=0.0_dp)
    do
      next = min(minval(xi, mask=xi > edges(size(edges)) + thin), &
          minval(e%q_edges, mask=e%q_edges > edges(size(edges)) + thin))
      if (next > 1.e300_dp) exit
      edges = [edges, next]
    end do
    call panels(edges, order, speed, weights)
    allocate (steps(size(speed)), outgoing(size(speed)), reflected(size(speed)))
    steps = 0
    outgoing = 0
    reflected = 0
    do i = 1, size(speed)
      if (speed(i) < xi(n)) then
        k = count(xi <= speed(i))
        steps(i) = -weights(i)*(phi(k) - phi(k - 1))/(xi(k) - xi(k - 1))
      end if
      if (speed(i) >= e%q_edges(size(e%q_edges))) cycle
      k = count(e%q_edges <= speed(i))
      associate (t => (speed(i) - e%q_edges(k))/(e%q_edges(k + 1) - e%q_edges(k)), f => e%outgoing((k - 1)*order + 1:k*order))
        if (any(abs(t - x) < 1.e-14_dp)) then
          outgoing(i) = f(minloc(abs(t - x), dim=1))
        else
          outgoing(i) = sum(bary*f/(t - x))/sum(bary/(t - x))
        end if
      end associate
      if (speed(i) > e%b) reflected(i) = outgoing(i) - launched(m, e, speed(i))
    end do
  end subroutine joint_modes

  !> Of the outgoing distribution at the edge, the electrons that come from the wall, at a speed above b.
  real(dp) function launched(m, e, speed) result(f)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(in) :: e
    real(dp), intent(in) :: speed
    real(dp) :: reach, share, slope
    reach = 0.5_dp*(speed**2 - e%b**2)
    f = emitted_vdf(m, e%a + reach)
    if (.not. m%mirror%active()) return
    call m%mirror%released(reach*m%temp, (e%a + reach)*m%temp, share, slope)
    f = share*f
  end function launched

  !> Least-squares fit of the trial e (projected Levenberg-Marquardt). branch says which of a and b are unknown.
  !! With near the trial is close to the solution: the fit goes through the last smoothing only and stops sooner. The
  !! front is looked for once the exterior is nearly right. The tolerances are those of the largest residuals, not of
  !! their squares: a fit that misses them by little goes on with more weight where the residuals are large and less
  !! where they are small, as long as this does not raise the residuals between the knots.
  subroutine joint_fit(m, branch, e, ok, tolerance, near)
    type(valley_model), intent(in) :: m
    character(1), intent(in) :: branch
    type(joint_state), intent(inout) :: e
    logical, intent(out) :: ok
    real(dp), intent(in) :: tolerance(3)
    logical, intent(in) :: near
    integer, parameter :: last = size(smoothing), more = 4
    real(dp), parameter :: hopeless = 3.0_dp
    type(joint_state) :: other
    real(dp) :: miss(3), limit
    integer :: k, total
    e%emphasis = spread([1.0_dp, weights(1)], 1, size(e%drop) - 1)
    e%balance = weights(2)
    total = 0
    do k = merge(last, 1, near), last
      ! The front may have gone far from the knot that its cell replaced.
      if (e%stepped .or. e%low > 0) call place_cell(e, e%front)
      call relax(m, branch, e, ok, smoothing(k), merge(1.e-4_dp, 1.e-2_dp, k == last .and. .not. near), &
          free=k == last .or. (e%stepped .and. k > 1))
      total = total + e%iterations
      e%iterations = total
      if (.not. ok) return
    end do
    other = e
    do k = 1, more
      miss = misses(other, tolerance)
      if (all(miss < 1) .or. maxval(miss) > hopeless) exit
      if (k == 1) limit = max(between(m, e, tolerance), 1.0_dp)
      if (miss(3) >= 1) other%balance = 4*other%balance
      if (any(miss(:2) >= 1)) other%emphasis = other%emphasis*min(4.0_dp, max(0.5_dp, &
          2*abs(other%errors)/spread(tolerance(:2), 1, size(e%drop) - 1)))
      call relax(m, branch, other, ok, smoothing(last), 1.e-3_dp, free=.true.)
      total = total + other%iterations
      if (.not. ok) exit
      if (between(m, other, tolerance) > limit) exit
      if (maxval(misses(other, tolerance)) < maxval(misses(e, tolerance))) e = other
    end do
    ok = .true.
    e%iterations = total
  end subroutine joint_fit

  !> Residuals of e over what is allowed.
  pure function misses(e, tolerance) result(miss)
    type(joint_state), intent(in) :: e
    real(dp), intent(in) :: tolerance(3)
    real(dp) :: miss(3)
    miss = [e%density_error, e%pressure_error, e%current_error]/tolerance
  end function misses

  !> The largest residual of the density or of the pressure half-way between the knots, over what is allowed at them. The
  !! thin cell of a step and the cells beside it do not count: the plasma is not neutral in a step.
  real(dp) function between(m, e, tolerance) result(miss)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(in) :: e
    real(dp), intent(in) :: tolerance(3)
    type(similarity) :: s
    real(dp), dimension(0:2*size(e%drop)) :: xi, phi, density, flux, stress
    integer :: n, k
    logical :: ok
    n = size(e%drop)
    xi(0 :: 2) = joint_knots(e)
    phi(0 :: 2) = joint_potential(e)
    xi(1 :: 2) = 0.5_dp*(xi(0:2*n - 2:2) + xi(2 :: 2))
    phi(1 :: 2) = 0.5_dp*(phi(0:2*n - 2:2) + phi(2 :: 2))
    call grids(m, e, xi, phi, s)
    call similarity_moments(s, phi, 1, 2*n - 1, density, flux, stress, ok)
    miss = huge(1.0_dp)
    if (.not. ok) return
    miss = 0
    do k = 1, n
      if ((e%low > 0 .or. e%stepped) .and. abs(k - e%cell) < 2) cycle
      miss = max(miss, abs(density(2*k - 1) - 1)/tolerance(1), abs(phi(2*k - 1) - (stress(2*k - 1) - m%far_stress))/tolerance(2))
    end do
  end function between

  !> The trial e with an exterior that falls from the edge (low = 1) or rises from it (0). The first step starts from
  !! zero if this makes it negative.
  function with_low(e, low) result(t)
    type(joint_state), intent(in) :: e
    integer, intent(in) :: low
    type(joint_state) :: t
    t = e
    t%low = low
    if (low /= e%low) t%drop(1) = max(-e%drop(1), 1.e-5_dp)
  end function with_low

  !> The trial e, whose exterior is smooth, with a step in it: the electrons that pass the minimum leave as a beam that
  !! starts at the speed b, and where the beam is dense no smooth potential keeps the density at the speeds just below
  !! it. The step has the given speed, in terms of b, and depth, in terms of what stops the slowest electrons of the beam
  !! there: up to it the potential is that of the edge, and from its foot the potential rises until it is back on the
  !! exterior of e. A step without a depth takes the place of the steepest fall of that exterior below the speed b.
  function with_step(e, speed, depth) result(t)
    type(joint_state), intent(in) :: e
    real(dp), intent(in) :: speed, depth
    type(joint_state) :: t
    ! The potential rises behind a stretch of this length [v_0] and with this slope [T_e/v_0].
    real(dp), parameter :: flat = 0.1_dp, slope = 0.25_dp
    real(dp) :: old(0:size(e%drop)), phi(0:size(e%drop)), from(0:size(e%drop)), xi(0:size(e%drop)), foot
    integer :: k, n, steepest

    n = size(e%drop)
    t = e
    t%low = 0
    t%stepped = .true.
    old = joint_potential(e)
    from = joint_knots(e)
    if (depth > 0) then
      call place_cell(t, speed*e%b)
      phi = joint_potential(t)
      xi = joint_knots(t)
      foot = old(0) - 0.5_dp*depth*(e%b - t%front)**2
      where (xi < t%front)
        phi = old(0)
      elsewhere
        phi = min(max(phi, foot), foot + slope*max(0.0_dp, xi - t%front - flat))
      end where
      phi(n) = 0
    else
      steepest = maxloc(old(0:n - 1) - old(1:n), mask=from(0:n - 1) < e%b, dim=1)
      call place_cell(t, 0.5_dp*(from(steepest - 1) + from(steepest)))
      xi = joint_knots(t)
      phi = [(along(from, old, merge(min(xi(k), from(steepest - 1)), max(xi(k), from(steepest)), xi(k) < t%front)), k=0, n)]
    end if
    t%drop = phi(1:n) - phi(0:n - 1)
  end function with_step

  !> Put the thin cell of e around the given speed, in the place of the closest knot, and carry the potential over.
  subroutine place_cell(e, speed)
    type(joint_state), intent(inout) :: e
    real(dp), intent(in) :: speed
    real(dp) :: old(0:size(e%drop)), from(0:size(e%drop)), xi(0:size(e%drop)), phi(0:size(e%drop))
    integer :: k, n
    n = size(e%drop)
    old = joint_potential(e)
    from = joint_knots(e)
    e%front = min(max(speed, slow_front), fast_front)
    e%cell = max(usual, minloc(abs(standard - e%front), dim=1))
    xi = joint_knots(e)
    phi = [(along(from, old, xi(k)), k=0, n)]
    e%drop = phi(1:n) - phi(0:n - 1)
    if (e%low > 0) e%drop(1) = -e%drop(1)
  end subroutine place_cell

  !> The potential phi at the knots xi, at a point between them.
  pure real(dp) function along(xi, phi, x) result(value)
    real(dp), intent(in) :: xi(0:), phi(0:), x
    integer :: j
    j = min(count(xi <= x), size(phi) - 1)
    value = phi(j - 1) + (phi(j) - phi(j - 1))*(x - xi(j - 1))/(xi(j) - xi(j - 1))
  end function along

  !> ok is false only where the equations could not be evaluated.
  subroutine relax(m, branch, e, ok, smooth, enough, free)
    type(valley_model), intent(in) :: m
    character(1), intent(in) :: branch
    type(joint_state), intent(inout) :: e
    logical, intent(out) :: ok
    ! enough is the relative gain of an iteration at which the fit stops.
    real(dp), intent(in) :: smooth, enough
    ! Whether the front moves, if there is one.
    logical, intent(in) :: free
    real(dp), parameter :: small = 1.e-8_dp
    integer, parameter :: most = 30
    type(joint_state) :: test
    integer :: n, nx, nr, iter, k, j, nf
    real(dp), allocatable :: x(:), xt(:), r(:), rt(:), jac(:, :), normal(:, :), damped(:, :), gradient(:), step(:)
    integer, allocatable :: moving(:)
    real(dp) :: damping, cost, new, change
    real(dp) :: full(size(e%drop) + 3)
    logical, dimension(size(e%drop) + 3) :: usable, held, low_side, signed

    n = size(e%drop)
    nx = n + 3
    nr = 3*n + 3
    if (branch == 'B') e%b = 0
    if (branch == 'C') e%a = 0
    signed = .false.
    signed(2:n) = (e%low > 0 .or. smooth < smoothing(1) .or. any(e%drop < 0))
    where (.not. signed(:n)) e%drop = max(e%drop, 1.e-7_dp)
    usable = .true.
    usable(n + 1) = branch == 'A' .or. branch == 'B'
    usable(n + 2) = branch == 'A' .or. branch == 'C'
    allocate (r(nr), rt(nr), jac(nr, nx), gradient(nx))
    usable(n + 3) = (branch == 'B' .and. e%low > 0 .or. e%stepped) .and. free
    x = [e%drop, e%a, e%b, e%front]
    e%iterations = 0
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
          ! The barriers move by no more than half of themselves and a quarter, and that of the wall not to where hardly
          ! an electron passes it.
          do j = n + 1, n + 2
            if (usable(j)) xt(j) = min(xt(j), 1.5_dp*x(j) + 0.25_dp)
          end do
          if (usable(n + 1) .and. xt(n + 1) > x(n + 1)) then
            if (.not. passes(m, xt(n + 1))) xt(n + 1) = x(n + 1)
          end if
          test = e
          test%drop = xt(:n)
          test%a = xt(n + 1)
          test%b = xt(n + 2)
          if (usable(n + 3)) test%front = min(max(xt(n + 3), 0.8_dp*x(n + 3), slow_front), 1.25_dp*x(n + 3), fast_front)
          xt(n + 3) = test%front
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
      if (k > 30) exit
      x = xt
      test%iterations = iter
      e = test
      r = rt
      damping = max(damping/6, 1.e-9_dp)
      if (change < small .or. cost - new < enough*cost) then
        e%cost = new
        ok = .true.
        return
      end if
      cost = new
      call evaluate(m, e, smooth, r, ok, jac, usable)
      if (.not. ok) exit
    end do
    ! No step improves the trial any more, an orbit next to it is not resolved, or the iterations are used up: the
    ! residuals tell whether it is a solution.
    e%cost = cost
    ok = .true.
  end subroutine relax

  !> Weighted residuals of a trial and their derivatives with respect to the steps, a, b and the front: the density and
  !! the pressure at the knots 1..n-1, then the rows of the edge, the changes of slope and the place of the front.
  recursive subroutine evaluate(m, e, smooth, r, ok, jac, usable)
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
    real(dp) :: rows(5), h
    real(dp) :: shifted(size(r))
    real(dp) :: xi(0:size(e%drop)), bend(size(e%drop) - 1)
    integer :: n, k
    logical :: fine

    n = size(e%drop)
    phi = joint_potential(e)
    xi = joint_knots(e)
    ! The step at the front may be steep.
    bend = smooth
    if (e%low > 0 .or. e%stepped) bend(e%cell - 1:e%cell) = 0
    call grids(m, e, xi, phi, s)
    if (present(jac)) then
      call similarity_moments(s, phi, 1, n - 1, density, flux, stress, ok, dd, ds, density_slope=density_slope, &
          stress_slope=stress_slope)
    else
      call similarity_moments(s, phi, 1, n - 1, density, flux, stress, ok)
    end if
    if (.not. ok) return
    call joint_moments(m, e, s, phi, rows, ok)
    if (.not. ok) return
    e%errors = reshape([density(1:n - 1) - 1, phi(1:n - 1) - (stress(1:n - 1) - m%far_stress)], [n - 1, 2])
    r(:2*n - 2) = reshape(e%emphasis*e%errors, [2*n - 2])
    r(2*n - 1:2*n + 3) = rows*[1.0_dp, 1.0_dp, e%balance, 1.0_dp, response]
    r(2*n + 4:3*n + 2) = bend*((phi(2:n) - phi(1:n - 1))/(xi(2:n) - xi(1:n - 1)) &
        - (phi(1:n - 1) - phi(0:n - 2))/(xi(1:n - 1) - xi(0:n - 2)))
    ! Without a step the front stays where it is.
    r(3*n + 3) = 1.e-5_dp*(e%front/standard(usual) - 1)
    e%density_error = max(maxval(abs(e%errors(:, 1))), abs(rows(1)))
    e%valley_error = abs(rows(4))
    e%pressure_error = max(maxval(abs(e%errors(:, 2))), abs(rows(2)), e%valley_error)
    e%current_error = abs(rows(3))
    ok = all(ieee_is_finite(r))
    if (.not. ok .or. .not. present(jac)) return
    jac = 0
    h = 1.e-6_dp
    !$omp parallel do schedule(dynamic) private(fine) reduction(.and.: ok)
    do k = 1, n
      call step_column(k, fine)
      ok = ok .and. fine
    end do
    !$omp end parallel do
    if (.not. ok) return
    do k = n + 1, n + 3
      if (.not. usable(k)) cycle
      near = e
      if (k == n + 1) near%a = e%a + h
      if (k == n + 2) near%b = e%b + h
      if (k == n + 3) near%front = e%front + h
      call evaluate(m, near, smooth, shifted, ok)
      if (.not. ok) return
      jac(:, k) = (shifted - r)/h
    end do
    ok = all(ieee_is_finite(jac))

  contains

    !> Derivatives with respect to the step of cell k, which moves its slope and every potential below it.
    subroutine step_column(k, fine)
      integer, intent(in) :: k
      logical, intent(out) :: fine
      type(joint_state) :: moved
      real(dp) :: potential(0:n), other(5), sense, width
      sense = merge(1.0_dp, -1.0_dp, k <= e%low)
      width = xi(k) - xi(k - 1)
      jac(:n - 1, k) = -sense*e%emphasis(:, 1)*density_slope(1:n - 1, k)/width
      jac(n:2*n - 2, k) = sense*e%emphasis(:, 2)*stress_slope(1:n - 1, k)/width
      jac(n:n + k - 2, k) = jac(n:n + k - 2, k) + sense*e%emphasis(:k - 1, 2)
      if (k > 1) jac(2*n + 2 + k, k) = -bend(k - 1)*sense/width
      if (k < n) jac(2*n + 3 + k, k) = bend(k)*sense/width
      moved = e
      moved%drop(k) = e%drop(k) + h
      potential = joint_potential(moved)
      call joint_moments(m, moved, s, potential, other, fine)
      if (fine) jac(2*n - 1:2*n + 3, k) = (other - rows)*[1.0_dp, 1.0_dp, e%balance, 1.0_dp, response]/h
    end subroutine step_column
  end subroutine evaluate

  !> Potential, field and densities of the layer from the wall to the edge, by integrating Poisson's equation with the
  !! electrons of the edge distribution and the wall. ok is false where the square of the field would be negative:
  !! the edge distribution then belongs to no layer. least is the smallest value of that square between the edge and
  !! the minimum (or the wall), and between the minimum and the wall, over the potential difference from there.
  !! Above a valley c is the speed lost since the edge, below it h the speed gained since the minimum. The edge is
  !! approached exponentially or slower: the profile ends where a hundredth of b (a thousandth of a) is left, or before
  !! where the square of the field is negligible.
  !!
  !! That square over the potential difference is the mean charge in between, known no better than the density of the
  !! exterior. In a falling layer it vanishes at the edge (the response in joint_moments) and stays small next to it: a
  !! negative one up to that error is taken for zero, and the profile then ends at a potential above the edge, by
  !! close_by (T_e) at most. Above a valley a tenth of the error is allowed, or loosely what is allowed in a falling layer,
  !! and next to nothing where the edge is above the wind: there the equations have solutions with a valley whose field is
  !! imaginary by little.
  !!
  !! Below a mirror the electrons that it returned are missing, and those of the edge distribution can be fewer than the
  !! ions. The potential then rises along the mirror, where the plasma stays neutral, until they are as many: a falling
  !! layer lies between that potential, lift above the edge, and the wall. The orbits leave this rise out.
  subroutine joint_profile(m, e, result, least, ok, loosely)
    type(valley_model), intent(in) :: m
    type(joint_state), intent(in) :: e
    type(inner_layer), intent(out) :: result
    real(dp), intent(out) :: least(2)
    logical, intent(out) :: ok
    logical, intent(in) :: loosely
    integer, parameter :: n = 128, sub = 4
    real(dp) :: h(0:n), c(0:n), low(0:n), high(0:n), square(0:n), electrons(0:n), emission(0:n), root(0:n), z(0:n)
    real(dp) :: x(sub), w(sub), node(order), wn(order), bary(order), x32(32), w32(32)
    real(dp) :: phi(0:size(e%drop)), length, field, top, total, wall, offset, unresolved, negligible, psi(2), lift
    real(dp), allocatable :: height(:), potential(:), e_field(:), density(:), emitted(:), released(:), breaks(:)
    type(panel_values) :: incoming
    integer :: i, j, last
    logical :: wall_side

    wall_side = .false.
    ! Of the electrons that pass the minimum outwards, those the wall has just released.
    allocate (released(size(e%q)), source=0.0_dp)
    do j = 1, size(e%q)
      if (e%q(j) > e%b) released(j) = emitted_vdf(m, e%a + 0.5_dp*(e%q(j)**2 - e%b**2))
    end do
    call gauss_legendre_unit(sub, x, w)
    call gauss_legendre_unit(32, x32, w32)
    call gauss_legendre_unit(order, node, wn)
    bary = [((-1.0_dp)**(j - 1)*sqrt(wn(j)*node(j)*(1 - node(j))), j=1, order)]
    if (m%climb /= 0) then
      incoming = panel_values(e%u_edges, e%incoming, node, bary)
      breaks = turned_breaks(m, e%a)
    end if
    phi = joint_potential(e)
    length = sqrt(eps0*m%temp/(qe*m%n0))
    field = m%temp/length
    least = huge(1.0_dp)
    ok = .false.
    allocate (height(0), potential(0), e_field(0), density(0), emitted(0))
    lift = 0
    offset = 0
    offset = charge(0.0_dp)
    unresolved = max(1.e-3_dp, e%density_error)
    negligible = 1.e-5_dp
    if (phi(0) < 0) negligible = max(negligible, merge(1.e-3_dp, 0.1_dp*e%density_error, loosely))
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
        if (2*square(i) < -negligible*c(i)**2 .or. h(i) < 0.5_dp*e%b) return
        last = i - 1
      end do
      do i = 0, n
        call local(-0.5_dp*c(i)**2, electrons(i), emission(i))
      end do
      if (e%a > 0) then
        root(1:last) = sqrt(2*square(1:last))/h(1:last)
        root(0) = sqrt(max(tiny(1.0_dp), charge(-0.5_dp*e%b**2)))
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
      ! From the minimum, or a thousandth of the rise above its lower end, to the wall.
      wall_side = .true.
      if (m%mirror%active() .and. .not. e%b > 0) then
        lift = neutral()
        if (.not. lift < e%a) return
      end if
      top = sqrt(2*(e%a - lift))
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
        if (e%b > 0 .or. 2*square(i) < -unresolved*h(i)**2 .or. h(i)**2 > 2*close_by) return
        last = i + 1
      end do
      if (last > n) return
      root(last:) = sqrt(2*square(last:))/h(last:)
      if (e%b > 0) then
        last = 0
        root(0) = sqrt(max(tiny(1.0_dp), charge(-0.5_dp*e%b**2)))
      end if
      do i = 0, n
        call local(0.5_dp*(h(i)**2 - e%b**2) + lift, electrons(i), emission(i))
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
      potential = [phi(0) + 0.5_dp*(h(n:j:-1)**2 - e%b**2) + lift, potential]
      e_field = [h(n:j:-1)*root(n:j:-1), e_field]
      density = [electrons(n:j:-1), density]
      emitted = [emission(n:j:-1), emitted]
    end if
    if (.not. all(height(2:) > height(:size(height) - 1))) return
    psi = [-0.5_dp*e%b**2, e%a - 0.5_dp*e%b**2]
    wall = phi(0) + psi(2)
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
    result%exterior = 'nonlinear'
    result%escaping_flux_m2_s = m%source%flux_above(e%a*m%temp)*m%n0*m%v0
    associate (flux => e%wu*e%u*e%incoming*m%n0*m%v0, u => e%u)
      if (m%reflection%active()) result%reflected_flux_m2_s = sum(flux*m%reflection%at(m%temp*(e%a + 0.5_dp*(u**2 - e%b**2))), &
          mask=u > e%b)
      ! What leaves over a moving surface less the emission.
      if (m%climb /= 0) result%reflected_flux_m2_s = sum(e%wq*e%q*(e%outgoing - released), mask=e%q > e%b)*m%n0*m%v0
      result%returned_flux_m2_s = sum(flux, mask=u < e%limit)
    end associate
    if (m%mirror%active()) then
      ! Per area above the mirror: what comes up from the wall, and what arrives and turns at the mirror or the wall.
      associate (out => pack(e%wq*e%q*e%outgoing, e%q > e%b), sent => &
          [(e%wq(j)*e%q(j)*launched(m, e, e%q(j)), j=count(.not. e%q > e%b) + 1, size(e%q))])
        result%escaping_flux_m2_s = sum(sent)*m%n0*m%v0
        result%reflected_flux_m2_s = (sum(out) - sum(sent))*m%n0*m%v0
      end associate
    end if
    result%returned_speed_mps = e%limit*m%v0
    result%inward_speed_mps = e%u*m%v0
    result%speed_weights_mps = e%wu*m%v0
    result%inward_vdf_s_m4 = e%incoming*(m%n0/m%v0)
    result%wind_inward_speed_mps = spread(ieee_value(1.0_dp, ieee_quiet_nan), 1, size(e%u))
    result%ion_density_change = maxval(abs([(polytropic_ion_density_ratio(-psi(j), m%ion_response, m%ion_tau, m%ion_gamma), &
        j=1, 2)] - 1))
    ok = .true.

  contains

    !> Electrons minus ions at the potential psi (T_e) above the edge, less what is left of it at the edge.
    real(dp) function charge(psi)
      real(dp), intent(in) :: psi
      real(dp) :: electrons
      call local(psi, electrons)
      charge = electrons - polytropic_ion_density_ratio(-psi, m%ion_response, m%ion_tau, m%ion_gamma) - offset
    end function charge

    !> Lowest potential above the edge at which the electrons are as many as the ions: zero where they are not fewer at
    !! the edge, that of the wall where they are fewer all the way.
    real(dp) function neutral() result(psi)
      integer, parameter :: steps = 64
      real(dp) :: from, to
      integer :: k
      psi = 0
      if (.not. offset < 0) return
      offset = 0
      do k = 1, steps
        from = psi
        psi = e%a*(real(k, dp)/steps)**2
        if (charge(psi) > 0) exit
      end do
      if (k > steps) return
      to = psi
      do k = 1, 50
        psi = 0.5_dp*(from + to)
        if (charge(psi) > 0) then
          to = psi
        else
          from = psi
        end if
      end do
    end function neutral

    !> Integral of the charge over the potential between the speeds from and to gained since its lower end.
    real(dp) function rise_integral(from, to) result(value)
      real(dp), intent(in) :: from, to
      real(dp) :: speed
      integer :: k
      value = 0
      do k = 1, sub
        speed = from + (to - from)*x(k)
        value = value + (to - from)*w(k)*speed*charge(0.5_dp*(speed**2 - e%b**2) + lift)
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

    !> Density at the potential psi of all the electrons, and of those from the wall that have not left the layer yet.
    subroutine local(psi, electrons, emission)
      real(dp), intent(in) :: psi
      real(dp), intent(out) :: electrons
      real(dp), intent(out), optional :: emission
      real(dp) :: cut, outgoing, turned, held
      ! On the wall side of a valley only the electrons that pass it (faster than b at the edge) come from the edge.
      cut = merge(e%b, sqrt(max(0.0_dp, -2*psi)), wall_side)
      turned = 0
      held = 0
      if (wall_side) call trapped(0.5_dp*e%b**2 + psi, turned, held)
      call crossing(e%u_edges, e%incoming, psi, cut, electrons)
      call crossing(e%q_edges, e%foot, psi, cut, outgoing)
      electrons = electrons + outgoing + turned + held
      if (.not. present(emission)) return
      call crossing(e%q_edges, released, psi, max(cut, e%b), emission)
      emission = emission + turned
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

    !> Density of the emitted electrons that turn before the minimum, y above it. The wall returns its share of them each
    !! time they come back, as it does with the electrons that come from above. In a layer that moves outward over the
    !! surface it holds some of these as well.
    subroutine trapped(y, value, held)
      real(dp), intent(in) :: y
      real(dp), intent(out) :: value, held
      real(dp) :: from, to, energy, cut, p
      integer :: k, l, count
      value = 0
      held = 0
      cut = max(0.0_dp, e%a - y)
      if (m%climb /= 0) then
        call turned_electrons(m, e%a, e%b, incoming, breaks, cut, node, wn, value, held, p)
        return
      end if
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
