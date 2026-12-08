! SPDX-License-Identifier: MIT
!> Fixed far reservoir matched to an electron-replacement outer region (port of presheath.py).
!! The far reservoir is at 0 V and neutral. The outer coordinate is the optical distance from the neutral edge;
!! the sheath profile starts at the wall and stops short of its asymptotic neutral edge.
module sheath_model_presheath_core
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use sheath_model_constants, only: dp, i32, eps0, qe
  use sheath_model_status, only: SHEATH_OK, SHEATH_NO_PHYSICAL_SOLUTION, SHEATH_NUMERICAL_FAILURE
  use sheath_model_fixed_orbits, only: fixed_orbits, returning
  use sheath_model_fixed_results, only: presheath_result, outer_well_seed, fixed_branch_criterion
  use sheath_model_fixed_branch, only: classify_fixed_branch
  use sheath_model_outer_well, only: turning_region, solve_turning_region
  use sheath_model_quadrature, only: scalar_function, brent_root, cumulative_trapezoid
  implicit none
  private
  public :: presheath_solve, interpolate_table

  !> Sheath segment from the wall: heights [m], potentials [V] and fields [V/m].
  type :: sheath_profile
    real(dp), allocatable :: z(:), phi(:), field(:)
  end type sheath_profile

contains

  !> Solve one branch (A, B_out, B_nw, C). B_out may start from a seed; without one, A and B_out start from the
  !! hypothetical neutral valley of the branch criterion. With fixed_wall [V] the wall potential is prescribed and the
  !! wall current is left free; A and B_out then start from the neutral valley below that wall.
  subroutine presheath_solve(model, branch, nodes, far_tau, ratio_tolerance, scan_points, result, status, message, seed, &
      wall_guess, fixed_wall)
    type(fixed_orbits), intent(in) :: model
    character(len=*), intent(in) :: branch
    integer, intent(in) :: nodes, scan_points
    real(dp), intent(in) :: far_tau, ratio_tolerance
    type(presheath_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(outer_well_seed), intent(in), optional :: seed
    real(dp), intent(in), optional :: wall_guess, fixed_wall
    type(fixed_branch_criterion) :: criterion
    type(outer_well_seed) :: start
    real(dp) :: depth, flux
    logical :: found

    select case (trim(branch))
    case ('B_nw')
      call no_well(model, far_tau, result, status, message, wall_guess, fixed_wall)
      return
    case ('C')
      call weak_emission(model, far_tau, result, status, message, fixed_wall)
      return
    end select
    if (present(fixed_wall) .and. trim(branch) == 'B_out') then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'An outer valley needs a positive prescribed wall potential below the ion limit.'
      if (.not. (fixed_wall > 0.0_dp .and. fixed_wall < model%ion_limit)) return
    end if
    if (present(seed)) then
      call outer_well(model, seed, nodes, far_tau, result, status, message, fixed_wall)
      return
    end if
    status = SHEATH_NO_PHYSICAL_SOLUTION
    if (present(fixed_wall)) then
      message = 'No electron-rich valley below the prescribed wall potential.'
      call neutral_depth_at_wall(model, fixed_wall, depth, found)
      if (.not. found) return
    else
      call classify_fixed_branch(model, ratio_tolerance, scan_points, criterion)
      message = 'Could not seed the branch from the hypothetical neutral minimum.'
      if (criterion%neutral_depth_v <= 0.0_dp) return
      depth = criterion%neutral_depth_v
    end if
    if (trim(branch) == 'A') then
      call inside_well(model, depth, far_tau, result, status, message, fixed_wall)
      return
    end if
    if (present(fixed_wall)) then
      flux = model%emission%flux_above(fixed_wall + depth)*model%speed*model%density
    else
      flux = model%escape(depth)*model%speed*model%density
    end if
    start%minimum_depth_v = depth
    start%band_above_minimum_v = 0.035_dp*depth
    start%minimum_tau = 0.04_dp
    start%escaping_flux_m2_s = flux
    call outer_well(model, start, nodes, far_tau, result, status, message, fixed_wall)
    if (status == SHEATH_OK) return
    start%minimum_depth_v = 0.4_dp*depth
    start%band_above_minimum_v = 0.9_dp*depth
    start%minimum_tau = 0.8_dp
    call outer_well(model, start, nodes, far_tau, result, status, message, fixed_wall)
  end subroutine presheath_solve

  !> Deep end of the first depth interval below wall [V] where the valley, with every emitted electron above the
  !! barrier wall + depth escaping, is electron rich; found is false when there is none.
  subroutine neutral_depth_at_wall(model, wall, depth, found)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: wall
    real(dp), intent(out) :: depth
    logical, intent(out) :: found
    real(dp), allocatable :: lows(:), highs(:)
    call model%rich_valleys(wall, lows, highs)
    found = size(highs) > 0
    depth = 0.0_dp
    if (found) depth = highs(1)
  end subroutine neutral_depth_at_wall

  !> Normalized wall current of a valley at depth [V] whose barrier lets out the escaping flux (normalized).
  pure real(dp) function valley_current(model, depth, escaping) result(current)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: depth, escaping
    current = model%influx(depth) - escaping - model%ion_flux
  end function valley_current

  !> First root of f below upper, stepping down by a growing step toward floor; found is false otherwise.
  subroutine first_root_below(f, upper, floor, step0, root, found)
    procedure(scalar_function) :: f
    real(dp), intent(in) :: upper, floor, step0
    real(dp), intent(out) :: root
    logical, intent(out) :: found
    real(dp) :: right, f_right, left, f_left, step
    found = .false.
    root = upper
    right = upper
    f_right = f(upper)
    step = step0
    do while (right > floor)
      left = max(right - step, floor)
      if (left == right) return
      f_left = f(left)
      if (f_left == 0.0_dp .or. (ieee_is_finite(f_left) .and. ieee_is_finite(f_right) .and. &
          sign(1.0_dp, f_left) /= sign(1.0_dp, f_right))) then
        call brent_root(f, left, right, 1e-15_dp, root, found, f_left, f_right)
        return
      end if
      right = left
      f_right = f_left
      step = 1.5_dp*step
    end do
  end subroutine first_root_below

  !> March the outer region from the band or valley toward the far reservoir. Depths psi are positive below 0 V.
  subroutine upward(model, depth, wall, tau_start, psi_start, extent, taus, potentials, max_error, ok, message)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: depth, wall, tau_start, psi_start, extent
    real(dp), allocatable, intent(out) :: taus(:), potentials(:)
    real(dp), intent(out) :: max_error
    logical, intent(out) :: ok
    character(len=*), intent(out) :: message
    real(dp), allocatable :: tau_hist(:), psi_hist(:), history(:), times(:)
    real(dp) :: psi, photo, replacement, reflected, incoming, initial, step, tau, root
    integer :: n

    ok = .false.
    psi = psi_start
    photo = model%photo_density(wall, -psi, depth)
    replacement = model%passing(psi, depth, -1)
    reflected = model%panel(reflected_start, 0.0_dp, sqrt(max(depth - psi, 0.0_dp)))
    incoming = model%passing(psi, 0.0_dp, 1)
    initial = incoming + model%passing(psi, 0.0_dp, -1) + reflected + exp(-tau_start)*(photo - replacement)
    step = 0.002_dp
    max_error = abs(initial - model%ions(-psi))
    tau_hist = [tau_start]
    psi_hist = [psi_start]
    n = 1
    do while (tau_hist(n) < extent .and. psi_hist(n) > 1e-8_dp)
      tau = min(tau_hist(n) + step, extent)
      history = [psi_hist(n), psi_hist(n:1:-1)]
      times = [tau, tau_hist(n:1:-1)]
      call first_root_below(excess, psi_hist(n), 0.0_dp, max(psi_hist(n)*1e-4_dp, 1e-12_dp), root, ok)
      if (.not. ok) then
        write (message, '(a,es10.3)') 'Lost the upward neutral branch at tau=', tau
        return
      end if
      max_error = max(max_error, abs(excess(root)))
      tau_hist = [tau_hist, tau]
      psi_hist = [psi_hist, root]
      n = n + 1
      step = min(0.05_dp, 1.3_dp*step)
    end do
    taus = tau_hist
    potentials = -psi_hist
    ok = .true.
    message = ''
  contains
    real(dp) function reflected_start(v)
      real(dp), intent(in) :: v
      reflected_start = model%wind_difference(psi + v*v)
    end function reflected_start

    real(dp) function excess(p)
      real(dp), intent(in) :: p
      real(dp) :: speed, energy, turn, total, passing_delta, left, right, width
      integer :: k, j
      history(1) = p
      total = 0.0_dp
      left = 0.0_dp
      ! Each panel ends at the next depth in the history or at the valley depth.
      do k = 1, n + 1
        if (k <= n) then
          right = sqrt(max(history(k + 1) - p, 0.0_dp))
        else
          right = sqrt(max(depth - p, 0.0_dp))
        end if
        width = right - left
        if (width == 0.0_dp) cycle
        do j = 1, size(model%x)
          speed = left + width*model%x(j)
          energy = p + speed*speed
          if (k <= n) then
            turn = panel_interpolation(history, times, energy, k)
          else if (energy >= history(n + 1)) then
            turn = times(n + 1)
          else
            turn = interpolate_table(history, times, energy)
          end if
          total = total + model%wind_difference(energy)*exp(turn - tau)*width*model%w(j)
        end do
        left = right
      end do
      passing_delta = model%photo_density(wall, -p, depth) - model%passing(p, depth, -1)
      excess = model%passing(p, 0.0_dp, 1) + model%passing(p, 0.0_dp, -1) + total + exp(-tau)*passing_delta &
          - model%ions(-p)
    end function excess
  end subroutine upward

  !> First root of f below upper where f changes from negative (above the root) to nonnegative (below it), stepping
  !! down by a growing step toward floor; roots where f falls through zero are passed over. found is false otherwise.
  subroutine rising_root_below(f, upper, floor, step0, root, found)
    procedure(scalar_function) :: f
    real(dp), intent(in) :: upper, floor, step0
    real(dp), intent(out) :: root
    logical, intent(out) :: found
    real(dp) :: right, f_right, left, f_left, step
    found = .false.
    root = upper
    right = upper
    f_right = f(upper)
    step = step0
    do while (right > floor)
      left = max(right - step, floor)
      if (left == right) return
      f_left = f(left)
      if (ieee_is_finite(f_left) .and. ieee_is_finite(f_right) .and. f_right < 0.0_dp .and. f_left >= 0.0_dp) then
        if (f_left == 0.0_dp) then
          root = left
          found = .true.
        else
          call brent_root(f, left, right, 1e-15_dp, root, found, f_left, f_right)
        end if
        return
      end if
      right = left
      f_right = f_left
      step = 1.5_dp*step
    end do
  end subroutine rising_root_below

  !> Root of f next to guess where f rises through zero, kept inside (floor, ceiling); found is false otherwise.
  subroutine rising_root_near(f, guess, floor, ceiling, root, found)
    procedure(scalar_function) :: f
    real(dp), intent(in) :: guess, floor, ceiling
    real(dp), intent(out) :: root
    logical, intent(out) :: found
    real(dp) :: near, f_near, far, f_far, step
    logical :: upward
    found = .false.
    root = guess
    f_near = f(guess)
    if (f_near == 0.0_dp) then
      found = .true.
      return
    end if
    if (.not. ieee_is_finite(f_near)) return
    upward = f_near < 0.0_dp
    near = guess
    step = max(abs(guess)*1e-4_dp, 1e-12_dp)
    do
      if (upward) then
        far = min(near + step, ceiling)
      else
        far = max(near - step, floor)
      end if
      if (far == near) return
      f_far = f(far)
      if (.not. ieee_is_finite(f_far)) return
      if (upward .and. f_far >= 0.0_dp) then
        call brent_root(f, near, far, 1e-15_dp, root, found, f_near, f_far)
        return
      end if
      if (.not. upward .and. f_far < 0.0_dp) then
        call brent_root(f, far, near, 1e-15_dp, root, found, f_far, f_near)
        return
      end if
      near = far
      f_near = f_far
      step = 1.5_dp*step
    end do
  end subroutine rising_root_near

  !> Follow the outer neutral potential from a positive edge band [V] toward the far reservoir. While the outer
  !! potential stays positive, no far electron with E >= 0 turns outside the sheath, so the outward electrons only
  !! relax from the edge population toward the far wind; the band -phi <= E < 0 stays trapped at the zero-speed far
  !! value. Reaching 0 V, or a fold of the neutral branch, ends the march with ok false.
  subroutine above_positive_edge(model, depth, wall, band, extent, taus, potentials, max_error, ok, message)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: depth, wall, band, extent
    real(dp), allocatable, intent(out) :: taus(:), potentials(:)
    real(dp), intent(out) :: max_error
    logical, intent(out) :: ok
    character(len=*), intent(out) :: message
    real(dp) :: tau, step, phi, at
    integer :: n

    ok = .false.
    tau = 0.0_dp
    max_error = abs(excess(band))
    taus = [0.0_dp]
    potentials = [band]
    step = 0.002_dp
    n = 1
    do while (taus(n) < extent)
      tau = min(taus(n) + step, extent)
      call rising_root_near(excess, potentials(n), 0.0_dp, 0.95_dp*model%ion_limit, phi, ok)
      if (.not. ok) then
        write (message, '(a,es10.3,a)') 'The outer potential reaches 0 V at tau=', tau, &
            ', where far electrons would turn outside the sheath.'
        return
      end if
      if (abs(phi - potentials(n)) > 0.05_dp*potentials(n) + 1e-12_dp) then
        ok = .false.
        if (step < 1e-7_dp) then
          write (message, '(a,es10.3)') 'The outer neutral branch folds at tau=', taus(n)
          return
        end if
        step = step/4.0_dp
        cycle
      end if
      max_error = max(max_error, abs(excess(phi)))
      taus = [taus, tau]
      potentials = [potentials, phi]
      n = n + 1
      step = min(0.05_dp, 1.3_dp*step)
    end do
    ok = .true.
    message = ''
  contains
    real(dp) function excess(p)
      real(dp), intent(in) :: p
      real(dp) :: steady, edge
      at = p
      steady = model%passing(-p, 0.0_dp, 1) + model%passing(-p, 0.0_dp, -1) + model%trapped_density(p) &
          - model%ions(p)
      edge = model%photo_density(wall, p, depth) - model%passing(-p, depth, -1) &
          + model%panel(reflected, sqrt(p), sqrt(p + depth))
      excess = steady + exp(-tau)*edge
    end function excess

    real(dp) function reflected(v)
      real(dp), intent(in) :: v
      reflected = model%wind_difference(v*v - at)
    end function reflected
  end subroutine above_positive_edge

  !> Branch A: valley inside the collisionless sheath, near the hint from the branch criterion. With fixed_wall the
  !! wall potential is prescribed instead of the zero-current barrier.
  subroutine inside_well(model, depth_hint, extent, result, status, message, fixed_wall)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: depth_hint, extent
    type(presheath_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: fixed_wall
    type(sheath_profile) :: left, right
    real(dp), allocatable :: taus(:), outer(:)
    real(dp) :: depth_left, depth_right, value_left, value_right, window_depth, window_value
    real(dp) :: d, h, band, wall, err, edge, ratio, candidate_depth, candidate_wall
    integer, parameter :: shallow_size = 30, scan_size = shallow_size + 90
    integer :: i, nl, nr
    logical :: ok

    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'No neutral, field-free edge found above the inner valley.'
    depth_left = trial_depth(1)
    call candidate(depth_left, edge, value_left)
    do i = 2, scan_size
      depth_right = trial_depth(i)
      call candidate(depth_right, edge, value_right)
      if (ieee_is_finite(value_left + value_right) .and. &
          (sign(1.0_dp, value_left) /= sign(1.0_dp, value_right))) exit
      ! The edge appears at a depth where the mean excess is positive; a scan step can jump past that window.
      if (.not. ieee_is_finite(value_left) .and. ieee_is_finite(value_right) .and. value_right < 0.0_dp) then
        call boundary_window(depth_left, depth_right, window_depth, window_value)
        if (ieee_is_finite(window_value)) then
          depth_left = window_depth
          value_left = window_value
          exit
        end if
      end if
      ! The edge disappears again where it reaches the far potential; the last depths before that have a negative
      ! mean excess, and a scan step can jump past them as well.
      if (ieee_is_finite(value_left) .and. value_left > 0.0_dp .and. .not. ieee_is_finite(value_right)) then
        call closing_window(depth_left, depth_right, window_depth, window_value)
        if (ieee_is_finite(window_value)) then
          depth_right = window_depth
          value_right = window_value
          exit
        end if
      end if
      depth_left = depth_right
      value_left = value_right
    end do
    if (i > scan_size) return
    call brent_root(candidate_ratio, depth_left, depth_right, 1e-15_dp, d, ok, value_left, value_right)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Inner-valley root search failed.'
    if (.not. ok) return
    call candidate(d, h, ratio)
    band = h - d
    call wall_of(d, wall, ok)
    if (.not. ok) return
    call check_wall(model, wall, -d, status, message)
    if (status /= SHEATH_OK) return
    if (band > 0.0_dp) then
      call above_positive_edge(model, d, wall, band, extent, taus, outer, err, ok, message)
    else
      call upward(model, d, wall, 0.0_dp, -band, extent, taus, outer, err, ok, message)
    end if
    status = SHEATH_NUMERICAL_FAILURE
    if (.not. ok) return
    call sheath_segment(model, surface, -d, wall, 1, .false., .false., left, status, message)
    if (status /= SHEATH_OK) return
    call sheath_segment(model, upstream, -d, band, 1, .true., .false., right, status, message)
    if (status /= SHEATH_OK) return
    nl = size(left%z)
    nr = size(right%z)
    result%sheath_z_m = [left%z(nl) - left%z(nl:1:-1), left%z(nl) + right%z(2:)]
    result%sheath_potential_v = [left%phi(nl:1:-1), right%phi(2:)]
    result%sheath_field_v_m = [left%field(nl:1:-1), -right%field(2:)]
    call finish(model, 'A', wall, band, .true., -d, taus, outer, &
        valley_current(model, d, model%emission%flux_above(wall + d)), err, result, status, message)
  contains
    !> Wall potential for a valley at depth: prescribed, or from the zero-current barrier.
    subroutine wall_of(depth, w, good)
      real(dp), intent(in) :: depth
      real(dp), intent(out) :: w
      logical, intent(out) :: good
      if (present(fixed_wall)) then
        w = fixed_wall
        good = fixed_wall + depth >= 0.0_dp
        return
      end if
      w = 0.0_dp
      good = model%escape(depth) > 0.0_dp .and. model%escape(depth) <= model%source
      if (.not. good) return
      call model%barrier(depth, w, good)
      w = w - depth
    end subroutine wall_of

    !> Valley depths from shallow to the hint; an edge above 0 V can sit over a valley much shallower than the hint.
    real(dp) function trial_depth(i)
      integer, intent(in) :: i
      if (i <= shallow_size) then
        trial_depth = depth_hint*1e-4_dp*(0.4_dp/1e-4_dp)**(real(i - 1, dp)/real(shallow_size, dp))
      else
        trial_depth = depth_hint*(1.0_dp - 0.6_dp*(1e-10_dp/0.6_dp)**(real(i - shallow_size - 1, dp)/89.0_dp))
      end if
    end function trial_depth

    !> Neutral edge height above a valley at depth and the mean charge excess below it. The edge is the first rise
    !! of the excess to zero; an edge above 0 V is searched only when none lies below it.
    subroutine candidate(depth, edge_h, value)
      real(dp), intent(in) :: depth
      real(dp), intent(out) :: edge_h, value
      real(dp) :: h_left, h_right, ex_left, ex_right, w_trial, y, integral, top
      integer :: j
      logical :: found
      edge_h = ieee_value(0.0_dp, ieee_quiet_nan)
      value = edge_h
      call wall_of(depth, w_trial, found)
      if (.not. found) return
      h_left = 0.0_dp
      ex_left = model%upstream_edge_excess(h_left, depth, w_trial)
      do j = 2, 750
        h_right = depth*(real(j - 1, dp)/749.0_dp)**2
        ex_right = model%upstream_edge_excess(h_right, depth, w_trial)
        if (ex_left < 0.0_dp .and. ex_right >= 0.0_dp) exit
        h_left = h_right
        ex_left = ex_right
      end do
      if (j > 750) then
        top = 0.95_dp*model%ion_limit
        do j = 1, 400
          h_right = depth + 1e-12_dp*top*(1e12_dp)**(real(j - 1, dp)/399.0_dp)
          ex_right = model%upstream_edge_excess(h_right, depth, w_trial)
          if (ex_left < 0.0_dp .and. ex_right >= 0.0_dp) exit
          h_left = h_right
          ex_left = ex_right
        end do
        if (j > 400) return
      end if
      candidate_depth = depth
      candidate_wall = w_trial
      call brent_root(edge_excess, h_left, h_right, 1e-15_dp, edge_h, found, ex_left, ex_right)
      if (.not. found) return
      if (edge_h <= depth) then
        integral = 0.0_dp
        do j = 1, size(model%x)
          y = sqrt(edge_h)*model%x(j)
          integral = integral + 2.0_dp*y*model%w(j)*model%upstream_edge_excess(y*y, depth, w_trial)
        end do
        value = sqrt(edge_h)*integral/edge_h
      else
        ! The trapped density has a square-root cusp at 0 V, so integrate each side separately.
        value = (model%panel(edge_excess, 0.0_dp, depth) + model%panel(edge_excess, depth, edge_h))/edge_h
      end if
    end subroutine candidate

    real(dp) function edge_excess(hh)
      real(dp), intent(in) :: hh
      edge_excess = model%upstream_edge_excess(hh, candidate_depth, candidate_wall)
    end function edge_excess

    !> Bisect between a depth without an edge (shallow) and one with a negative mean excess (deep) for a depth with a
    !! positive mean excess; positive_value stays NaN when none is found.
    subroutine boundary_window(shallow, deep, positive_depth, positive_value)
      real(dp), intent(in) :: shallow, deep
      real(dp), intent(out) :: positive_depth, positive_value
      real(dp) :: left, right, mid, e, v
      integer :: j
      positive_depth = shallow
      positive_value = ieee_value(0.0_dp, ieee_quiet_nan)
      left = shallow
      right = deep
      do j = 1, 60
        mid = 0.5_dp*(left + right)
        if (mid == left .or. mid == right) return
        call candidate(mid, e, v)
        if (.not. ieee_is_finite(v)) then
          left = mid
        else if (v < 0.0_dp) then
          right = mid
        else
          positive_depth = mid
          positive_value = v
          return
        end if
      end do
    end subroutine boundary_window

    !> Bisect between a depth with a positive mean excess (shallow) and one without an edge (deep) for a depth with a
    !! negative mean excess; negative_value stays NaN when none is found.
    subroutine closing_window(shallow, deep, negative_depth, negative_value)
      real(dp), intent(in) :: shallow, deep
      real(dp), intent(out) :: negative_depth, negative_value
      real(dp) :: left, right, mid, e, v
      integer :: j
      negative_depth = deep
      negative_value = ieee_value(0.0_dp, ieee_quiet_nan)
      left = shallow
      right = deep
      do j = 1, 60
        mid = 0.5_dp*(left + right)
        if (mid == left .or. mid == right) return
        call candidate(mid, e, v)
        if (.not. ieee_is_finite(v)) then
          right = mid
        else if (v > 0.0_dp) then
          left = mid
        else
          negative_depth = mid
          negative_value = v
          return
        end if
      end do
    end subroutine closing_window

    real(dp) function candidate_ratio(depth)
      real(dp), intent(in) :: depth
      real(dp) :: e
      call candidate(depth, e, candidate_ratio)
    end function candidate_ratio

    real(dp) function surface(hh)
      real(dp), intent(in) :: hh
      surface = model%surface_excess(hh, d, wall)
    end function surface

    real(dp) function upstream(hh)
      real(dp), intent(in) :: hh
      upstream = model%upstream_edge_excess(hh, d, wall)
    end function upstream
  end subroutine inside_well

  !> Branch B_out: valley in the quasi-neutral outer region, from a continuation seed (prescribed wall: fixed_wall).
  subroutine outer_well(model, seed, nodes, extent, result, status, message, fixed_wall)
    type(fixed_orbits), intent(in) :: model
    type(outer_well_seed), intent(in) :: seed
    integer, intent(in) :: nodes
    real(dp), intent(in) :: extent
    type(presheath_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: fixed_wall
    type(turning_region) :: region
    type(sheath_profile) :: inner
    real(dp), allocatable :: far_tau(:), far_phi(:)
    real(dp) :: depth, wall, band, tau_min, err
    integer :: n
    logical :: ok

    status = SHEATH_NUMERICAL_FAILURE
    call solve_turning_region(model, seed, nodes, region, ok, message, fixed_wall)
    if (.not. ok) return
    depth = region%seed%minimum_depth_v
    wall = region%wall
    band = region%seed%band_above_minimum_v - depth
    call check_wall(model, wall, band, status, message)
    if (status /= SHEATH_OK) return
    tau_min = region%seed%minimum_tau
    call upward(model, depth, wall, tau_min, depth, tau_min + extent, far_tau, far_phi, err, ok, message)
    status = SHEATH_NUMERICAL_FAILURE
    if (.not. ok) return
    call monotone_wall(model, band, wall, depth, back, inner, status, message)
    if (status /= SHEATH_OK) return
    n = size(region%tau)
    result%sheath_z_m = inner%z
    result%sheath_potential_v = inner%phi
    result%sheath_field_v_m = inner%field
    result%seed = region%seed
    ! The sample runs from the valley (s = 0) to the band (s = 1); far energies E = -potential ascend reversed.
    result%turning_energy_ev = -region%potential_v(n:1:-1)
    result%turning_tau = region%tau(n:1:-1)
    call finish(model, 'B_out', wall, band, .true., -depth, [region%tau(n:1:-1), far_tau(2:)], &
        [region%potential_v(n:1:-1), far_phi(2:)], region%current, max(err, region%neutrality_error), &
        result, status, message)
  contains
    real(dp) function back(energy)
      real(dp), intent(in) :: energy
      back = region%returning_phase(model, energy)
    end function back
  end subroutine outer_well

  !> Branch B_nw: no valley; the potential falls monotonically from the wall to the far reservoir.
  !! A positive wall_guess first brackets the zero-current wall potential within 0.1% of it, recentring the bracket
  !! on the secant root of the two currents up to twice (within 20% of the guess) before the default scan.
  !! A positive fixed_wall prescribes the wall potential instead, and the wall current is left free.
  subroutine no_well(model, extent, result, status, message, wall_guess, fixed_wall)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: extent
    type(presheath_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: wall_guess, fixed_wall
    type(sheath_profile) :: inner
    real(dp), allocatable :: tau_hist(:), psi_hist(:), grid(:), tau(:), psi(:)
    real(dp) :: g0, far_outward, wall, value, previous_wall, previous_value, residual, err, band, root
    real(dp) :: fraction_now, w_now, t_now, q_now, centre
    real(dp), allocatable :: hist_psi(:), hist_tau(:)
    real(dp) :: memo_q(4), memo_value(4)
    integer :: i, n, m_now, panel_index, n_memo, memo_next, attempt
    logical :: have_previous, found, ok

    g0 = model%wind(0.0_dp, 1)
    far_outward = model%passing(0.0_dp, 0.0_dp, -1)
    grid = [(0.02_dp + 0.96_dp*real(i, dp)/17.0_dp, i=0, 17), (0.981_dp + 0.001_dp*real(i, dp), i=0, 14)]
    have_previous = .false.
    found = .false.
    previous_wall = 0.0_dp
    previous_value = 0.0_dp
    ! Without a valley every far electron reaches the wall and returning electrons only add to them, so the wall
    ! current is at least escape(0) - source: it cannot vanish when every emitted electron escapes at 0 V.
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'Every emitted electron escapes at 0 V, so no monotone outer solution carries zero current.'
    if (.not. present(fixed_wall) .and. model%escape(0.0_dp) > model%source) return
    if (present(fixed_wall)) then
      message = 'A monotone outer solution needs a positive prescribed wall potential.'
      if (.not. fixed_wall > 0.0_dp) return
      wall = fixed_wall
      found = .true.
    else if (present(wall_guess)) then
      if (wall_guess > 0.0_dp .and. ieee_is_finite(wall_guess)) then
        centre = wall_guess
        do attempt = 1, 3
          previous_wall = 0.999_dp*centre
          wall = 1.001_dp*centre
          previous_value = current(previous_wall)
          value = current(wall)
          if (.not. (ieee_is_finite(previous_value) .and. ieee_is_finite(value))) exit
          if (value == 0.0_dp .or. sign(1.0_dp, value) /= sign(1.0_dp, previous_value)) then
            call brent_root(current, previous_wall, wall, 1e-12_dp, root, ok, previous_value, value)
            if (ok) then
              wall = root
              found = .true.
            end if
            exit
          end if
          ! Recentre on the secant root of the pair; give up when it leaves 20% of the guess.
          if (value == previous_value) exit
          centre = wall - value*(wall - previous_wall)/(value - previous_value)
          if (.not. (ieee_is_finite(centre) .and. abs(centre - wall_guess) <= 0.2_dp*wall_guess)) exit
        end do
      end if
    end if
    do i = size(grid), 1, -1
      if (found) exit
      wall = wall_at(grid(i))
      value = ieee_value(0.0_dp, ieee_quiet_nan)
      if (ieee_is_finite(wall)) value = current(wall)
      if (ieee_is_finite(value)) then
        if (have_previous .and. (value == 0.0_dp .or. sign(1.0_dp, value) /= sign(1.0_dp, previous_value))) then
          call brent_root(current, previous_wall, wall, 1e-12_dp, root, ok, previous_value, value)
          if (ok) then
            wall = root
            found = .true.
          end if
          exit
        end if
        have_previous = .true.
        previous_wall = wall
        previous_value = value
      else
        have_previous = .false.
      end if
    end do
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'No current-balanced monotone outer solution found.'
    if (.not. found) return
    call march(wall, residual, err, ok)
    if (.not. ok) return
    n = size(psi_hist)
    psi = psi_hist(n:1:-1)
    tau = tau_hist(n:1:-1)
    band = -psi(1)
    call check_wall(model, wall, band, status, message)
    if (status /= SHEATH_OK) return
    call monotone_wall(model, band, wall, 0.0_dp, back_final, inner, status, message)
    if (status /= SHEATH_OK) return
    result%sheath_z_m = inner%z
    result%sheath_potential_v = inner%phi
    result%sheath_field_v_m = inner%field
    result%turning_energy_ev = psi(:n - 1)
    result%turning_tau = tau(:n - 1)
    call finish(model, 'B_nw', wall, band, .false., 0.0_dp, tau(:n - 1), -psi(:n - 1), residual, err, &
        result, status, message)
  contains
    real(dp) function wall_at(fraction)
      real(dp), intent(in) :: fraction
      real(dp) :: top, w
      logical :: good
      wall_at = ieee_value(0.0_dp, ieee_quiet_nan)
      fraction_now = fraction
      if (density_gap(0.0_dp) <= 0.0_dp) return
      top = 1.0_dp
      do while (density_gap(top) > 0.0_dp .and. top < 1e6_dp)
        top = 2.0_dp*top
      end do
      call brent_root(density_gap, 0.0_dp, top, 1e-14_dp, w, good)
      if (good) wall_at = w
    end function wall_at

    real(dp) function density_gap(w_trial)
      real(dp), intent(in) :: w_trial
      density_gap = model%photo_density(w_trial, 0.0_dp, 0.0_dp) - fraction_now*far_outward
    end function density_gap

    real(dp) function current(w_trial)
      real(dp), intent(in) :: w_trial
      real(dp) :: e
      logical :: good
      call march(w_trial, current, e, good)
      if (.not. good) current = ieee_value(0.0_dp, ieee_quiet_nan)
    end function current

    !> March inward from the far reservoir to tau = 0 and return the zero-current residual at the band.
    subroutine march(w_march, net, error, good)
      real(dp), intent(in) :: w_march
      real(dp), intent(out) :: net, error
      logical, intent(out) :: good
      real(dp) :: floor, p, flux_back
      real(dp), allocatable :: cuts(:)
      good = .false.
      net = 0.0_dp
      error = 0.0_dp
      w_now = w_march
      tau_hist = [extent + 6.0_dp, extent]
      psi_hist = [0.0_dp, 0.0_dp]
      m_now = 2
      do while (tau_hist(m_now) > 0.0_dp)
        t_now = max(0.0_dp, tau_hist(m_now) - merge(0.1_dp, 0.02_dp, tau_hist(m_now) > 1.0_dp))
        floor = max(psi_hist(m_now) - 4.0_dp, -0.999999_dp*model%ion_limit)
        hist_psi = [psi_hist(m_now), psi_hist(m_now:1:-1)]
        hist_tau = [t_now, tau_hist(m_now:1:-1)]
        n_memo = 0
        memo_next = 1
        call step_root(psi_hist(m_now), floor, p, good)
        if (.not. good) return
        error = max(error, abs(march_excess(p)))
        tau_hist = [tau_hist, t_now]
        psi_hist = [psi_hist, p]
        m_now = m_now + 1
      end do
      ! The returning flux at the band uses the history before its own step, as in the Python closure.
      q_now = psi_hist(m_now)
      t_now = tau_hist(m_now)
      hist_psi = [q_now, psi_hist(m_now - 1:1:-1)]
      hist_tau = [t_now, tau_hist(m_now - 1:1:-1)]
      cuts = sqrt(max(psi_hist(m_now:1:-1) - q_now, 0.0_dp))
      flux_back = 0.0_dp
      do panel_index = 1, size(cuts) - 1
        flux_back = flux_back + model%split_panel(back_flux_integrand, cuts(panel_index), cuts(panel_index + 1), &
            -q_now, w_now)
      end do
      net = model%influx(0.0_dp) + flux_back - model%emission%flux_above(w_now + q_now) - model%ion_flux
      good = ieee_is_finite(net)
    end subroutine march

    !> Next depth of the march: the first root of march_excess below the previous depth upper. From the third
    !! marched point on, the bracket is placed around the quadratic extrapolation of the history in tau; it is
    !! accepted only if march_excess keeps the sign of upper down to its top, so a root between upper and the
    !! bracket sends the step back to the downward stepping of first_root_below.
    subroutine step_root(upper, floor, root, good)
      real(dp), intent(in) :: upper, floor
      real(dp), intent(out) :: root
      logical, intent(out) :: good
      real(dp) :: guess, half, low, high, f_upper, f_low, f_high, t1, t2, t3
      integer :: attempt
      good = .false.
      if (m_now >= 4) then
        t1 = tau_hist(m_now - 2)
        t2 = tau_hist(m_now - 1)
        t3 = tau_hist(m_now)
        guess = psi_hist(m_now - 2)*(t_now - t2)*(t_now - t3)/((t1 - t2)*(t1 - t3)) &
            + psi_hist(m_now - 1)*(t_now - t1)*(t_now - t3)/((t2 - t1)*(t2 - t3)) &
            + psi_hist(m_now)*(t_now - t1)*(t_now - t2)/((t3 - t1)*(t3 - t2))
        half = 0.05_dp*(upper - guess)
        if (ieee_is_finite(guess) .and. half > 0.0_dp) then
          f_upper = march_excess(upper)
          do attempt = 1, 3
            high = guess + half
            low = max(guess - half, floor)
            if (.not. (high < upper .and. low < high)) exit
            f_high = march_excess(high)
            if (.not. (ieee_is_finite(f_upper) .and. ieee_is_finite(f_high))) exit
            if (f_high == 0.0_dp) then
              root = high
              good = .true.
              return
            end if
            if (sign(1.0_dp, f_high) /= sign(1.0_dp, f_upper)) exit
            f_low = march_excess(low)
            if (.not. ieee_is_finite(f_low)) exit
            if (f_low == 0.0_dp .or. sign(1.0_dp, f_low) /= sign(1.0_dp, f_high)) then
              call brent_root(march_excess, low, high, 1e-15_dp, root, good, f_low, f_high)
              return
            end if
            if (low == floor) exit
            half = 4.0_dp*half
          end do
        end if
      end if
      call first_root_below(march_excess, upper, floor, max(1e-14_dp, abs(upper)*1e-3_dp), root, good)
    end subroutine step_root

    !> Excess of the next march point at depth q; the last few values of the current step are reused.
    real(dp) function march_excess(q)
      real(dp), intent(in) :: q
      integer :: k
      do k = 1, n_memo
        if (memo_q(k) == q) then
          march_excess = memo_value(k)
          return
        end if
      end do
      march_excess = evaluate_excess(q)
      memo_q(memo_next) = q
      memo_value(memo_next) = march_excess
      memo_next = mod(memo_next, size(memo_q)) + 1
      n_memo = min(n_memo + 1, size(memo_q))
    end function march_excess

    real(dp) function evaluate_excess(q)
      real(dp), intent(in) :: q
      real(dp) :: below, wind, left, right
      q_now = q
      hist_psi(1) = q
      below = 0.0_dp
      left = 0.0_dp
      do panel_index = 1, m_now
        right = sqrt(max(hist_psi(panel_index + 1) - q, 0.0_dp))
        if (left == right) cycle
        below = below + model%split_panel(below_integrand, left, right, -q, w_now)
        left = right
      end do
      wind = model%passing(q, 0.0_dp, 1) + (1.0_dp - exp(-t_now))*(model%passing(q, 0.0_dp, -1) &
          + g0*sqrt(max(-q, 0.0_dp)))
      evaluate_excess = wind + exp(-t_now)*model%photo_density(w_now, -q) + below - model%ions(-q)
    end function evaluate_excess

    real(dp) function below_integrand(v)
      real(dp), intent(in) :: v
      below_integrand = back_at(q_now + v*v)
    end function below_integrand

    real(dp) function back_flux_integrand(v)
      real(dp), intent(in) :: v
      back_flux_integrand = v*back_at(q_now + v*v)
    end function back_flux_integrand

    !> Returning density at far energy for the history table that starts at the current point (q_now, t_now).
    real(dp) function back_at(energy)
      real(dp), intent(in) :: energy
      real(dp) :: turn
      turn = panel_interpolation(hist_psi, hist_tau, energy, panel_index)
      back_at = returning(model%photo(energy, w_now), g0, g0, turn, t_now)
    end function back_at

    real(dp) function back_final(energy)
      real(dp), intent(in) :: energy
      real(dp) :: turn
      turn = interpolate_table(psi, tau, energy)
      back_final = returning(model%photo(energy, wall), g0, g0, turn, 0.0_dp)
    end function back_final
  end subroutine no_well

  !> Branch C: negative wall with every emitted electron escaping (at the prescribed fixed_wall < 0 if present).
  !! The sheath edge is the first point above the wall where the charge turns from ion rich to neutral, so that the
  !! field vanishes there; an electron-rich layer at the wall (a plane just above a valley) lies inside the sheath
  !! and only lowers the wall field. When it would need an imaginary wall field, the first integral is negative and
  !! the valley lies above the wall (branch A).
  subroutine weak_emission(model, extent, result, status, message, fixed_wall)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: extent
    type(presheath_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: fixed_wall
    type(sheath_profile) :: inner
    real(dp), allocatable :: taus(:), outer(:)
    real(dp) :: top, d, edge, err
    integer :: n
    logical :: ok

    status = SHEATH_NO_PHYSICAL_SOLUTION
    if (present(fixed_wall)) then
      message = 'A wall with every emitted electron escaping needs a negative prescribed potential.'
      if (.not. fixed_wall < 0.0_dp) return
      d = -fixed_wall
    else
      top = 1.0_dp
      do while (balance(top) > 0.0_dp .and. top < 1e12_dp)
        top = 2.0_dp*top
      end do
      message = 'No negative wall potential balances the fixed reservoir and source.'
      if (balance(0.0_dp) <= 0.0_dp .or. balance(top) >= 0.0_dp) return
      call brent_root(balance, 0.0_dp, top, 1e-13_dp, d, ok)
      if (.not. ok) return
    end if
    call rising_root_below(edge_excess, d, 0.0_dp, max(d*1e-5_dp, 1e-12_dp), edge, ok)
    message = 'No negative-potential neutral edge found above the wall.'
    if (.not. ok .or. edge >= d) return
    call upward(model, d, -d, 0.0_dp, edge, extent, taus, outer, err, ok, message)
    status = SHEATH_NUMERICAL_FAILURE
    if (.not. ok) return
    call sheath_segment(model, inner_excess, -edge, -d, -1, .false., .true., inner, status, message)
    if (status /= SHEATH_OK) return
    n = size(inner%z)
    result%sheath_z_m = inner%z(n) - inner%z(n:1:-1)
    result%sheath_potential_v = inner%phi(n:1:-1)
    result%sheath_field_v_m = -inner%field(n:1:-1)
    call finish(model, 'C', -d, -edge, .true., -d, taus, outer, balance(d), err, result, status, message)
  contains
    real(dp) function balance(depth)
      real(dp), intent(in) :: depth
      balance = model%escape(depth) - model%source
    end function balance

    real(dp) function edge_excess(psi)
      real(dp), intent(in) :: psi
      edge_excess = model%upstream_edge_excess(d - psi, d, -d)
    end function edge_excess

    real(dp) function inner_excess(x)
      real(dp), intent(in) :: x
      inner_excess = -model%upstream_edge_excess(d - edge - x, d, -d)
    end function inner_excess
  end subroutine weak_emission

  subroutine check_wall(model, wall, lower, status, message)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: wall, lower
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    status = SHEATH_OK
    message = ''
    if (lower < wall .and. wall < model%ion_limit) return
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'Wall is outside the unblocked positive-drop ion fluid branch.'
  end subroutine check_wall

  !> Monotone sheath from the band up to the wall with returning electrons given by back(E).
  subroutine monotone_wall(model, band, wall, depth, back, profile, status, message)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: band, wall, depth
    procedure(scalar_function) :: back
    type(sheath_profile), intent(out) :: profile
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(sheath_profile) :: raw
    real(dp) :: phi_now
    integer :: n
    phi_now = 0.0_dp
    call sheath_segment(model, excess, band, wall, 1, .false., .true., raw, status, message)
    if (status /= SHEATH_OK) return
    n = size(raw%z)
    profile%z = raw%z(n) - raw%z(n:1:-1)
    profile%phi = raw%phi(n:1:-1)
    profile%field = raw%field(n:1:-1)
  contains
    real(dp) function excess(delta)
      real(dp), intent(in) :: delta
      real(dp) :: phi, zero, low, top, middle, ret, photo
      phi = band + delta
      zero = sqrt(max(phi, delta))
      low = sqrt(delta)
      top = sqrt(phi + depth)
      middle = min(max(zero, low), top)
      phi_now = phi
      ret = model%split_panel(integrand, low, middle, phi, wall) + model%split_panel(integrand, middle, top, phi, wall)
      photo = model%photo_density(wall, phi) + model%photo_density(wall, phi, high=-band)
      excess = model%passing(-phi, depth, 1) + photo + ret - model%ions(phi)
    end function excess

    real(dp) function integrand(v)
      real(dp), intent(in) :: v
      integrand = back(v*v - phi_now)
    end function integrand
  end subroutine monotone_wall

  !> Poisson first integral of a segment from start toward end on a square-root grid.
  subroutine sheath_segment(model, excess, start, end, direction, asymptotic, asymptotic_start, profile, status, message)
    type(fixed_orbits), intent(in) :: model
    procedure(scalar_function) :: excess
    real(dp), intent(in) :: start, end
    integer, intent(in) :: direction
    logical, intent(in) :: asymptotic, asymptotic_start
    type(sheath_profile), intent(out) :: profile
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer, parameter :: points = 1800
    real(dp) :: y(points), density(points), field_squared(points), coarse((points + 1)/2), factor, floor
    real(dp), allocatable :: e(:), yy(:), integrand(:)
    integer :: i, first, last

    do i = 1, points
      y(i) = sqrt(abs(end - start))*real(i - 1, dp)/real(points - 1, dp)
      density(i) = excess(y(i)*y(i))
    end do
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Collisionless segment has a non-finite charge density.'
    if (.not. all(ieee_is_finite(density))) return
    factor = 2.0_dp*qe*model%density/eps0
    field_squared = factor*cumulative_trapezoid(2.0_dp*y*density, y)
    ! The field vanishes at a neutral edge, where only the trapezoid error is left. The half-resolution sum measures
    ! that error, so a weak-field sheath is not rejected for it.
    coarse = factor*cumulative_trapezoid(2.0_dp*y(1:points:2)*density(1:points:2), y(1:points:2))
    floor = max(2e-9_dp, maxval(abs(field_squared))*1e-8_dp, &
        4.0_dp*maxval(abs(field_squared(1:points:2) - coarse))/3.0_dp)
    message = 'Poisson first integral is negative on the collisionless segment.'
    if (minval(field_squared) < -floor) return
    first = 1
    last = points
    if (asymptotic) last = points - 4
    if (asymptotic_start) first = 9
    e = sqrt(max(field_squared(first:last), 0.0_dp))
    yy = y(first:last)
    message = 'Collisionless segment has an unresolved zero field.'
    if (any(e(2:) <= 0.0_dp) .or. (asymptotic_start .and. e(1) <= 0.0_dp)) return
    allocate (integrand(size(e)))
    integrand(2:) = 2.0_dp*yy(2:)/e(2:)
    if (yy(1) /= 0.0_dp) then
      integrand(1) = 2.0_dp*yy(1)/e(1)
    else
      integrand(1) = integrand(2)
    end if
    profile%z = cumulative_trapezoid(integrand, yy)
    profile%phi = start + direction*yy*yy
    profile%field = e
    status = SHEATH_OK
    message = ''
  end subroutine sheath_segment

  subroutine finish(model, branch, wall, band, has_minimum, minimum, taus, outer, current, error, result, status, message)
    type(fixed_orbits), intent(in) :: model
    character(len=*), intent(in) :: branch
    real(dp), intent(in) :: wall, band, minimum, taus(:), outer(:), current, error
    logical, intent(in) :: has_minimum
    type(presheath_result), intent(inout) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    result%valid = .true.
    result%branch = branch
    result%wall_potential_v = wall
    result%band_potential_v = band
    result%has_minimum = has_minimum
    result%minimum_potential_v = minimum
    result%outer_tau = taus
    result%outer_potential_v = outer
    result%current_residual_a_m2 = current*qe*model%speed*model%density
    result%outer_neutrality_residual_m3 = error*model%density
    result%wall_field_v_m = result%sheath_field_v_m(1)
    status = SHEATH_OK
    message = ''
  end subroutine finish

  !> Each history panel lies between two known knots. At rounded endpoints, let the table choose the side.
  pure real(dp) function panel_interpolation(xp, fp, x, k) result(value)
    real(dp), intent(in) :: xp(:), fp(:), x
    integer, intent(in) :: k
    if (x > xp(k) .and. x < xp(k + 1)) then
      value = fp(k) + (fp(k + 1) - fp(k))*(x - xp(k))/(xp(k + 1) - xp(k))
    else
      value = interpolate_table(xp, fp, x)
    end if
  end function panel_interpolation

  !> Linear interpolation clamped to the table ends (numpy.interp); xp ascending.
  pure real(dp) function interpolate_table(xp, fp, x) result(value)
    real(dp), intent(in) :: xp(:), fp(:), x
    integer :: lo, hi, mid, n
    n = size(xp)
    if (x <= xp(1)) then
      value = fp(1)
      return
    end if
    if (x >= xp(n)) then
      value = fp(n)
      return
    end if
    lo = 1
    hi = n
    do while (hi - lo > 1)
      mid = (lo + hi)/2
      if (x >= xp(mid)) then
        lo = mid
      else
        hi = mid
      end if
    end do
    if (xp(lo + 1) == xp(lo)) then
      value = fp(lo + 1)
    else
      value = fp(lo) + (fp(lo + 1) - fp(lo))*(x - xp(lo))/(xp(lo + 1) - xp(lo))
    end if
  end function interpolate_table

end module sheath_model_presheath_core
