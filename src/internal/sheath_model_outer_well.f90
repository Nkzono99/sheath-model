! SPDX-License-Identifier: MIT
!> Quasi-neutral collocation between an outer valley and the sheath edge (port of _outer_well.py).
!! The potential nodes are fixed between the valley and the edge band, on a cosine grid of s = sqrt((depth - psi)/gap),
!! and their distances tau are unknown, which resolves the fold of the neutral curve at the edge. The profile is
!! linear in tau between nodes for the replacement exponents; a cubic spline through the nodes carries the fold
!! condition and the monotonicity check. The other unknowns are log depth, log gap and log barrier; the equations are
!! neutrality at the nodes, the edge fold and zero wall current. At a prescribed wall potential the barrier is
!! wall + depth and the current equation is dropped. With the conserving replacement every interval between nodes also
!! has an amplitude of the replacement targets, set by the same electron flux at every node.
module sheath_model_outer_well
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, pi
  use sheath_model_search, only: sheath_search_options
  use sheath_model_numerics, only: solve_guarded_system
  use sheath_model_fixed_orbits, only: fixed_orbits
  use sheath_model_fixed_results, only: outer_well_seed
  use sheath_model_outer_kinetics, only: outer_returns, profile_returns
  use sheath_model_quadrature, only: cubic_spline, build_cubic_spline, sort_unique
  implicit none
  private
  public :: turning_region, solve_turning_region, interpolate

  !> Turning path tau(s) on the valley-to-band coordinate s in [0, 1].
  type :: turning_path
    logical :: split = .false.
    real(dp) :: cross = 0.0_dp
    type(cubic_spline) :: whole, left, right
  contains
    procedure :: tau => path_tau
    procedure :: fold => path_fold
    procedure :: extrema => path_extrema
  end type turning_path

  !> Solved wall side of an outer valley: the collocation nodes from the sheath edge (tau = 0) to the valley, and the
  !! return law of that profile. amplitude holds the amplitudes of the replacement targets on the intervals between the
  !! nodes, from the edge, when they were solved (conserve).
  type :: turning_region
    type(outer_well_seed) :: seed
    logical :: collapsed = .false.
    real(dp) :: wall = 0.0_dp
    real(dp) :: current = 0.0_dp
    real(dp) :: neutrality_error = 0.0_dp
    real(dp), allocatable :: potential_v(:), tau(:), amplitude(:)
    type(outer_returns) :: returns
  end type turning_region

contains

  pure function cosine_mesh(nodes) result(mesh)
    integer, intent(in) :: nodes
    real(dp) :: mesh(nodes)
    integer :: i
    do i = 1, nodes
      mesh(i) = (1.0_dp - cos(pi*real(i - 1, dp)/real(nodes - 1, dp)))/2.0_dp
    end do
  end function cosine_mesh

  !> Collocation points: a cosine mesh, or two meshes split at the 0 V crossing s = sqrt(depth/gap).
  pure function grid_points(nodes, split, depth, gap) result(points)
    integer, intent(in) :: nodes
    logical, intent(in) :: split
    real(dp), intent(in) :: depth, gap
    real(dp) :: points(nodes)
    real(dp) :: cross
    integer :: split_at
    if (.not. split) then
      points = cosine_mesh(nodes)
      return
    end if
    split_at = 2*nodes/3
    cross = sqrt(depth/gap)
    points(:split_at + 1) = cross*cosine_mesh(split_at + 1)
    points(split_at + 2:) = cross + (1.0_dp - cross)*right_tail(nodes - split_at)
  contains
    pure function right_tail(m) result(values)
      integer, intent(in) :: m
      real(dp) :: values(m - 1)
      real(dp) :: mesh(m)
      mesh = cosine_mesh(m)
      values = mesh(2:)**2
    end function right_tail
  end function grid_points

  subroutine build_path(nodes, split, depth, gap, tau, path)
    integer, intent(in) :: nodes
    logical, intent(in) :: split
    real(dp), intent(in) :: depth, gap, tau(nodes)
    type(turning_path), intent(out) :: path
    integer :: split_at
    path%split = split
    if (.not. split) then
      call build_cubic_spline(cosine_mesh(nodes), tau, path%whole)
      return
    end if
    split_at = 2*nodes/3
    path%cross = sqrt(depth/gap)
    call build_cubic_spline(cosine_mesh(split_at + 1), tau(:split_at + 1), path%left)
    call build_cubic_spline(cosine_mesh(nodes - split_at), tau(split_at + 1:), path%right)
  end subroutine build_path

  real(dp) function path_tau(self, s) result(value)
    class(turning_path), intent(in) :: self
    real(dp), intent(in) :: s
    if (.not. self%split) then
      value = self%whole%value(s)
    else if (s <= self%cross) then
      value = self%left%value(min(s/self%cross, 1.0_dp))
    else
      value = self%right%value(sqrt(max((s - self%cross)/(1.0_dp - self%cross), 0.0_dp)))
    end if
  end function path_tau

  !> d tau/ds at the band (s = 1).
  real(dp) function path_fold(self) result(value)
    class(turning_path), intent(in) :: self
    if (.not. self%split) then
      value = self%whole%slope(1.0_dp)
    else
      value = self%right%slope(1.0_dp)/(2.0_dp*(1.0_dp - self%cross))
    end if
  end function path_fold

  function path_extrema(self) result(points)
    class(turning_path), intent(in) :: self
    real(dp), allocatable :: points(:)
    if (.not. self%split) then
      points = self%whole%slope_roots()
    else
      points = [self%cross*self%left%slope_roots(), self%cross, self%cross + (1.0_dp - self%cross)*self%right%slope_roots()**2]
    end if
  end function path_extrema

  !> Net electron excess at the potential nodes s, normalized wall current and the return law of a trial path.
  !! amplitude scales the replacement targets on the intervals, counted from the edge.
  subroutine moments(orbits, path, s, depth, gap, wall, excess, current, returns, amplitude)
    type(fixed_orbits), intent(in) :: orbits
    type(turning_path), intent(in) :: path
    real(dp), intent(in) :: s(:), depth, gap, wall
    real(dp), intent(out) :: excess(size(s)), current
    type(outer_returns), intent(out) :: returns
    real(dp), intent(in), optional :: amplitude(:)
    real(dp) :: tau(size(s)), potential(size(s))
    integer :: i, n
    n = size(s)
    do i = 1, n
      tau(i) = path%tau(s(i))
    end do
    potential = gap*s*s - depth
    call profile_returns(orbits, tau(n:1:-1), potential(n:1:-1), 1.0_dp, wall, potential(n), returns, amplitude)
    do i = 1, n
      excess(i) = returns%node_density(orbits, n + 1 - i) - orbits%ions(potential(i))
    end do
    current = returns%wall_flux(orbits) - orbits%emission%flux_above(wall - potential(n)) - orbits%ion_flux
  end subroutine moments

  !> Solve neutrality, the edge fold and the wall current for the turning path from a seed. With wall [V] the
  !! barrier is wall + depth and the wall current is left free (the current equation and log barrier are dropped).
  !! The path is solved in units of the seed's minimum distance, so a thin turning region keeps its resolution:
  !! first as logarithms of its node increments, which keeps the nodes ordered and avoids spurious reversed roots,
  !! then as the node distances themselves, which converge better from a seed close to a very thin region.
  !!
  !! With conserve the amplitude of every interval is solved as well, from the same electron flux at every node as at
  !! the edge. The wall equation sets that flux; comparing every node with the ion flux instead would mix the
  !! quadratures of the wall and the node fluxes, and a thin interval answers their difference with a large amplitude.
  recursive subroutine solve_turning_region(orbits, seed, nodes, region, ok, message, wall, conserve)
    type(fixed_orbits), intent(in) :: orbits
    type(outer_well_seed), intent(in) :: seed
    integer, intent(in) :: nodes
    type(turning_region), intent(out) :: region
    logical, intent(out) :: ok
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: wall
    logical, intent(in), optional :: conserve
    type(sheath_search_options) :: options
    type(outer_well_seed) :: next
    type(turning_path) :: path
    real(dp), allocatable :: s0(:), tau0(:), increments(:), levels(:), start(:), solution(:), sample(:), smooth(:)
    real(dp), allocatable :: mesh(:), tau(:), excess(:), extrema(:)
    real(dp) :: d0, gap0, b0, depth, gap, barrier, norm, reversal, current, peak, unit
    integer :: iterations, n, base, i
    logical :: split, converged, prescribed, logarithmic, conserving, has_path

    ok = .false.
    prescribed = present(wall)
    conserving = .false.
    if (present(conserve)) conserving = conserve
    d0 = seed%minimum_depth_v
    gap0 = seed%band_above_minimum_v
    split = gap0 > d0
    unit = seed%minimum_tau
    s0 = grid_points(nodes, split, d0, gap0)
    allocate (tau0(nodes - 1))
    tau0 = seed%minimum_tau*(1.0_dp - s0(:nodes - 1))**2
    has_path = .false.
    if (allocated(seed%path_coordinate)) has_path = size(seed%path_coordinate) > 1
    if (has_path) then
      do i = 1, nodes - 1
        tau0(i) = interpolate(seed%path_coordinate, seed%path_tau, s0(i))
      end do
    end if
    increments = tau0 - [tau0(2:), 0.0_dp]
    if (any(increments <= 0.0_dp) .and. has_path) then
      ! An accepted path may reverse by up to 1e-3 of its length; start from the parabola then.
      tau0 = seed%minimum_tau*(1.0_dp - s0(:nodes - 1))**2
      increments = tau0 - [tau0(2:), 0.0_dp]
    end if
    message = 'The outer-well seed path must decrease toward the edge.'
    if (any(increments <= 0.0_dp)) return
    if (prescribed) then
      message = 'An outer valley needs a positive prescribed wall potential below the ion limit.'
      if (.not. (wall > 0.0_dp .and. wall < orbits%ion_limit)) return
      base = nodes + 1
      levels = [log(d0), log(gap0)]
    else
      base = nodes + 2
      call orbits%emission%barrier(seed%escaping_flux_m2_s/(orbits%speed*orbits%density), b0, converged)
      message = 'Outer-well seed has no positive escaping flux.'
      if (.not. converged) return
      levels = [log(d0), log(gap0), log(max(b0, 1.001_dp*d0))]
    end if
    n = base
    if (conserving) then
      n = base + nodes - 1
      levels = [levels, (1.0_dp, i=1, nodes - 1)]
    end if
    options%residual_tolerance = 1e-11_dp
    options%max_iterations = 100
    options%max_backtracks = 30
    allocate (solution(n))
    ! Quadrature noise leaves about 1e-9 of the far density in a thin turning region.
    logarithmic = .true.
    start = [log(increments/unit), levels]
    call solve_guarded_system(n, start, residual, options, solution, norm, iterations, converged)
    if (.not. (norm <= 1e-8_dp)) then
      logarithmic = .false.
      start = [tau0/unit, levels]
      call solve_guarded_system(n, start, residual, options, solution, norm, iterations, converged)
    end if
    message = 'Outer minimum collocation did not converge.'
    if (.not. (norm <= 1e-8_dp)) return
    depth = exp(solution(nodes))
    gap = exp(solution(nodes + 1))
    ! A vanishing turning region is the A solution. Test its gap before
    ! checking the ordering of distances along this degenerate path.
    region%collapsed = gap <= 1e-9_dp*depth
    if (region%collapsed) then
      message = 'The fold edge lies on the outer valley (the A solution).'
      return
    end if
    if (prescribed) then
      barrier = wall + depth
    else
      barrier = exp(solution(nodes + 2))
    end if
    call build_path(nodes, split, depth, gap, nodes_tau(solution(:nodes - 1)), path)
    mesh = grid_points(nodes, split, depth, gap)
    allocate (tau(nodes))
    do i = 1, nodes
      tau(i) = path%tau(mesh(i))
    end do
    next%minimum_depth_v = depth
    next%band_above_minimum_v = gap
    next%minimum_tau = tau(1)
    next%escaping_flux_m2_s = orbits%emission%flux_above(barrier)*orbits%speed*orbits%density
    next%path_coordinate = mesh
    next%path_tau = tau
    if (.not. split .and. gap > depth) then
      call solve_turning_region(orbits, next, nodes, region, ok, message, wall, conserve)
      return
    end if
    extrema = path%extrema()
    sample = sort_unique([(real(i, dp)/real(4*nodes - 1, dp), i=0, 4*nodes - 1), mesh, &
        pack(extrema, ieee_is_finite(extrema))])
    allocate (smooth(size(sample)))
    do i = 1, size(sample)
      smooth(i) = path%tau(sample(i))
    end do
    reversal = max(0.0_dp, maxval(tau(2:) - tau(:nodes - 1)))
    peak = -huge(1.0_dp)
    do i = size(smooth), 1, -1
      peak = max(peak, smooth(i))
      reversal = max(reversal, peak - smooth(i))
    end do
    ! The spline wiggles between nodes by about 1e-4 of a thin region; a spurious root reverses by a percent.
    message = 'Outer minimum path reverses in tau.'
    if (tau(1) <= 0.0_dp .or. reversal > 1e-3_dp*tau(1)) return
    allocate (excess(nodes))
    if (conserving) then
      region%amplitude = solution(base + 1:)
      call moments(orbits, path, mesh, depth, gap, barrier - depth, excess, current, region%returns, region%amplitude)
    else
      call moments(orbits, path, mesh, depth, gap, barrier - depth, excess, current, region%returns)
    end if
    region%seed = next
    region%wall = barrier - depth
    region%potential_v = gap*mesh(nodes:1:-1)**2 - depth
    region%tau = tau(nodes:1:-1)
    region%current = current
    region%neutrality_error = maxval(abs(excess))
    ok = .true.
    message = ''
  contains
    !> Node distances from the path unknowns, ending at the edge (tau = 0).
    function nodes_tau(path_pars) result(values)
      real(dp), intent(in) :: path_pars(:)
      real(dp) :: values(size(path_pars) + 1)
      integer :: k
      values(size(values)) = 0.0_dp
      if (logarithmic) then
        do k = size(path_pars), 1, -1
          values(k) = values(k + 1) + unit*exp(path_pars(k))
        end do
      else
        values(:size(path_pars)) = unit*path_pars
      end if
    end function nodes_tau

    subroutine residual(pars, f, valid)
      real(dp), intent(in) :: pars(:)
      real(dp), intent(out) :: f(:)
      logical, intent(out) :: valid
      type(turning_path) :: trial
      type(outer_returns) :: returns
      real(dp), allocatable :: flux(:)
      real(dp) :: d, g, b, ex(nodes), cur
      valid = .false.
      f = 1e3_dp
      if (.not. all(ieee_is_finite(pars))) return
      if (maxval(abs(pars(:nodes - 1))) > 60.0_dp .or. any(abs(pars(nodes:base)) > 27.0_dp)) return
      d = exp(pars(nodes))
      g = exp(pars(nodes + 1))
      if (prescribed) then
        b = wall + d
      else
        b = exp(pars(nodes + 2))
      end if
      if (g - d >= orbits%ion_limit .or. b <= d .or. (split .and. g <= d)) return
      if (conserving) then
        if (.not. (minval(pars(base + 1:)) > 0.0_dp .and. maxval(pars(base + 1:)) <= 3.0_dp)) return
      end if
      call build_path(nodes, split, d, g, nodes_tau(pars(:nodes - 1)), trial)
      if (conserving) then
        call moments(orbits, trial, grid_points(nodes, split, d, g), d, g, b - d, ex, cur, returns, pars(base + 1:))
      else
        call moments(orbits, trial, grid_points(nodes, split, d, g), d, g, b - d, ex, cur, returns)
      end if
      f(:nodes) = ex
      f(nodes + 1) = trial%fold()/unit
      if (.not. prescribed) f(nodes + 2) = cur
      if (conserving) then
        call returns%node_fluxes(orbits, flux)
        f(base + 1:) = flux(2:) - flux(1)
      end if
      valid = all(ieee_is_finite(f))
    end subroutine residual
  end subroutine solve_turning_region

  !> Linear interpolation clamped to the table ends (numpy.interp).
  pure real(dp) function interpolate(xp, fp, x) result(value)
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
    value = fp(lo) + (fp(lo + 1) - fp(lo))*(x - xp(lo))/(xp(lo + 1) - xp(lo))
  end function interpolate

end module sheath_model_outer_well
