! SPDX-License-Identifier: MIT
!> Quasi-neutral collocation between an outer valley and the sheath edge (port of _outer_well.py).
!! The unknowns are the optical distances tau(s) on a cosine grid of s = sqrt((depth - psi)/gap), and log depth,
!! log gap and log barrier. The equations are neutrality at the nodes, the edge fold and zero wall current. At a
!! prescribed wall potential the barrier is wall + depth and the current equation is dropped.
module sheath_model_outer_well
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, pi
  use sheath_model_search, only: sheath_search_options
  use sheath_model_numerics, only: solve_guarded_system
  use sheath_model_fixed_orbits, only: fixed_orbits, relax, returning
  use sheath_model_fixed_results, only: outer_well_seed
  use sheath_model_quadrature, only: cubic_spline, build_cubic_spline, sort_unique
  implicit none
  private
  public :: turning_region, solve_turning_region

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

  type :: turning_sample
    real(dp) :: coordinate, speed, weight, outward, inward, photo
  end type turning_sample

  type :: turning_node
    real(dp) :: coordinate, photo_pass, inward_pass, outward_pass, ions
    type(turning_sample), allocatable :: samples(:)
  end type turning_node

  !> The quadrature and orbit populations are common to all tau-only perturbations of a path.
  type :: turning_moment_cache
    real(dp) :: depth, gap, wall
    type(turning_node), allocatable :: nodes(:)
  end type turning_moment_cache

  !> Solved wall side of an outer valley.
  type :: turning_region
    type(outer_well_seed) :: seed
    real(dp) :: wall = 0.0_dp
    real(dp) :: current = 0.0_dp
    real(dp) :: neutrality_error = 0.0_dp
    real(dp), allocatable :: potential_v(:), tau(:)
    type(turning_path) :: path
  contains
    procedure :: returning_phase => region_returning_phase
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

  !> Normalized outward and inward replacement targets at far energy E below an outer valley of depth.
  subroutine targets(orbits, energy, depth, outward, inward)
    type(fixed_orbits), intent(in) :: orbits
    real(dp), intent(in) :: energy, depth
    real(dp), intent(out) :: outward, inward
    call orbits%targets(energy, depth, outward, inward)
  end subroutine targets

  !> Net electron excess at points s and normalized wall current for a trial path.
  subroutine moments(orbits, path, s, depth, gap, wall, excess, current, cache)
    type(fixed_orbits), intent(in) :: orbits
    type(turning_path), intent(in) :: path
    real(dp), intent(in) :: s(:), depth, gap, wall
    real(dp), intent(out) :: excess(size(s)), current
    type(turning_moment_cache), optional, target, intent(inout) :: cache
    type(turning_node), target :: scratch
    type(turning_node), pointer :: node
    real(dp), allocatable :: energies(:)
    real(dp) :: back_flux, min_psi
    integer :: i
    integer, parameter :: max_cached_samples = 750000
    logical :: reuse, store

    reuse = .false.
    if (present(cache)) then
      if (allocated(cache%nodes)) then
        reuse = cache%depth == depth .and. cache%gap == gap .and. cache%wall == wall
        if (.not. reuse) deallocate (cache%nodes)
      end if
    end if
    if (.not. reuse) then
      min_psi = minval(depth - gap*s*s)
      energies = [0.0_dp, orbits%emission%breaks(wall, min_psi, depth)]
      if (present(cache)) then
        ! Keep memory bounded for very high orders or many bin edges. Those grids can stream node by node.
        if (size(s) <= max_cached_samples/size(orbits%x)/(size(energies) + 1)) then
          allocate (cache%nodes(size(s)))
          cache%depth = depth
          cache%gap = gap
          cache%wall = wall
        end if
      end if
    end if
    store = .false.
    if (present(cache)) store = allocated(cache%nodes)
    do i = 1, size(s)
      node => scratch
      if (store) node => cache%nodes(i)
      if (.not. reuse) call prepare_node(orbits, s(i), depth, gap, wall, energies, node)
      call node_moments(path, node, excess(i), back_flux)
    end do
    current = orbits%influx(depth) + back_flux - orbits%emission%flux_above(wall + depth - gap) - orbits%ion_flux
  end subroutine moments

  subroutine prepare_node(orbits, s, depth, gap, wall, energies, node)
    type(fixed_orbits), intent(in) :: orbits
    real(dp), intent(in) :: s, depth, gap, wall, energies(:)
    type(turning_node), intent(out) :: node
    real(dp), allocatable :: angles(:)
    real(dp) :: psi, cutoff_speed, scale, lo, hi, angle, energy
    integer :: k, j, point

    node%coordinate = s
    psi = depth - gap*s*s
    cutoff_speed = sqrt(gap)*s
    node%photo_pass = orbits%photo_density(wall, -psi, depth)
    node%inward_pass = orbits%passing(psi, depth, 1)
    node%outward_pass = orbits%passing(psi, depth, -1)
    node%ions = orbits%ions(-psi)
    scale = max(cutoff_speed, 1e-100_dp)
    angles = sort_unique([0.0_dp, asin(min(max(sqrt(max(energies - psi, 0.0_dp))/scale, 0.0_dp), 1.0_dp)), pi/2.0_dp])
    allocate (node%samples((size(angles) - 1)*size(orbits%x)))
    point = 0
    do k = 1, size(angles) - 1
      lo = angles(k)
      hi = angles(k + 1)
      do j = 1, size(orbits%x)
        point = point + 1
        angle = lo + (hi - lo)*orbits%x(j)
        associate (sample => node%samples(point))
          sample%speed = cutoff_speed*sin(angle)
          energy = psi + sample%speed*sample%speed
          sample%weight = cutoff_speed*cos(angle)*(hi - lo)*orbits%w(j)
          sample%coordinate = s*cos(angle)
          call targets(orbits, energy, depth, sample%outward, sample%inward)
          sample%photo = orbits%photo(energy, wall)
        end associate
      end do
    end do
  end subroutine prepare_node

  subroutine node_moments(path, node, excess, back_flux)
    type(turning_path), intent(in) :: path
    type(turning_node), intent(in) :: node
    real(dp), intent(out) :: excess, back_flux
    real(dp) :: tau, passing, density, turn, outward, incoming
    integer :: j
    tau = path%tau(node%coordinate)
    passing = node%inward_pass + relax(node%photo_pass, node%outward_pass, tau)
    density = 0.0_dp
    back_flux = 0.0_dp
    do j = 1, size(node%samples)
      associate (sample => node%samples(j))
        turn = path%tau(sample%coordinate)
        outward = relax(sample%photo, sample%outward, tau)
        incoming = returning(sample%photo, sample%outward, sample%inward, turn, tau)
        density = density + sample%weight*(outward + incoming)
        back_flux = back_flux + sample%weight*sample%speed*incoming
      end associate
    end do
    excess = passing + density - node%ions
  end subroutine node_moments

  !> Solve neutrality, the edge fold and the wall current for the turning path from a seed. With wall [V] the
  !! barrier is wall + depth and the wall current is left free (the current equation and log barrier are dropped).
  recursive subroutine solve_turning_region(orbits, seed, nodes, region, ok, message, wall)
    type(fixed_orbits), intent(in) :: orbits
    type(outer_well_seed), intent(in) :: seed
    integer, intent(in) :: nodes
    type(turning_region), intent(out) :: region
    logical, intent(out) :: ok
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: wall
    type(sheath_search_options) :: options
    type(outer_well_seed) :: next
    type(turning_moment_cache) :: cache
    real(dp), allocatable :: s0(:), tau0(:), start(:), solution(:), sample(:), tau(:), excess(:), extrema(:)
    real(dp) :: d0, gap0, b0, depth, gap, barrier, norm, reversal, current, peak
    integer :: iterations, n, i
    logical :: split, converged, prescribed

    ok = .false.
    prescribed = present(wall)
    d0 = seed%minimum_depth_v
    gap0 = seed%band_above_minimum_v
    split = gap0 > d0
    s0 = grid_points(nodes, split, d0, gap0)
    allocate (tau0(nodes - 1))
    tau0 = seed%minimum_tau*(1.0_dp - s0(:nodes - 1))**2
    if (allocated(seed%path_coordinate)) then
      if (size(seed%path_coordinate) > 1) then
        do i = 1, nodes - 1
          tau0(i) = interpolate(seed%path_coordinate, seed%path_tau, s0(i))
        end do
      end if
    end if
    if (prescribed) then
      message = 'An outer valley needs a positive prescribed wall potential below the ion limit.'
      if (.not. (wall > 0.0_dp .and. wall < orbits%ion_limit)) return
      n = nodes + 1
      start = [tau0, log(d0), log(gap0)]
    else
      n = nodes + 2
      call orbits%emission%barrier(seed%escaping_flux_m2_s/(orbits%speed*orbits%density), b0, converged)
      message = 'Outer-well seed has no positive escaping flux.'
      if (.not. converged) return
      start = [tau0, log(d0), log(gap0), log(max(b0, 1.001_dp*d0))]
    end if
    options%residual_tolerance = 1e-11_dp
    options%max_iterations = 100
    options%max_backtracks = 30
    allocate (solution(n))
    call solve_guarded_system(n, start, residual, options, solution, norm, iterations, converged)
    message = 'Outer minimum collocation did not converge.'
    if (.not. (norm <= 3e-9_dp)) return
    depth = exp(solution(nodes))
    gap = exp(solution(nodes + 1))
    if (prescribed) then
      barrier = wall + depth
    else
      barrier = exp(solution(nodes + 2))
    end if
    call build_path(nodes, split, depth, gap, [solution(:nodes - 1), 0.0_dp], region%path)
    extrema = region%path%extrema()
    sample = sort_unique([(real(i, dp)/real(4*nodes - 1, dp), i=0, 4*nodes - 1), grid_points(nodes, split, depth, gap), &
        pack(extrema, ieee_is_finite(extrema))])
    allocate (tau(size(sample)))
    do i = 1, size(sample)
      tau(i) = region%path%tau(sample(i))
    end do
    next%minimum_depth_v = depth
    next%band_above_minimum_v = gap
    next%minimum_tau = tau(1)
    next%escaping_flux_m2_s = orbits%emission%flux_above(barrier)*orbits%speed*orbits%density
    next%path_coordinate = sample
    next%path_tau = tau
    if (.not. split .and. gap > depth) then
      call solve_turning_region(orbits, next, nodes, region, ok, message, wall)
      return
    end if
    reversal = 0.0_dp
    peak = -huge(1.0_dp)
    do i = size(tau), 1, -1
      peak = max(peak, tau(i))
      reversal = max(reversal, peak - tau(i))
    end do
    message = 'Outer minimum path reverses in tau.'
    if (tau(1) <= 0.0_dp .or. reversal > 1e-8_dp) return
    allocate (excess(size(sample)))
    call moments(orbits, region%path, sample, depth, gap, barrier - depth, excess, current)
    region%seed = next
    region%wall = barrier - depth
    region%potential_v = gap*sample**2 - depth
    region%tau = tau
    region%current = current
    region%neutrality_error = maxval(abs(excess))
    ok = .true.
    message = ''
  contains
    subroutine residual(pars, f, valid)
      real(dp), intent(in) :: pars(:)
      real(dp), intent(out) :: f(:)
      logical, intent(out) :: valid
      type(turning_path) :: trial
      real(dp) :: d, g, b, ex(nodes), cur
      valid = .false.
      f = 1e3_dp
      if (.not. all(ieee_is_finite(pars))) return
      if (maxval(abs(pars(:nodes - 1))) > 40.0_dp .or. any(abs(pars(nodes:)) > 27.0_dp)) return
      d = exp(pars(nodes))
      g = exp(pars(nodes + 1))
      if (prescribed) then
        b = wall + d
      else
        b = exp(pars(nodes + 2))
      end if
      if (g - d >= orbits%ion_limit .or. b <= d .or. (split .and. g <= d)) return
      call build_path(nodes, split, d, g, [pars(:nodes - 1), 0.0_dp], trial)
      call moments(orbits, trial, grid_points(nodes, split, d, g), d, g, b - d, ex, cur, cache)
      f(:nodes) = ex
      f(nodes + 1) = trial%fold()
      if (.not. prescribed) f(nodes + 2) = cur
      valid = all(ieee_is_finite(f))
    end subroutine residual
  end subroutine solve_turning_region

  !> Returning phase-space density at far energy E for the wall side of the solved outer valley.
  real(dp) function region_returning_phase(self, orbits, energy) result(value)
    class(turning_region), intent(in) :: self
    type(fixed_orbits), intent(in) :: orbits
    real(dp), intent(in) :: energy
    real(dp) :: depth, gap, turn, outward, inward
    depth = self%seed%minimum_depth_v
    gap = self%seed%band_above_minimum_v
    turn = self%path%tau(sqrt(min(max((depth - energy)/gap, 0.0_dp), 1.0_dp)))
    call targets(orbits, energy, depth, outward, inward)
    value = returning(orbits%photo(energy, self%wall), outward, inward, turn, 0.0_dp)
  end function region_returning_phase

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
