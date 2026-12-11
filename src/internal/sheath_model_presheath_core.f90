! SPDX-License-Identifier: MIT
!> Fixed far reservoir matched to an electron-replacement outer region (port of presheath.py).
!! The far reservoir is at 0 V and neutral. The outer coordinate tau is the distance from the neutral edge;
!! the sheath profile starts at the wall and stops short of its asymptotic neutral edge. Along an orbit the outer
!! region relaxes the deviation from the replacement target as exp(-theta): at a fixed rate in time,
!! theta = int sqrt(T_ref) dtau / sqrt(E + phi) with T_ref the largest far electron (core) temperature, at a fixed
!! rate per length, theta = int dtau along the path, or with the conserving mix of the two and amplitudes of the
!! replacement targets that create no net electrons at any height (model%replacement, set by set_replacement).
module sheath_model_presheath_core
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use sheath_model_constants, only: dp, i32, eps0, qe, pi
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION, &
      SHEATH_NUMERICAL_FAILURE
  use sheath_model_search, only: sheath_search_options
  use sheath_model_numerics, only: solve_guarded_system
  use sheath_model_fixed_orbits, only: fixed_orbits, huge_energy
  use sheath_model_fixed_results, only: presheath_result, outer_well_seed, fixed_branch_criterion
  use sheath_model_fixed_branch, only: classify_fixed_branch
  use sheath_model_outer_kinetics, only: outer_returns, profile_returns, local_returns, segment_exponent
  use sheath_model_outer_well, only: turning_region, solve_turning_region, interpolate
  use sheath_model_quadrature, only: scalar_function, brent_root, cumulative_trapezoid, sort_unique
  implicit none
  private
  public :: presheath_solve, set_replacement

  !> Sheath segment from the wall: heights [m], potentials [V] and fields [V/m].
  type :: sheath_profile
    real(dp), allocatable :: z(:), phi(:), field(:)
  end type sheath_profile

  abstract interface
    subroutine system_residual(x, f, valid)
      import :: dp
      real(dp), intent(in) :: x(:)
      real(dp), intent(out) :: f(:)
      logical, intent(out) :: valid
    end subroutine system_residual
  end interface

contains

  !> Set the replacement law of the outer region: 'time', 'distance' or 'conserving'. The conserving law needs a far
  !! reservoir without current (net electron flux toward the wall equal to the ion flux within 1e-6, else
  !! SHEATH_INVALID_ARGUMENT), since every height can carry the ion flux only if the far reservoir does, and takes
  !! kappa [V^-1/2] of its time share a / (1 - a) = kappa sqrt(-phi) from the far reservoir.
  !!
  !! Where only far electrons are present at a small negative potential -psi, the incoming ones hold their far values
  !! and the electron flux equals the ion flux, the replacement creates no net electrons if a / (1 - a) = D / H.
  !! D = 1/2 int_0^psi (F_in - F_out) dE is the net flux of the far electrons that do not reach -psi, which the
  !! outward electrons lack against their target, and H = c (n_i - n_F) is the clock times their density excess over
  !! the target (the far electrons carried to -psi). D / (H sqrt(psi)) tends to kappa as psi goes to 0; it is taken
  !! from two small depths.
  subroutine set_replacement(model, replacement, status, message)
    type(fixed_orbits), intent(inout) :: model
    character(len=*), intent(in) :: replacement
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: far_flux, psi, kappa
    integer :: j
    status = SHEATH_OK
    message = ''
    model%replacement = replacement
    model%kappa = 0.0_dp
    if (trim(replacement) /= 'conserving') return
    far_flux = 0.0_dp
    do j = 1, size(model%q)
      far_flux = far_flux + model%qw(j)*model%q(j)*model%wind_difference(model%q(j)**2)
    end do
    if (.not. abs(far_flux - model%ion_flux) <= 1e-6_dp*model%ion_flux) then
      status = SHEATH_INVALID_ARGUMENT
      write (message, '(a,es13.6,a)') 'The conserving replacement needs a far reservoir without current: its net '// &
          'electron flux toward the wall is ', far_flux/model%ion_flux, ' of the ion flux.'
      return
    end if
    psi = 1e-3_dp*model%clock**2
    kappa = 2.0_dp*ratio(psi) - ratio(2.0_dp*psi)
    if (.not. ieee_is_finite(kappa) .or. .not. kappa >= 0.0_dp) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The conserving replacement has no time share: just below 0 V the far electrons carried there do '// &
          'not fall short of the ion density with a net flux toward the wall.'
      return
    end if
    model%kappa = kappa
  contains
    real(dp) function ratio(depth)
      real(dp), intent(in) :: depth
      real(dp) :: root, q, lacking, target
      integer :: m
      root = sqrt(depth)
      lacking = 0.0_dp
      do m = 1, size(model%x)
        q = root*model%x(m)
        lacking = lacking + model%w(m)*q*model%wind_difference(q*q)
      end do
      lacking = root*lacking
      target = model%passing(depth, 0.0_dp, 1) + model%passing(depth, 0.0_dp, -1)
      ratio = lacking/(model%clock*(model%ions(-depth) - target)*root)
    end function ratio
  end subroutine set_replacement

  !> Solve one branch (A, B_out, B_nw, C). A valley at or below 0 V (A) decouples the sheath from the outer region and
  !! starts from the hypothetical neutral valley of the branch criterion; a positive valley (A), no valley (B_nw) and
  !! an outer valley below a regular edge (B_out) solve the sheath and the outer profile together, and an outer valley
  !! whose edge is the fold of the outer neutral curve (B_out) starts from seed or from widths around the neutral
  !! valley. With fixed_wall [V] the wall potential is prescribed and the wall current is left free; A and B_out then
  !! start from the neutral valley below that wall.
  subroutine presheath_solve(model, branch, nodes, far_tau, ratio_tolerance, scan_points, result, status, message, seed, &
      fixed_wall)
    type(fixed_orbits), intent(in) :: model
    character(len=*), intent(in) :: branch
    integer, intent(in) :: nodes, scan_points
    real(dp), intent(in) :: far_tau, ratio_tolerance
    type(presheath_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(outer_well_seed), intent(in), optional :: seed
    real(dp), intent(in), optional :: fixed_wall
    type(fixed_branch_criterion) :: criterion
    type(outer_well_seed) :: start
    character(len=len(message)) :: failures
    real(dp), allocatable :: widths(:)
    real(dp) :: depth, flux
    integer(i32) :: worst
    integer :: i
    logical :: found

    select case (trim(branch))
    case ('C')
      call weak_emission(model, far_tau, nodes, result, status, message, fixed_wall)
      return
    case ('B_nw')
      call coupled(model, 'B_nw', nodes, far_tau, result, status, message, fixed_wall)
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
    allocate (widths(0))
    if (present(fixed_wall)) then
      call neutral_depth_at_wall(model, fixed_wall, depth, found)
    else
      call classify_fixed_branch(model, ratio_tolerance, scan_points, criterion)
      depth = criterion%neutral_depth_v
      found = depth > 0.0_dp
      ! The valley lies near the neutral depth, with an edge r * depth above it at tau of about 0.06 r. The turning
      ! region closes as the ratio of the emission to the far phase density at the valley rises to 1, about as
      ! r = 1.5 (1 - ratio)^2.
      if (found .and. criterion%ratio < 1.0_dp) widths = [1.5_dp*(1.0_dp - criterion%ratio)**2]
    end if
    widths = [widths, 0.035_dp, 0.15_dp, 0.5_dp, 2.0_dp]
    failures = ''
    worst = SHEATH_NO_PHYSICAL_SOLUTION
    if (trim(branch) == 'A') then
      if (found) then
        call inside_well(model, depth, far_tau, nodes, result, status, message, fixed_wall)
        if (status == SHEATH_OK) return
        call note('Valley at or below 0 V: ')
      end if
      call coupled(model, 'A', nodes, far_tau, result, status, message, fixed_wall)
      if (status == SHEATH_OK) return
      call note('Positive valley: ')
    else
      if (found) then
        if (present(fixed_wall)) then
          flux = model%emission%flux_above(fixed_wall + depth)*model%speed*model%density
        else
          flux = model%escape(depth)*model%speed*model%density
        end if
        do i = 1, size(widths)
          start%minimum_depth_v = depth
          start%band_above_minimum_v = widths(i)*depth
          start%minimum_tau = min(0.2_dp, max(1e-12_dp, 0.06_dp*widths(i)))
          start%escaping_flux_m2_s = flux
          call outer_well(model, start, nodes, far_tau, result, status, message, fixed_wall)
          if (status == SHEATH_OK) return
        end do
        call note('Fold edge: ')
      end if
      call coupled(model, 'B_out', nodes, far_tau, result, status, message, fixed_wall)
      if (status == SHEATH_OK) return
      call note('Regular edge: ')
    end if
    status = worst
    message = failures
  contains
    subroutine note(label)
      character(len=*), intent(in) :: label
      if (status == SHEATH_NUMERICAL_FAILURE) worst = SHEATH_NUMERICAL_FAILURE
      if (len_trim(failures) > 0) then
        failures = trim(failures)//' '//label//trim(message)
      else
        failures = label//trim(message)
      end if
    end subroutine note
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

  !> Root of f nearest to guess inside (floor, ceiling), from a bracket widened on both sides; found is false otherwise.
  subroutine root_near(f, guess, floor, ceiling, width0, root, found)
    procedure(scalar_function) :: f
    real(dp), intent(in) :: guess, floor, ceiling, width0
    real(dp), intent(out) :: root
    logical, intent(out) :: found
    real(dp) :: value, width, left, right, f_left, f_right, lo, hi, f_lo, f_hi
    integer :: iteration
    found = .false.
    root = guess
    value = f(guess)
    if (value == 0.0_dp) then
      found = .true.
      return
    end if
    width = max(width0, abs(guess)*1e-4_dp, 1e-9_dp)
    left = guess
    right = guess
    f_left = value
    f_right = value
    do iteration = 1, 80
      lo = max(floor, guess - width)
      hi = min(ceiling, guess + width)
      if (lo < left) then
        f_lo = f(lo)
        if (f_lo == 0.0_dp .or. sign(1.0_dp, f_lo) /= sign(1.0_dp, f_left)) then
          call brent_root(f, lo, left, 1e-15_dp, root, found, f_lo, f_left)
          return
        end if
        left = lo
        f_left = f_lo
      end if
      if (hi > right) then
        f_hi = f(hi)
        if (f_hi == 0.0_dp .or. sign(1.0_dp, f_hi) /= sign(1.0_dp, f_right)) then
          call brent_root(f, right, hi, 1e-15_dp, root, found, f_right, f_hi)
          return
        end if
        right = hi
        f_right = f_hi
      end if
      if (lo <= floor .and. hi >= ceiling) return
      width = 1.8_dp*width
    end do
  end subroutine root_near

  !> First root below upper where f turns from negative above it to nonnegative below it, stepping down by a growing
  !! step toward floor; found is false otherwise.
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

  !> First bracket [a, b] of a sign change of f on grid. Where f is undefined (NaN) next to a defined value, the cell
  !! is bisected toward the undefined side, since a narrow defined window can hold the change.
  subroutine sign_change(f, grid, a, b, found)
    procedure(scalar_function) :: f
    real(dp), intent(in) :: grid(:)
    real(dp), intent(out) :: a, b
    logical, intent(out) :: found
    real(dp) :: values(size(grid)), defined, undefined, reference, middle, value
    integer :: i, iteration
    found = .false.
    a = 0.0_dp
    b = 0.0_dp
    do i = 1, size(grid)
      values(i) = f(grid(i))
    end do
    do i = 1, size(grid) - 1
      if (ieee_is_finite(values(i)) .and. ieee_is_finite(values(i + 1))) then
        if (values(i) == 0.0_dp .or. sign(1.0_dp, values(i)) /= sign(1.0_dp, values(i + 1))) then
          a = grid(i)
          b = grid(i + 1)
          found = .true.
          return
        end if
        cycle
      end if
      if (ieee_is_finite(values(i)) .eqv. ieee_is_finite(values(i + 1))) cycle
      if (ieee_is_finite(values(i))) then
        defined = grid(i)
        undefined = grid(i + 1)
        reference = values(i)
      else
        defined = grid(i + 1)
        undefined = grid(i)
        reference = values(i + 1)
      end if
      do iteration = 1, 50
        middle = 0.5_dp*(defined + undefined)
        value = f(middle)
        if (.not. ieee_is_finite(value)) then
          undefined = middle
        else if (value == 0.0_dp .or. sign(1.0_dp, value) /= sign(1.0_dp, reference)) then
          a = min(defined, middle)
          b = max(defined, middle)
          found = .true.
          return
        else
          defined = middle
        end if
      end do
    end do
  end subroutine sign_change

  !> n points from a to b in geometric progression.
  pure function geometric(a, b, n) result(points)
    real(dp), intent(in) :: a, b
    integer, intent(in) :: n
    real(dp) :: points(n)
    integer :: i
    do i = 1, n
      points(i) = a*(b/a)**(real(i - 1, dp)/real(n - 1, dp))
    end do
  end function geometric

  !> Follow the outer neutral potential from the last point of a known profile (taus, potentials) to tau = end.
  !! Electrons with E >= depth leave the wall and escape, relaxing from the edge. Far electrons with
  !! max(0, -phi) <= E < depth turned behind the current point: inside the sheath, where they keep the far inward
  !! value, or on the profile. Orbits with E < 0 are closed at the far zero-speed value. Far electrons arriving from
  !! ahead are taken unchanged, so with a drifting reservoir the potential must not fall below 0 V. The profile is
  !! extended in place; max_error is the largest neutrality residual of the new points.
  subroutine march(model, depth, wall, end, taus, potentials, max_error, status, message)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: depth, wall, end
    real(dp), allocatable, intent(inout) :: taus(:), potentials(:)
    real(dp), intent(out) :: max_error
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: energy(:), theta(:), change(:), low(:), high(:), widths(:), shares(:)
    real(dp) :: scale, step, dtau, last, slope, floor, guess, phi, other, ceiling, share
    integer :: n, j, k
    logical :: found, below

    n = size(taus)
    energy = depth + model%q**2
    low = min(potentials(:n - 1), potentials(2:))
    high = max(potentials(:n - 1), potentials(2:))
    widths = taus(2:) - taus(:n - 1)
    shares = model%time_share(low, high)
    allocate (theta(size(energy)), change(size(energy)))
    do j = 1, size(energy)
      theta(j) = 0.0_dp
      do k = 1, n - 1
        theta(j) = theta(j) + segment_exponent(energy(j), low(k), high(k), widths(k), model%clock, shares(k))
      end do
      change(j) = model%qw(j)*model%q(j)*(model%photo(energy(j), wall) - model%wind(energy(j), -1))
    end do
    scale = maxval(abs(potentials)) + 1e-12_dp
    ceiling = 0.95_dp*model%ion_limit
    step = 0.002_dp
    max_error = 0.0_dp
    do while (taus(n) < end*(1.0_dp - 1e-14_dp))
      dtau = min(step, end - taus(n))
      last = potentials(n)
      ! Bracket around the linear extrapolation of the last two points.
      slope = 0.0_dp
      if (n > 1) then
        if (taus(n) > taus(n - 1)) slope = (potentials(n) - potentials(n - 1))/(taus(n) - taus(n - 1))
      end if
      ! Far electrons of a drifting reservoir would turn ahead below min(0, last): no root is taken there.
      if (model%symmetric) then
        floor = -depth
      else
        floor = max(-depth, min(0.0_dp, last))
      end if
      guess = min(max(last + slope*dtau, floor), ceiling)
      call root_near(excess, guess, floor, ceiling, 0.2_dp*abs(slope*dtau), phi, found)
      if (.not. found .and. floor > -depth) then
        call root_near(excess, guess, -depth, floor, 0.0_dp, other, below)
        if (below) then
          status = SHEATH_NO_PHYSICAL_SOLUTION
          write (message, '(a,es10.3,a)') 'The outer potential falls below 0 V at tau=', taus(n) + dtau, &
              ', where far electrons of the drifting reservoir would turn ahead.'
          return
        end if
      end if
      if (.not. found .or. abs(phi - last) > 0.05_dp*scale) then
        if (dtau < 1e-7_dp) then
          status = SHEATH_NO_PHYSICAL_SOLUTION
          write (message, '(a,es10.3,a,es10.3,a)') 'The outer neutral root vanishes at tau=', taus(n), ' (phi=', last, &
              ' V): no potential nearby balances the replaced electrons, as near a sonic ion flow.'
          return
        end if
        step = dtau/4.0_dp
        cycle
      end if
      max_error = max(max_error, abs(excess(phi)))
      share = model%time_share(min(last, phi), max(last, phi))
      do j = 1, size(energy)
        theta(j) = theta(j) + segment_exponent(energy(j), min(last, phi), max(last, phi), dtau, model%clock, share)
      end do
      low = [low, min(last, phi)]
      high = [high, max(last, phi)]
      widths = [widths, dtau]
      shares = [shares, share]
      taus = [taus, taus(n) + dtau]
      potentials = [potentials, phi]
      n = n + 1
      scale = max(scale, abs(phi))
      step = min(0.05_dp, 1.3_dp*dtau)
    end do
    status = SHEATH_OK
    message = ''
  contains
    real(dp) function excess(p)
      real(dp), intent(in) :: p
      real(dp) :: escaping, now, trial_share
      integer :: i
      escaping = 0.0_dp
      trial_share = model%time_share(min(last, p), max(last, p))
      do i = 1, size(energy)
        now = theta(i) + segment_exponent(energy(i), min(last, p), max(last, p), dtau, model%clock, trial_share)
        escaping = escaping + change(i)*exp(-now)/sqrt(energy(i) + p)
      end do
      excess = model%passing(-p, 0.0_dp, 1) + model%passing(-p, 0.0_dp, -1) + model%trapped_density(p) + escaping &
          - model%ions(p)
      if (.not. model%symmetric .and. depth > max(-p, 0.0_dp)) excess = excess + turned_back(p)
    end function excess

    !> Excess of the far outward-moving electrons below depth that turned behind, over the far outward value.
    real(dp) function turned_back(p)
      real(dp), intent(in) :: p
      real(dp), allocatable :: speeds(:)
      real(dp) :: bottom, angle, speed, weight, e, th, width, trial_share
      integer :: i, m, s
      bottom = max(0.0_dp, -p)
      trial_share = model%time_share(min(last, p), max(last, p))
      speeds = sort_unique(sqrt(min(max([bottom, -last, depth] + p, bottom + p), depth + p)))
      turned_back = 0.0_dp
      do i = 1, size(speeds) - 1
        width = speeds(i + 1) - speeds(i)
        do m = 1, size(model%x)
          angle = 0.5_dp*pi*model%x(m)
          speed = speeds(i) + width*sin(angle)**2
          weight = width*pi*sin(angle)*cos(angle)*model%w(m)
          e = speed*speed - p
          ! Residence exponent from the last turning point (or the edge) to here, the new segment included.
          th = segment_exponent(e, min(last, p), max(last, p), dtau, model%clock, trial_share)
          if (e + min(last, p) >= 0.0_dp) then
            do s = size(low), 1, -1
              th = th + segment_exponent(e, low(s), high(s), widths(s), model%clock, shares(s))
              if (e + low(s) < 0.0_dp) exit
            end do
          end if
          turned_back = turned_back + weight*(model%wind(e, 1) - model%wind(e, -1))*exp(-th)
        end do
      end do
    end function turned_back
  end subroutine march

  !> Root of a square system from start and its largest residual. The far nodes barely feel their amplitudes, so where
  !! the Newton iteration stalls a Levenberg-Marquardt pass is tried from its result (or from the start, if that went
  !! far).
  subroutine solve_square(n, start, residual, solution, norm)
    integer, intent(in) :: n
    real(dp), intent(in) :: start(n)
    procedure(system_residual) :: residual
    real(dp), intent(out) :: solution(n), norm
    type(sheath_search_options) :: options
    real(dp) :: other(n), other_norm
    integer :: iterations
    logical :: converged
    options%residual_tolerance = 1e-12_dp
    options%max_iterations = 60
    options%max_backtracks = 30
    call solve_guarded_system(n, start, residual, options, solution, norm, iterations, converged)
    if (norm < 1e-9_dp) return
    options%method = 'lm'
    options%max_iterations = 30
    if (norm < 1e-4_dp) then
      call solve_guarded_system(n, solution, residual, options, other, other_norm, iterations, converged)
    else
      call solve_guarded_system(n, start, residual, options, other, other_norm, iterations, converged)
    end if
    if (other_norm < norm) then
      solution = other
      norm = other_norm
    end if
  end subroutine solve_square

  !> Outer potentials and amplitudes on the last new nodes of tau that keep the electron flux of the node before them.
  !! potential and amplitude enter with the nodes and intervals already solved (at least the edge) and return with
  !! all of them. The equations are neutrality at every new node and the same electron flux there as at the last
  !! solved node, in one quadrature. The start is interpolated from a profile (start_tau, start_potential) solved with
  !! amplitude 1. error is the largest neutrality residual; neutrality is also checked halfway between the new nodes.
  subroutine conserve_outer(model, tau, wall, floor, start_tau, start_potential, new, potential, amplitude, error, &
      status, message)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: tau(:), wall, floor, start_tau(:), start_potential(:)
    integer, intent(in) :: new
    real(dp), allocatable, intent(inout) :: potential(:), amplitude(:)
    real(dp), intent(out) :: error
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(outer_returns) :: probe
    real(dp) :: state(2*new), solution(2*new), f(2*new), mismatch(new), tail, norm
    real(dp) :: fixed(size(tau) - new), fixed_amplitude(size(tau) - new - 1)
    real(dp) :: probe_tau(size(tau) + new), probe_potential(size(tau) + new), probe_amplitude(size(tau) + new - 1)
    integer :: first, k
    logical :: valid

    ! The nodes 1..first are solved; the new ones follow.
    first = size(tau) - new
    tail = max(1.0_dp, 0.25_dp*tau(size(tau)))
    fixed = potential
    fixed_amplitude = amplitude
    do k = 1, new
      state(k) = interpolate(start_tau, start_potential, tau(first + k))
    end do
    state(new + 1:) = 1.0_dp
    call solve_square(2*new, state, residual, solution, norm)
    status = SHEATH_NUMERICAL_FAILURE
    if (.not. norm < 1e-8_dp) then
      write (message, '(a,es9.2,a)') 'The conserving outer collocation did not converge (residual ', min(norm, 1e99_dp), &
          ').'
      return
    end if
    potential = [fixed, solution(:new)]
    amplitude = [fixed_amplitude, solution(new + 1:)]
    probe_tau(:first) = tau(:first)
    probe_potential(:first) = fixed
    probe_amplitude(:first - 1) = fixed_amplitude
    do k = 1, new
      probe_tau(first + 2*k - 1) = 0.5_dp*(tau(first + k - 1) + tau(first + k))
      probe_potential(first + 2*k - 1) = 0.5_dp*(potential(first + k - 1) + potential(first + k))
      probe_tau(first + 2*k) = tau(first + k)
      probe_potential(first + 2*k) = potential(first + k)
      probe_amplitude(first + 2*k - 2:first + 2*k - 1) = solution(new + k)
    end do
    call profile_returns(model, probe_tau, probe_potential, tail, wall, floor, probe, probe_amplitude)
    do k = 1, new
      mismatch(k) = abs(probe%node_density(model, first + 2*k - 1) - model%ions(probe_potential(first + 2*k - 1)))
    end do
    if (maxval(mismatch) > 1e-2_dp) then
      write (message, '(a,es9.2,a,es9.2,a)') 'The outer neutral potential jumps between nodes (midpoint residual ', &
          maxval(mismatch), ' at tau=', probe_tau(first + 2*maxloc(mismatch, 1) - 1), ').'
      return
    end if
    call residual(solution, f, valid)
    error = maxval(abs(f(:new)))
    status = SHEATH_OK
    message = ''
  contains
    subroutine residual(values, f, valid)
      real(dp), intent(in) :: values(:)
      real(dp), intent(out) :: f(:)
      logical, intent(out) :: valid
      type(outer_returns) :: profile
      real(dp), allocatable :: flux(:)
      integer :: j
      valid = .false.
      f = 1e2_dp
      if (.not. all(ieee_is_finite(values))) return
      if (maxval(values(:new)) >= model%ion_limit) return
      if (.not. (minval(values(new + 1:)) > 0.0_dp .and. maxval(values(new + 1:)) <= 3.0_dp)) return
      call profile_returns(model, tau, [fixed, values(:new)], tail, wall, floor, profile, &
          [fixed_amplitude, values(new + 1:)])
      call profile%node_fluxes(model, flux)
      do j = 1, new
        f(j) = profile%node_density(model, first + j) - model%ions(values(j))
        f(new + j) = flux(first + j) - flux(first)
      end do
      valid = all(ieee_is_finite(f))
    end subroutine residual
  end subroutine conserve_outer

  !> Conserving outer profile above a sheath that no outer electron but the incoming far ones enters (A with a
  !! negative edge, C): the wall, valley and edge stay, and the outer potential is solved on
  !! tau = extent * (k / (nodes - 1))**3 from the profile (taus, outer) marched with amplitude 1, which the solved
  !! nodes replace.
  subroutine conserve_decoupled(model, wall, floor, nodes, extent, taus, outer, amplitude, error, status, message)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: wall, floor, extent
    integer, intent(in) :: nodes
    real(dp), allocatable, intent(inout) :: taus(:), outer(:)
    real(dp), allocatable, intent(out) :: amplitude(:)
    real(dp), intent(out) :: error
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: potential(:)
    real(dp) :: grid(nodes)
    integer :: k
    do k = 1, nodes
      grid(k) = extent*(real(k - 1, dp)/real(nodes - 1, dp))**3
    end do
    potential = outer(:1)
    allocate (amplitude(0))
    call conserve_outer(model, grid, wall, floor, taus, outer, nodes - 1, potential, amplitude, error, status, message)
    if (status /= SHEATH_OK) return
    taus = grid
    outer = potential
  end subroutine conserve_decoupled

  !> Branch A with a valley at or below 0 V, near the hint from the branch criterion: the sheath decouples from the
  !! outer region, which no emitted electron turns in. With fixed_wall the wall potential is prescribed instead of the
  !! zero-current barrier.
  subroutine inside_well(model, depth_hint, extent, nodes, result, status, message, fixed_wall)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: depth_hint, extent
    integer, intent(in) :: nodes
    type(presheath_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: fixed_wall
    type(sheath_profile) :: left, right
    real(dp), allocatable :: taus(:), outer(:), amplitude(:)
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
    if (model%replacement == 'conserving' .and. band >= 0.0_dp) then
      ! Bound electrons then enter the sheath, whose valley, edge and outer amplitudes must be solved together.
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The conserving replacement does not solve an edge at or above 0 V over a valley at or below 0 V.'
      return
    end if
    taus = [0.0_dp]
    outer = [band]
    call march(model, d, wall, extent, taus, outer, err, status, message)
    if (status /= SHEATH_OK) return
    if (model%replacement == 'conserving') then
      call conserve_decoupled(model, wall, -d, nodes, extent, taus, outer, amplitude, err, status, message)
      if (status /= SHEATH_OK) return
    end if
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
        valley_current(model, d, model%emission%flux_above(wall + d)), err, result, status, message, &
        amplitude=amplitude)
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

  !> Branch B_out whose edge is the fold of the outer neutral curve, from a seed (prescribed wall: fixed_wall).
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
    type(outer_well_seed) :: solved
    type(sheath_profile) :: inner
    real(dp), allocatable :: taus(:), outer(:), amplitude(:), start_tau(:), start(:)
    real(dp) :: depth, wall, band, err
    integer :: m, k
    logical :: ok

    status = SHEATH_NUMERICAL_FAILURE
    call solve_turning_region(model, seed, nodes, region, ok, message, fixed_wall)
    if (.not. ok) return
    depth = region%seed%minimum_depth_v
    ! Beyond R = 1 the turning region closes onto the A solution: an edge on the valley to the solver tolerance.
    if (region%seed%band_above_minimum_v <= 1e-9_dp*depth) then
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The fold edge lies on the outer valley (the A solution).'
      return
    end if
    wall = region%wall
    band = region%seed%band_above_minimum_v - depth
    call check_wall(model, wall, band, status, message)
    if (status /= SHEATH_OK) return
    taus = region%tau
    outer = region%potential_v
    call march(model, depth, wall, region%tau(size(region%tau)) + extent, taus, outer, err, status, message)
    if (status /= SHEATH_OK) return
    if (model%replacement == 'conserving') then
      ! The solution with amplitude 1 seeds the turning region and the profile beyond the valley. Beyond it the nodes
      ! are fixed and spaced quadratically: the density of the electrons turning at the valley varies as a square
      ! root there, and a thin interval next to it makes the neutral root ill-conditioned.
      m = size(region%tau)
      start_tau = taus(m:) - region%tau(m)
      start = outer(m:)
      solved = region%seed
      status = SHEATH_NUMERICAL_FAILURE
      call solve_turning_region(model, solved, nodes, region, ok, message, fixed_wall, conserve=.true.)
      if (.not. ok) return
      depth = region%seed%minimum_depth_v
      if (region%seed%band_above_minimum_v <= 1e-9_dp*depth) then
        status = SHEATH_NO_PHYSICAL_SOLUTION
        message = 'The fold edge lies on the outer valley (the A solution).'
        return
      end if
      wall = region%wall
      band = region%seed%band_above_minimum_v - depth
      call check_wall(model, wall, band, status, message)
      if (status /= SHEATH_OK) return
      taus = [region%tau, (region%tau(m) + extent*(real(k, dp)/real(nodes - 1, dp))**2, k=1, nodes - 1)]
      outer = region%potential_v
      amplitude = region%amplitude
      call conserve_outer(model, taus, wall, band, region%tau(m) + start_tau, start, nodes - 1, outer, amplitude, &
          err, status, message)
      if (status /= SHEATH_OK) return
    end if
    call sheath_segment(model, excess, band, wall, 1, .false., .true., inner, status, message)
    if (status /= SHEATH_OK) return
    call flip(inner, result)
    result%seed = region%seed
    call finish(model, 'B_out', wall, band, .true., -depth, taus, outer, region%current, &
        max(err, region%neutrality_error), result, status, message, region%returns, amplitude)
  contains
    real(dp) function excess(h)
      real(dp), intent(in) :: h
      excess = wall_side(model, band, wall, region%returns, h)
    end function excess
  end subroutine outer_well

  !> A with a positive valley, B_nw, or B_out with a regular edge: sheath and outer profile solved together.
  !! The unknowns are the outer potentials at tau = extent * (k / (nodes - 1))**3, the wall potential (unless
  !! fixed_wall prescribes it) and for A the valley potential; the equations are neutrality at every node, zero wall
  !! current (unless prescribed) and for A a field-free edge (zero Sagdeev area above the valley). Seeds come from the
  !! local closure with eta = 1, 0.5 and 0. With the conserving replacement the solution with amplitude 1 is refined
  !! with the amplitudes of the intervals as further unknowns, from the same electron flux at every node as at the
  !! edge, where the wall equation sets it.
  subroutine coupled(model, branch, nodes, extent, result, status, message, fixed_wall)
    type(fixed_orbits), intent(in) :: model
    character(len=*), intent(in) :: branch
    integer, intent(in) :: nodes
    real(dp), intent(in) :: extent
    type(presheath_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: fixed_wall
    type(sheath_search_options) :: options
    type(outer_returns) :: profile
    real(dp), parameter :: etas(3) = [1.0_dp, 0.5_dp, 0.0_dp]
    real(dp) :: tau(nodes), start(nodes), seeds(3, 3), tail, norm, bump, wall, floor
    real(dp), allocatable :: state(:), solution(:), refined(:)
    character(len=len(message)) :: failure
    integer(i32) :: failure_status
    integer :: n, i, k, m, count, seed_count, iterations
    logical :: valley, prescribed, converged, ok

    prescribed = present(fixed_wall)
    valley = trim(branch) == 'A'
    status = SHEATH_NO_PHYSICAL_SOLUTION
    if (trim(branch) == 'B_nw' .and. .not. prescribed) then
      ! Every far electron reaches the wall and returning electrons only add to them.
      message = 'Every emitted electron escapes at 0 V, so no outer solution without a valley carries zero current.'
      if (model%escape(0.0_dp) > model%source) return
    end if
    if (prescribed) then
      message = 'A positive sheath edge needs a positive prescribed wall potential below the ion limit.'
      if (.not. (fixed_wall > 0.0_dp .and. fixed_wall < model%ion_limit)) return
    end if
    count = nodes
    do k = 1, nodes
      tau(k) = extent*(real(k - 1, dp)/real(nodes - 1, dp))**3
    end do
    tail = max(1.0_dp, 0.25_dp*extent)
    n = count
    if (.not. prescribed) n = n + 1
    if (valley) n = n + 1
    seed_count = 0
    do i = 1, size(etas)
      if (valley) then
        call local_valley(model, etas(i), seeds(1, seed_count + 1), seeds(2, seed_count + 1), &
            seeds(3, seed_count + 1), ok, fixed_wall)
      else
        call local_edge(model, etas(i), seeds(1, seed_count + 1), seeds(2, seed_count + 1), &
            seeds(3, seed_count + 1), ok, fixed_wall)
      end if
      if (ok) seed_count = seed_count + 1
    end do
    message = 'The local closure gives no seed for '//trim(branch)//'.'
    if (seed_count == 0) return
    options%residual_tolerance = 1e-11_dp
    options%max_iterations = 60
    options%max_backtracks = 30
    allocate (solution(n))
    failure = 'The coupled outer collocation did not converge.'
    failure_status = SHEATH_NUMERICAL_FAILURE
    do i = 1, seed_count
      do k = 0, 1
        bump = real(k, dp)*min(0.2_dp*model%clock**2, max(0.3_dp, 0.5_dp*seeds(1, i)))
        start = seeds(2, i)*exp(-tau) + bump*(1.0_dp - exp(-tau/0.2_dp))*exp(-tau)
        state = start
        if (.not. prescribed) state = [state, seeds(1, i)]
        if (valley) state = [state, seeds(3, i)]
        call solve_guarded_system(n, state, residual, options, solution, norm, iterations, converged)
        if (.not. (norm < 1e-9_dp)) cycle
        if (model%replacement == 'conserving') then
          state = [solution, (1.0_dp, m=1, count - 1)]
          if (.not. allocated(refined)) allocate (refined(size(state)))
          call solve_square(size(state), state, residual, refined, norm)
          if (.not. norm < 1e-8_dp) then
            write (failure, '(a,es9.2,a)') 'The conserving outer collocation did not converge (residual ', &
                min(norm, 1e99_dp), ').'
            failure_status = SHEATH_NUMERICAL_FAILURE
            cycle
          end if
          call accept(refined, status, message)
        else
          call accept(solution, status, message)
        end if
        if (status == SHEATH_OK) return
        failure = message
        failure_status = status
      end do
    end do
    status = failure_status
    message = failure
  contains
    subroutine unpack(values, p, wall, floor)
      real(dp), intent(in) :: values(:)
      real(dp), intent(out) :: p(count), wall, floor
      p = values(:count)
      if (prescribed) then
        wall = fixed_wall
      else
        wall = values(count + 1)
      end if
      if (valley) then
        floor = values(n)
      else
        floor = p(1)
      end if
    end subroutine unpack

    subroutine residual(values, f, valid)
      real(dp), intent(in) :: values(:)
      real(dp), intent(out) :: f(:)
      logical, intent(out) :: valid
      type(outer_returns) :: profile
      real(dp) :: p(count), wall, floor
      valid = .false.
      f = 1e2_dp
      if (.not. all(ieee_is_finite(values))) return
      call unpack(values, p, wall, floor)
      if (.not. (0.0_dp < floor .and. floor <= p(1) .and. p(1) < wall .and. wall < model%ion_limit)) return
      if (maxval(p) >= model%ion_limit .or. (valley .and. floor >= p(1))) return
      ! A state longer than the n unknowns of the plain laws carries the amplitudes of the intervals.
      if (size(values) > n) then
        if (.not. (minval(values(n + 1:)) > 0.0_dp .and. maxval(values(n + 1:)) <= 3.0_dp)) return
        call profile_returns(model, tau, p, tail, wall, floor, profile, values(n + 1:))
      else
        call profile_returns(model, tau, p, tail, wall, floor, profile)
      end if
      call equations(profile, p, wall, floor, f)
      valid = all(ieee_is_finite(f))
    end subroutine residual

    !> Neutrality at the nodes, then the wall current (unless prescribed) and the edge condition of A; with amplitudes,
    !! the same electron flux at every node as at the edge.
    subroutine equations(profile, p, wall, floor, f)
      type(outer_returns), intent(in) :: profile
      real(dp), intent(in) :: p(count), wall, floor
      real(dp), intent(out) :: f(:)
      real(dp), allocatable :: flux(:)
      real(dp) :: span
      integer :: j, m
      do j = 1, count
        f(j) = profile%node_density(model, j) - model%ions(p(j))
      end do
      j = count
      if (.not. prescribed) then
        j = j + 1
        f(j) = profile%wall_flux(model) - model%emission%flux_above(wall - floor) - model%ion_flux
      end if
      if (valley) then
        span = p(1) - floor
        f(j + 1) = 0.0_dp
        do m = 1, size(model%x)
          f(j + 1) = f(j + 1) + 2.0_dp*model%x(m)*model%w(m)*upstream_side(model, floor, wall, profile, &
              span*model%x(m)**2)
        end do
      end if
      if (profile%scaled) then
        call profile%node_fluxes(model, flux)
        f(n + 1:) = flux(2:) - flux(1)
      end if
    end subroutine equations

    !> Accept a converged state; profile, wall and floor of the host hold it for the sheath segments.
    subroutine accept(values, st, text)
      real(dp), intent(in) :: values(:)
      integer(i32), intent(out) :: st
      character(len=*), intent(out) :: text
      type(outer_returns) :: probe
      type(sheath_profile) :: left, right
      real(dp), allocatable :: amplitude(:)
      real(dp) :: p(count), dip, mismatch(count - 1), current, error, minimum
      real(dp) :: f(size(values)), probe_tau(2*count - 1), probe_p(2*count - 1), probe_amplitude(2*count - 2)
      integer :: nl, nr, k
      call unpack(values, p, wall, floor)
      if (size(values) > n) amplitude = values(n + 1:)
      dip = minval(p)
      st = SHEATH_NO_PHYSICAL_SOLUTION
      if (trim(branch) /= 'A' .and. p(2) > p(1)) then
        ! The sheath falls to the edge, so a rising outer potential would make the edge a valley.
        text = 'The outer potential rises from the '//trim(branch)//' edge.'
        return
      end if
      text = 'The outer potential dips below 0 V: an outer valley (B_out).'
      if (trim(branch) == 'B_nw' .and. dip < -1e-6_dp) return
      text = 'The outer potential has no valley below 0 V (B_nw).'
      if (trim(branch) == 'B_out' .and. dip >= -1e-6_dp) return
      ! A finite jump satisfies neutrality at every node; check the midpoints, which the solver never saw. A jump at
      ! the edge leaves a residual in the first interval; a profile that switches between neutral roots from node to
      ! node leaves one in later intervals, far above the interpolation error of a smooth profile (below 3e-3).
      probe_tau(1 :: 2) = tau
      probe_p(1 :: 2) = p
      probe_tau(2 :: 2) = 0.5_dp*(tau(:count - 1) + tau(2:))
      probe_p(2 :: 2) = 0.5_dp*(p(:count - 1) + p(2:))
      if (allocated(amplitude)) then
        probe_amplitude(1 :: 2) = amplitude
        probe_amplitude(2 :: 2) = amplitude
        call profile_returns(model, probe_tau, probe_p, tail, wall, floor, probe, probe_amplitude)
      else
        call profile_returns(model, probe_tau, probe_p, tail, wall, floor, probe)
      end if
      do k = 1, count - 1
        mismatch(k) = abs(probe%node_density(model, 2*k) - model%ions(probe_p(2*k)))
      end do
      st = SHEATH_NUMERICAL_FAILURE
      if (mismatch(1) > 1e-3_dp) then
        write (text, '(a,es9.2,a)') 'The outer neutral potential jumps at the '//trim(branch)// &
            ' edge (midpoint residual ', mismatch(1), ').'
        return
      end if
      if (maxval(mismatch) > 1e-2_dp) then
        write (text, '(a,es9.2,a,es9.2,a)') 'The outer neutral potential jumps between nodes (midpoint residual ', &
            maxval(mismatch), ' at tau=', probe_tau(2*maxloc(mismatch, 1)), ').'
        return
      end if
      call profile_returns(model, tau, p, tail, wall, floor, profile, amplitude)
      f = 0.0_dp
      call equations(profile, p, wall, floor, f)
      current = profile%wall_flux(model) - model%emission%flux_above(wall - floor) - model%ion_flux
      error = maxval(abs(f(:count)))
      call check_wall(model, wall, floor, st, text)
      if (st /= SHEATH_OK) return
      if (valley) then
        call sheath_segment(model, wall_excess, floor, wall, 1, .false., .false., left, st, text)
        if (st /= SHEATH_OK) return
        call sheath_segment(model, edge_excess, floor, p(1), 1, .true., .false., right, st, text)
        if (st /= SHEATH_OK) return
        nl = size(left%z)
        nr = size(right%z)
        result%sheath_z_m = [left%z(nl) - left%z(nl:1:-1), left%z(nl) + right%z(2:)]
        result%sheath_potential_v = [left%phi(nl:1:-1), right%phi(2:)]
        result%sheath_field_v_m = [left%field(nl:1:-1), -right%field(2:)]
        minimum = floor
      else
        call sheath_segment(model, wall_excess, floor, wall, 1, .false., .true., left, st, text)
        if (st /= SHEATH_OK) return
        call flip(left, result)
        minimum = dip
      end if
      call finish(model, branch, wall, p(1), trim(branch) /= 'B_nw', minimum, tau, p, current, error, result, st, &
          text, profile, amplitude)
    end subroutine accept

    real(dp) function wall_excess(h)
      real(dp), intent(in) :: h
      wall_excess = wall_side(model, floor, wall, profile, h)
    end function wall_excess

    real(dp) function edge_excess(h)
      real(dp), intent(in) :: h
      edge_excess = upstream_side(model, floor, wall, profile, h)
    end function edge_excess
  end subroutine coupled

  !> Zero-current wall potential of the local closure with a positive lowest sheath potential floor, or the
  !! prescribed fixed_wall; NaN when there is none.
  real(dp) function local_wall(model, floor, eta, fixed_wall) result(wall)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: floor, eta
    real(dp), intent(in), optional :: fixed_wall
    real(dp) :: need, top
    logical :: ok
    if (present(fixed_wall)) then
      wall = fixed_wall
      return
    end if
    wall = ieee_value(0.0_dp, ieee_quiet_nan)
    need = model%influx(0.0_dp) + 0.5_dp*eta*model%wind(0.0_dp, 1)*floor - model%ion_flux
    if (need <= 0.0_dp .or. gap(floor) < 0.0_dp) return
    top = floor + 1.0_dp
    do while (gap(top) > 0.0_dp .and. top < 1e6_dp)
      top = 2.0_dp*top
    end do
    if (gap(top) > 0.0_dp) return
    call brent_root(gap, floor, top, 1e-14_dp, wall, ok)
    if (.not. ok) wall = ieee_value(0.0_dp, ieee_quiet_nan)
  contains
    real(dp) function gap(w)
      real(dp), intent(in) :: w
      gap = eta*model%emission%flux_above(w - floor) + (1.0_dp - eta)*model%emission%flux_above(w) - need
    end function gap
  end function local_wall

  !> Wall, edge and edge potentials of the local closure without a valley.
  subroutine local_edge(model, eta, wall, band, floor, ok, fixed_wall)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: eta
    real(dp), intent(out) :: wall, band, floor
    logical, intent(out) :: ok
    real(dp), intent(in), optional :: fixed_wall
    real(dp) :: a, b
    call sign_change(edge, min(0.8_dp*model%ion_limit, 4.0_dp*model%clock**2)*geometric(1e-6_dp, 1.0_dp, 120), a, b, ok)
    if (.not. ok) return
    call brent_root(edge, a, b, 1e-14_dp, band, ok)
    if (.not. ok) return
    wall = local_wall(model, band, eta, fixed_wall)
    floor = band
  contains
    real(dp) function edge(trial)
      real(dp), intent(in) :: trial
      type(outer_returns) :: returns
      real(dp) :: w
      w = local_wall(model, trial, eta, fixed_wall)
      edge = ieee_value(0.0_dp, ieee_quiet_nan)
      if (.not. (trial < w .and. w < model%ion_limit)) return
      call local_returns(model, w, trial, eta, returns)
      edge = wall_side(model, trial, w, returns, 0.0_dp)
    end function edge
  end subroutine local_edge

  !> Wall, edge and valley potentials of the local closure with a positive valley.
  subroutine local_valley(model, eta, wall, band, floor, ok, fixed_wall)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: eta
    real(dp), intent(out) :: wall, band, floor
    logical, intent(out) :: ok
    real(dp), intent(in), optional :: fixed_wall
    type(outer_returns) :: returns
    real(dp), allocatable :: unit_h(:)
    real(dp) :: a, b, valley, edge, mean, trial_valley, trial_wall
    integer :: i
    unit_h = sort_unique([geometric(1e-13_dp, 1e-3_dp, 30), ((real(i, dp)/299.0_dp)**2, i=0, 299)])
    call sign_change(mean_excess, min(0.5_dp*model%ion_limit, 4.0_dp*model%clock**2)*geometric(1e-4_dp, 0.98_dp, 120), &
        a, b, ok)
    if (.not. ok) return
    call brent_root(mean_excess, a, b, 1e-14_dp, valley, ok)
    if (.not. ok) return
    call candidate(valley, edge, mean)
    ok = ieee_is_finite(edge)
    wall = local_wall(model, valley, eta, fixed_wall)
    band = valley + edge
    floor = valley
  contains
    real(dp) function mean_excess(trial)
      real(dp), intent(in) :: trial
      real(dp) :: h
      call candidate(trial, h, mean_excess)
    end function mean_excess

    !> Edge height above a valley and the mean charge excess below the edge; NaN when there is no edge.
    subroutine candidate(trial, edge_h, value)
      real(dp), intent(in) :: trial
      real(dp), intent(out) :: edge_h, value
      real(dp) :: span, values(size(unit_h))
      integer :: j
      logical :: found
      edge_h = ieee_value(0.0_dp, ieee_quiet_nan)
      value = edge_h
      trial_valley = trial
      trial_wall = local_wall(model, trial, eta, fixed_wall)
      if (.not. (trial < trial_wall .and. trial_wall < model%ion_limit)) return
      call local_returns(model, trial_wall, trial, eta, returns)
      span = min(0.95_dp*model%ion_limit, trial + 3.0_dp*model%clock**2) - trial
      do j = 1, size(unit_h)
        values(j) = excess(span*unit_h(j))
      end do
      if (.not. values(1) > 0.0_dp) return
      do j = 1, size(unit_h) - 1
        if (values(j) < 0.0_dp .and. values(j + 1) >= 0.0_dp) exit
      end do
      if (j >= size(unit_h)) return
      call brent_root(excess, span*unit_h(j), span*unit_h(j + 1), 1e-15_dp, edge_h, found, values(j), values(j + 1))
      if (.not. found) then
        edge_h = ieee_value(0.0_dp, ieee_quiet_nan)
        return
      end if
      value = 0.0_dp
      do j = 1, size(model%x)
        value = value + 2.0_dp*model%x(j)*model%w(j)*excess(edge_h*model%x(j)**2)
      end do
    end subroutine candidate

    real(dp) function excess(h)
      real(dp), intent(in) :: h
      excess = upstream_side(model, trial_valley, trial_wall, returns, h)
    end function excess
  end subroutine local_valley

  !> Branch C: negative wall with every emitted electron escaping (at the prescribed fixed_wall < 0 if present).
  !! The sheath edge is the first point above the wall where the charge turns from ion rich to neutral, so that the
  !! field vanishes there; an electron-rich layer at the wall (a plane just above a valley) lies inside the sheath
  !! and only lowers the wall field. When it would need an imaginary wall field, the first integral is negative and
  !! the valley lies above the wall (branch A).
  subroutine weak_emission(model, extent, nodes, result, status, message, fixed_wall)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: extent
    integer, intent(in) :: nodes
    type(presheath_result), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: fixed_wall
    type(sheath_profile) :: inner
    real(dp), allocatable :: taus(:), outer(:), amplitude(:)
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
    taus = [0.0_dp]
    outer = [-edge]
    call march(model, d, -d, extent, taus, outer, err, status, message)
    if (status /= SHEATH_OK) return
    if (model%replacement == 'conserving') then
      call conserve_decoupled(model, -d, -d, nodes, extent, taus, outer, amplitude, err, status, message)
      if (status /= SHEATH_OK) return
    end if
    call sheath_segment(model, inner_excess, -edge, -d, -1, .false., .true., inner, status, message)
    if (status /= SHEATH_OK) return
    n = size(inner%z)
    result%sheath_z_m = inner%z(n) - inner%z(n:1:-1)
    result%sheath_potential_v = inner%phi(n:1:-1)
    result%sheath_field_v_m = -inner%field(n:1:-1)
    call finish(model, 'C', -d, -edge, .true., -d, taus, outer, balance(d), err, result, status, message, &
        amplitude=amplitude)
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

  !> Charge excess between the lowest sheath potential floor and the wall at h = phi - floor. Emission below -floor
  !! turns inside the sheath and returns unchanged; above it the edge return comes back.
  real(dp) function wall_side(model, floor, wall, returns, h) result(value)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: floor, wall, h
    type(outer_returns), intent(in) :: returns
    real(dp) :: phi
    phi = floor + h
    value = 2.0_dp*model%photo_density(wall, phi, high=-floor) + model%photo_density(wall, phi, low=-floor) &
        + returns%returning_density(model, phi, -floor, -huge_energy) - model%ions(phi)
  end function wall_side

  !> Charge excess between a positive valley and the edge at h = phi - valley. Orbits below -valley are closed
  !! between the valley and the outer region, so both legs carry the edge return.
  real(dp) function upstream_side(model, valley, wall, returns, h) result(value)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: valley, wall, h
    type(outer_returns), intent(in) :: returns
    real(dp) :: phi
    phi = valley + h
    value = model%photo_density(wall, phi, low=-valley) + returns%returning_density(model, phi, -huge_energy, -valley) &
        - model%ions(phi)
  end function upstream_side

  !> Store a segment computed from its start toward the wall reversed, so that it runs from the wall.
  subroutine flip(segment, result)
    type(sheath_profile), intent(in) :: segment
    type(presheath_result), intent(inout) :: result
    integer :: n
    n = size(segment%z)
    result%sheath_z_m = segment%z(n) - segment%z(n:1:-1)
    result%sheath_potential_v = segment%phi(n:1:-1)
    result%sheath_field_v_m = segment%field(n:1:-1)
  end subroutine flip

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
    real(dp) :: y(points), density(points), field_squared(points), coarse((points + 1)/2), factor, floor, span
    real(dp), allocatable :: e(:), yy(:), integrand(:)
    integer :: i, first, last

    span = abs(end - start)
    do i = 1, points
      y(i) = sqrt(span)*real(i - 1, dp)/real(points - 1, dp)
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
    if (asymptotic_start) then
      first = 9
      ! Next to a neutral edge the field vanishes to rounding; start past the last zero within 1e-3 of the span.
      do i = 1, points
        if (field_squared(i) <= 0.0_dp .and. y(i)*y(i) < 1e-3_dp*span) first = max(first, i + 1)
      end do
    end if
    e = sqrt(max(field_squared(first:last), 0.0_dp))
    yy = y(first:last)
    message = 'Collisionless segment has an unresolved zero field.'
    if (size(e) < 2) return
    if (any(e(2:) <= 0.0_dp) .or. (asymptotic_start .and. e(1) <= 0.0_dp)) return
    allocate (integrand(size(e)))
    integrand(2:) = 2.0_dp*yy(2:)/e(2:)
    ! At a simple minimum E is proportional to sqrt(phi - phi_min).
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

  !> Fill the result; the outer potential must return to the far 0 V. With returns, the emitted electrons that turn
  !! in the outer region and return replaced are tabulated. amplitude holds the amplitudes of the replacement targets
  !! on the intervals between the outer nodes when they were solved (an unallocated actual argument is absent).
  subroutine finish(model, branch, wall, band, has_minimum, minimum, taus, outer, current, error, result, status, &
      message, returns, amplitude)
    type(fixed_orbits), intent(in) :: model
    character(len=*), intent(in) :: branch
    real(dp), intent(in) :: wall, band, minimum, taus(:), outer(:), current, error
    logical, intent(in) :: has_minimum
    type(presheath_result), intent(inout) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(outer_returns), intent(in), optional :: returns
    real(dp), intent(in), optional :: amplitude(:)
    type(outer_returns) :: profile
    real(dp), allocatable :: energy(:), phase(:), interval(:), fluxes(:)
    real(dp) :: end_potential, unit, floor
    integer :: n, k
    n = size(outer)
    end_potential = outer(size(outer))
    if (abs(end_potential) > 0.01_dp*model%clock**2) then
      ! The far reservoir can have another neutral potential, which the outer region then settles at.
      status = SHEATH_NO_PHYSICAL_SOLUTION
      write (message, '(a,es10.3,a,es10.3,a)') 'The outer potential settles at ', end_potential, ' V by tau=', &
          taus(size(taus)), ' instead of returning to the far 0 V.'
      return
    end if
    unit = model%speed*model%density
    result%valid = .true.
    result%branch = branch
    result%replacement = model%replacement
    result%wall_potential_v = wall
    result%band_potential_v = band
    result%has_minimum = has_minimum
    result%minimum_potential_v = minimum
    result%outer_tau = taus
    result%outer_potential_v = outer
    ! Emission above -floor leaves the sheath: the valley for A and the wall for C, the edge otherwise.
    floor = merge(minimum, band, branch == 'A' .or. branch == 'C')
    call profile_returns(model, taus, outer, max(1.0_dp, 0.25_dp*taus(size(taus))), wall, floor, profile, amplitude)
    call profile%node_fluxes(model, fluxes)
    result%outer_current_a_m2 = (fluxes - model%ion_flux)*qe*unit
    result%outer_time_share = model%time_share(min(outer(:n - 1), outer(2:)), max(outer(:n - 1), outer(2:)))
    if (present(amplitude)) then
      result%outer_amplitude = amplitude
    else
      result%outer_amplitude = [(1.0_dp, k=1, n - 1)]
    end if
    result%time_share_coefficient = model%kappa
    result%current_residual_a_m2 = current*qe*unit
    result%outer_neutrality_residual_m3 = error*model%density
    result%wall_field_v_m = result%sheath_field_v_m(1)
    if (present(returns)) then
      call returns%return_table(model, energy, phase, interval)
    else
      allocate (energy(0), phase(0), interval(0))
    end if
    result%replaced_return_energy_ev = energy
    result%replaced_return_flux_m2_s_ev = 0.5_dp*phase*unit
    result%replaced_return_bin_flux_m2_s = interval*unit
    status = SHEATH_OK
    message = ''
  end subroutine finish

end module sheath_model_presheath_core
