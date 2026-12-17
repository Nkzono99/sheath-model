! SPDX-License-Identifier: MIT
!> Sheaths below a fixed far reservoir: branch criterion and the settings of the outer closures.
!! The reservoir electron distribution and density are fixed at 0 V; no electron normalization is adjusted.
!! Without an outer region the semi-infinite problem is overdetermined. The default closure connects the layer
!! to the wind through a magnetized exterior with transverse flow (sheath_model_valley); the others close it with a
!! finite 0 V column or with a quasi-neutral outer region with electron replacement. The solve_* procedures find
!! zero-current roots; the *_at_wall procedures prescribe the wall potential and leave the wall current free. For the
!! cross-flow closures that is solve_crossflow_at_wall (sheath_model_frozen), which freezes the exterior of a root.
module sheath_model_fixed_reservoir
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION, SHEATH_NUMERICAL_FAILURE
  use sheath_model_emission, only: emitted_fluxes
  use sheath_model_reservoir, only: fixed_reservoir_input, validate_fixed_reservoir
  use sheath_model_fixed_results, only: fixed_branch_criterion, finite_column_result, presheath_result, outer_well_seed
  use sheath_model_fixed_orbits, only: fixed_orbits
  use sheath_model_fixed_branch, only: classify_fixed_branch
  use sheath_model_finite_column, only: column_solve, column_states_at
  use sheath_model_presheath_core, only: presheath_solve, set_replacement
  implicit none
  private
  public :: fixed_reservoir_solver, presheath_branch_order

  !> Closure and numerical settings. closure is 'crossflow' (default: the inner layer of the cross-flow model,
  !! solve_crossflow_layer with the nonlinear edge condition), 'crossflow_linear' (the same layer with the linear
  !! exterior), 'presheath' (quasi-neutral outer region with electron replacement), 'finite_column' (0 V top at
  !! height_m with a free top field) or 'rarefaction' (a negative plane fed by an ion rarefaction wave, for a normal
  !! ion speed below the sound speed or away from the plane: solve_rarefaction_sheath; matching planes only).
  !! 'steady' and 'steady_linear' are deprecated names of the first two. The cross-flow layers do not depend on the
  !! size of the body or on the transverse flow, and the cross-flow and rarefaction closures have no numerical
  !! settings here. The numerical settings have the
  !! defaults of the Python keywords: points/order of solve_finite_column, nodes/order/far_tau of solve_presheath,
  !! and ratio_tolerance/scan_points of classify_branch. presheath_nodes counts the outer collocation nodes: of the
  !! B_out turning region between the valley and a fold edge, or of the whole outer profile for A with a positive
  !! valley, B_nw and B_out with a regular edge. presheath_replacement is the replacement law of the outer region
  !! (Python replacement): 'time' (a fixed rate in time), 'distance' (a fixed rate per length) or 'conserving'.
  !! 'conserving' creates no net electrons at any height: the rate is [(1 - a) |v| + a v_ref] / l with the time share
  !! a / (1 - a) = kappa sqrt(-phi) below 0 V and a = 0 above (kappa follows from the far reservoir), and the targets
  !! of the outward and the bound (E < 0) electrons carry an amplitude on every interval between outer nodes, set by
  !! the same electron flux at every node; the incoming far electrons keep their far target. It needs a far reservoir
  !! without current (net electron flux toward the wall equal to the ion flux within 1e-6) and a zero-current wall
  !! (solve_presheath), starts each branch from its solution with amplitude 1, and does not solve an A edge at or
  !! above 0 V over a valley at or below 0 V. It also puts the outer profile of A and C on presheath_nodes nodes, and
  !! continues a fold-edge B_out on presheath_nodes - 1 more beyond the valley.
  type :: fixed_reservoir_solver
    character(len=16) :: closure = 'crossflow'
    real(dp) :: height_m = 0.0_dp
    integer :: column_points = 2049
    integer :: column_order = 80
    integer :: presheath_nodes = 33
    integer :: presheath_order = 96
    real(dp) :: far_tau = 16.0_dp
    character(len=10) :: presheath_replacement = 'time'
    real(dp) :: ratio_tolerance = 1e-7_dp
    integer :: scan_points = 96
  contains
    procedure :: classify_branch
    procedure :: solve_finite_column
    procedure :: solve_presheath
    procedure :: solve_finite_column_at_wall
    procedure :: solve_presheath_at_wall
  end type fixed_reservoir_solver

contains

  !> Local sign test at a hypothetical neutral, zero-current valley (Python classify_branch).
  subroutine classify_branch(self, input, criterion, status, message)
    class(fixed_reservoir_solver), intent(in) :: self
    type(fixed_reservoir_input), intent(in) :: input
    type(fixed_branch_criterion), intent(out) :: criterion
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(fixed_orbits) :: model
    call validate_fixed_reservoir(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Use a positive ratio tolerance and at least eight scan points.'
    if (.not. (self%ratio_tolerance > 0.0_dp .and. ieee_is_finite(self%ratio_tolerance)) .or. self%scan_points < 8) return
    call model%initialize(input, 24)
    call classify_fixed_branch(model, self%ratio_tolerance, self%scan_points, criterion)
    status = SHEATH_OK
    message = ''
  end subroutine classify_branch

  !> Zero-current column of height height_m with a 0 V top and a free top field. branch is A, B, C or auto
  !! (default: the monotone branch first, then the turning branch when the monotone length cannot reach the height).
  subroutine solve_finite_column(self, input, column, status, message, branch)
    class(fixed_reservoir_solver), intent(in) :: self
    type(fixed_reservoir_input), intent(in) :: input
    type(finite_column_result), intent(out) :: column
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    character(len=*), intent(in), optional :: branch
    type(fixed_orbits) :: model
    character(len=1) :: selected
    call check_column(self, input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    selected = ' '
    if (present(branch)) then
      message = 'branch must be auto, A, B or C.'
      select case (trim(branch))
      case ('auto')
      case ('A', 'B', 'C')
        selected = branch(1:1)
      case default
        return
      end select
    end if
    call model%initialize(input, self%column_order)
    call column_solve(model, self%height_m, selected, self%column_points, column, status, message)
  end subroutine solve_finite_column

  !> Finite-column profiles at a prescribed wall potential [V] with a free wall current (current_residual_a_m2):
  !! the monotone branch of the wall sign (B above 0 V, C below) and every turning root (A) found on a valley-depth
  !! scan, ascending in depth. The scan covers each electron-rich depth interval, searches the cells next to failed
  !! orbits and near-tangent root pairs, but a finite scan can still miss roots: a valid depth window narrower than
  !! the scan grid between failed orbits, or a pair closer than the dip search resolves. With an empty array the
  !! status is SHEATH_NUMERICAL_FAILURE if the monotone branch failed numerically, otherwise
  !! SHEATH_NO_PHYSICAL_SOLUTION.
  subroutine solve_finite_column_at_wall(self, input, wall_potential_v, columns, status, message)
    class(fixed_reservoir_solver), intent(in) :: self
    type(fixed_reservoir_input), intent(in) :: input
    real(dp), intent(in) :: wall_potential_v
    type(finite_column_result), allocatable, intent(out) :: columns(:)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(fixed_orbits) :: model
    allocate (columns(0))
    call check_column(self, input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'The prescribed wall potential must be finite.'
    if (.not. ieee_is_finite(wall_potential_v)) return
    call model%initialize(input, self%column_order)
    call column_states_at(model, self%height_m, wall_potential_v, self%column_points, columns, status, message)
  end subroutine solve_finite_column_at_wall

  !> Presheath solutions at a prescribed wall potential [V] with a free wall current (current_residual_a_m2).
  !! branch is auto (default: the branches the wall sign allows, C and A below 0 V; A, B_out and B_nw above) or one
  !! of A, B_out, B_nw, C. With auto, B_out is tried only when A is not found, since the two lie on opposite sides
  !! of the local branch criterion. A and B_out start from the depth where the valley below the wall stops being
  !! electron rich, or B_out from seed. A branch that fails is skipped; with an empty array the status is
  !! SHEATH_NUMERICAL_FAILURE if any branch failed numerically, otherwise SHEATH_NO_PHYSICAL_SOLUTION. The conserving
  !! replacement is not solved at a prescribed wall: it would carry the free wall current to the far reservoir, which
  !! has none.
  subroutine solve_presheath_at_wall(self, input, wall_potential_v, solutions, status, message, branch, seed)
    class(fixed_reservoir_solver), intent(in) :: self
    type(fixed_reservoir_input), intent(in) :: input
    real(dp), intent(in) :: wall_potential_v
    type(presheath_result), allocatable, intent(out) :: solutions(:)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    character(len=*), intent(in), optional :: branch
    type(outer_well_seed), intent(in), optional :: seed
    type(fixed_orbits) :: model
    type(presheath_result) :: trial
    character(len=5) :: selected, tries(3)
    character(len=256) :: attempt
    integer(i32) :: st
    integer :: i, count
    logical :: numerical
    allocate (solutions(0))
    numerical = .false.
    selected = 'auto'
    if (present(branch)) selected = branch
    call check_presheath(self, input, selected, seed, .true., status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'The prescribed wall potential must be finite.'
    if (.not. ieee_is_finite(wall_potential_v)) return
    message = 'The conserving replacement is solved only for a zero-current wall (solve_presheath).'
    if (trim(self%presheath_replacement) == 'conserving') return
    if (trim(selected) /= 'auto') then
      tries(1) = selected
      count = 1
    else if (wall_potential_v < 0.0_dp) then
      tries(:2) = ['C    ', 'A    ']
      count = 2
    else
      tries = ['A    ', 'B_out', 'B_nw ']
      count = 3
    end if
    call model%initialize(input, self%presheath_order)
    call set_replacement(model, self%presheath_replacement, status, message)
    if (status /= SHEATH_OK) return
    message = ''
    do i = 1, count
      if (trim(selected) == 'auto' .and. trim(tries(i)) == 'B_out' .and. size(solutions) > 0) then
        if (any(solutions%branch == 'A')) cycle
      end if
      if (present(seed) .and. trim(tries(i)) == 'B_out') then
        call presheath_solve(model, tries(i), self%presheath_nodes, self%far_tau, self%ratio_tolerance, &
            self%scan_points, trial, st, attempt, seed, fixed_wall=wall_potential_v)
      else
        call presheath_solve(model, tries(i), self%presheath_nodes, self%far_tau, self%ratio_tolerance, &
            self%scan_points, trial, st, attempt, fixed_wall=wall_potential_v)
      end if
      if (st == SHEATH_OK) then
        solutions = [solutions, trial]
      else if (st == SHEATH_NUMERICAL_FAILURE .or. .not. numerical) then
        if (st == SHEATH_NUMERICAL_FAILURE) numerical = .true.
        message = trim(tries(i))//': '//trim(attempt)
      end if
    end do
    status = SHEATH_NO_PHYSICAL_SOLUTION
    if (numerical) status = SHEATH_NUMERICAL_FAILURE
    if (size(solutions) == 0) return
    status = SHEATH_OK
    message = ''
  end subroutine solve_presheath_at_wall

  !> Zero-current collisionless sheath plus quasi-neutral outer region. branch is A, B_out, B_nw or C, or auto for
  !! the first branch that solves in presheath_branch_order. The far reservoir must be neutral. A nearby B_out
  !! result's seed continues an outer valley whose edge is a fold of the outer neutral curve.
  subroutine solve_presheath(self, input, branch, solution, status, message, seed)
    class(fixed_reservoir_solver), intent(in) :: self
    type(fixed_reservoir_input), intent(in) :: input
    character(len=*), intent(in) :: branch
    type(presheath_result), intent(out) :: solution
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(outer_well_seed), intent(in), optional :: seed
    type(fixed_orbits) :: model
    character(len=5) :: order(4)
    character(len=256) :: attempt
    integer :: i
    logical :: numerical
    call check_presheath(self, input, branch, seed, .false., status, message)
    if (status /= SHEATH_OK) return
    call model%initialize(input, self%presheath_order)
    call set_replacement(model, self%presheath_replacement, status, message)
    if (status /= SHEATH_OK) return
    if (trim(branch) /= 'auto') then
      call presheath_solve(model, branch, self%presheath_nodes, self%far_tau, self%ratio_tolerance, self%scan_points, &
          solution, status, message, seed)
      return
    end if
    call presheath_branch_order(self, input, order, status, message)
    if (status /= SHEATH_OK) return
    numerical = .false.
    message = ''
    do i = 1, size(order)
      if (trim(order(i)) == 'B_out') then
        call presheath_solve(model, order(i), self%presheath_nodes, self%far_tau, self%ratio_tolerance, &
            self%scan_points, solution, status, attempt, seed)
      else
        call presheath_solve(model, order(i), self%presheath_nodes, self%far_tau, self%ratio_tolerance, &
            self%scan_points, solution, status, attempt)
      end if
      if (status == SHEATH_OK) then
        message = ''
        return
      end if
      if (status == SHEATH_NUMERICAL_FAILURE) numerical = .true.
      if (len_trim(message) > 0) message = trim(message)//' | '
      message = trim(message)//trim(order(i))//': '//trim(attempt)
    end do
    status = SHEATH_NO_PHYSICAL_SOLUTION
    if (numerical) status = SHEATH_NUMERICAL_FAILURE
  end subroutine solve_presheath

  !> Presheath branches in the order the auto choices try them: C, A, B_nw, B_out when every emitted electron
  !! escapes at 0 V (the zero-current wall is then negative), otherwise A, B_out, B_nw, C. Where the branch criterion
  !! gives neither A nor no_minimum, B_out and B_nw go before A (C, B_nw, B_out, A and B_out, B_nw, A, C): without
  !! an electron-rich valley at or below 0 V only a positive valley can be A, and A fails fast where it is absent
  !! while B_out and B_nw do not. The order only saves time: another branch can coexist, and the first one that
  !! solves is not selected for stability.
  subroutine presheath_branch_order(self, input, order, status, message)
    class(fixed_reservoir_solver), intent(in) :: self
    type(fixed_reservoir_input), intent(in) :: input
    character(len=5), intent(out) :: order(4)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(fixed_branch_criterion) :: criterion
    type(fixed_orbits) :: model
    logical :: all_escape, a_side
    order = ''
    call self%classify_branch(input, criterion, status, message)
    if (status /= SHEATH_OK) return
    call model%initialize(input, 24)
    all_escape = model%escape(0.0_dp) >= model%source
    a_side = trim(criterion%outcome) == 'A' .or. trim(criterion%outcome) == 'no_minimum'
    if (all_escape .and. a_side) then
      order = [character(len=5) :: 'C', 'A', 'B_nw', 'B_out']
    else if (all_escape) then
      order = [character(len=5) :: 'C', 'B_nw', 'B_out', 'A']
    else if (a_side) then
      order = [character(len=5) :: 'A', 'B_out', 'B_nw', 'C']
    else
      order = [character(len=5) :: 'B_out', 'B_nw', 'A', 'C']
    end if
  end subroutine presheath_branch_order

  subroutine check_column(self, input, status, message)
    class(fixed_reservoir_solver), intent(in) :: self
    type(fixed_reservoir_input), intent(in) :: input
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    call validate_fixed_reservoir(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Finite-column solver does not support surface secondary emission.'
    if (input%secondaries%peak_yield > 0.0_dp) return
    message = 'Use a positive finite height, at least 129 points, quadrature order >= 24 and positive emission.'
    if (.not. (ieee_is_finite(self%height_m) .and. self%height_m > 0.0_dp)) return
    if (self%column_points < 129 .or. self%column_order < 24 .or. .not. positive_emission(input)) return
    status = SHEATH_OK
    message = ''
  end subroutine check_column

  !> Validate the input, settings, branch and an optional B_out seed. prescribed (a wall-potential solve) allows
  !! auto and a seed without escaping flux, which only the zero-current solve uses.
  subroutine check_presheath(self, input, branch, seed, prescribed, status, message)
    class(fixed_reservoir_solver), intent(in) :: self
    type(fixed_reservoir_input), intent(in) :: input
    character(len=*), intent(in) :: branch
    type(outer_well_seed), intent(in), optional :: seed
    logical, intent(in) :: prescribed
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: electrons
    call validate_fixed_reservoir(input, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'The presheath solver does not support surface secondary emission.'
    if (input%secondaries%peak_yield > 0.0_dp) return
    message = 'The presheath solver requires positive emission.'
    if (.not. positive_emission(input)) return
    message = 'The prescribed far reservoir must be neutral.'
    electrons = sum(input%electrons%density_m3)
    if (abs(electrons - input%ion_density_m3) > 1e-10_dp*max(electrons, input%ion_density_m3)) return
    message = 'Use an odd node count >= 9, quadrature order >= 24 and far_tau in [1, 50].'
    if (self%presheath_nodes < 9 .or. mod(self%presheath_nodes, 2) /= 1 .or. self%presheath_order < 24) return
    if (.not. (self%far_tau >= 1.0_dp .and. self%far_tau <= 50.0_dp)) return
    message = 'presheath_replacement must be time, distance or conserving.'
    select case (trim(self%presheath_replacement))
    case ('time', 'distance', 'conserving')
    case default
      return
    end select
    message = 'branch must be auto, A, B_out, B_nw or C.'
    select case (trim(branch))
    case ('A', 'B_out', 'B_nw', 'C', 'auto')
    case default
      return
    end select
    if (present(seed)) then
      message = 'Only B_out uses an outer-well seed.'
      if (trim(branch) /= 'B_out' .and. trim(branch) /= 'auto') return
      message = 'Outer-well seed depth, band and tau must be positive and finite, with a positive escaping flux for a '// &
          'zero-current solve.'
      if (.not. all(ieee_is_finite([seed%minimum_depth_v, seed%band_above_minimum_v, seed%minimum_tau, &
          seed%escaping_flux_m2_s]))) return
      if (min(seed%minimum_depth_v, seed%band_above_minimum_v, seed%minimum_tau) <= 0.0_dp) return
      if (seed%escaping_flux_m2_s < 0.0_dp .or. (.not. prescribed .and. seed%escaping_flux_m2_s <= 0.0_dp)) return
      if (allocated(seed%path_coordinate) .neqv. allocated(seed%path_tau)) return
      if (allocated(seed%path_coordinate)) then
        message = 'The outer-well seed path must have increasing coordinates from 0 to 1.'
        if (size(seed%path_coordinate) /= size(seed%path_tau) .or. size(seed%path_coordinate) < 2) return
        if (.not. all(ieee_is_finite(seed%path_coordinate)) .or. .not. all(ieee_is_finite(seed%path_tau))) return
        if (seed%path_coordinate(1) /= 0.0_dp .or. seed%path_coordinate(size(seed%path_coordinate)) /= 1.0_dp) return
        if (any(seed%path_coordinate(2:) <= seed%path_coordinate(:size(seed%path_coordinate) - 1))) return
      end if
    end if
    status = SHEATH_OK
    message = ''
  end subroutine check_presheath

  logical function positive_emission(input)
    type(fixed_reservoir_input), intent(in) :: input
    real(dp) :: outward, escape, returning
    call emitted_fluxes(input%emission, input%electron_mass_kg, 0.0_dp, outward, escape, returning)
    positive_emission = outward > 0.0_dp .and. ieee_is_finite(outward)
  end function positive_emission

end module sheath_model_fixed_reservoir
