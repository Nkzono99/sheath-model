! SPDX-License-Identifier: MIT
!> Conditions that a fixed-reservoir outer sheath imposes on a simulator's matching plane, and the zero-current
!! iteration that follows the electrons observed leaving it. The plane is the outer model's wall (z = 0).
!! Electrons crossing the plane outward, of any origin, form the outer model's emitted source.
!! Potentials are relative to the far reservoir at 0 V; number fluxes are positive in their named direction.
module sheath_model_fixed_matching
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  use sheath_model_emission, only: emission_source, validate_emission, write_emission_source, read_emission_source, &
      observed_outflow_source
  use sheath_model_reservoir, only: fixed_reservoir_input, reservoir_electrons, reservoir_inward_flux, &
      reservoir_speed_unit
  use sheath_model_fixed_results, only: fixed_branch_criterion, finite_column_result, presheath_result, outer_well_seed
  use sheath_model_fixed_reservoir, only: fixed_reservoir_solver
  use sheath_model_fixed_orbits, only: fixed_orbits, returning
  use sheath_model_presheath_core, only: interpolate_table
  use sheath_model_quadrature, only: gauss_legendre_unit, sort_unique
  use sheath_model_selection, only: select_combined_candidate
  implicit none
  private
  public :: fixed_reservoir_matching_conditions, evaluate_matching_conditions, fixed_reservoir_matching_iteration
  public :: plane_electron_access_energy_ev, plane_ion_access_energy_ev
  public :: plane_electron_escape_threshold_ev, plane_ion_escape_threshold_ev, plane_electron_inward_flux_m2_s
  public :: plane_electron_reflection_threshold_ev
  public :: matching_states_at, select_combined_matching_conditions

  integer, parameter :: state_version = 1
  integer, parameter :: return_bins = 64
  !> Bins of the far electrons that turn below the plane in a plane source built from a surface solution.
  integer, parameter :: turning_bins = 48

  !> Plane potential/field, path extrema, the far reservoir and fluxes on the matching plane.
  !! Electrons leaving the plane with normal energy K at local potential phi_loc escape for
  !! K >= phi_loc - min(phi_loc, electron_path_minimum_v) and come back unchanged for
  !! K <= phi_loc - electron_reflection_potential_v. In between (B_out and B_nw only) they turn in the outer
  !! region and are replaced: the outer model absorbs them and returns the replaced_return_* spectrum instead.
  type :: fixed_reservoir_matching_conditions
    logical :: valid = .false.
    !> 'finite_column' or 'presheath', and the branch (A, B, C; or A, B_out, B_nw, C).
    character(len=13) :: closure = ''
    character(len=5) :: branch = ''
    !> phi_H [V] and E(H+)=-dphi/dz [V/m].
    real(dp) :: plane_potential_v = 0.0_dp
    real(dp) :: plane_field_v_m = 0.0_dp
    !> Lowest potential an electron passes between the plane and the far reservoir besides the plane itself:
    !! the valley for A and B_out, otherwise 0. Ions pass nothing above 0 V.
    real(dp) :: electron_path_minimum_v = 0.0_dp
    real(dp) :: ion_path_maximum_v = 0.0_dp
    !> Lowest turning potential of electrons that return unchanged (the band for B_out and B_nw, otherwise the
    !! path minimum).
    real(dp) :: electron_reflection_potential_v = 0.0_dp
    !> Far reservoir electrons (full-velocity-space components) and electron mass [kg]; inward electrons at the
    !! plane are their inward half restricted to the access energy.
    type(reservoir_electrons), allocatable :: electrons(:)
    real(dp) :: electron_mass_kg = 0.0_dp
    !> Far ion fluid: density, inward entry speed and temperature.
    real(dp) :: ion_reservoir_density_m3 = 0.0_dp
    real(dp) :: ion_entry_speed_mps = 0.0_dp
    real(dp) :: ion_temperature_ev = 0.0_dp
    real(dp) :: electron_inward_flux_m2_s = 0.0_dp
    real(dp) :: ion_inward_flux_m2_s = 0.0_dp
    !> Emitted electrons leaving the plane: all, escaping and not escaping; reflected is the unchanged part of
    !! the non-escaping flux.
    real(dp) :: emitted_outward_flux_m2_s = 0.0_dp
    real(dp) :: emitted_escape_flux_m2_s = 0.0_dp
    real(dp) :: emitted_return_flux_m2_s = 0.0_dp
    real(dp) :: emitted_reflected_flux_m2_s = 0.0_dp
    !> Replaced electrons returning to the plane, binned in far energy E [eV] (normal energy at the plane is
    !! E + phi_loc), with the number flux [m^-2 s^-1] of each bin. Empty when nothing is replaced.
    real(dp), allocatable :: replaced_return_energy_edges_ev(:), replaced_return_flux_m2_s(:)
    !> Conventional current along +z [A/m^2]; near zero for a zero-current root.
    real(dp) :: net_current_a_m2 = 0.0_dp
  end type fixed_reservoir_matching_conditions

  interface evaluate_matching_conditions
    module procedure matching_from_column, matching_from_presheath
  end interface evaluate_matching_conditions
  interface matching_states_at
    module procedure fixed_matching_states_at
  end interface matching_states_at
  interface select_combined_matching_conditions
    module procedure fixed_select_combined
  end interface select_combined_matching_conditions
  interface plane_electron_access_energy_ev
    module procedure fixed_electron_access_energy_ev
  end interface plane_electron_access_energy_ev
  interface plane_ion_access_energy_ev
    module procedure fixed_ion_access_energy_ev
  end interface plane_ion_access_energy_ev
  interface plane_electron_escape_threshold_ev
    module procedure fixed_electron_escape_threshold_ev
  end interface plane_electron_escape_threshold_ev
  interface plane_ion_escape_threshold_ev
    module procedure fixed_ion_escape_threshold_ev
  end interface plane_ion_escape_threshold_ev
  interface plane_electron_inward_flux_m2_s
    module procedure fixed_electron_inward_flux_m2_s
  end interface plane_electron_inward_flux_m2_s

  !> Zero-current fixed-reservoir root that follows the observed emitted source. An explicit branch is the only
  !! one tried. With auto, initialize tries initial_order (default from the branch criterion) and update tries the
  !! current branch first, then the branch it joins continuously (continuation_order), then the rest, seeding B_out
  !! from the current outer valley. initialize_from_wall starts
  !! from the surface solution seen on a plane above the emitting surface.
  type :: fixed_reservoir_matching_iteration
    private
    logical :: initialized = .false.
    character(len=5) :: policy = 'auto'
    character(len=5) :: current = ''
    type(fixed_reservoir_input) :: reservoir
    type(fixed_reservoir_solver) :: solver
    type(finite_column_result) :: column
    type(presheath_result) :: presheath
    type(fixed_reservoir_matching_conditions) :: matching
    integer(i32) :: solves = 0_i32
    real(dp) :: change = 0.0_dp
  contains
    procedure :: initialize
    procedure :: initialize_from_wall
    procedure :: update
    procedure :: conditions => iteration_conditions
    procedure :: source => iteration_source
    procedure :: accepted_solves => iteration_accepted_solves
    procedure :: relative_change => iteration_relative_change
    procedure :: write_state
    procedure :: read_state
  end type fixed_reservoir_matching_iteration

contains

  !> Exterior candidates at a prescribed plane potential [V] for solver%closure, with the plane current left free
  !! (net_current_a_m2): finite column B above 0 V or C below plus every turning root (A) on the valley scan;
  !! presheath C and A below 0 V, A, B_out (when A is not found) and B_nw above. seed continues a nearby outer
  !! valley (B_out).
  !! Empty with SHEATH_NO_PHYSICAL_SOLUTION when none is found; a finite scan can miss roots.
  subroutine fixed_matching_states_at(reservoir, solver, plane_potential_v, candidates, status, message, seed)
    type(fixed_reservoir_input), intent(in) :: reservoir
    type(fixed_reservoir_solver), intent(in) :: solver
    real(dp), intent(in) :: plane_potential_v
    type(fixed_reservoir_matching_conditions), allocatable, intent(out) :: candidates(:)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(outer_well_seed), intent(in), optional :: seed
    type(finite_column_result), allocatable :: columns(:)
    type(presheath_result), allocatable :: solutions(:)
    type(fixed_reservoir_matching_conditions) :: trial
    integer(i32) :: st
    integer :: i
    character(len=256) :: attempt
    allocate (candidates(0))
    status = SHEATH_INVALID_ARGUMENT
    select case (trim(solver%closure))
    case ('finite_column')
      message = 'Only the presheath closure uses an outer-well seed.'
      if (present(seed)) return
      call solver%solve_finite_column_at_wall(reservoir, plane_potential_v, columns, status, message)
      if (status /= SHEATH_OK) return
      do i = 1, size(columns)
        call evaluate_matching_conditions(reservoir, columns(i), trial, st, attempt)
        if (st == SHEATH_OK) candidates = [candidates, trial]
      end do
    case ('presheath')
      call solver%solve_presheath_at_wall(reservoir, plane_potential_v, solutions, status, message, seed=seed)
      if (status /= SHEATH_OK) return
      do i = 1, size(solutions)
        call evaluate_matching_conditions(reservoir, solutions(i), trial, st, attempt)
        if (st == SHEATH_OK) candidates = [candidates, trial]
      end do
    case default
      message = 'closure must be finite_column or presheath.'
      return
    end select
    status = SHEATH_NUMERICAL_FAILURE
    message = 'No candidate has finite plane conditions.'
    if (size(candidates) == 0) return
    status = SHEATH_OK
    message = ''
  end subroutine fixed_matching_states_at

  !> Select a candidate by the weighted mismatch in inner field and current, as for the Zhao conditions:
  !! target_index minimizes hypot((E(H+) - E(H-))/sigma_field_v_m, (J/(e Gamma_i))/sigma_current) and selected_index
  !! is the candidate of the target's branch nearest the potential relaxed from previous toward it (max_step_v = 0
  !! disables the step cap). Closure of all candidates should match previous.
  subroutine fixed_select_combined(candidates, previous, inner_field_v_m, sigma_field_v_m, &
      sigma_current, relaxation, max_step_v, selected_index, target_index, status, message)
    type(fixed_reservoir_matching_conditions), intent(in) :: candidates(:), previous
    real(dp), intent(in) :: inner_field_v_m, sigma_field_v_m, sigma_current, relaxation, max_step_v
    integer, intent(out) :: selected_index, target_index
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    logical :: valid(size(candidates))
    integer :: i
    valid = candidates%valid
    do i = 1, size(candidates)
      if (candidates(i)%closure /= previous%closure) valid(i) = .false.
    end do
    call select_combined_candidate(valid, candidates%plane_potential_v, candidates%plane_field_v_m, &
        candidates%net_current_a_m2, qe*candidates%ion_inward_flux_m2_s, candidates%electron_path_minimum_v, &
        candidates%branch, previous%valid, previous%plane_potential_v, inner_field_v_m, sigma_field_v_m, &
        sigma_current, relaxation, max_step_v, selected_index, target_index, status, message)
  end subroutine fixed_select_combined

  pure real(dp) function fixed_electron_access_energy_ev(conditions, plane_potential_v) result(energy_ev)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    real(dp), intent(in) :: plane_potential_v
    energy_ev = -min(plane_potential_v, conditions%electron_path_minimum_v, 0.0_dp)
  end function fixed_electron_access_energy_ev

  pure real(dp) function fixed_ion_access_energy_ev(conditions, plane_potential_v) result(energy_ev)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    real(dp), intent(in) :: plane_potential_v
    energy_ev = max(plane_potential_v, conditions%ion_path_maximum_v, 0.0_dp)
  end function fixed_ion_access_energy_ev

  pure real(dp) function fixed_electron_escape_threshold_ev(conditions, plane_potential_v) result(energy_ev)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    real(dp), intent(in) :: plane_potential_v
    energy_ev = plane_potential_v - min(plane_potential_v, conditions%electron_path_minimum_v)
  end function fixed_electron_escape_threshold_ev

  pure real(dp) function fixed_ion_escape_threshold_ev(conditions, plane_potential_v) result(energy_ev)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    real(dp), intent(in) :: plane_potential_v
    energy_ev = max(plane_potential_v, conditions%ion_path_maximum_v) - plane_potential_v
  end function fixed_ion_escape_threshold_ev

  !> Normal energy [eV] at the plane up to which an electron leaving outward comes back unchanged:
  !! max(0, plane_potential_v - electron_reflection_potential_v), capped at the escape threshold.
  pure real(dp) function plane_electron_reflection_threshold_ev(conditions, plane_potential_v) result(energy_ev)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    real(dp), intent(in) :: plane_potential_v
    energy_ev = min(max(plane_potential_v - conditions%electron_reflection_potential_v, 0.0_dp), &
        fixed_electron_escape_threshold_ev(conditions, plane_potential_v))
  end function plane_electron_reflection_threshold_ev

  !> Number flux [1/(m^2 s)] of far electrons reaching a plane at local potential plane_potential_v: the inward
  !! half of the reservoir components above the access energy. A nonpositive electron_mass_kg uses the mass stored
  !! in the conditions.
  pure real(dp) function fixed_electron_inward_flux_m2_s(conditions, plane_potential_v, electron_mass_kg) result(flux)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    real(dp), intent(in) :: plane_potential_v, electron_mass_kg
    real(dp) :: mass
    mass = electron_mass_kg
    if (.not. mass > 0.0_dp) mass = conditions%electron_mass_kg
    flux = 0.0_dp
    if (.not. allocated(conditions%electrons)) return
    flux = reservoir_inward_flux(conditions%electrons, reservoir_speed_unit(mass), &
        fixed_electron_access_energy_ev(conditions, plane_potential_v))
  end function fixed_electron_inward_flux_m2_s

  !> Conditions of a finite-column root for the input it was solved with.
  subroutine matching_from_column(input, root, conditions, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    type(finite_column_result), intent(in) :: root
    type(fixed_reservoir_matching_conditions), intent(out) :: conditions
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(fixed_orbits) :: model
    real(dp) :: minimum
    status = SHEATH_INVALID_ARGUMENT
    message = 'Matching conditions need a valid finite-column root.'
    if (.not. root%valid) return
    call model%initialize(input, 24)
    minimum = 0.0_dp
    if (root%branch == 'A') minimum = root%minimum_potential_v
    call fill_conditions(model, input, 'finite_column', root%branch, root%wall_potential_v, root%wall_field_v_m, &
        minimum, minimum, conditions, status, message)
  end subroutine matching_from_column

  !> Conditions of a presheath root for the input it was solved with, including the replaced-return spectrum.
  subroutine matching_from_presheath(input, root, conditions, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    type(presheath_result), intent(in) :: root
    type(fixed_reservoir_matching_conditions), intent(out) :: conditions
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(fixed_orbits) :: model
    real(dp) :: minimum, reflection
    status = SHEATH_INVALID_ARGUMENT
    message = 'Matching conditions need a valid presheath root.'
    if (.not. root%valid) return
    call model%initialize(input, 24)
    minimum = 0.0_dp
    if (trim(root%branch) == 'A' .or. trim(root%branch) == 'B_out') minimum = root%minimum_potential_v
    reflection = minimum
    if (trim(root%branch) == 'B_out' .or. trim(root%branch) == 'B_nw') reflection = root%band_potential_v
    call fill_conditions(model, input, 'presheath', root%branch, root%wall_potential_v, root%wall_field_v_m, &
        minimum, reflection, conditions, status, message)
    if (status /= SHEATH_OK) return
    if (reflection > minimum) then
      call replaced_return(model, root, -reflection, -minimum, conditions, status, message)
    end if
  end subroutine matching_from_presheath

  subroutine fill_conditions(model, input, closure, branch, wall, field, minimum, reflection, conditions, status, message)
    type(fixed_orbits), intent(in) :: model
    type(fixed_reservoir_input), intent(in) :: input
    character(len=*), intent(in) :: closure, branch
    real(dp), intent(in) :: wall, field, minimum, reflection
    type(fixed_reservoir_matching_conditions), intent(inout) :: conditions
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: unit
    unit = model%speed*model%density
    conditions%closure = closure
    conditions%branch = branch
    conditions%plane_potential_v = wall
    conditions%plane_field_v_m = field
    conditions%electron_path_minimum_v = minimum
    conditions%ion_path_maximum_v = 0.0_dp
    conditions%electron_reflection_potential_v = reflection
    conditions%electrons = input%electrons
    conditions%electron_mass_kg = input%electron_mass_kg
    conditions%ion_reservoir_density_m3 = input%ion_density_m3
    conditions%ion_entry_speed_mps = input%ion_entry_speed_mps
    conditions%ion_temperature_ev = input%ion_temperature_ev
    conditions%electron_inward_flux_m2_s = reservoir_inward_flux(input%electrons, model%speed, &
        -min(wall, minimum, 0.0_dp))
    conditions%ion_inward_flux_m2_s = input%ion_density_m3*input%ion_entry_speed_mps
    conditions%emitted_outward_flux_m2_s = model%source*unit
    conditions%emitted_escape_flux_m2_s = model%emission%flux_above(wall - min(wall, minimum))*unit
    conditions%emitted_return_flux_m2_s = conditions%emitted_outward_flux_m2_s - conditions%emitted_escape_flux_m2_s
    conditions%emitted_reflected_flux_m2_s = conditions%emitted_outward_flux_m2_s &
        - model%emission%flux_above(max(wall - reflection, 0.0_dp))*unit
    if (reflection <= minimum) conditions%emitted_reflected_flux_m2_s = conditions%emitted_return_flux_m2_s
    allocate (conditions%replaced_return_energy_edges_ev(0), conditions%replaced_return_flux_m2_s(0))
    conditions%net_current_a_m2 = qe*(conditions%electron_inward_flux_m2_s - conditions%ion_inward_flux_m2_s &
        - conditions%emitted_outward_flux_m2_s + conditions%emitted_reflected_flux_m2_s)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Matching plane field or fluxes are non-finite or have unphysical signs.'
    if (.not. all(ieee_is_finite([wall, field, conditions%electron_inward_flux_m2_s, &
        conditions%emitted_escape_flux_m2_s, conditions%emitted_reflected_flux_m2_s]))) return
    if (conditions%electron_inward_flux_m2_s < 0.0_dp .or. conditions%emitted_escape_flux_m2_s < 0.0_dp) return
    conditions%valid = .true.
    status = SHEATH_OK
    message = ''
  end subroutine fill_conditions

  !> Bin the replaced electrons that return to the plane in far energy between low and high [eV].
  subroutine replaced_return(model, root, low, high, conditions, status, message)
    type(fixed_orbits), intent(in) :: model
    type(presheath_result), intent(in) :: root
    real(dp), intent(in) :: low, high
    type(fixed_reservoir_matching_conditions), intent(inout) :: conditions
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: edges(:), flux(:)
    real(dp) :: x(8), w(8), energy, depth, outward, inward, turn, g
    integer :: i, j
    depth = max(-root%minimum_potential_v, 0.0_dp)
    if (.not. root%has_minimum) depth = 0.0_dp
    edges = sort_unique([(low + (high - low)*real(i, dp)/real(return_bins, dp), i=0, return_bins), &
        model%emission%breaks(root%wall_potential_v, low, high)])
    allocate (flux(size(edges) - 1))
    call gauss_legendre_unit(8, x, w)
    do i = 1, size(flux)
      flux(i) = 0.0_dp
      do j = 1, 8
        energy = edges(i) + (edges(i + 1) - edges(i))*x(j)
        turn = interpolate_table(root%turning_energy_ev, root%turning_tau, energy)
        call model%targets(energy, depth, outward, inward)
        g = returning(model%photo(energy, root%wall_potential_v), outward, inward, turn, 0.0_dp)
        flux(i) = flux(i) + w(j)*(edges(i + 1) - edges(i))*g
      end do
      flux(i) = 0.5_dp*model%speed*model%density*flux(i)
    end do
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Replaced-return spectrum is non-finite or negative.'
    if (.not. all(ieee_is_finite(flux)) .or. any(flux < 0.0_dp)) return
    conditions%replaced_return_energy_edges_ev = edges
    conditions%replaced_return_flux_m2_s = flux
    conditions%net_current_a_m2 = conditions%net_current_a_m2 + qe*sum(flux)
    status = SHEATH_OK
    message = ''
  end subroutine replaced_return

  !> Solve the first root with reservoir%emission as the emitted source. branch is auto (default) or one branch of
  !! the closure (finite_column: A, B, C; presheath: A, B_out, B_nw, C). initial_order lists branches separated by
  !! spaces for auto; the default is the column's monotone-first search or, for the presheath, default_order: C first
  !! when all emission escapes at 0 V (A next when the branch criterion gives A), else A or B_out by the criterion.
  subroutine initialize(self, reservoir, solver, status, message, branch, initial_order)
    class(fixed_reservoir_matching_iteration), intent(out) :: self
    type(fixed_reservoir_input), intent(in) :: reservoir
    type(fixed_reservoir_solver), intent(in) :: solver
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    character(len=*), intent(in), optional :: branch, initial_order
    character(len=64) :: order
    type(outer_well_seed) :: no_seed

    self%reservoir = reservoir
    self%solver = solver
    if (present(branch)) self%policy = branch
    status = SHEATH_INVALID_ARGUMENT
    message = 'closure must be finite_column or presheath.'
    if (trim(solver%closure) /= 'finite_column' .and. trim(solver%closure) /= 'presheath') return
    message = 'branch must be auto or a branch of the closure.'
    if (.not. allowed(solver%closure, self%policy, .true.)) return
    if (trim(self%policy) /= 'auto') then
      order = self%policy
    else if (present(initial_order)) then
      order = initial_order
      message = 'initial_order must list branches of the closure.'
      if (.not. valid_order(solver%closure, order)) return
    else
      call default_order(self%solver, self%reservoir, order, status, message)
      if (status /= SHEATH_OK) return
    end if
    call solve_in_order(self%solver, self%reservoir, order, no_seed, .false., self%column, self%presheath, &
        self%matching, status, message, 0.0_dp)
    if (status /= SHEATH_OK) return
    self%current = self%matching%branch
    self%solves = 1_i32
    self%change = 0.0_dp
    self%initialized = .true.
  end subroutine initialize

  !> Start from the zero-current solution anchored at the emitting surface, seen on a matching plane at
  !! plane_height_m [m] above it. reservoir%emission is the surface emission and solver the plane-level solver; for
  !! finite_column, solver%height_m is the column above the plane and the surface solve spans
  !! plane_height_m + solver%height_m. The surface root is found as initialize finds its first root (initial_order).
  !! The electrons that cross the plane upward in it become the plane source (plane_source_from_surface), and the
  !! plane-level root of the branch the plane sees (the surface branch, or C when the electron path below the plane
  !! passes a lower potential than the plane) must reproduce the surface potential at the plane within
  !! potential_tolerance_v [V] (default 1e-3). Otherwise the status is SHEATH_NUMERICAL_FAILURE and the iteration
  !! stays uninitialized. The branch policy is auto, and the stored source, root and conditions are those of the
  !! plane problem, so update, write_state and read_state continue as after initialize.
  subroutine initialize_from_wall(self, reservoir, solver, plane_height_m, status, message, initial_order, &
      potential_tolerance_v)
    class(fixed_reservoir_matching_iteration), intent(out) :: self
    type(fixed_reservoir_input), intent(in) :: reservoir
    type(fixed_reservoir_solver), intent(in) :: solver
    real(dp), intent(in) :: plane_height_m
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    character(len=*), intent(in), optional :: initial_order
    real(dp), intent(in), optional :: potential_tolerance_v
    type(fixed_reservoir_solver) :: surface_solver
    type(finite_column_result) :: column
    type(presheath_result) :: presheath
    type(fixed_reservoir_matching_conditions) :: surface, empty
    type(outer_well_seed) :: no_seed
    character(len=64) :: order
    character(len=5) :: branch
    character(len=16) :: values(2)
    real(dp) :: tolerance, wall, plane, field, lowest
    logical :: ok

    status = SHEATH_INVALID_ARGUMENT
    message = 'closure must be finite_column or presheath.'
    if (trim(solver%closure) /= 'finite_column' .and. trim(solver%closure) /= 'presheath') return
    message = 'The plane height must be positive and finite, and so must a finite column above the plane.'
    if (.not. (ieee_is_finite(plane_height_m) .and. plane_height_m > 0.0_dp)) return
    if (trim(solver%closure) == 'finite_column' .and. &
        .not. (ieee_is_finite(solver%height_m) .and. solver%height_m > 0.0_dp)) return
    tolerance = 1e-3_dp
    if (present(potential_tolerance_v)) tolerance = potential_tolerance_v
    message = 'The potential tolerance must be positive and finite.'
    if (.not. (ieee_is_finite(tolerance) .and. tolerance > 0.0_dp)) return
    surface_solver = solver
    if (trim(solver%closure) == 'finite_column') surface_solver%height_m = plane_height_m + solver%height_m
    if (present(initial_order)) then
      order = initial_order
      message = 'initial_order must list branches of the closure.'
      if (.not. valid_order(solver%closure, order)) return
    else
      call default_order(surface_solver, reservoir, order, status, message)
      if (status /= SHEATH_OK) return
    end if
    call solve_in_order(surface_solver, reservoir, order, no_seed, .false., column, presheath, surface, status, &
        message, 0.0_dp)
    if (status /= SHEATH_OK) then
      message = 'Surface solve: '//trim(message)
      return
    end if

    status = SHEATH_INVALID_ARGUMENT
    if (trim(solver%closure) == 'finite_column') then
      call profile_at(column%z_m, column%potential_v, column%field_v_m, plane_height_m, plane, field, lowest, ok)
    else
      call profile_at(presheath%sheath_z_m, presheath%sheath_potential_v, presheath%sheath_field_v_m, &
          plane_height_m, plane, field, lowest, ok)
    end if
    message = 'The plane must lie inside the collisionless sheath of the surface solution.'
    if (.not. ok) return
    wall = surface%plane_potential_v
    branch = surface%branch
    if (lowest < plane) branch = 'C'
    call plane_source_from_surface(reservoir, wall, plane, lowest, self%reservoir, status, message)
    if (status /= SHEATH_OK) return

    self%solver = solver
    call solve_in_order(solver, self%reservoir, branch, presheath%seed, trim(branch) == 'B_out', self%column, &
        self%presheath, self%matching, status, message, merge(plane, 0.0_dp, trim(branch) == 'B_nw'))
    if (status /= SHEATH_OK) then
      message = 'Plane solve: '//trim(message)
      self%matching = empty
      return
    end if
    if (abs(self%matching%plane_potential_v - plane) > tolerance) then
      write (values(1), '(es16.8)') self%matching%plane_potential_v
      write (values(2), '(es16.8)') plane
      status = SHEATH_NUMERICAL_FAILURE
      message = 'Plane root '//trim(adjustl(values(1)))//' V does not reproduce the surface solution at the plane, '// &
          trim(adjustl(values(2)))//' V.'
      self%matching = empty
      return
    end if
    self%current = self%matching%branch
    self%solves = 1_i32
    self%change = 0.0_dp
    self%initialized = .true.
  end subroutine initialize_from_wall

  !> Re-solve with a new emitted source. On failure the previous source, root and conditions are kept and status
  !! reports why; relative_change is updated only by accepted solves.
  subroutine update(self, source, status, message)
    class(fixed_reservoir_matching_iteration), intent(inout) :: self
    type(emission_source), intent(in) :: source
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(fixed_reservoir_input) :: trial
    type(finite_column_result) :: column
    type(presheath_result) :: presheath
    type(fixed_reservoir_matching_conditions) :: matching
    character(len=64) :: order

    status = SHEATH_INVALID_ARGUMENT
    message = 'Matching iteration must be initialized before update.'
    if (.not. self%initialized) return
    call validate_emission(source, status, message)
    if (status /= SHEATH_OK) return
    if (trim(self%policy) /= 'auto') then
      order = self%policy
    else
      order = continuation_order(self%solver%closure, self%current, self%matching%plane_potential_v)
    end if
    trial = self%reservoir
    trial%emission = source
    call solve_in_order(self%solver, trial, order, self%presheath%seed, trim(self%current) == 'B_out', column, &
        presheath, matching, status, message, merge(self%matching%plane_potential_v, 0.0_dp, &
        trim(self%current) == 'B_nw'))
    if (status /= SHEATH_OK) return
    self%change = max(relative_difference(matching%emitted_outward_flux_m2_s, self%matching%emitted_outward_flux_m2_s), &
        relative_difference(source%mean_normal_energy(), self%reservoir%emission%mean_normal_energy()))
    self%reservoir = trial
    self%column = column
    self%presheath = presheath
    self%matching = matching
    self%current = matching%branch
    self%solves = self%solves + 1_i32
  end subroutine update

  type(fixed_reservoir_matching_conditions) function iteration_conditions(self) result(conditions)
    class(fixed_reservoir_matching_iteration), intent(in) :: self
    conditions = self%matching
  end function iteration_conditions

  type(emission_source) function iteration_source(self) result(source)
    class(fixed_reservoir_matching_iteration), intent(in) :: self
    source = self%reservoir%emission
  end function iteration_source

  integer(i32) function iteration_accepted_solves(self) result(solves)
    class(fixed_reservoir_matching_iteration), intent(in) :: self
    solves = self%solves
  end function iteration_accepted_solves

  real(dp) function iteration_relative_change(self) result(change)
    class(fixed_reservoir_matching_iteration), intent(in) :: self
    change = self%change
  end function iteration_relative_change

  !> Write the state to an unformatted unit owned by the caller. The reservoir and solver are not written.
  subroutine write_state(self, unit, status, message)
    class(fixed_reservoir_matching_iteration), intent(in) :: self
    integer, intent(in) :: unit
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer :: iostat, n
    status = SHEATH_INVALID_ARGUMENT
    message = 'Matching iteration must be initialized before write.'
    if (.not. self%initialized) return
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Could not write the matching iteration state.'
    n = 0
    if (allocated(self%presheath%seed%path_coordinate)) n = size(self%presheath%seed%path_coordinate)
    write (unit, iostat=iostat) state_version, self%solver%closure, self%policy, self%current, self%solves, self%change, &
        self%matching%plane_potential_v, self%presheath%seed%minimum_depth_v, self%presheath%seed%band_above_minimum_v, &
        self%presheath%seed%minimum_tau, self%presheath%seed%escaping_flux_m2_s, n
    if (iostat /= 0) return
    if (n > 0) then
      write (unit, iostat=iostat) self%presheath%seed%path_coordinate, self%presheath%seed%path_tau
      if (iostat /= 0) return
    end if
    call write_emission_source(self%reservoir%emission, unit, iostat)
    if (iostat /= 0) return
    status = SHEATH_OK
    message = ''
  end subroutine write_state

  !> Restore a state written by write_state for the supplied reservoir and solver. The saved branch is re-solved
  !! with the saved source (B_out from its saved seed); a different branch or no root is an error, not a fallback.
  subroutine read_state(self, unit, reservoir, solver, status, message)
    class(fixed_reservoir_matching_iteration), intent(out) :: self
    integer, intent(in) :: unit
    type(fixed_reservoir_input), intent(in) :: reservoir
    type(fixed_reservoir_solver), intent(in) :: solver
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(outer_well_seed) :: seed
    type(emission_source) :: saved_source
    character(len=13) :: closure
    character(len=5) :: branch
    integer :: version, iostat, n
    integer(i32) :: solves
    real(dp) :: change, wall

    status = SHEATH_INVALID_ARGUMENT
    message = 'Could not read a fixed-reservoir matching state of a supported version.'
    read (unit, iostat=iostat) version, closure, self%policy, self%current, solves, change, wall, seed%minimum_depth_v, &
        seed%band_above_minimum_v, seed%minimum_tau, seed%escaping_flux_m2_s, n
    if (iostat /= 0 .or. version /= state_version .or. n < 0) return
    if (n > 0) then
      allocate (seed%path_coordinate(n), seed%path_tau(n))
      read (unit, iostat=iostat) seed%path_coordinate, seed%path_tau
      if (iostat /= 0) return
    end if
    call read_emission_source(saved_source, unit, iostat)
    if (iostat /= 0) return
    call validate_emission(saved_source, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    message = 'Saved matching state has another closure or an invalid branch.'
    if (closure /= solver%closure) return
    if (.not. allowed(closure, self%current, .false.) .or. .not. allowed(closure, self%policy, .true.)) return
    self%reservoir = reservoir
    self%reservoir%emission = saved_source
    self%solver = solver
    branch = self%current
    call solve_in_order(self%solver, self%reservoir, branch, seed, branch == 'B_out', self%column, self%presheath, &
        self%matching, status, message, wall)
    if (status /= SHEATH_OK) then
      message = 'Saved matching state does not reproduce a root for this reservoir: '//trim(message)
      return
    end if
    self%solves = solves
    self%change = change
    self%initialized = .true.
  end subroutine read_state

  !> Potential [V] and field [V/m] at height [m] on a profile sampled from the wall at ascending z (cubic Hermite in
  !! phi with dphi/dz = -E, linear in E), and the lowest potential on [0, height]. ok is false outside the samples.
  pure subroutine profile_at(z, phi, field, height, phi_at, field_at, lowest, ok)
    real(dp), intent(in) :: z(:), phi(:), field(:), height
    real(dp), intent(out) :: phi_at, field_at, lowest
    logical, intent(out) :: ok
    real(dp) :: h, t
    integer :: i, n
    phi_at = 0.0_dp
    field_at = 0.0_dp
    lowest = 0.0_dp
    n = size(z)
    ok = .false.
    if (n < 2 .or. size(phi) /= n .or. size(field) /= n) return
    if (.not. (height > z(1) .and. height < z(n))) return
    if (any(z(2:) <= z(:n - 1))) return
    i = 1
    do while (z(i + 1) <= height)
      i = i + 1
    end do
    h = z(i + 1) - z(i)
    t = (height - z(i))/h
    phi_at = (2.0_dp*t**3 - 3.0_dp*t**2 + 1.0_dp)*phi(i) - (t**3 - 2.0_dp*t**2 + t)*h*field(i) &
        + (3.0_dp*t**2 - 2.0_dp*t**3)*phi(i + 1) - (t**3 - t**2)*h*field(i + 1)
    field_at = field(i) + t*(field(i + 1) - field(i))
    lowest = min(minval(phi(:i)), phi_at)
    ok = ieee_is_finite(phi_at) .and. ieee_is_finite(field_at)
  end subroutine profile_at

  !> Source of a plane above the emitting surface: the electrons that cross it upward in a surface solution with
  !! wall potential wall, plane potential plane and lowest potential lowest between them [V], returned as input with
  !! that emission. With cut = plane - lowest, they are surface electrons with plane normal energy
  !! K = K_s - (wall - plane) >= cut, and far electrons that pass the plane toward the wall and turn below it,
  !! K = E + plane < cut. A Maxwellian surface source with cut = 0 (monotone descent to the plane) stays an attenuated
  !! Maxwellian; otherwise the outward flux above each edge is evaluated exactly and the source is binned: the
  !! surface spectrum's edges shifted to the plane, a partial bin split near the cut, 48 bins of the turning far
  !! electrons clustered toward the cut, and for a Maxwellian, bins growing from T/256 to 48 T above the cut.
  subroutine plane_source_from_surface(reservoir, wall, plane, lowest, input, status, message)
    type(fixed_reservoir_input), intent(in) :: reservoir
    real(dp), intent(in) :: wall, plane, lowest
    type(fixed_reservoir_input), intent(out) :: input
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(fixed_orbits) :: model
    real(dp), allocatable :: edges(:), shifted(:), flux(:)
    real(dp) :: unit, shift, cut, next
    integer :: i, n

    input = reservoir
    call model%initialize(reservoir, 24)
    unit = model%speed*model%density
    shift = wall - plane
    cut = max(plane - lowest, 0.0_dp)
    if (.not. model%emission%binned .and. cut == 0.0_dp) then
      input%emission = reservoir%emission%with_outward_flux(model%emission%flux_above(shift)*unit, &
          reservoir%electron_mass_kg)
      call validate_emission(input%emission, status, message)
      return
    end if
    allocate (edges(0))
    if (cut > 0.0_dp) edges = [(cut*(1.0_dp - (1.0_dp - real(i, dp)/turning_bins)**2), i=0, turning_bins)]
    if (model%emission%binned) then
      shifted = model%emission%edges - shift
      shifted = pack(shifted, shifted > cut)
      next = cut
      if (size(shifted) > 0) next = shifted(1)
      if (size(shifted) == 0 .or. model%emission%edges(1) - shift < cut) then
        edges = [edges, cut, (cut + (next - cut)*0.5_dp**i, i=1, 8)]
      end if
      edges = [edges, cut, shifted]
    else
      edges = [edges, cut, (cut + model%emission%temperature*2.0_dp**i, i=-8, 5), cut + 48.0_dp*model%emission%temperature]
    end if
    edges = sort_unique(edges)
    n = size(edges) - 1
    allocate (flux(n))
    do i = 1, n
      flux(i) = max(outward_above(edges(i)) - outward_above(edges(i + 1)), 0.0_dp)
    end do
    call observed_outflow_source(edges, flux, input%emission, status, message)
    if (status /= SHEATH_OK) message = 'Plane source: '//trim(message)
  contains
    !> Outward flux [m^-2 s^-1] above plane normal energy k.
    real(dp) function outward_above(k)
      real(dp), intent(in) :: k
      outward_above = model%emission%flux_above(max(k, cut) + shift)*unit
      if (k < cut) outward_above = outward_above + reservoir_inward_flux(reservoir%electrons, model%speed, k - plane) &
          - reservoir_inward_flux(reservoir%electrons, model%speed, cut - plane)
    end function outward_above
  end subroutine plane_source_from_surface

  !> Try branches in order and return the first root with valid conditions.
  subroutine solve_in_order(solver, input, order, seed, use_seed, column, presheath, matching, status, message, &
      wall_guess)
    type(fixed_reservoir_solver), intent(in) :: solver
    type(fixed_reservoir_input), intent(in) :: input
    character(len=*), intent(in) :: order
    type(outer_well_seed), intent(in) :: seed
    logical, intent(in) :: use_seed
    type(finite_column_result), intent(out) :: column
    type(presheath_result), intent(out) :: presheath
    type(fixed_reservoir_matching_conditions), intent(out) :: matching
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in) :: wall_guess
    character(len=5) :: words(8)
    character(len=256) :: attempt
    integer :: count, i

    call split_words(order, words, count)
    message = ''
    status = SHEATH_NUMERICAL_FAILURE
    do i = 1, count
      if (trim(solver%closure) == 'finite_column') then
        call solver%solve_finite_column(input, column, status, attempt, branch=words(i))
        if (status == SHEATH_OK) call evaluate_matching_conditions(input, column, matching, status, attempt)
      else
        if (use_seed .and. trim(words(i)) == 'B_out' .and. seed%minimum_depth_v > 0.0_dp) then
          call solver%solve_presheath(input, words(i), presheath, status, attempt, seed)
        else if (trim(words(i)) == 'B_nw' .and. wall_guess > 0.0_dp) then
          call solver%solve_presheath(input, words(i), presheath, status, attempt, wall_guess_v=wall_guess)
        else
          call solver%solve_presheath(input, words(i), presheath, status, attempt)
        end if
        if (status == SHEATH_OK) call evaluate_matching_conditions(input, presheath, matching, status, attempt)
      end if
      if (status == SHEATH_OK) then
        message = ''
        return
      end if
      if (len_trim(message) > 0) message = trim(message)//' | '
      message = trim(message)//trim(words(i))//': '//trim(attempt)
    end do
  end subroutine solve_in_order

  !> Default auto order: the column's own search (auto), or for the presheath C first when every emitted electron
  !! escapes at 0 V (then A when the branch criterion gives A, else B_nw, B_out, A), else A or B_out by the branch
  !! criterion, then the rest.
  subroutine default_order(solver, input, order, status, message)
    type(fixed_reservoir_solver), intent(in) :: solver
    type(fixed_reservoir_input), intent(in) :: input
    character(len=*), intent(out) :: order
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(fixed_branch_criterion) :: criterion
    type(fixed_orbits) :: model
    if (trim(solver%closure) == 'finite_column') then
      order = 'auto'
      status = SHEATH_OK
      message = ''
      return
    end if
    call solver%classify_branch(input, criterion, status, message)
    if (status /= SHEATH_OK) return
    call model%initialize(input, 24)
    if (model%escape(0.0_dp) >= model%source .and. trim(criterion%outcome) == 'A') then
      order = 'C A B_nw B_out'
    else if (model%escape(0.0_dp) >= model%source) then
      order = 'C B_nw B_out A'
    else if (trim(criterion%outcome) == 'A') then
      order = 'A B_out B_nw C'
    else
      order = 'B_out B_nw A C'
    end if
  end subroutine default_order

  !> Current branch first, then the branch it joins continuously, then the rest. Below 0 V, A and C are one
  !! zero-current family: the valley above the plane reaches the plane where E(H+) changes sign, so A on a negative
  !! plane tries C next and C tries A next (then the monotone B_nw before the outer valley B_out). Otherwise the
  !! rest follow in the closure's order (A, B, C; A, B_out, B_nw, C).
  function continuation_order(closure, current, plane_potential_v) result(order)
    character(len=*), intent(in) :: closure, current
    real(dp), intent(in) :: plane_potential_v
    character(len=64) :: order
    character(len=5) :: words(4)
    integer :: i, count
    if (trim(closure) == 'finite_column') then
      count = 3
      words(1:3) = [character(len=5) :: 'A', 'B', 'C']
      if (trim(current) == 'A' .and. plane_potential_v < 0.0_dp) words(1:3) = [character(len=5) :: 'A', 'C', 'B']
    else
      count = 4
      words = [character(len=5) :: 'A', 'B_out', 'B_nw', 'C']
      if (trim(current) == 'A' .and. plane_potential_v < 0.0_dp) then
        words = [character(len=5) :: 'A', 'C', 'B_out', 'B_nw']
      else if (trim(current) == 'C') then
        words = [character(len=5) :: 'C', 'A', 'B_nw', 'B_out']
      end if
    end if
    order = current
    do i = 1, count
      if (trim(words(i)) /= trim(current)) order = trim(order)//' '//words(i)
    end do
  end function continuation_order

  logical function allowed(closure, branch, allow_auto)
    character(len=*), intent(in) :: closure, branch
    logical, intent(in) :: allow_auto
    allowed = allow_auto .and. trim(branch) == 'auto'
    if (allowed) return
    if (trim(closure) == 'finite_column') then
      allowed = trim(branch) == 'A' .or. trim(branch) == 'B' .or. trim(branch) == 'C'
    else
      allowed = trim(branch) == 'A' .or. trim(branch) == 'B_out' .or. trim(branch) == 'B_nw' .or. trim(branch) == 'C'
    end if
  end function allowed

  logical function valid_order(closure, order)
    character(len=*), intent(in) :: closure, order
    character(len=5) :: words(8)
    integer :: count, i
    call split_words(order, words, count)
    valid_order = count > 0
    do i = 1, count
      if (.not. allowed(closure, words(i), .false.)) valid_order = .false.
    end do
  end function valid_order

  !> Split a blank- or comma-separated list into at most eight words.
  pure subroutine split_words(text, words, count)
    character(len=*), intent(in) :: text
    character(len=5), intent(out) :: words(8)
    integer, intent(out) :: count
    integer :: i, start
    logical :: inside
    count = 0
    words = ''
    inside = .false.
    start = 1
    do i = 1, len(text) + 1
      if (i <= len(text)) then
        if (text(i:i) /= ' ' .and. text(i:i) /= ',') then
          if (.not. inside) start = i
          inside = .true.
          cycle
        end if
      end if
      if (inside .and. count < 8) then
        count = count + 1
        words(count) = text(start:i - 1)
      end if
      inside = .false.
    end do
  end subroutine split_words

  pure real(dp) function relative_difference(new, old) result(change)
    real(dp), intent(in) :: new, old
    change = 0.0_dp
    if (old > 0.0_dp) then
      change = abs(new - old)/old
    else if (new > 0.0_dp) then
      change = 1.0_dp
    end if
  end function relative_difference

end module sheath_model_fixed_matching
