! SPDX-License-Identifier: MIT
!> Conditions that a fixed-reservoir outer sheath imposes on a simulator's matching plane, and the zero-current
!! iteration that follows the electrons observed leaving it. The plane is the outer model's wall (z = 0).
!! Electrons crossing the plane outward, of any origin, form the outer model's emitted source.
!! The outer sheath is closed as solver%closure selects: crossflow (default) or crossflow_linear, presheath,
!! finite_column or rarefaction. Potentials are relative to the far reservoir at 0 V; number fluxes are positive in
!! their named direction.
module sheath_model_fixed_matching
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION, &
      SHEATH_NUMERICAL_FAILURE
  use sheath_model_emission, only: emission_source, maxwellian_emission, validate_emission, write_emission_source, &
      read_emission_source, observed_outflow_source
  use sheath_model_reservoir, only: fixed_reservoir_input, reservoir_electrons, reservoir_inward_flux, &
      reservoir_speed_unit, expand_kappa_mixture
  use sheath_model_fixed_results, only: finite_column_result, presheath_result, outer_well_seed
  use sheath_model_fixed_reservoir, only: fixed_reservoir_solver, presheath_branch_order
  use sheath_model_fixed_orbits, only: fixed_orbits
  use sheath_model_valley, only: inner_layer, crossflow_secondaries, solve_crossflow_layer
  use sheath_model_frozen, only: crossflow_wall_state, steady_states_from_table, edge_inward_table
  use sheath_model_rarefaction, only: rarefaction_input, rarefaction_sheath, rarefaction_profile, &
      solve_rarefaction_sheath, solve_rarefaction_at_wall, sample_rarefaction_profile
  use sheath_model_quadrature, only: sort_unique
  use sheath_model_selection, only: select_combined_candidate
  implicit none
  private
  public :: fixed_reservoir_matching_conditions, evaluate_matching_conditions, fixed_reservoir_matching_iteration
  public :: plane_electron_access_energy_ev, plane_ion_access_energy_ev
  public :: plane_electron_escape_threshold_ev, plane_ion_escape_threshold_ev, plane_electron_inward_flux_m2_s
  public :: plane_electron_reflection_threshold_ev
  public :: matching_states_at, select_combined_matching_conditions

  integer, parameter :: state_version = 6
  !> Bins of the far electrons that turn below the plane in a plane source built from a surface solution.
  integer, parameter :: turning_bins = 48

  !> Plane potential/field, path extrema, the far reservoir and fluxes on the matching plane.
  !! Electrons leaving the plane with normal energy K at local potential phi_loc escape for
  !! K >= phi_loc - min(phi_loc, electron_path_minimum_v) and come back unchanged for
  !! K <= phi_loc - electron_reflection_potential_v. In between (presheath B_out, B_nw and A with a positive valley)
  !! they turn in the outer region and are replaced: the outer model absorbs them and returns the replaced_return_*
  !! spectrum instead. In the cross-flow closures the electrons that enter come from the sheath edge, binned in the
  !! exterior_inward_* table, not from the far components.
  type :: fixed_reservoir_matching_conditions
    logical :: valid = .false.
    !> 'crossflow', 'crossflow_linear', 'presheath', 'finite_column' or 'rarefaction', and the branch (A, B, C for
    !! crossflow; A, C for crossflow_linear; A, B_out, B_nw, C for the presheath; A, B, C for the column; A, C for
    !! rarefaction).
    character(len=16) :: closure = ''
    character(len=5) :: branch = ''
    !> phi_H [V] and E(H+)=-dphi/dz [V/m].
    real(dp) :: plane_potential_v = 0.0_dp
    real(dp) :: plane_field_v_m = 0.0_dp
    !> Lowest potential an electron passes between the plane and the far reservoir besides the plane itself, at
    !! most 0 V: the valley for A and B_out (for the presheath, also an outer potential below it), otherwise 0
    !! (presheath: the lowest outer potential). Ions pass nothing above 0 V. The cross-flow closures have no static
    !! path beyond the sheath edge: this is the lowest potential between the plane and the edge (the valley for A,
    !! the plane for C), and it may lie above 0 V.
    real(dp) :: electron_path_minimum_v = 0.0_dp
    real(dp) :: ion_path_maximum_v = 0.0_dp
    !> Lowest turning potential of electrons that return unchanged: the lowest sheath potential (the band for B_out
    !! and B_nw, the valley for presheath A), otherwise the path minimum.
    real(dp) :: electron_reflection_potential_v = 0.0_dp
    !> Far reservoir electrons (full-velocity-space components) and electron mass [kg]; inward electrons at the
    !! plane are their inward half restricted to the access energy. The rarefaction closure stores the components it
    !! uses: without normal drift, their densities multiplied by the electron normalization of the root.
    type(reservoir_electrons), allocatable :: electrons(:)
    real(dp) :: electron_mass_kg = 0.0_dp
    !> Far ion fluid: density, inward entry speed and temperature. They hold where the potential is
    !! ion_entry_potential_v [V]: 0 V, the far reservoir, except in the rarefaction closure, where the ions enter the
    !! sheath from the edge of the rarefaction wave with the density, the (sound) speed and the potential of that
    !! edge. A cold ion passes a local potential phi_loc with the normal energy
    !! m_i ion_entry_speed_mps**2/(2e) + ion_entry_potential_v - phi_loc [eV].
    real(dp) :: ion_reservoir_density_m3 = 0.0_dp
    real(dp) :: ion_entry_speed_mps = 0.0_dp
    real(dp) :: ion_entry_potential_v = 0.0_dp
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
    !> Cross-flow closures: the whole incoming distribution at the sheath edge, binned in E = K - phi_loc [eV] as the
    !! replaced-return table (K the normal energy where the static sheath potential is phi_loc), with the number
    !! flux [m^-2 s^-1] of each bin. The table starts at minus the edge potential; the bins above the access energy
    !! reach the plane, and their sum at phi_loc = plane_potential_v is electron_inward_flux_m2_s. A candidate of
    !! matching_states_at keeps the table of the zero-current root whose exterior it freezes. Empty for the
    !! presheath and the column, whose entering electrons are the far components above the access energy.
    real(dp), allocatable :: exterior_inward_energy_edges_ev(:), exterior_inward_flux_m2_s(:)
    !> Conventional current along +z [A/m^2]; near zero for a zero-current root.
    real(dp) :: net_current_a_m2 = 0.0_dp
  end type fixed_reservoir_matching_conditions

  interface evaluate_matching_conditions
    module procedure matching_from_column, matching_from_presheath, matching_from_crossflow, matching_from_rarefaction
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
  !! from the current outer valley. A cross-flow closure has one zero-current root for a source (A, C or, with the
  !! nonlinear edge condition, B with emitted electrons returned by the exterior); an explicit
  !! branch only accepts it when it matches. A rarefaction can also have a space-charge-limited root A.
  !! initialize_from_wall starts from the surface solution seen on a plane above the emitting surface.
  type :: fixed_reservoir_matching_iteration
    private
    logical :: initialized = .false.
    character(len=5) :: policy = 'auto'
    character(len=5) :: current = ''
    type(fixed_reservoir_input) :: reservoir
    type(fixed_reservoir_solver) :: solver
    type(finite_column_result) :: column
    type(presheath_result) :: presheath
    type(inner_layer) :: steady
    !> Layer of the surface below the plane, from initialize_from_wall with a cross-flow closure; empty otherwise.
    type(inner_layer) :: surface
    type(rarefaction_sheath) :: wave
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
  !! valley (B_out). A cross-flow closure freezes the exterior of a zero-current root and solves the inner layer alone
  !! (solve_crossflow_at_wall): A on a valley scan and C. The root is frozen, the valid zero-current conditions of the
  !! same closure whose exterior_inward_* table is kept (from the matching iteration or
  !! evaluate_matching_conditions); without it the root is solved here for the reservoir's source, at the cost of
  !! a cross-flow solve per call. A root of branch B cannot be frozen (SHEATH_INVALID_ARGUMENT). These candidates carry
  !! the frozen table and hold only while the exterior has not answered the changed outflow. The rarefaction closure
  !! has one candidate, the wave and sheath of a wall held at the potential (solve_rarefaction_at_wall).
  !! Empty with SHEATH_NO_PHYSICAL_SOLUTION when none is found; a finite scan can miss roots.
  subroutine fixed_matching_states_at(reservoir, solver_in, plane_potential_v, candidates, status, message, seed, frozen)
    type(fixed_reservoir_input), intent(in) :: reservoir
    type(fixed_reservoir_solver), intent(in) :: solver_in
    type(fixed_reservoir_solver) :: solver
    real(dp), intent(in) :: plane_potential_v
    type(fixed_reservoir_matching_conditions), allocatable, intent(out) :: candidates(:)
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(outer_well_seed), intent(in), optional :: seed
    type(fixed_reservoir_matching_conditions), intent(in), optional :: frozen
    type(finite_column_result), allocatable :: columns(:)
    type(presheath_result), allocatable :: solutions(:)
    type(inner_layer) :: steady
    type(crossflow_wall_state), allocatable :: states(:)
    type(fixed_reservoir_matching_conditions) :: trial
    type(rarefaction_input) :: wind
    type(rarefaction_sheath) :: held
    type(fixed_reservoir_input) :: expanded
    real(dp), allocatable :: edges(:), flux(:)
    integer(i32) :: st
    integer :: i
    character(len=256) :: attempt
    solver = current_closure(solver_in)
    allocate (candidates(0))
    status = SHEATH_INVALID_ARGUMENT
    message = 'Only the cross-flow closures freeze an exterior.'
    if (present(frozen) .and. .not. crossflow_closure(solver%closure)) return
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
    case ('crossflow', 'crossflow_linear')
      message = 'Only the presheath closure uses an outer-well seed.'
      if (present(seed)) return
      if (present(frozen)) then
        message = 'frozen must hold valid zero-current conditions of the same cross-flow closure.'
        if (.not. frozen%valid .or. trim(frozen%closure) /= trim(solver%closure)) return
        if (.not. allocated(frozen%exterior_inward_flux_m2_s)) return
        message = 'A frozen exterior needs a zero-current root of branch A or C.'
        if (trim(frozen%branch) == 'B') return
        edges = frozen%exterior_inward_energy_edges_ev
        flux = frozen%exterior_inward_flux_m2_s
      else
        call solve_crossflow(solver, reservoir, steady, status, message)
        if (status /= SHEATH_OK) return
        status = SHEATH_INVALID_ARGUMENT
        message = 'A frozen exterior needs a zero-current root of branch A or C.'
        if (steady%branch == 'B') return
        call edge_inward_table(steady, reservoir%electron_mass_kg, edges, flux)
      end if
      call crossflow_reservoir(reservoir, expanded, status, message)
      if (status /= SHEATH_OK) return
      call steady_states_from_table(expanded, edges, flux, plane_potential_v, states, status, message)
      if (status /= SHEATH_OK) return
      do i = 1, size(states)
        call crossflow_conditions(reservoir, solver%closure, edges, flux, states(i)%branch, states(i)%wall_potential_v, &
            states(i)%wall_field_v_m, states(i)%minimum_potential_v, trial, st, attempt)
        if (st == SHEATH_OK) candidates = [candidates, trial]
      end do
    case ('rarefaction')
      message = 'Only the presheath closure uses an outer-well seed.'
      if (present(seed)) return
      call rarefaction_wind(reservoir, wind, status, message)
      if (status /= SHEATH_OK) return
      call solve_rarefaction_at_wall(wind, plane_potential_v, held, status, message)
      if (status /= SHEATH_OK) return
      call evaluate_matching_conditions(wind, held, trial, st, attempt)
      if (st == SHEATH_OK) candidates = [candidates, trial]
    case default
      message = 'closure must be crossflow, crossflow_linear, presheath, finite_column or rarefaction.'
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

  !> Lowest E = K - phi_loc [eV] of an entering electron that reaches a plane at local potential plane_potential_v:
  !! -min(phi_loc, path minimum, 0) from the far reservoir; in the cross-flow closures, which start the electrons at the
  !! sheath edge, -min(phi_loc, path minimum).
  pure real(dp) function fixed_electron_access_energy_ev(conditions, plane_potential_v) result(energy_ev)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    real(dp), intent(in) :: plane_potential_v
    if (crossflow_closure(conditions%closure)) then
      energy_ev = -min(plane_potential_v, conditions%electron_path_minimum_v)
    else
      energy_ev = -min(plane_potential_v, conditions%electron_path_minimum_v, 0.0_dp)
    end if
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

  !> Number flux [1/(m^2 s)] of entering electrons reaching a plane at local potential plane_potential_v: the inward
  !! half of the reservoir components above the access energy, or in the cross-flow closures the exterior_inward_*
  !! bins above it (a partial bin linear in E). A nonpositive electron_mass_kg uses the mass stored in the
  !! conditions; the cross-flow closures do not use it.
  pure real(dp) function fixed_electron_inward_flux_m2_s(conditions, plane_potential_v, electron_mass_kg) result(flux)
    type(fixed_reservoir_matching_conditions), intent(in) :: conditions
    real(dp), intent(in) :: plane_potential_v, electron_mass_kg
    real(dp) :: mass
    mass = electron_mass_kg
    if (.not. mass > 0.0_dp) mass = conditions%electron_mass_kg
    flux = 0.0_dp
    if (crossflow_closure(conditions%closure)) then
      if (allocated(conditions%exterior_inward_flux_m2_s)) flux = table_above(conditions%exterior_inward_energy_edges_ev, &
          conditions%exterior_inward_flux_m2_s, fixed_electron_access_energy_ev(conditions, plane_potential_v))
      return
    end if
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
    ! Escaping electrons pass every outer potential and the far 0 V; an emitted electron that turns inside the sheath,
    ! below its lowest potential, returns unchanged.
    minimum = min(0.0_dp, minval(root%outer_potential_v))
    if (trim(root%branch) == 'A' .or. trim(root%branch) == 'B_out') minimum = min(minimum, root%minimum_potential_v)
    reflection = minimum
    if (trim(root%branch) == 'A') reflection = root%minimum_potential_v
    if (trim(root%branch) == 'B_out' .or. trim(root%branch) == 'B_nw') reflection = root%band_potential_v
    call fill_conditions(model, input, 'presheath', root%branch, root%wall_potential_v, root%wall_field_v_m, &
        minimum, reflection, conditions, status, message)
    if (status /= SHEATH_OK) return
    if (size(root%replaced_return_bin_flux_m2_s) > 0) call replaced_return(root, conditions, status, message)
  end subroutine matching_from_presheath

  !> Conditions of an inner layer of the cross-flow model (solve_crossflow_layer) for the input it was solved with.
  !! The plane is the wall of the layer (leading order: potential, field, path minimum), the entering electrons are
  !! the incoming distribution at the sheath edge (exterior_inward_*), and every emitted electron that passes the
  !! minimum leaves for good. The closure is crossflow for a layer with the nonlinear edge condition and
  !! crossflow_linear otherwise. The conditions have no reflected electrons: such a layer is refused.
  subroutine matching_from_crossflow(input, root, conditions, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    type(inner_layer), intent(in) :: root
    type(fixed_reservoir_matching_conditions), intent(out) :: conditions
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: edges(:), flux(:)
    status = SHEATH_INVALID_ARGUMENT
    message = 'Matching conditions need a solved cross-flow layer.'
    if (.not. allocated(root%inward_speed_mps) .or. .not. allocated(root%electric_field_v_m)) return
    if (size(root%inward_speed_mps) == 0 .or. size(root%electric_field_v_m) == 0) return
    message = 'Matching conditions need a layer whose wall does not reflect.'
    if (root%reflected_flux_m2_s > 0) return
    call edge_inward_table(root, input%electron_mass_kg, edges, flux)
    call crossflow_conditions(input, merge('crossflow_linear', 'crossflow       ', trim(root%exterior) == 'linear'), &
        edges, flux, root%branch, root%wall_potential_v, root%electric_field_v_m(1), root%minimum_potential_v, conditions, &
        status, message, secondary_flux=root%secondary_flux_m2_s, secondary_temp=input%secondaries%temperature_ev)
  end subroutine matching_from_crossflow

  !> Plane conditions of a cross-flow closure whose entering electrons are the edge table (edge_inward_table): a wall at
  !! wall with field field, below which the lowest layer potential is minimum. The zero-current root uses its own
  !! table; a layer solved at a prescribed wall keeps the table of the root whose exterior is frozen.
  subroutine crossflow_conditions(input, closure, edges, flux, branch, wall, field, minimum, conditions, status, message, &
      secondary_flux, secondary_temp)
    type(fixed_reservoir_input), intent(in) :: input
    character(len=*), intent(in) :: closure, branch
    real(dp), intent(in) :: edges(:), flux(:), wall, field, minimum
    type(fixed_reservoir_matching_conditions), intent(out) :: conditions
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: secondary_flux, secondary_temp
    type(fixed_orbits) :: model
    real(dp) :: sec_flux, sec_temp, sec_escape
    call model%initialize(input, 24)
    call fill_conditions(model, input, closure, branch, wall, field, minimum, minimum, conditions, status, message)
    if (status /= SHEATH_OK) return
    conditions%valid = .false.
    sec_flux = 0.0_dp
    if (present(secondary_flux)) sec_flux = secondary_flux
    sec_temp = input%secondaries%temperature_ev
    if (present(secondary_temp)) sec_temp = secondary_temp
    if (sec_flux > 0.0_dp) then
      sec_escape = sec_flux*exp(-max(wall - min(wall, minimum), 0.0_dp)/sec_temp)
      conditions%emitted_outward_flux_m2_s = conditions%emitted_outward_flux_m2_s + sec_flux
      conditions%emitted_escape_flux_m2_s = conditions%emitted_escape_flux_m2_s + sec_escape
      conditions%emitted_return_flux_m2_s = conditions%emitted_outward_flux_m2_s - conditions%emitted_escape_flux_m2_s
      conditions%emitted_reflected_flux_m2_s = conditions%emitted_return_flux_m2_s
    end if
    conditions%exterior_inward_energy_edges_ev = edges
    conditions%exterior_inward_flux_m2_s = flux
    conditions%electron_inward_flux_m2_s = fixed_electron_inward_flux_m2_s(conditions, wall, 0.0_dp)
    conditions%net_current_a_m2 = qe*(conditions%electron_inward_flux_m2_s - conditions%ion_inward_flux_m2_s &
        - conditions%emitted_outward_flux_m2_s + conditions%emitted_reflected_flux_m2_s)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Cross-flow edge distribution is non-finite or negative.'
    if (.not. all(ieee_is_finite(conditions%exterior_inward_flux_m2_s)) .or. &
        any(conditions%exterior_inward_flux_m2_s < 0.0_dp) .or. &
        .not. ieee_is_finite(conditions%electron_inward_flux_m2_s)) return
    message = 'The energy bins of the cross-flow edge distribution do not ascend.'
    if (size(edges) /= size(flux) + 1 .or. size(flux) < 1) return
    if (.not. all(edges(2:) > edges(:size(edges) - 1))) return
    conditions%valid = .true.
    status = SHEATH_OK
    message = ''
  end subroutine crossflow_conditions

  !> Conditions of a rarefaction root (solve_rarefaction_sheath, or solve_rarefaction_at_wall with a free plane
  !! current) for the input it was solved with. On C all emitted electrons escape. On A the minimum beyond
  !! the plane sets both the incoming wind cutoff and the return barrier of the emitted electrons.
  !! The entering electrons are the components of conditions%electrons, the wind without normal
  !! drift scaled by the electron normalization of the root. The ions enter from the edge of the wave
  !! (ion_entry_potential_v), not from the far reservoir.
  subroutine matching_from_rarefaction(input, root, conditions, status, message)
    type(rarefaction_input), intent(in) :: input
    type(rarefaction_sheath), intent(in) :: root
    type(fixed_reservoir_matching_conditions), intent(out) :: conditions
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    status = SHEATH_INVALID_ARGUMENT
    message = 'Matching conditions need a solved rarefaction sheath and its input.'
    if (.not. allocated(input%electrons) .or. .not. allocated(root%wave_speed_mps)) return
    if (.not. all(ieee_is_finite([root%wall_potential_v, root%wall_field_v_m, root%edge_potential_v, &
        root%edge_density_m3, root%edge_speed_mps, root%ion_flux_m2_s, root%electron_flux_m2_s, &
        root%emitted_flux_m2_s, root%escaping_flux_m2_s, root%minimum_potential_v, root%electron_normalization]))) return
    conditions%closure = 'rarefaction'
    conditions%branch = 'C'
    if (root%minimum_potential_v < root%wall_potential_v) then
      conditions%branch = 'A'
      conditions%electron_path_minimum_v = root%minimum_potential_v
      conditions%electron_reflection_potential_v = root%minimum_potential_v
    end if
    conditions%plane_potential_v = root%wall_potential_v
    conditions%plane_field_v_m = root%wall_field_v_m
    conditions%electrons = input%electrons
    conditions%electrons%density_m3 = root%electron_normalization*input%electrons%density_m3
    conditions%electron_mass_kg = input%electron_mass_kg
    conditions%ion_reservoir_density_m3 = root%edge_density_m3
    conditions%ion_entry_speed_mps = root%edge_speed_mps
    conditions%ion_entry_potential_v = root%edge_potential_v
    conditions%ion_temperature_ev = input%ion_temperature_ev
    conditions%electron_inward_flux_m2_s = fixed_electron_inward_flux_m2_s(conditions, root%wall_potential_v, 0.0_dp)
    conditions%ion_inward_flux_m2_s = root%ion_flux_m2_s
    conditions%emitted_outward_flux_m2_s = root%emitted_flux_m2_s
    conditions%emitted_escape_flux_m2_s = root%escaping_flux_m2_s
    conditions%emitted_return_flux_m2_s = root%emitted_flux_m2_s - root%escaping_flux_m2_s
    conditions%emitted_reflected_flux_m2_s = conditions%emitted_return_flux_m2_s
    allocate (conditions%replaced_return_energy_edges_ev(0), conditions%replaced_return_flux_m2_s(0))
    allocate (conditions%exterior_inward_energy_edges_ev(0), conditions%exterior_inward_flux_m2_s(0))
    conditions%net_current_a_m2 = qe*(conditions%electron_inward_flux_m2_s - conditions%ion_inward_flux_m2_s &
        - conditions%emitted_escape_flux_m2_s)
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Matching plane fluxes of the rarefaction sheath are non-finite or have unphysical signs.'
    if (.not. ieee_is_finite(conditions%electron_inward_flux_m2_s)) return
    if (conditions%electron_inward_flux_m2_s < 0.0_dp .or. conditions%emitted_outward_flux_m2_s < 0.0_dp) return
    conditions%valid = .true.
    status = SHEATH_OK
    message = ''
  end subroutine matching_from_rarefaction

  !> The wind of the rarefaction closure from a fixed reservoir: Maxwellian (kappa = 0) or kappa (kappa > 1.5)
  !! components whose densities add up to the ion density, the signed normal ion speed ion_entry_speed_mps (negative
  !! where the plane faces away from the flow), the emitted source and optional surface secondaries. The closure takes
  !! the electrons without normal drift, so the drifts of the components are not used.
  subroutine rarefaction_wind(reservoir, wind, status, message)
    type(fixed_reservoir_input), intent(in) :: reservoir
    type(rarefaction_input), intent(out) :: wind
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    status = SHEATH_INVALID_ARGUMENT
    message = 'The rarefaction closure needs Maxwellian (kappa 0) or kappa (> 1.5) electron components.'
    if (.not. allocated(reservoir%electrons)) return
    if (size(reservoir%electrons) < 1) return
    if (.not. all(reservoir%electrons%kappa == 0.0_dp .or. &
        (ieee_is_finite(reservoir%electrons%kappa) .and. reservoir%electrons%kappa > 1.5_dp))) return
    message = 'The rarefaction closure needs finite electron drifts and a neutral wind.'
    if (.not. all(ieee_is_finite(reservoir%electrons%drift_mps))) return
    if (.not. (ieee_is_finite(reservoir%ion_density_m3) .and. reservoir%ion_density_m3 > 0.0_dp)) return
    if (.not. all(ieee_is_finite(reservoir%electrons%density_m3) .and. reservoir%electrons%density_m3 > 0.0_dp)) return
    if (.not. abs(sum(reservoir%electrons%density_m3) - reservoir%ion_density_m3) <= &
        1.e-12_dp*reservoir%ion_density_m3) return
    wind%electrons = reservoir%electrons
    wind%electrons%drift_mps = 0.0_dp
    wind%emission = reservoir%emission
    wind%secondaries = reservoir%secondaries
    wind%ion_speed_mps = reservoir%ion_entry_speed_mps
    wind%ion_temperature_ev = reservoir%ion_temperature_ev
    wind%ion_pressure_factor = reservoir%ion_pressure_factor
    wind%ion_mass_kg = reservoir%ion_mass_kg
    wind%electron_mass_kg = reservoir%electron_mass_kg
    status = SHEATH_OK
    message = ''
  end subroutine rarefaction_wind

  !> Prepare a neutral, current-free fixed reservoir for the cross-flow solver, expanding any 3D kappa electron
  !! components (kappa > 1.5) into a 10-component Gauss-Legendre Maxwellian scale mixture.
  subroutine crossflow_reservoir(input, expanded, status, message)
    type(fixed_reservoir_input), intent(in) :: input
    type(fixed_reservoir_input), intent(out) :: expanded
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(reservoir_electrons), allocatable :: components(:)
    integer :: i
    status = SHEATH_INVALID_ARGUMENT
    message = 'The cross-flow closure needs Maxwellian (kappa 0) or kappa (> 1.5) electron components.'
    if (.not. allocated(input%electrons)) return
    if (size(input%electrons) < 1) return
    if (.not. all(input%electrons%kappa == 0.0_dp .or. &
        (ieee_is_finite(input%electrons%kappa) .and. input%electrons%kappa > 1.5_dp))) return
    message = 'Electron components need finite positive density and temperature and finite drift.'
    if (.not. all(ieee_is_finite(input%electrons%density_m3) .and. input%electrons%density_m3 > 0.0_dp .and. &
        ieee_is_finite(input%electrons%temperature_ev) .and. input%electrons%temperature_ev > 0.0_dp .and. &
        ieee_is_finite(input%electrons%drift_mps))) return
    message = 'Secondaries require a finite nonnegative peak yield and positive peak energy and temperature.'
    associate (sec => input%secondaries)
      if (.not. all(ieee_is_finite([sec%peak_yield, sec%peak_energy_ev, sec%temperature_ev]))) return
      if (sec%peak_yield < 0.0_dp .or. min(sec%peak_energy_ev, sec%temperature_ev) <= 0.0_dp) return
    end associate
    expanded = input
    expanded%secondaries%peak_yield = 0.0_dp
    if (any(input%electrons%kappa /= 0.0_dp)) then
      allocate (components(0))
      do i = lbound(input%electrons, 1), ubound(input%electrons, 1)
        associate (c => input%electrons(i))
          if (c%kappa == 0.0_dp) then
            components = [components, c]
          else
            components = [components, expand_kappa_mixture(c%density_m3, c%temperature_ev, c%kappa, c%drift_mps)]
          end if
        end associate
      end do
      call move_alloc(components, expanded%electrons)
    end if
    status = SHEATH_OK
    message = ''
  end subroutine crossflow_reservoir

  !> Sum of the bins above energy, with the partial bin linear in energy. Bins ascend and adjoin.
  pure real(dp) function table_above(edges, flux, energy) result(total)
    real(dp), intent(in) :: edges(:), flux(:), energy
    integer :: i
    total = 0.0_dp
    do i = size(flux), 1, -1
      if (edges(i) >= energy) then
        total = total + flux(i)
      else
        if (edges(i + 1) > energy) total = total + flux(i)*(edges(i + 1) - energy)/(edges(i + 1) - edges(i))
        exit
      end if
    end do
  end function table_above

  pure logical function crossflow_closure(closure)
    character(len=*), intent(in) :: closure
    crossflow_closure = trim(closure) == 'crossflow' .or. trim(closure) == 'crossflow_linear'
  end function crossflow_closure

  !> The solver settings with a deprecated closure keyword replaced by its current name: 'steady' is 'crossflow' and
  !! 'steady_linear' is 'crossflow_linear'. The deprecated keywords will be removed in a later release.
  pure function current_closure(solver_in) result(solver)
    type(fixed_reservoir_solver), intent(in) :: solver_in
    type(fixed_reservoir_solver) :: solver
    solver = solver_in
    select case (trim(solver_in%closure))
    case ('steady')
      solver%closure = 'crossflow'
    case ('steady_linear')
      solver%closure = 'crossflow_linear'
    end select
  end function current_closure

  pure logical function known_closure(closure)
    character(len=*), intent(in) :: closure
    known_closure = crossflow_closure(closure) .or. trim(closure) == 'presheath' .or. &
        trim(closure) == 'finite_column' .or. trim(closure) == 'rarefaction'
  end function known_closure

  !> The zero-current inner layer of solver%closure: crossflow has the nonlinear edge condition, crossflow_linear the
  !! linear exterior.
  subroutine solve_crossflow(solver, input, root, status, message, start)
    type(fixed_reservoir_solver), intent(in) :: solver
    type(fixed_reservoir_input), intent(in) :: input
    type(inner_layer), intent(out) :: root
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(inner_layer), intent(in), optional :: start
    type(fixed_reservoir_input) :: expanded
    type(crossflow_secondaries) :: sec
    character(len=9) :: exterior
    call crossflow_reservoir(input, expanded, status, message)
    if (status /= SHEATH_OK) return
    exterior = merge('nonlinear', 'linear   ', trim(solver%closure) == 'crossflow')
    if (input%secondaries%peak_yield > 0.0_dp) then
      sec = crossflow_secondaries(input%secondaries%peak_yield, input%secondaries%peak_energy_ev, &
          input%secondaries%temperature_ev, 0.0_dp)
      call solve_crossflow_layer(expanded, root, status, message, exterior=exterior, secondaries=sec, start=start)
    else
      call solve_crossflow_layer(expanded, root, status, message, exterior=exterior, start=start)
    end if
  end subroutine solve_crossflow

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
    allocate (conditions%exterior_inward_energy_edges_ev(0), conditions%exterior_inward_flux_m2_s(0))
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

  !> Bin the replaced electrons that return to the plane between the far energies of the root's table [eV].
  subroutine replaced_return(root, conditions, status, message)
    type(presheath_result), intent(in) :: root
    type(fixed_reservoir_matching_conditions), intent(inout) :: conditions
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Replaced-return spectrum is non-finite or negative.'
    if (.not. all(ieee_is_finite(root%replaced_return_bin_flux_m2_s)) .or. &
        any(root%replaced_return_bin_flux_m2_s < 0.0_dp)) return
    conditions%replaced_return_energy_edges_ev = root%replaced_return_energy_ev
    conditions%replaced_return_flux_m2_s = root%replaced_return_bin_flux_m2_s
    conditions%net_current_a_m2 = conditions%net_current_a_m2 + qe*sum(root%replaced_return_bin_flux_m2_s)
    status = SHEATH_OK
    message = ''
  end subroutine replaced_return

  !> Solve the first root with reservoir%emission as the emitted source. branch is auto (default) or one branch of
  !! the closure (crossflow: A, B, C; crossflow_linear: A, C; finite_column: A, B, C; presheath: A, B_out, B_nw, C;
  !! rarefaction: A, C). The rarefaction closure reads the reservoir as rarefaction_wind does: the ion entry speed is
  !! signed and may be below the sound speed, and the electron drifts are not used.
  !! initial_order lists branches separated by spaces for auto; the default is the column's monotone-first search
  !! or, for the presheath, the order of presheath_branch_order (that of solve_presheath with branch auto). A cross-flow
  !! closure solves once and accepts its root when it is in the order. start is an iteration of a nearby reservoir,
  !! such as the previous step of a slowly moving sun, and must not be self: a cross-flow closure first follows its
  !! root (solve_crossflow_layer) and searches as without start when that fails. The other closures do not use it.
  subroutine initialize(self, reservoir, solver_in, status, message, branch, initial_order, start)
    class(fixed_reservoir_matching_iteration), intent(out) :: self
    type(fixed_reservoir_input), intent(in) :: reservoir
    type(fixed_reservoir_solver), intent(in) :: solver_in
    type(fixed_reservoir_solver) :: solver
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    character(len=*), intent(in), optional :: branch, initial_order
    type(fixed_reservoir_matching_iteration), intent(in), optional :: start
    character(len=64) :: order
    type(outer_well_seed) :: no_seed
    type(inner_layer) :: near

    solver = current_closure(solver_in)
    self%reservoir = reservoir
    self%solver = solver
    if (present(branch)) self%policy = branch
    status = SHEATH_INVALID_ARGUMENT
    message = 'closure must be crossflow, crossflow_linear, presheath, finite_column or rarefaction.'
    if (.not. known_closure(solver%closure)) return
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
    if (present(start)) near = start%steady
    call solve_in_order(self%solver, self%reservoir, order, no_seed, .false., self%column, self%presheath, &
        self%steady, self%wave, self%matching, status, message, near)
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
  !! plane problem, so update, write_state and read_state continue as after initialize. In the cross-flow closures the
  !! plane lies in the inner layer of the surface root, and the electrons that turn below the plane come from its
  !! edge distribution. In the rarefaction closure the plane lies in the Debye sheath below the edge of the wave,
  !! which has no finite height: the sheath is sampled to within 1e-4 of the wall-to-edge voltage span.
  !! start is as for initialize; the surface root is followed only when start also came from initialize_from_wall.
  subroutine initialize_from_wall(self, reservoir, solver_in, plane_height_m, status, message, initial_order, &
      potential_tolerance_v, start)
    class(fixed_reservoir_matching_iteration), intent(out) :: self
    type(fixed_reservoir_input), intent(in) :: reservoir
    type(fixed_reservoir_solver), intent(in) :: solver_in
    type(fixed_reservoir_solver) :: solver
    real(dp), intent(in) :: plane_height_m
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    character(len=*), intent(in), optional :: initial_order
    real(dp), intent(in), optional :: potential_tolerance_v
    type(fixed_reservoir_matching_iteration), intent(in), optional :: start
    type(fixed_reservoir_solver) :: surface_solver
    type(finite_column_result) :: column
    type(presheath_result) :: presheath
    type(inner_layer) :: steady, near
    type(rarefaction_sheath) :: wave
    type(rarefaction_input) :: wind
    type(rarefaction_profile) :: sheath
    type(fixed_reservoir_input) :: scaled
    type(fixed_reservoir_matching_conditions) :: surface, empty
    type(outer_well_seed) :: no_seed
    character(len=64) :: order
    character(len=5) :: branch
    character(len=16) :: values(2)
    real(dp) :: tolerance, wall, plane, field, lowest
    logical :: ok

    solver = current_closure(solver_in)
    status = SHEATH_INVALID_ARGUMENT
    message = 'closure must be crossflow, crossflow_linear, presheath, finite_column or rarefaction.'
    if (.not. known_closure(solver%closure)) return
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
    if (present(start)) near = start%surface
    call solve_in_order(surface_solver, reservoir, order, no_seed, .false., column, presheath, steady, wave, surface, &
        status, message, near)
    if (status /= SHEATH_OK) then
      message = 'Surface solve: '//trim(message)
      return
    end if

    status = SHEATH_INVALID_ARGUMENT
    if (trim(solver%closure) == 'finite_column') then
      call profile_at(column%z_m, column%potential_v, column%field_v_m, plane_height_m, plane, field, lowest, ok)
    else if (crossflow_closure(solver%closure)) then
      call profile_at(steady%z_m, steady%potential_v, steady%electric_field_v_m, plane_height_m, &
          plane, field, lowest, ok)
    else if (trim(solver%closure) == 'rarefaction') then
      call rarefaction_wind(reservoir, wind, status, message)
      if (status == SHEATH_OK) call sample_rarefaction_profile(wind, wave, sheath, status, message, points=513, &
          closest=1.0e-4_dp, height_limit=plane_height_m, wall_points=64)
      if (status /= SHEATH_OK) then
        message = 'Surface sheath: '//trim(message)
        return
      end if
      status = SHEATH_INVALID_ARGUMENT
      call profile_at(sheath%height_m, sheath%potential_v, sheath%electric_field_v_m, plane_height_m, &
          plane, field, lowest, ok)
    else
      call profile_at(presheath%sheath_z_m, presheath%sheath_potential_v, presheath%sheath_field_v_m, &
          plane_height_m, plane, field, lowest, ok)
    end if
    message = 'The plane must lie inside the collisionless sheath of the surface solution.'
    if (.not. ok) return
    wall = surface%plane_potential_v
    branch = surface%branch
    if (lowest < plane) branch = 'C'
    if (crossflow_closure(solver%closure)) then
      call plane_source_from_surface(reservoir, wall, plane, lowest, self%reservoir, status, message, &
          surface%exterior_inward_energy_edges_ev, surface%exterior_inward_flux_m2_s, &
          secondary_flux=steady%secondary_flux_m2_s)
      self%reservoir%secondaries%peak_yield = 0.0_dp
    else if (trim(solver%closure) == 'rarefaction') then
      ! The electrons that turn below the plane are those of the surface root, scaled and without drift.
      scaled = reservoir
      scaled%electrons = surface%electrons
      call plane_source_from_surface(scaled, wall, plane, lowest, self%reservoir, status, message, &
          photo_subdivisions=4, secondary_flux=wave%secondary_yield*wave%electron_flux_m2_s)
      self%reservoir%electrons = reservoir%electrons
      self%reservoir%secondaries%peak_yield = 0.0_dp
    else
      call plane_source_from_surface(reservoir, wall, plane, lowest, self%reservoir, status, message)
    end if
    if (status /= SHEATH_OK) return

    self%solver = solver
    if (present(start)) near = start%steady
    call solve_in_order(solver, self%reservoir, branch, presheath%seed, trim(branch) == 'B_out', self%column, &
        self%presheath, self%steady, self%wave, self%matching, status, message, near)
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
    if (crossflow_closure(solver%closure)) self%surface = steady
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
    type(inner_layer) :: steady
    type(rarefaction_sheath) :: wave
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
    ! Observed outflow on the matching plane already includes any physical secondaries from the wall.
    trial%secondaries%peak_yield = 0.0_dp
    call solve_in_order(self%solver, trial, order, self%presheath%seed, trim(self%current) == 'B_out', column, &
        presheath, steady, wave, matching, status, message)
    if (status /= SHEATH_OK) return
    self%change = max(relative_difference(matching%emitted_outward_flux_m2_s, self%matching%emitted_outward_flux_m2_s), &
        relative_difference(source%mean_normal_energy(), self%reservoir%emission%mean_normal_energy()))
    self%reservoir = trial
    self%column = column
    self%presheath = presheath
    self%steady = steady
    self%wave = wave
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
    write (unit, iostat=iostat) state_version, self%solver%closure, self%solver%presheath_replacement, self%policy, &
        self%current, self%solves, self%change, self%reservoir%secondaries%peak_yield > 0.0_dp, &
        self%presheath%seed%minimum_depth_v, self%presheath%seed%band_above_minimum_v, self%presheath%seed%minimum_tau, &
        self%presheath%seed%escaping_flux_m2_s, n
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
  subroutine read_state(self, unit, reservoir, solver_in, status, message)
    class(fixed_reservoir_matching_iteration), intent(out) :: self
    integer, intent(in) :: unit
    type(fixed_reservoir_input), intent(in) :: reservoir
    type(fixed_reservoir_solver), intent(in) :: solver_in
    type(fixed_reservoir_solver) :: solver
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    type(outer_well_seed) :: seed
    type(emission_source) :: saved_source
    character(len=16) :: closure
    character(len=10) :: replacement
    character(len=5) :: branch
    integer :: version, iostat, n
    integer(i32) :: solves
    real(dp) :: change
    logical :: use_secondaries

    solver = current_closure(solver_in)
    status = SHEATH_INVALID_ARGUMENT
    message = 'Could not read a fixed-reservoir matching state of a supported version.'
    read (unit, iostat=iostat) version, closure, replacement, self%policy, self%current, solves, change, &
        use_secondaries, seed%minimum_depth_v, seed%band_above_minimum_v, seed%minimum_tau, &
        seed%escaping_flux_m2_s, n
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
    message = 'Saved matching state has another closure, replacement law or an invalid branch.'
    if (closure /= solver%closure) return
    if (trim(closure) == 'presheath' .and. replacement /= solver%presheath_replacement) return
    if (.not. allowed(closure, self%current, .false.) .or. .not. allowed(closure, self%policy, .true.)) return
    self%reservoir = reservoir
    self%reservoir%emission = saved_source
    if (.not. use_secondaries) self%reservoir%secondaries%peak_yield = 0.0_dp
    self%solver = solver
    branch = self%current
    call solve_in_order(self%solver, self%reservoir, branch, seed, branch == 'B_out', self%column, self%presheath, &
        self%steady, self%wave, self%matching, status, message)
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
  !! With table_edges and table_flux (a cross-flow root's exterior_inward_* table) the turning electrons come from that
  !! table instead of the far components.
  subroutine plane_source_from_surface(reservoir, wall, plane, lowest, input, status, message, table_edges, table_flux, &
      photo_subdivisions, secondary_flux)
    type(fixed_reservoir_input), intent(in) :: reservoir
    real(dp), intent(in) :: wall, plane, lowest
    type(fixed_reservoir_input), intent(out) :: input
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), intent(in), optional :: table_edges(:), table_flux(:)
    integer, intent(in), optional :: photo_subdivisions
    real(dp), intent(in), optional :: secondary_flux
    type(fixed_orbits) :: model
    real(dp), allocatable :: edges(:), shifted(:), flux(:)
    real(dp) :: unit, shift, cut, next, sec_flux, sec_temp
    integer :: i, n, subdivisions

    input = reservoir
    call model%initialize(reservoir, 24)
    unit = model%speed*model%density
    shift = wall - plane
    cut = max(plane - lowest, 0.0_dp)
    sec_flux = 0.0_dp
    if (present(secondary_flux)) sec_flux = max(0.0_dp, secondary_flux)
    sec_temp = reservoir%secondaries%temperature_ev
    if (sec_flux <= 0.0_dp .and. .not. model%emission%binned .and. cut == 0.0_dp) then
      input%emission = reservoir%emission%with_outward_flux(model%emission%flux_above(shift)*unit, &
          reservoir%electron_mass_kg)
      call validate_emission(input%emission, status, message)
      return
    end if
    if (sec_flux > 0.0_dp .and. model%source <= 0.0_dp .and. cut == 0.0_dp) then
      input%emission = maxwellian_emission(1.0_dp, sec_temp)
      input%emission = input%emission%with_outward_flux(sec_flux*exp(-max(shift, 0.0_dp)/sec_temp), &
          reservoir%electron_mass_kg)
      call validate_emission(input%emission, status, message)
      return
    end if
    subdivisions = 1
    if (present(photo_subdivisions)) subdivisions = photo_subdivisions
    allocate (edges(0))
    if (cut > 0.0_dp) edges = [(cut*(1.0_dp - (1.0_dp - real(i, dp)/turning_bins)**2), i=0, turning_bins)]
    if (model%source > 0.0_dp) then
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
        ! A coarse Maxwellian tail shifts the sonic edge on a low-sun rarefaction.
        ! Refine that tail alone; retain the original knots for the other closures.
        if (present(photo_subdivisions)) then
          edges = [edges, cut, (cut + model%emission%temperature*2.0_dp**(real(i, dp)/subdivisions), &
              i=-8*subdivisions, 5*subdivisions), cut + 48.0_dp*model%emission%temperature]
        else
          edges = [edges, cut, (cut + model%emission%temperature*2.0_dp**i, i=-8, 5), cut + 48.0_dp*model%emission%temperature]
        end if
      end if
    end if
    if (sec_flux > 0.0_dp) then
      edges = [edges, cut, (cut + sec_temp*2.0_dp**(real(i, dp)/subdivisions), &
          i=-8*subdivisions, 5*subdivisions), cut + 48.0_dp*sec_temp]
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
      outward_above = 0.0_dp
      if (model%source > 0.0_dp) outward_above = model%emission%flux_above(max(k, cut) + shift)*unit
      if (sec_flux > 0.0_dp) outward_above = outward_above + sec_flux*exp(-max(max(k, cut) + shift, 0.0_dp)/sec_temp)
      if (k < cut) outward_above = outward_above + inward_above(k - plane) - inward_above(cut - plane)
    end function outward_above

    !> Entering electrons [m^-2 s^-1] with E = K - phi_loc above energy.
    real(dp) function inward_above(energy)
      real(dp), intent(in) :: energy
      if (present(table_flux)) then
        inward_above = table_above(table_edges, table_flux, energy)
      else
        inward_above = reservoir_inward_flux(reservoir%electrons, model%speed, energy)
      end if
    end function inward_above
  end subroutine plane_source_from_surface

  !> Try branches in order and return the first root with valid conditions. A cross-flow closure and the rarefaction
  !! closure solve once and accept the root when auto or its branch is in the order.
  subroutine solve_in_order(solver, input, order, seed, use_seed, column, presheath, steady, wave, matching, status, &
      message, near)
    type(fixed_reservoir_solver), intent(in) :: solver
    type(fixed_reservoir_input), intent(in) :: input
    character(len=*), intent(in) :: order
    type(outer_well_seed), intent(in) :: seed
    logical, intent(in) :: use_seed
    type(finite_column_result), intent(out) :: column
    type(presheath_result), intent(out) :: presheath
    type(inner_layer), intent(out) :: steady
    type(rarefaction_sheath), intent(out) :: wave
    type(fixed_reservoir_matching_conditions), intent(out) :: matching
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    !> Root of a nearby cross-flow input, followed first.
    type(inner_layer), intent(in), optional :: near
    type(fixed_reservoir_matching_conditions) :: empty
    type(rarefaction_input) :: wind
    character(len=5) :: words(8)
    character(len=256) :: attempt
    integer :: count, i

    call split_words(order, words, count)
    message = ''
    status = SHEATH_NUMERICAL_FAILURE
    if (crossflow_closure(solver%closure) .or. trim(solver%closure) == 'rarefaction') then
      if (crossflow_closure(solver%closure)) then
        call solve_crossflow(solver, input, steady, status, message, near)
        if (status == SHEATH_OK) call evaluate_matching_conditions(input, steady, matching, status, message)
      else
        call rarefaction_wind(input, wind, status, message)
        if (status == SHEATH_OK) call solve_rarefaction_sheath(wind, wave, status, message, &
            monotone=trim(order) == 'C')
        if (status == SHEATH_OK) call evaluate_matching_conditions(wind, wave, matching, status, message)
      end if
      if (status /= SHEATH_OK) return
      do i = 1, count
        if (trim(words(i)) == 'auto' .or. trim(words(i)) == trim(matching%branch)) return
      end do
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'The cross-flow root is '//trim(matching%branch)//', not '//trim(order)//'.'
      if (.not. crossflow_closure(solver%closure)) message = 'The rarefaction root is '//trim(matching%branch)// &
          ', not '//trim(order)//'.'
      matching = empty
      return
    end if
    do i = 1, count
      if (trim(solver%closure) == 'finite_column') then
        call solver%solve_finite_column(input, column, status, attempt, branch=words(i))
        if (status == SHEATH_OK) call evaluate_matching_conditions(input, column, matching, status, attempt)
      else
        status = SHEATH_NUMERICAL_FAILURE
        ! A seed continues a fold-edge outer valley; without one, or when it no longer converges, B_out starts over.
        if (use_seed .and. trim(words(i)) == 'B_out' .and. seed%minimum_depth_v > 0.0_dp) then
          call solver%solve_presheath(input, words(i), presheath, status, attempt, seed)
        end if
        if (status /= SHEATH_OK) call solver%solve_presheath(input, words(i), presheath, status, attempt)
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

  !> Default auto order: the column's own search and the cross-flow solve (auto), or presheath_branch_order for the
  !! presheath.
  subroutine default_order(solver, input, order, status, message)
    type(fixed_reservoir_solver), intent(in) :: solver
    type(fixed_reservoir_input), intent(in) :: input
    character(len=*), intent(out) :: order
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    character(len=5) :: words(4)
    order = 'auto'
    status = SHEATH_OK
    message = ''
    if (trim(solver%closure) /= 'presheath') return
    call presheath_branch_order(solver, input, words, status, message)
    if (status /= SHEATH_OK) return
    order = trim(words(1))//' '//trim(words(2))//' '//trim(words(3))//' '//trim(words(4))
  end subroutine default_order

  !> Current branch first, then the branch it joins continuously, then the rest. Below 0 V, A and C are one
  !! zero-current family: the valley above the plane reaches the plane where E(H+) changes sign, so A on a negative
  !! plane tries C next and C tries A next (then the monotone B_nw before the outer valley B_out). Otherwise the
  !! rest follow in the closure's order (A, B, C; A, B_out, B_nw, C). A cross-flow closure has a single root (auto).
  function continuation_order(closure, current, plane_potential_v) result(order)
    character(len=*), intent(in) :: closure, current
    real(dp), intent(in) :: plane_potential_v
    character(len=64) :: order
    character(len=5) :: words(4)
    integer :: i, count
    if (crossflow_closure(closure) .or. trim(closure) == 'rarefaction') then
      order = 'auto'
      return
    end if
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
    if (trim(closure) == 'rarefaction') then
      allowed = trim(branch) == 'C' .or. trim(branch) == 'A'
    else if (trim(closure) == 'finite_column' .or. trim(closure) == 'crossflow') then
      allowed = trim(branch) == 'A' .or. trim(branch) == 'B' .or. trim(branch) == 'C'
    else if (crossflow_closure(closure)) then
      allowed = trim(branch) == 'A' .or. trim(branch) == 'C'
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
