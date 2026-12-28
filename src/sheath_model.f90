! SPDX-License-Identifier: MIT
!> Sheaths above an electron-emitting surface in a flowing plasma.
!! The cross-flow model (default) joins the sheath over a sunlit sphere or disk to the solar wind
!! through a magnetized exterior, whose flow across the field carries the disturbance off the sunlit
!! face. The fixed-reservoir model holds the far electron distribution fixed (finite 0 V column or
!! replacement outer region); the Zhao model solves J=0, prescribed E_H, and static potentials with fixed-entry or solar inputs.
!! Further tools check the steady assumptions (necessary conditions, a time-dependent plane) and
!! handle oblique fields and three-dimensional geometry.
!! Matching conditions describe any of the outer models on a simulator's boundary plane.
!! Public quantities use SI units except temperatures/normal energies [eV] and solar elevation [degrees].
!! The potential reference is zero at infinity; +z points from the boundary toward upstream.
!! Check status against SHEATH_OK before using results; message provides diagnostic details.
module sheath_model
  use sheath_model_emission, only: emission_source, maxwellian_emission, binned_emission, lambertian_emission, &
      log_energy_edges, energy_bin, observed_outflow_source, log_energy_bin_count, log_energy_bin, &
      emitted_fluxes, LOG_ENERGY_DEFAULT_LOWEST_EV, LOG_ENERGY_DEFAULT_DECADES, &
      LOG_ENERGY_DEFAULT_BINS_PER_DECADE, LOG_ENERGY_DEFAULT_BINS
  use sheath_model_ions, only: ion_density_ratio, ion_critical_potential
  use sheath_model_state, only: plasma_input, sheath_state_result, evaluate_sheath_state
  use sheath_model_constants, only: dp, i32
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, &
      SHEATH_NO_PHYSICAL_SOLUTION, SHEATH_NUMERICAL_FAILURE, SHEATH_AMBIGUOUS_SOLUTION
  use sheath_model_equilibrium, only: sheath_equilibrium_input, zhao_equilibrium_input, fixed_entry_equilibrium_input, &
      sheath_equilibrium_result, &
      sheath_density_result, evaluate_density, &
      sheath_profile_options, sheath_profile_result
  use sheath_model_field, only: prescribed_field_input, prescribed_field_result
  use sheath_model_solver, only: sheath_solver
  use sheath_model_matching, only: sheath_matching_conditions, evaluate_matching_conditions, &
      matching_states_at, select_combined_matching_conditions, &
      plane_electron_access_energy_ev, plane_ion_access_energy_ev, &
      plane_electron_escape_threshold_ev, plane_ion_escape_threshold_ev, plane_electron_inward_flux_m2_s
  use sheath_model_matching_iteration, only: sheath_matching_iteration
  use sheath_model_search, only: sheath_search_options, sheath_search_diagnostics, sheath_continuation_options
  use sheath_model_atlas, only: sheath_equilibrium_atlas, sheath_field_atlas, sheath_atlas_options, sheath_atlas_point
  use sheath_model_reservoir, only: reservoir_electrons, maxwellian_electrons, kappa_electrons, fixed_reservoir_input, &
      kinetic_wind_input
  use sheath_model_steady, only: steady_outflow, steady_outflow_above, inflow_balance, steady_inflow_balance, &
      steady_density_lower_bound, valley_density_upper_bound, ion_reflection_bound, steady_ion_reflection_bound
  use sheath_model_fixed_results, only: fixed_branch_criterion, finite_column_result, outer_well_seed, presheath_result
  use sheath_model_fixed_reservoir, only: fixed_reservoir_solver
  use sheath_model_connection, only: connection_options, connection_result, energy_barriers, &
      kinetic_energy_budget, solve_connection
  use sheath_model_magnetized, only: gyrotropic_electrons, gyrotropic_wind, lambertian_spectrum, magnetized_options, &
      magnetized_result, return_response, solve_magnetized_connection
  use sheath_model_modes, only: mode_field, planar_charge_mode, spherical_charge_mode
  use sheath_model_momentum, only: column_voltage, reconstruct_column_voltage
  use sheath_model_projected, only: projection_weights, disk_projection_weights, sphere_projection_weights
  use sheath_model_projected, only: crossflow_sheath, crossflow_profile, exterior_plane, solve_crossflow_disk, &
      solve_crossflow_sphere
  use sheath_model_steady_exterior, only: crossflow_exterior, solve_crossflow_exterior
  use sheath_model_projected, only: CROSSFLOW_DEFAULT_RADIUS_M, CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS, &
      CROSSFLOW_DEFAULT_SOLAR_COSINE
  use sheath_model_valley, only: inner_layer, crossflow_secondaries, crossflow_reflection, solve_crossflow_layer, &
      similarity_drop_lower_bound
  use sheath_model_frozen, only: crossflow_wall_state, solve_crossflow_at_wall, edge_inward_table
  ! Deprecated names of the cross-flow model (formerly the steady connected model), to be removed in a later release.
  use sheath_model_projected, only: steady_sheath => crossflow_sheath, steady_profile => crossflow_profile, &
      solve_steady_disk => solve_crossflow_disk, solve_steady_sphere => solve_crossflow_sphere, &
      STEADY_DEFAULT_RADIUS_M => CROSSFLOW_DEFAULT_RADIUS_M, &
      STEADY_DEFAULT_TRANSVERSE_SPEED_MPS => CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS, &
      STEADY_DEFAULT_SOLAR_COSINE => CROSSFLOW_DEFAULT_SOLAR_COSINE
  use sheath_model_steady_exterior, only: steady_exterior => crossflow_exterior, &
      solve_steady_exterior => solve_crossflow_exterior
  use sheath_model_valley, only: solve_steady_layer => solve_crossflow_layer
  use sheath_model_frozen, only: steady_wall_state => crossflow_wall_state, solve_steady_at_wall => solve_crossflow_at_wall
  use sheath_model_geometry, only: magnetic_connection, ballistic_source, electron_projection, trace_magnetic_connection, &
      electron_crossing, trace_electron_orbit, sheath_transit
  use sheath_model_exterior, only: planar_exterior, exterior_flight
  use sheath_model_gyro, only: gyro_escape, maxwellian_gyro_escape
  use sheath_model_field_line_kinetic, only: kinetic_line_options, kinetic_line_result, kinetic_line_wall, solve_kinetic_line
  use sheath_model_wake_modes, only: wake_beam_modes, solve_wake_beam_modes
  use sheath_model_wake_zoom, only: wake_beam_vlasov, solve_wake_beam_vlasov
  use sheath_model_wake_trace, only: wake_trace_result, trace_wake_electrons
  use sheath_model_wake_arrival, only: arrival_wake_result, solve_arrival_wake
  use sheath_model_wake_evolution, only: arrival_evolution, evolve_arrival_wake
  use sheath_model_wake, only: solve_wake_response, wake_ion_fan_result, wake_ion_fans, wake_continuity_flux
  use sheath_model_field_line, only: field_line_input
  use sheath_model_mirror, only: magnetic_mirror
  use sheath_model_field_line_fan, only: field_line_fan
  use sheath_model_advected_modes, only: field_line_contact, field_line_history, field_line_profile, field_line_slice, &
      field_line_ion_stream, field_line_boundary_conditions, &
      solve_field_line_contact, solve_field_line_contacts, prepare_field_line, sample_field_line, &
      evaluate_field_line_boundary, evaluate_field_line_wake_boundary
  use sheath_model_diurnal, only: diurnal_input, diurnal_boundary, diurnal_sheath, solve_diurnal_sheath, solve_diurnal_cycle
  use sheath_model_rarefaction, only: rarefaction_input, rarefaction_secondaries, rarefaction_sheath, &
      rarefaction_profile, &
      solve_rarefaction_sheath, solve_rarefaction_at_wall, rarefaction_sheath_profile
  use sheath_model_spherical, only: spherical_response, linear_spherical_response
  use sheath_model_fixed_matching, only: fixed_reservoir_matching_conditions, fixed_reservoir_matching_iteration, &
      evaluate_matching_conditions, plane_electron_access_energy_ev, plane_ion_access_energy_ev, &
      plane_electron_escape_threshold_ev, plane_ion_escape_threshold_ev, plane_electron_inward_flux_m2_s, &
      plane_electron_reflection_threshold_ev, matching_states_at, select_combined_matching_conditions
  implicit none

  private

  public :: emission_source, maxwellian_emission, binned_emission, lambertian_emission
  public :: log_energy_edges, energy_bin, observed_outflow_source, log_energy_bin_count, log_energy_bin
  public :: emitted_fluxes
  public :: LOG_ENERGY_DEFAULT_LOWEST_EV, LOG_ENERGY_DEFAULT_DECADES, LOG_ENERGY_DEFAULT_BINS_PER_DECADE
  public :: LOG_ENERGY_DEFAULT_BINS
  public :: sheath_matching_conditions, evaluate_matching_conditions, sheath_matching_iteration
  public :: matching_states_at, select_combined_matching_conditions
  public :: plane_electron_access_energy_ev, plane_ion_access_energy_ev
  public :: plane_electron_escape_threshold_ev, plane_ion_escape_threshold_ev, plane_electron_inward_flux_m2_s
  public :: ion_density_ratio, ion_critical_potential
  public :: plasma_input, sheath_state_result, evaluate_sheath_state
  public :: dp, i32, SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION
  public :: SHEATH_NUMERICAL_FAILURE, SHEATH_AMBIGUOUS_SOLUTION
  public :: zhao_equilibrium_input, fixed_entry_equilibrium_input, sheath_equilibrium_result, sheath_density_result
  public :: sheath_solver, evaluate_density, sheath_equilibrium_input
  public :: sheath_profile_options, sheath_profile_result
  public :: prescribed_field_input, prescribed_field_result
  public :: sheath_search_options, sheath_search_diagnostics
  public :: sheath_equilibrium_atlas, sheath_atlas_options, sheath_atlas_point, sheath_continuation_options
  public :: sheath_field_atlas
  public :: reservoir_electrons, maxwellian_electrons, kappa_electrons, fixed_reservoir_input
  public :: ion_reflection_bound, steady_ion_reflection_bound
  public :: steady_outflow, steady_outflow_above, inflow_balance, steady_inflow_balance, steady_density_lower_bound
  public :: valley_density_upper_bound
  public :: kinetic_wind_input, connection_options, connection_result, energy_barriers, &
      kinetic_energy_budget, solve_connection
  public :: gyrotropic_electrons, gyrotropic_wind, lambertian_spectrum, magnetized_options, magnetized_result
  public :: return_response, solve_magnetized_connection
  public :: mode_field, planar_charge_mode, spherical_charge_mode
  public :: column_voltage, reconstruct_column_voltage
  public :: projection_weights, disk_projection_weights, sphere_projection_weights
  public :: crossflow_sheath, crossflow_profile, exterior_plane, solve_crossflow_disk, solve_crossflow_sphere
  public :: crossflow_exterior, solve_crossflow_exterior, solve_crossflow_exteriors
  public :: CROSSFLOW_DEFAULT_RADIUS_M, CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS, CROSSFLOW_DEFAULT_SOLAR_COSINE
  public :: inner_layer, crossflow_secondaries, crossflow_reflection, solve_crossflow_layer, similarity_drop_lower_bound
  public :: crossflow_wall_state, solve_crossflow_at_wall, edge_inward_table
  public :: steady_sheath, steady_profile, solve_steady_disk, solve_steady_sphere, steady_exterior, solve_steady_exterior
  public :: STEADY_DEFAULT_RADIUS_M, STEADY_DEFAULT_TRANSVERSE_SPEED_MPS, STEADY_DEFAULT_SOLAR_COSINE
  public :: solve_steady_layer, steady_wall_state, solve_steady_at_wall
  public :: magnetic_connection, ballistic_source, electron_projection, trace_magnetic_connection
  public :: electron_crossing, trace_electron_orbit, sheath_transit
  public :: spherical_response, linear_spherical_response
  public :: planar_exterior, exterior_flight
  public :: gyro_escape, maxwellian_gyro_escape
  public :: rarefaction_input, rarefaction_secondaries, rarefaction_sheath, rarefaction_profile
  public :: kinetic_line_options, kinetic_line_result, kinetic_line_wall, solve_kinetic_line
  public :: wake_beam_modes, solve_wake_beam_modes
  public :: wake_beam_vlasov, solve_wake_beam_vlasov
  public :: wake_trace_result, trace_wake_electrons
  public :: arrival_wake_result, solve_arrival_wake
  public :: arrival_evolution, evolve_arrival_wake
  public :: solve_wake_response, wake_ion_fan_result, wake_ion_fans, wake_continuity_flux
  public :: field_line_input, field_line_contact, field_line_profile, field_line_fan, field_line_history, field_line_slice
  public :: magnetic_mirror
  public :: field_line_ion_stream, field_line_boundary_conditions
  public :: solve_field_line_contact, solve_field_line_contacts, prepare_field_line, sample_field_line
  public :: evaluate_field_line_boundary, evaluate_field_line_wake_boundary
  public :: diurnal_input, diurnal_boundary, diurnal_sheath, solve_diurnal_sheath, solve_diurnal_cycle
  public :: solve_rarefaction_sheath, solve_rarefaction_at_wall, rarefaction_sheath_profile
  public :: fixed_reservoir_solver, fixed_branch_criterion, finite_column_result, outer_well_seed, presheath_result
  public :: fixed_reservoir_matching_conditions, fixed_reservoir_matching_iteration, plane_electron_reflection_threshold_ev
contains

  !> Independent nonlinear exterior solves. Each output uses the same index as its
  !! input. A failed case has its own status and message and does not stop the others.
  !! Optional secondary emission parameters apply to every case.
  subroutine solve_crossflow_exteriors(inputs, results, statuses, messages, secondaries)
!$  use omp_lib, only: omp_get_max_threads, omp_in_parallel, omp_set_num_threads
    type(fixed_reservoir_input), intent(in) :: inputs(:)
    type(crossflow_secondaries), intent(in), optional :: secondaries
    type(crossflow_exterior), intent(out) :: results(size(inputs))
    integer(i32), intent(out) :: statuses(size(inputs))
    character(*), intent(out) :: messages(size(inputs))
    integer :: i

    if (size(inputs) == 0) return
    if (size(inputs) == 1) then
      call solve_crossflow_exterior(inputs(1), results(1), statuses(1), messages(1), secondaries)
      return
    end if
    ! Limit inner parallelism in each implicit task, leaving the caller's OpenMP
    ! settings untouched. A single case above can use the usual inner parallelism.
    !$omp parallel default(none) shared(inputs, results, statuses, messages, secondaries) &
    !$omp& if(.not. omp_in_parallel()) num_threads(min(size(inputs), omp_get_max_threads()))
!$  call omp_set_num_threads(1)
    !$omp do schedule(dynamic, 1)
    do i = 1, size(inputs)
      call solve_crossflow_exterior(inputs(i), results(i), statuses(i), messages(i), secondaries)
    end do
    !$omp end do
    !$omp end parallel
  end subroutine solve_crossflow_exteriors
end module sheath_model
