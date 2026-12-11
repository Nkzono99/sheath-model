! SPDX-License-Identifier: MIT
!> Results of the fixed-reservoir models (finite column and presheath).
!! Potentials are relative to the far reservoir at 0 V [V]; heights start at the wall [m].
module sheath_model_fixed_results
  use sheath_model_constants, only: dp
  implicit none
  private
  public :: fixed_branch_criterion, finite_column_result
  public :: outer_well_seed, presheath_result

  !> Local sign test at a hypothetical neutral, zero-current valley.
  !! outcome is A, B, marginal, no_current, no_minimum or unresolved; values are set only for A, B and marginal.
  type :: fixed_branch_criterion
    character(len=10) :: outcome = ''
    real(dp) :: neutral_depth_v = 0.0_dp
    real(dp) :: emission_barrier_ev = 0.0_dp
    real(dp) :: ratio = 0.0_dp
    real(dp) :: effective_emission_temperature_ev = 0.0_dp
  end type fixed_branch_criterion

  !> Column of height_m with a 0 V top. Profiles run from the wall (z = 0) to the top.
  !! minimum_potential_v is the valley for A, 0 for B and the wall for C; monotone_max_height_m is +huge when the
  !! monotone branch has no finite height limit. current_residual_a_m2 is the conventional wall current along +z
  !! (electrons toward the wall count positive): near zero for a zero-current root, free at a prescribed wall.
  type :: finite_column_result
    logical :: valid = .false.
    character(len=1) :: branch = ' '
    real(dp) :: wall_potential_v = 0.0_dp
    real(dp) :: minimum_potential_v = 0.0_dp
    real(dp) :: wall_field_v_m = 0.0_dp
    real(dp) :: escaping_flux_m2_s = 0.0_dp
    real(dp) :: minimum_height_m = 0.0_dp
    real(dp) :: monotone_max_height_m = 0.0_dp
    real(dp) :: current_residual_a_m2 = 0.0_dp
    real(dp), allocatable :: z_m(:), potential_v(:), field_v_m(:)
  end type finite_column_result

  !> Continuation seed for the wall side of an outer valley (B_out). The optional path holds increasing
  !! coordinates from 0 (valley) to 1 (band) and their distances tau.
  type :: outer_well_seed
    real(dp) :: minimum_depth_v = 0.0_dp
    real(dp) :: band_above_minimum_v = 0.0_dp
    real(dp) :: minimum_tau = 0.0_dp
    real(dp) :: escaping_flux_m2_s = 0.0_dp
    real(dp), allocatable :: path_coordinate(:), path_tau(:)
  end type outer_well_seed

  !> Thin collisionless sheath [m] matched to a quasi-neutral outer region in replacement lengths tau.
  !! branch is A, B_out, B_nw or C, and replacement the replacement law it was solved with (time, distance or
  !! conserving). has_minimum is false for B_nw. outer_current_a_m2(:) is the normal current density [A/m^2] at each
  !! outer node, with the sign of current_residual_a_m2 (electrons toward the wall positive): e (electron flux toward
  !! the wall - ion flux). The collisionless sheath carries the wall current to the edge. With time and distance the
  !! replacement creates and removes electrons but not ions, so the current changes across the outer region toward
  !! the far value e (n_e u_d - ion flux) of the far reservoir with electron drift u_d toward the wall; with
  !! conserving every node carries the current of the edge.
  !! outer_time_share(:) and outer_amplitude(:) describe the replacement on each interval between consecutive outer
  !! nodes: the share a of the rate that is fixed in time (1 for time, 0 for distance), and the amplitude of the
  !! replacement targets of the outward and bound electrons (1 for time and distance). time_share_coefficient is
  !! kappa [V^-1/2] of a / (1 - a) = kappa sqrt(-phi) for conserving, and 0 otherwise.
  !! Emitted electrons that turn in the outer region
  !! return replaced: replaced_return_energy_ev(:) tabulates their far energies [eV] (ascending),
  !! replaced_return_flux_m2_s_ev(:) the number flux they bring back to the wall per unit far energy
  !! [m^-2 s^-1 eV^-1] and replaced_return_bin_flux_m2_s(:) the number flux [m^-2 s^-1] between consecutive
  !! energies. All are empty when every emitted electron either turns inside the sheath or escapes.
  type :: presheath_result
    logical :: valid = .false.
    character(len=5) :: branch = ''
    character(len=10) :: replacement = ''
    real(dp) :: wall_potential_v = 0.0_dp
    real(dp) :: band_potential_v = 0.0_dp
    logical :: has_minimum = .false.
    real(dp) :: minimum_potential_v = 0.0_dp
    real(dp) :: wall_field_v_m = 0.0_dp
    real(dp) :: current_residual_a_m2 = 0.0_dp
    real(dp) :: outer_neutrality_residual_m3 = 0.0_dp
    real(dp) :: time_share_coefficient = 0.0_dp
    real(dp), allocatable :: outer_tau(:), outer_potential_v(:), outer_current_a_m2(:)
    real(dp), allocatable :: outer_time_share(:), outer_amplitude(:)
    real(dp), allocatable :: sheath_z_m(:), sheath_potential_v(:), sheath_field_v_m(:)
    real(dp), allocatable :: replaced_return_energy_ev(:), replaced_return_flux_m2_s_ev(:)
    real(dp), allocatable :: replaced_return_bin_flux_m2_s(:)
    type(outer_well_seed) :: seed
  end type presheath_result

end module sheath_model_fixed_results
