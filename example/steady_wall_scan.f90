! SPDX-License-Identifier: MIT
!> The cross-flow model at prescribed wall potentials, with the exterior frozen at its zero-current root.
!! The first line is the root; each following line is the inner layer at one wall potential: wall potential [V],
!! branch, lowest potential [V], top of the layer [V], charge excess n_e/n_i - 1 left at the top, wall field [V/m]
!! and wall current [A/m^2] (electrons toward the wall positive). Below the root the layer ends at a neutral top
!! under the frozen edge; above it the top is the frozen edge, left slightly ion rich, and the valley merges into the
!! edge about 1.1 V above the root. The last lines select a plane potential from the same states as a simulator
!! would (matching_states_at with the root's conditions, then select_combined_matching_conditions).
!! The wind is 20 cm^-3 at 12 eV and 400 km/s with 10 eV ions; the surface emits 36 uA/m^2 at 2.2 eV.
!! Usage: fpm run --example steady_wall_scan
program steady_wall_scan
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp
  type(fixed_reservoir_input) :: wind
  type(fixed_reservoir_solver) :: solver
  type(inner_layer) :: root
  type(crossflow_wall_state), allocatable :: states(:)
  type(fixed_reservoir_matching_conditions) :: zero
  type(fixed_reservoir_matching_conditions), allocatable :: at_phi(:), candidates(:)
  real(dp) :: wall, inner_field
  integer(i32) :: status
  integer :: i, k, selected, target
  character(len=512) :: message

  wind%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, 400e3_dp)]
  wind%ion_density_m3 = 20e6_dp
  wind%ion_entry_speed_mps = 400e3_dp
  wind%ion_temperature_ev = 10.0_dp
  wind%emission = maxwellian_emission(1.0_dp, 2.2_dp)
  wind%emission = wind%emission%with_outward_flux(36e-6_dp/qe, me)

  call solve_crossflow_layer(wind, root, status, message)
  call require_ok('solve_crossflow_layer')
  print '(a,f8.3,a,f8.3,a,f8.3,a,f8.4,a)', 'root   wall ', root%wall_potential_v, ' V, valley ', &
      root%minimum_potential_v, ' V, edge ', root%edge_potential_v, ' V, field ', &
      root%electric_field_v_m(1), ' V/m'
  do i = -8, 5
    wall = root%wall_potential_v + 0.25_dp*real(i, dp)
    call solve_crossflow_at_wall(wind, root, wall, states, status, message)
    if (status /= SHEATH_OK) then
      print '(f8.3,1x,a)', wall, trim(message)
      cycle
    end if
    do k = 1, size(states)
      print '(f8.3,1x,a,2f9.4,es11.2,f9.4,es12.3)', wall, states(k)%branch, states(k)%minimum_potential_v, &
          states(k)%top_potential_v, states(k)%top_charge_excess, states(k)%wall_field_v_m, states(k)%net_current_a_m2
    end do
  end do

  ! A simulator's matching plane: candidates on a potential grid around the root, with the root's exterior frozen.
  call evaluate_matching_conditions(wind, root, zero, status, message)
  call require_ok('evaluate_matching_conditions')
  allocate (candidates(0))
  do i = -4, 4
    call matching_states_at(wind, solver, zero%plane_potential_v + 0.05_dp*real(i, dp), at_phi, status, message, &
        frozen=zero)
    if (status == SHEATH_OK) candidates = [candidates, at_phi]
  end do
  ! Select toward an observed inner field (here 2 mV/m above the root's) with a relaxed step.
  inner_field = zero%plane_field_v_m + 2e-3_dp
  call select_combined_matching_conditions(candidates, zero, inner_field, 1e-3_dp, 5e-2_dp, 0.5_dp, 0.1_dp, &
      selected, target, status, message)
  call require_ok('select_combined_matching_conditions')
  print '(a,i0,a,f8.4,a,f8.4,a)', 'plane  ', size(candidates), ' candidates, target ', &
      candidates(target)%plane_potential_v, ' V, selected ', candidates(selected)%plane_potential_v, ' V'

contains

  subroutine require_ok(step)
    character(len=*), intent(in) :: step
    if (status /= SHEATH_OK) then
      print '(a,": ",a)', step, trim(message)
      error stop 1
    end if
  end subroutine require_ok
end program steady_wall_scan
