! SPDX-License-Identifier: MIT
!> Combined field/current matching with a fixed-reservoir outer sheath: enumerate exterior states at prescribed
!! plane potentials around the previous state and select the one that best matches an observed inner field and
!! zero current. Pass finite_column (default) or presheath as the argument. The observed field is synthetic here;
!! a simulator averages E(H-) just inside its matching plane over a window.
program fixed_combined_matching
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  type(fixed_reservoir_solver) :: solver
  type(fixed_reservoir_input) :: reservoir
  type(fixed_reservoir_matching_iteration) :: outer
  type(fixed_reservoir_matching_conditions) :: previous
  type(fixed_reservoir_matching_conditions), allocatable :: at_phi(:), candidates(:)
  real(dp) :: phi, inner_field
  integer(i32) :: status
  integer :: k, points, selected, target
  character(len=1024) :: message
  character(len=16) :: closure

  closure = 'finite_column'
  if (command_argument_count() > 0) call get_command_argument(1, closure)
  reservoir%electrons = [maxwellian_electrons(20e6_dp, 4.0_dp, 400e3_dp)]
  reservoir%ion_density_m3 = 20e6_dp
  reservoir%ion_entry_speed_mps = 400e3_dp
  reservoir%ion_temperature_ev = 10.0_dp
  reservoir%emission = maxwellian_emission(2.0_dp*sqrt(pi)*(36e-6_dp/qe)/sqrt(2.0_dp*qe*2.2_dp/me), 2.2_dp)
  solver%closure = trim(closure)
  solver%height_m = 56.5_dp
  solver%column_points = 513
  solver%presheath_nodes = 33
  solver%presheath_order = 48
  solver%far_tau = 10.0_dp
  points = merge(9, 5, solver%closure == 'finite_column')

  ! Previous state: here the zero-current root; a simulator keeps the state it selected in the last window.
  call outer%initialize(reservoir, solver, status, message)
  call require_ok('initialize')
  previous = outer%conditions()
  print '(a,a,a,f9.5,a,f9.5,a)', 'previous ', trim(previous%branch), ': phi_H=', previous%plane_potential_v, &
      ' V, E(H+)=', previous%plane_field_v_m, ' V/m'

  ! Candidates on a potential grid that contains the previous potential (ranks can share the grid).
  allocate (candidates(0))
  do k = -(points/2), points/2
    phi = previous%plane_potential_v + 0.05_dp*real(k, dp)
    call matching_states_at(reservoir, solver, phi, at_phi, status, message)
    if (status == SHEATH_OK) candidates = [candidates, at_phi]
  end do
  do k = 1, size(candidates)
    print '(2x,a5,a,f9.5,a,f9.5,a,es11.3)', candidates(k)%branch, ' phi_H=', candidates(k)%plane_potential_v, &
        ' E(H+)=', candidates(k)%plane_field_v_m, ' J/(e Gamma_i)=', &
        candidates(k)%net_current_a_m2/(qe*candidates(k)%ion_inward_flux_m2_s)
  end do

  ! Select toward the observed inner field (here 2.5 mV/m above the previous exterior field) with a relaxed step.
  inner_field = previous%plane_field_v_m + 2.5e-3_dp
  call select_combined_matching_conditions(candidates, previous, inner_field, 1e-3_dp, 5e-2_dp, 0.5_dp, 0.1_dp, &
      selected, target, status, message)
  call require_ok('select_combined_matching_conditions')
  print '(a,a,f9.5,a,f9.5,a)', 'target ', trim(candidates(target)%branch), candidates(target)%plane_potential_v, &
      ' V, selected ', candidates(selected)%plane_potential_v, ' V'

contains

  subroutine require_ok(step)
    character(len=*), intent(in) :: step
    if (status /= SHEATH_OK) then
      print '(a,": ",a)', step, trim(message)
      error stop 1
    end if
  end subroutine require_ok
end program fixed_combined_matching
