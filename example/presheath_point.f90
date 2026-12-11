! SPDX-License-Identifier: MIT
!> One parameter point of the fixed-reservoir presheath: the branch criterion R (branch R) or the zero-current root
!! of one branch (A, B_out, B_nw, C or auto), printed as one line of key=value pairs. The wind is one Maxwellian
!! electron component with the ion density and cold ions; the emission is a half Maxwellian given by its density.
!! The optional last argument is the replacement law of the outer region (time, the default, distance or conserving).
!! examples/presheath_type_maps.py runs it over the parameter grids of the presheath type maps.
!! Usage: fpm run --example presheath_point -- NI_M3 TE_EV DRIFT_MPS ION_SPEED_MPS TI_EV EMISSION_DENSITY_M3 &
!!            EMISSION_T_EV R|A|B_out|B_nw|C|auto [time|distance|conserving]
program presheath_point
  use sheath_model
  implicit none
  type(fixed_reservoir_solver) :: solver
  type(fixed_reservoir_input) :: input
  type(fixed_branch_criterion) :: criterion
  type(presheath_result) :: outer
  integer(i32) :: status
  character(len=512) :: message
  character(len=64) :: argument, branch
  real(dp) :: values(7), start, finish
  integer :: i

  if (command_argument_count() /= 8 .and. command_argument_count() /= 9) then
    print '(a)', 'Usage: presheath_point NI_M3 TE_EV DRIFT_MPS ION_SPEED_MPS TI_EV EMISSION_DENSITY_M3 EMISSION_T_EV '// &
        'R|A|B_out|B_nw|C|auto [time|distance|conserving]'
    error stop 2
  end if
  do i = 1, 7
    call get_command_argument(i, argument)
    read (argument, *) values(i)
  end do
  call get_command_argument(8, branch)
  if (command_argument_count() == 9) call get_command_argument(9, solver%presheath_replacement)
  input%electrons = [maxwellian_electrons(values(1), values(2), values(3))]
  input%ion_density_m3 = values(1)
  input%ion_entry_speed_mps = values(4)
  input%ion_temperature_ev = values(5)
  input%emission = maxwellian_emission(values(6), values(7))

  call cpu_time(start)
  if (trim(branch) == 'R') then
    call solver%classify_branch(input, criterion, status, message)
    call cpu_time(finish)
    if (status /= SHEATH_OK) then
      print '(a,i0,3a,f0.2)', 'status=', status, ' message="', trim(message), '" seconds=', finish - start
    else
      print '(3a,es22.15,a,es22.15,a,f0.2)', 'status=0 outcome=', trim(criterion%outcome), ' ratio=', &
          criterion%ratio, ' depth=', criterion%neutral_depth_v, ' seconds=', finish - start
    end if
    stop
  end if
  call solver%solve_presheath(input, trim(branch), outer, status, message)
  call cpu_time(finish)
  if (status /= SHEATH_OK) then
    print '(a,i0,3a,f0.2)', 'status=', status, ' message="', trim(message), '" seconds=', finish - start
  else
    ! fold: the B_out edge is a fold of the outer neutral curve (a continuation seed is returned).
    print '(2a,5(a,es22.15),a,i0,a,l1,a,f0.2)', 'status=0 branch=', trim(outer%branch), &
        ' wall=', outer%wall_potential_v, ' band=', outer%band_potential_v, ' minimum=', outer%minimum_potential_v, &
        ' outer_min=', minval(outer%outer_potential_v), ' outer_max=', maxval(outer%outer_potential_v), &
        ' returns=', size(outer%replaced_return_energy_ev), ' fold=', outer%seed%minimum_tau > 0.0_dp, &
        ' seconds=', finish - start
  end if
end program presheath_point
