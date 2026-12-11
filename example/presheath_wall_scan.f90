! SPDX-License-Identifier: MIT
!> Wall current of the fixed-reservoir presheath model at prescribed wall potentials. The first line is the
!! zero-current root of branch A; each following line is the A solution at one prescribed wall potential:
!! wall potential [V], wall current [A/m^2] (electrons toward the wall positive), wall field [V/m], potential of the
!! neutral edge [V] and of the valley [V]. The input is the lunar default at a solar elevation of 60 deg (8.7 cm^-3,
!! 12 eV, 468 km/s, photoelectrons 64 cm^-3 at normal incidence and 2.2 eV) with the electron drift equal to the ion
!! normal speed. examples/plot_model_outer.py draws the figure from this output.
!! Usage: fpm run --profile release --example presheath_wall_scan > wall_scan.txt
program presheath_wall_scan
  use sheath_model
  implicit none
  type(fixed_reservoir_solver) :: solver
  type(fixed_reservoir_input) :: input
  type(presheath_result) :: root
  type(presheath_result), allocatable :: solutions(:)
  integer(i32) :: status
  character(len=512) :: message
  real(dp) :: wall, sine
  integer :: i

  sine = sin(60.0_dp*acos(-1.0_dp)/180.0_dp)
  input%electrons = [maxwellian_electrons(8.7e6_dp, 12.0_dp, 468e3_dp*sine)]
  input%ion_density_m3 = 8.7e6_dp
  input%ion_entry_speed_mps = 468e3_dp*sine
  input%ion_temperature_ev = 0.0_dp
  input%emission = maxwellian_emission(64e6_dp*sine, 2.2_dp)

  call solver%solve_presheath(input, 'A', root, status, message)
  if (status /= SHEATH_OK) then
    print '(a)', trim(message)
    error stop 1
  end if
  print '(a,5(1x,es22.14))', 'root', root%wall_potential_v, root%current_residual_a_m2, root%wall_field_v_m, &
      root%band_potential_v, root%minimum_potential_v
  do i = 0, 24
    wall = 0.1_dp + 0.1_dp*i
    call solver%solve_presheath_at_wall(input, wall, solutions, status, message, branch='A')
    if (status /= SHEATH_OK .or. size(solutions) /= 1) then
      print '(a,f6.3,1x,a)', 'failed', wall, trim(message)
      error stop 1
    end if
    print '(a,5(1x,es22.14))', 'point', wall, solutions(1)%current_residual_a_m2, solutions(1)%wall_field_v_m, &
        solutions(1)%band_potential_v, solutions(1)%minimum_potential_v
  end do
end program presheath_wall_scan
