! SPDX-License-Identifier: MIT
!> Couple a simulator's top plane to the rarefaction closure. Night side: the plane conditions of a dark
!! plane and an update from an observed outflow. Low sun: the plane placed 10 m above a surface that emits
!! photoelectrons, started from the surface solution. The outflow histogram is synthetic here; a simulator
!! accumulates it from the electrons that cross its matching plane outward during a window.
program rarefaction_matching_plane
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  type(fixed_reservoir_solver) :: solver
  type(fixed_reservoir_input) :: reservoir
  type(fixed_reservoir_matching_iteration) :: outer
  type(fixed_reservoir_matching_conditions) :: plane
  type(emission_source) :: source
  real(dp), allocatable :: edges(:), flux(:)
  real(dp) :: sine
  integer(i32) :: status
  character(len=512) :: message

  solver%closure = 'rarefaction'

  ! The wind of the cross-flow closures (neutral, electron drift equal to the ion speed), 10 degrees past
  ! the terminator: the normal ion speed is negative. This closure does not use the electron drift.
  sine = -sin(10*pi/180)
  reservoir%electrons = [maxwellian_electrons(8.7e6_dp, 12.0_dp, 468e3_dp*sine)]
  reservoir%ion_density_m3 = 8.7e6_dp
  reservoir%ion_entry_speed_mps = 468e3_dp*sine
  call outer%initialize(reservoir, solver, status, message)
  call require_ok('initialize')
  plane = outer%conditions()
  call report('night, dark plane')

  ! One window: wind electrons that the region below the plane reflected, 2e10 m^-2 s^-1 with a 12 eV spectrum.
  edges = log_energy_edges()
  flux = 2e10_dp*(exp(-edges(:size(edges) - 1)/12) - exp(-edges(2:)/12))
  call observed_outflow_source(edges, flux, source, status, message)
  call require_ok('observed_outflow_source')
  call outer%update(source, status, message)
  call require_ok('update')
  plane = outer%conditions()
  call report('night, observed outflow')

  ! Low sun, 2 degrees: a surface with photoelectrons, and the plane 10 m above it inside the Debye sheath.
  sine = sin(2*pi/180)
  reservoir%electrons = [maxwellian_electrons(8.7e6_dp, 12.0_dp, 468e3_dp*sine)]
  reservoir%ion_entry_speed_mps = 468e3_dp*sine
  source = maxwellian_emission(1.0_dp, 2.2_dp)
  reservoir%emission = source%with_outward_flux(64e6_dp*sine*sqrt(2*qe*2.2_dp/me)/(2*sqrt(pi)), me)
  call outer%initialize(reservoir, solver, status, message)
  call require_ok('initialize at the surface')
  plane = outer%conditions()
  call report('low sun, surface')
  call outer%initialize_from_wall(reservoir, solver, 10.0_dp, status, message)
  call require_ok('initialize_from_wall')
  plane = outer%conditions()
  call report('low sun, plane 10 m above')

contains

  subroutine require_ok(step)
    character(len=*), intent(in) :: step
    if (status /= SHEATH_OK) then
      print '(a,": ",a)', step, trim(message)
      error stop 1
    end if
  end subroutine require_ok

  subroutine report(label)
    character(len=*), intent(in) :: label
    print '(a,": phi_H=",f9.3," V, E(H+)=",f8.4," V/m")', label, plane%plane_potential_v, plane%plane_field_v_m
    print '(a,f9.3,a,es11.4,a,f7.2,a)', '  ions enter from ', plane%ion_entry_potential_v, ' V with ', &
        plane%ion_reservoir_density_m3, ' m^-3 at ', plane%ion_entry_speed_mps/1e3_dp, ' km/s'
    print '(a,3es12.4,a,es10.2)', '  inward e/i, emitted escape [m^-2 s^-1]:', plane%electron_inward_flux_m2_s, &
        plane%ion_inward_flux_m2_s, plane%emitted_escape_flux_m2_s, '; J [A/m^2]:', plane%net_current_a_m2
  end subroutine report
end program rarefaction_matching_plane
