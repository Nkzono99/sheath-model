! SPDX-License-Identifier: MIT
!> Couple a simulator's top plane to a fixed-reservoir outer sheath: plane conditions, an outflow source,
!! an outer update, and a checkpoint round trip. Pass the closure as the argument: steady_sphere (default, with the
!! default lunar geometry), steady_disk, presheath or finite_column.
!! The outflow histogram is synthetic here; a simulator accumulates it from the electrons that cross its
!! matching plane outward during a window.
program fixed_matching_plane
  use sheath_model
  implicit none
  integer, parameter :: samples = 20000
  real(dp), parameter :: area_m2 = 1.0_dp, duration_s = 1.0e-6_dp
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  type(fixed_reservoir_solver) :: solver
  type(fixed_reservoir_input) :: reservoir
  type(fixed_reservoir_matching_iteration) :: outer, restored
  type(fixed_reservoir_matching_conditions) :: plane, restart
  type(emission_source) :: source
  real(dp), allocatable :: edges(:), weight(:)
  real(dp) :: energy_ev, particles, observed_flux, flux
  integer(i32) :: status
  integer :: j, unit
  character(len=1024) :: message
  character(len=16) :: closure

  closure = 'steady_sphere'
  if (command_argument_count() > 0) call get_command_argument(1, closure)

  ! Far reservoir at 0 V: a drifting Maxwellian (12 eV, 400 km/s toward the plane) and supersonic warm ions.
  ! The steady closures need a neutral wind without current: the electron drift equals the ion speed.
  reservoir%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, 400e3_dp)]
  reservoir%ion_density_m3 = 20e6_dp
  reservoir%ion_entry_speed_mps = 400e3_dp
  reservoir%ion_temperature_ev = 10.0_dp
  ! First emitted source: 36 uA/m^2 of 2.2 eV half-Maxwellian electrons (outward flux -> Maxwellian normalization).
  flux = 36e-6_dp/qe
  reservoir%emission = maxwellian_emission(2.0_dp*sqrt(pi)*flux/sqrt(2.0_dp*qe*2.2_dp/me), 2.2_dp)

  solver%closure = trim(closure)
  solver%height_m = 56.5_dp
  solver%column_points = 513
  solver%presheath_nodes = 33
  solver%presheath_order = 48
  solver%far_tau = 10.0_dp
  call outer%initialize(reservoir, solver, status, message)
  call require_ok('initialize')
  plane = outer%conditions()
  call report('initial')

  ! One window: bin the normal kinetic energy K [eV] of each outward crossing, weighted by physical particles.
  ! Here the crossings sample a 2.0 eV half-Maxwellian carrying 90% of the initial outward flux.
  edges = log_energy_edges()
  allocate (weight(size(edges) - 1), source=0.0_dp)
  observed_flux = 0.9_dp*plane%emitted_outward_flux_m2_s
  particles = observed_flux*area_m2*duration_s/real(samples, dp)
  do j = 1, samples
    energy_ev = -2.0_dp*log((real(j, dp) - 0.5_dp)/real(samples, dp))
    weight(log_energy_bin(energy_ev)) = weight(log_energy_bin(energy_ev)) + particles
  end do
  call observed_outflow_source(edges, weight/(area_m2*duration_s), source, status, message)
  call require_ok('observed_outflow_source')

  call outer%update(source, status, message)
  call require_ok('update')
  plane = outer%conditions()
  call report('updated')
  print '(a,es12.4,a,i0)', 'Relative change: ', outer%relative_change(), ', accepted solves: ', outer%accepted_solves()

  ! Checkpoint: the caller owns the unit; reservoir and solver are configuration and are passed again on restart.
  open (newunit=unit, status='scratch', form='unformatted', access='stream')
  call outer%write_state(unit, status, message)
  call require_ok('write_state')
  rewind (unit)
  call restored%read_state(unit, reservoir, solver, status, message)
  call require_ok('read_state')
  close (unit)
  restart = restored%conditions()
  print '(a,es12.4)', 'Restart potential difference [V]: ', abs(restart%plane_potential_v - plane%plane_potential_v)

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
    real(dp) :: k_esc, k_refl
    k_esc = plane_electron_escape_threshold_ev(plane, plane%plane_potential_v)
    k_refl = plane_electron_reflection_threshold_ev(plane, plane%plane_potential_v)
    print '(a," ",a," Type ",a,": phi_H=",f9.5," V, E(H+)=",es11.4," V/m, path minimum=",f9.5," V")', &
        label, trim(plane%closure), trim(plane%branch), plane%plane_potential_v, plane%plane_field_v_m, &
        plane%electron_path_minimum_v
    print '(a,2f9.4)', '  reflect unchanged below / escape above K [eV]:', k_refl, k_esc
    print '(a,3es12.4,a,es10.2)', '  inward e/i, emitted escape [m^-2 s^-1]:', plane%electron_inward_flux_m2_s, &
        plane%ion_inward_flux_m2_s, plane%emitted_escape_flux_m2_s, '; J [A/m^2]:', plane%net_current_a_m2
    if (size(plane%replaced_return_flux_m2_s) > 0) print '(a,es12.4,a,i0,a)', '  replaced return flux: ', &
        sum(plane%replaced_return_flux_m2_s), ' m^-2 s^-1 in ', size(plane%replaced_return_flux_m2_s), ' bins'
    if (size(plane%exterior_inward_flux_m2_s) > 0) print '(a,i0,a,f9.4,a)', '  edge distribution: ', &
        size(plane%exterior_inward_flux_m2_s), ' bins from E = ', plane%exterior_inward_energy_edges_ev(1), ' eV'
  end subroutine report
end program fixed_matching_plane
