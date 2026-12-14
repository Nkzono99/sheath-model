! SPDX-License-Identifier: MIT
program test_crossflow_batch
  use sheath_model
  implicit none
  type(fixed_reservoir_input) :: inputs(2)
  type(crossflow_exterior) :: results(2)
  integer(i32) :: statuses(2)
  character(256) :: messages(2)

  ! The first wind is missing its electrons. The second case should still converge.
  inputs(2)%ion_density_m3 = 20.e6_dp
  inputs(2)%ion_entry_speed_mps = 400.e3_dp
  inputs(2)%ion_temperature_ev = 10
  inputs(2)%electrons = [maxwellian_electrons(20.e6_dp, 7.0_dp, 400.e3_dp)]
  inputs(2)%emission = maxwellian_emission(1.0_dp, 2.2_dp)
  inputs(2)%emission = inputs(2)%emission%with_outward_flux(36.e-6_dp/1.602176634e-19_dp, inputs(2)%electron_mass_kg)
  call solve_crossflow_exteriors(inputs, results, statuses, messages)
  if (statuses(1) /= SHEATH_INVALID_ARGUMENT .or. len_trim(messages(1)) == 0) error stop 'missing wind diagnostics'
  if (allocated(results(1)%potential_v)) error stop 'unexpected failed profile'
  if (statuses(2) /= SHEATH_OK .or. results(2)%layer%branch /= 'A') error stop 'independent exterior failed'
  if (abs(results(2)%layer%edge_potential_v + 1.58525_dp) > 1.e-4_dp) error stop 'batch edge voltage'
end program test_crossflow_batch
