! SPDX-License-Identifier: MIT
!> Use bin-integrated normal fluxes and a thermal source in the same
!! batch. The sources have equal total flux, but different spectra.
program steady_spectrum
  use sheath_model
  implicit none
  integer, parameter :: n = 64
  real(dp), parameter :: qe = 1.602176634e-19_dp, total = 36e-6_dp/qe
  type(fixed_reservoir_input) :: wind(2)
  type(crossflow_exterior) :: result(2)
  real(dp) :: edges(0:n), tail(0:n)
  integer(i32) :: status(2)
  character(256) :: message(2)
  integer :: i

  wind(1)%electrons = [maxwellian_electrons(20e6_dp, 12._dp, 400e3_dp)]
  wind(1)%ion_density_m3 = 20e6_dp
  wind(1)%ion_entry_speed_mps = 400e3_dp
  wind(1)%ion_temperature_ev = 10._dp
  wind(2) = wind(1)
  wind(1)%emission = maxwellian_emission(1._dp, 2.2_dp)
  wind(1)%emission = wind(1)%emission%with_outward_flux(total, wind(1)%electron_mass_kg)

  ! Normal energy edges in eV. Put the small remaining tail in the
  ! final bin. The second argument is a flux in m^-2 s^-1 per bin.
  edges = [(80._dp*(real(i, dp)/n)**2, i=0, n)]
  tail = total*(0.8_dp*exp(-edges/1.6_dp) + 0.2_dp*exp(-edges/4._dp))
  tail(n) = 0
  wind(2)%emission = binned_emission(edges, tail(:n - 1) - tail(1:))
  call solve_crossflow_exteriors(wind, result, status, message)
  print '(a)', 'case  type   wall [V]    edge [V]    max density error   max pressure error [V]'
  do i = 1, size(result)
    if (status(i) /= SHEATH_OK) error stop trim(message(i))
    associate (s => result(i))
      print '(i4,4x,a,2f12.6,2es20.5)', i, s%layer%branch, s%layer%wall_potential_v, &
          s%layer%edge_potential_v, s%density_error, s%pressure_error_v
    end associate
  end do
end program steady_spectrum
