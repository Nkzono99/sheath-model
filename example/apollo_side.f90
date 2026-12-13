! SPDX-License-Identifier: MIT
!> Apollo 14 SIDE, three hours starting 1971-11-06 18:02 UT.
!! Separate proton proxies at the start, not time-tagged ion detections.
!! Fenner et al. (1973), Fig. 3, NASA-CR-144544, PDF page 90.
!! See examples/apollo_side.py for the assumptions and Apollo 12/15 SWS data.
!! fpm run --example apollo_side
program apollo_side
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp
  ! Site, density [m^-3], projected and thermal speeds [m/s], cosine of zenith.
  call examine(12, 18.5e6_dp, 222671.9262_dp, 30.e3_dp, .886880568_dp)
  call examine(15, 14.7e6_dp, 264728.9383_dp, 35.e3_dp, .886892991_dp)
contains
  subroutine examine(site, n, u, thermal, cosine)
    integer, intent(in) :: site
    real(dp), intent(in) :: n, u, thermal, cosine
    real(dp), parameter :: bias(2) = [-16.2_dp, -27.6_dp], energy(2) = [7.0_dp, 17.0_dp]
    type(fixed_reservoir_input) :: wind
    type(high_mach_valley) :: v
    character(len=256) :: message
    real(dp) :: drop, cap, weight, aperture
    integer(i32) :: status
    integer :: j

    wind%electrons = [maxwellian_electrons(n, 12.0_dp, u)]
    wind%ion_density_m3 = n
    wind%ion_entry_speed_mps = u
    wind%ion_temperature_ev = wind%ion_mass_kg*thermal**2/(2*qe)
    wind%emission = maxwellian_emission(1.0_dp, 1.47_dp)
    wind%emission = wind%emission%with_outward_flux(4.5e-6_dp*cosine/qe, wind%electron_mass_kg)
    print '(a,i2)', 'Proton proxy from Apollo ', site
    ! A smooth stationary minimum requires n_e >= n_i at that position.
    do j = 1, size(bias)
      drop = -bias(j) - energy(j)
      call valley_density_upper_bound(wind, drop, cap, status, message)
      if (status /= SHEATH_OK) error stop trim(message)
      print '(a,f4.1,a,f9.6)', 'Drop >= ', drop, ' V requires n_i/n0 <= ', cap/n
    end do
    call estimate_high_mach_valley(wind, v, status, message)
    if (status /= SHEATH_OK) error stop trim(message)
    print '(a,f11.6)', 'Estimated wall vs wind [V]    ', v%wall_potential_v
    print '(a,f11.6)', 'Estimated wall vs edge [V]    ', v%wall_potential_v - v%edge_potential_v
    print '(a,f11.6)', 'Estimated wall vs minimum [V] ', v%wall_potential_v - v%minimum_potential_v
    ! The unperturbed profile at the aperture height, without the
    ! instrument's own bias. The ion production height is unknown.
    j = count(v%z_m < 0.45_dp)
    if (j >= size(v%z_m)) error stop 'aperture outside inner layer'
    weight = (0.45_dp - v%z_m(j))/(v%z_m(j + 1) - v%z_m(j))
    aperture = (1 - weight)*v%potential_v(j) + weight*v%potential_v(j + 1)
    print '(a,f11.6)', 'Estimated wall vs 45 cm [V]   ', v%wall_potential_v - aperture
  end subroutine examine
end program apollo_side
