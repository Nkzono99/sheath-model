! SPDX-License-Identifier: MIT
program test_magnetized
  use sheath_model, only: dp, i32, SHEATH_OK, SHEATH_INVALID_ARGUMENT, gyrotropic_electrons, &
      gyrotropic_wind, emission_source, maxwellian_emission, lambertian_spectrum, binned_emission, &
      magnetized_options, magnetized_result, return_response, solve_magnetized_connection
  use sheath_model_constants, only: electron_mass, qe, eps0
  implicit none
  type(gyrotropic_wind) :: wind
  type(magnetized_options) :: opt
  type(emission_source) :: emit
  type(lambertian_spectrum) :: shells
  type(magnetized_result) :: s, t
  type(return_response) :: h
  real(dp), parameter :: n(3) = [1._dp, 0._dp, 0._dp], B = 4.e-7_dp
  integer(i32) :: status
  character(len=200) :: msg

  wind%velocity_mps = [-300.e3_dp, 10.e3_dp, 0._dp]
  wind%axis = [.6_dp, .8_dp, 0._dp]
  allocate (wind%electrons(0:0), shells%total_energy_edges_ev(0:3), shells%bin_flux_m2_s(-1:1))
  wind%electrons(:) = [gyrotropic_electrons(9.e6_dp, 12._dp, 11._dp)]
  opt = magnetized_options(4, 12, .125_dp, .5_dp, sequence=23)
  emit = maxwellian_emission(1._dp, 1.47_dp)
  emit = emit%with_outward_flux(4.5e-6_dp/qe, electron_mass)
  call solve_magnetized_connection(wind, emit, n, B, 8._dp, .9_dp, s, status, msg, opt)
  call ok()
  call balances(s)
  call check_return(s, -3.30457682912_dp, cmplx(.72267648264_dp, .02605536059_dp, dp))
  shells%total_energy_edges_ev(:) = [0._dp, 2._dp, 4._dp, 8._dp]
  shells%bin_flux_m2_s(:) = [1.e13_dp, 1.3e13_dp, 5.e12_dp]
  call solve_magnetized_connection(wind, shells, n, B, 8._dp, .9_dp, s, status, msg, opt)
  call ok()
  call balances(s)
  call check_return(s, -3.31904414529_dp, cmplx(.75062076595_dp, .02560934381_dp, dp))

  ! Field normal to the wall: gyromotion never changes the normal velocity.
  wind%axis = n
  opt%average_fraction = 0
  emit = maxwellian_emission(0._dp, 1._dp)
  call solve_magnetized_connection(wind, emit, n, B, 8._dp, .9_dp, s, status, msg, opt)
  call ok()
  call balances(s)
  call solve_magnetized_connection(wind, emit, n, 0._dp, 8._dp, .9_dp, t, status, msg, opt)
  call ok()
  if (maxval(abs(s%potential_v - t%potential_v)) > 2.e-12_dp) error stop 'parallel limit'
  if (abs(s%field_v_m(1) - s%surface_charge_c_m2/eps0) > 1.e-12_dp) error stop 'surface Gauss law'
  if (maxval(abs(s%emitted_density_m3)) > 0) error stop 'emission with no source'
  call s%return_response(0._dp, s%end_time_s, 0._dp, h, status, msg)
  call invalid()
  call solve_magnetized_connection(wind, binned_emission([0._dp, 2._dp], [1.e13_dp]), n, B, 8._dp, .9_dp, s, status, msg, opt)
  call invalid()
  shells%bin_flux_m2_s(1) = -1
  call solve_magnetized_connection(wind, shells, n, B, 8._dp, .9_dp, s, status, msg, opt)
  call invalid()
  call solve_magnetized_connection(wind, emit, -n, B, 8._dp, .9_dp, s, status, msg, opt)
  call invalid()
  opt%samples_per_cell = 0
  call solve_magnetized_connection(wind, emit, n, B, 8._dp, .9_dp, s, status, msg, opt)
  call invalid()
  wind%electrons(0)%parallel_drift_mps = 1
  call solve_magnetized_connection(wind, emit, n, B, 8._dp, .9_dp, s, status, msg)
  call invalid()
contains
  subroutine ok()
    if (status /= SHEATH_OK) then
      print *, trim(msg)
      error stop 'magnetized case'
    end if
  end subroutine
  subroutine invalid()
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'missing input check'
  end subroutine
  subroutine balances(q)
    type(magnetized_result), intent(in) :: q
    real(dp) :: total, dz, rho, laplacian, work
    integer :: i
    total = q%ion_inflow_m2 + q%emitted_m2 - q%wind_absorbed_m2 - q%reabsorbed_m2
    if (abs(q%surface_charge_c_m2/qe - total) > 1.e-5_dp) error stop 'wall charge'
    dz = q%height_m(2)
    do i = 2, size(q%height_m) - 1
      rho = qe*(9.e6_dp - q%wind_density_m3(i) - q%emitted_density_m3(i))
      associate (p => q%potential_v)
        work = q%force_potential_v(i) - q%force_potential_v(i + 1)
        if (abs(work - .5_dp*dz*(q%field_v_m(i) + q%field_v_m(i + 1))) > 2.e-12_dp) error stop 'force integral'
        laplacian = (p(i + 1) - 2*p(i) + p(i - 1))/dz**2
        if (abs(laplacian + rho/eps0) > 1.e-12_dp) error stop 'Poisson equation'
        if (abs(q%field_v_m(i) + (p(i + 1) - p(i - 1))/(2*dz)) > 1.e-12_dp) error stop 'normal field'
      end associate
    end do
  end subroutine
  subroutine check_return(q, wall, kernel)
    type(magnetized_result), intent(in) :: q
    real(dp), intent(in) :: wall
    complex(dp), intent(in) :: kernel
    type(return_response) :: r
    real(dp) :: half
    if (abs(q%potential_v(1) - wall) > 1.e-8_dp) error stop 'wall voltage'
    half = q%end_time_s/2
    call q%return_response(0._dp, half, half, r, status, msg, [0._dp, .001_dp, .004_dp], 4000._dp)
    call ok()
    if (abs(r%kernel - kernel) > 1.e-8_dp) error stop 'time and displacement'
    if (r%reabsorbed_m2 > r%returned_m2 .or. r%returned_m2 > r%outgoing_m2) error stop 'return counts'
    if (r%lost_m2 > 0 .or. r%mean_delay_s <= 0 .or. r%mean_delay_s >= half) error stop 'delays'
    if (r%rms_displacement_m <= 0) error stop 'lateral transport'
    call q%return_response(0._dp, half, half, r, status, msg)
    call ok()
    if (abs(r%kernel - r%returned_m2/r%outgoing_m2) > 2.e-15_dp) error stop 'zero frequency and wavenumber'
    call q%return_response(0._dp, half, q%end_time_s, r, status, msg)
    call invalid()
    call q%return_response(0._dp, half, half, r, status, msg, n)
    call invalid()
  end subroutine
end program
