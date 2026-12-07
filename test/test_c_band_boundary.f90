! SPDX-License-Identifier: MIT
program test_c_band_boundary
  ! Near the B/C junction a drifting C equation set also has a shallow J=0 root (phi0 ~ -2.5e-4 V) whose
  ! upstream negative-E^2 band spans the whole profile. Its field deficit (~8e-5 V/m) is below the field floor,
  ! but E^2<0 at the boundary leaves no plane field. The field floor must not accept it, so that the search
  ! returns the proper C root (phi0 ~ -0.90 V) and the plane conditions are finite.
  ! Fixture: the observed outflow of a BEACH regolith run at batch 2400 (sun elevation 52.7 deg).
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model
  implicit none
  type(sheath_solver) :: floor
  type(fixed_entry_equilibrium_input) :: input
  type(sheath_equilibrium_result) :: root
  type(sheath_matching_conditions) :: conditions
  real(dp), allocatable :: edges(:), flux(:)
  integer(i32) :: status
  character(len=256) :: message

  call load_outflow('test/fixtures/c_junction_outflow.csv')
  input%plasma = plasma_input(ion_density_m3=5.0e6_dp, electron_temperature_ev=10.0_dp, ion_temperature_ev=10.0_dp, &
      electron_drift_mps=3.18e5_dp, ion_entry_speed_mps=3.18e5_dp, emission=binned_emission(edges, flux))
  floor%search%upstream_field_floor_v_m = 2.0e-3_dp
  input%branch = 'C'

  call floor%solve_equilibrium(input, root, status, message)
  if (status /= SHEATH_OK .or. root%branch /= 'C') error stop 'field floor must find the C root at the junction'
  if (root%surface_potential_v > -0.85_dp .or. root%surface_potential_v < -0.95_dp) then
    print *, 'phi0 =', root%surface_potential_v
    error stop 'the shallow C root with a negative boundary E^2 must be rejected'
  end if
  if (root%upstream_negative_band_v <= 0.0_dp .or. root%upstream_negative_band_v > 0.02_dp) &
      error stop 'the accepted C band must stay next to upstream'
  call evaluate_matching_conditions(input, root, conditions, status, message)
  if (status /= SHEATH_OK) error stop 'plane conditions of the junction C root'
  if (.not. ieee_is_finite(conditions%plane_field_v_m) .or. conditions%plane_field_v_m >= 0.0_dp) &
      error stop 'the C plane field must be finite and negative'

  ! The same junction with Maxwellian photoelectrons (as in tests/test_upstream_band.py): this emission density makes
  ! phi0 = -1 mV solve neutrality and J=0, with E^2<0 down to the boundary. The search must skip it for the C root.
  input%plasma = plasma_input(ion_density_m3=5.0e6_dp, electron_temperature_ev=10.0_dp, &
      electron_drift_mps=4.0e5_dp, ion_entry_speed_mps=4.0e5_dp, &
      emission=maxwellian_emission(4.817562868255486e6_dp, 2.2_dp))
  call floor%solve_equilibrium(input, root, status, message)
  if (status /= SHEATH_OK .or. root%branch /= 'C') error stop 'field floor must find the Maxwellian junction C root'
  if (abs(root%surface_potential_v + 1.2236_dp) > 1e-3_dp) then
    print *, 'phi0 =', root%surface_potential_v
    error stop 'the shallow Maxwellian C root must be rejected'
  end if
  call evaluate_matching_conditions(input, root, conditions, status, message)
  if (status /= SHEATH_OK .or. .not. ieee_is_finite(conditions%plane_field_v_m)) &
      error stop 'plane conditions of the Maxwellian junction C root'

  print *, 'C band boundary checks passed.'

contains

  subroutine load_outflow(path)
    character(len=*), intent(in) :: path
    integer :: unit, ios, n, j
    real(dp) :: low, high, value
    character(len=256) :: header
    open (newunit=unit, file=path, status='old')
    read (unit, '(a)') header
    n = 0
    do
      read (unit, *, iostat=ios) low, high, value
      if (ios < 0) exit
      if (ios /= 0) error stop 'fixture format'
      n = n + 1
    end do
    allocate (edges(n + 1), flux(n))
    rewind (unit)
    read (unit, '(a)') header
    do j = 1, n
      read (unit, *) edges(j), high, flux(j)
      edges(j + 1) = high
    end do
    close (unit)
  end subroutine load_outflow

end program test_c_band_boundary
