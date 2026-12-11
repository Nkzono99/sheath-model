program test_separable_electrons
  ! Zhao et al. (2021) Eq. (5) background electrons (electron_distribution='separable'). The reference roots were
  ! solved independently in Python from Zhao's three conditions (neutrality, zero current and E^2=0 at infinity)
  ! and reproduce Zhao Fig. 5a; the local densities are checked against the closed form of Eq. (5).
  use sheath_model
  use sheath_model_constants, only: qe, electron_mass
  implicit none
  real(dp), parameter :: pi = acos(-1.0_dp), te = 12.0_dp
  type(sheath_solver) :: solver
  type(zhao_equilibrium_input) :: input, orbit
  type(sheath_equilibrium_result) :: root, rejected
  type(sheath_density_result) :: density
  type(sheath_profile_result) :: profile
  type(sheath_matching_conditions) :: conditions
  type(sheath_equilibrium_atlas) :: atlas
  integer(i32) :: status
  character(len=256) :: message
  real(dp) :: phi, psi, s, u, n

  input%sun_elevation_deg = 60.0_dp
  input%electron_distribution = 'separable'
  input%branch = 'A'
  call solver%solve_equilibrium(input, root, status, message)
  if (status /= SHEATH_OK .or. root%branch /= 'A') error stop 'separable A at 60 deg'
  if (abs(root%surface_potential_v - 2.9712_dp) > 1e-3_dp) error stop 'separable surface potential'
  if (abs(root%minimum_potential_v + 0.8169_dp) > 1e-3_dp) error stop 'separable minimum potential'
  if (root%upstream_negative_band_v /= 0.0_dp .or. root%upstream_field_deficit_v_m /= 0.0_dp) &
      error stop 'separable root has no upstream band'
  if (abs(root%net_current_a_m2) > 1e-8_dp*qe*root%ion_inward_flux_m2_s) error stop 'separable zero current'

  ! Upper side: free 0.5*N*exp(psi)*erfc(s-u) and reflected N*exp(psi)*(erf(s-u)+erf(u)).
  u = 468.0e3_dp*sin(pi/3.0_dp)/sqrt(2.0_dp*qe*te/electron_mass)
  n = root%ambient_electron_density_m3
  phi = 0.5_dp*root%minimum_potential_v
  psi = phi/te
  s = sqrt((phi - root%minimum_potential_v)/te)
  call evaluate_density(input, root, phi, density, status, message, side='upper')
  if (status /= SHEATH_OK) error stop 'separable upper density'
  if (abs(density%electron_free_m3 - 0.5_dp*n*exp(psi)*erfc(s - u)) > 1e-12_dp*n) error stop 'separable free density'
  if (abs(density%electron_reflected_m3 - n*exp(psi)*(erf(s - u) + erf(u))) > 1e-12_dp*n) &
      error stop 'separable reflected density'
  ! Lower side above zero potential: free only, beyond the barrier speed.
  phi = 0.5_dp*root%surface_potential_v
  s = sqrt((phi - root%minimum_potential_v)/te)
  call evaluate_density(input, root, phi, density, status, message, side='lower')
  if (status /= SHEATH_OK) error stop 'separable lower density'
  if (abs(density%electron_free_m3 - 0.5_dp*n*exp(phi/te)*erfc(s - u)) > 1e-12_dp*n) &
      error stop 'separable lower free density'
  if (density%electron_reflected_m3 /= 0.0_dp) error stop 'separable lower side has no reflected electrons'

  call solver%build_profile(input, root, profile, status, message)
  if (status /= SHEATH_OK) error stop 'separable profile'

  ! The orbit map with the same drift has the upstream band and needs a tolerance.
  orbit = input
  orbit%electron_distribution = 'orbit'
  call solver%solve_equilibrium(orbit, rejected, status, message)
  if (status == SHEATH_OK .or. rejected%valid) error stop 'orbit drifting A needs a band criterion'

  call evaluate_matching_conditions(input, root, conditions, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'matching must refuse separable electrons'
  call solver%add_equilibrium_to_atlas(input, root, atlas, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT .or. atlas%size() /= 0) error stop 'atlas must refuse separable electrons'

  input%electron_distribution = 'exact'
  call solver%solve_equilibrium(input, rejected, status, message)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'unknown electron distribution'
end program test_separable_electrons
