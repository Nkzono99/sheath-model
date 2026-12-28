! SPDX-License-Identifier: MIT
!> Secondary electrons at the foot of a convected field line. The surface is at rest and the layer moves
!! outward over it or towards it: the impact energy, the yield and the flux that overtakes the layer are
!! integrated here over the returned wind distribution in the frame of the surface.
program test_contact_secondaries
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp, pi = acos(-1.0_dp)
  real(dp), parameter :: te = 12.0_dp, tph = 2.2_dp, n = 7.5e6_dp, c = sqrt(0.5_dp), photo = 4.5e-6_dp/qe*c
  integer, parameter :: bins = 400
  type(fixed_reservoir_input) :: wind, fine
  type(crossflow_secondaries) :: law, approaching
  type(inner_layer) :: s, binned, rest
  integer(i32) :: status
  character(len=256) :: message
  real(dp) :: edges(bins + 1)
  integer :: i

  wind%ion_density_m3 = n
  wind%ion_entry_speed_mps = 400.e3_dp*c
  wind%ion_temperature_ev = 10.0_dp
  wind%electrons = [maxwellian_electrons(n, te, wind%ion_entry_speed_mps)]
  wind%emission = maxwellian_emission(1.0_dp, tph)
  wind%emission = wind%emission%with_outward_flux(photo, wind%electron_mass_kg)

  law = crossflow_secondaries(2.0_dp, 400.0_dp, 3.0_dp)
  call solve_crossflow_layer(wind, rest, status, message, exterior='linear', secondaries=law)
  if (status /= SHEATH_OK) error stop 'surface at rest'
  call check_layer(rest, 'at rest')
  law%approach_ev = 0.6_dp
  law%release = 0.7_dp
  call solve_crossflow_layer(wind, s, status, message, exterior='linear', secondaries=law)
  if (status /= SHEATH_OK) then
    print *, trim(message)
    error stop 'moving surface'
  end if
  call check_layer(s, 'moving')
  if (.not. (s%secondary_yield < 0.75_dp*rest%secondary_yield .and. s%secondary_yield > 0.5_dp*rest%secondary_yield)) &
      error stop 'yield over an inclined surface'
  approaching = law
  law%approach_ev = -0.6_dp
  law%release = 1
  call solve_crossflow_layer(wind, binned, status, message, exterior='linear', secondaries=law)
  if (status /= SHEATH_OK) error stop 'layer that moves towards the surface'
  call check_layer(binned, 'towards the surface')
  if (binned%secondary_yield < 1.05_dp*rest%secondary_yield) error stop 'yield of the faster impacts'
  law = approaching

  ! The same photoelectrons in narrow bins leave the layer where it was.
  fine = wind
  edges = [(26*tph*(real(i, dp)/bins)**2, i=0, bins)]
  fine%emission = binned_emission(edges, photo*(exp(-edges(:bins)/tph) - exp(-edges(2:)/tph)))
  call solve_crossflow_layer(fine, binned, status, message, exterior='linear', secondaries=law)
  if (status /= SHEATH_OK) then
    print *, trim(message)
    error stop 'binned photoelectrons'
  end if
  if (abs(binned%edge_potential_v - s%edge_potential_v) > 2.e-3_dp .or. &
      abs(binned%wall_potential_v - s%wall_potential_v) > 2.e-3_dp .or. &
      abs(binned%secondary_flux_m2_s/s%secondary_flux_m2_s - 1) > 1.e-3_dp) error stop 'bins and Maxwellian'

  call solve_crossflow_layer(wind, s, status, message, exterior='nonlinear', secondaries=law)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'moving surface with the nonlinear exterior'
  call solve_crossflow_layer(fine, s, status, message, exterior='nonlinear', secondaries=crossflow_secondaries(1.0_dp))
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'bins with the nonlinear exterior'

  ! A field line whose foot does not move and stands along the normal is the plain layer. So is one whose foot moves
  ! towards the surface, once the impacts know the motion and the field line gathers its share of the emission.
  block
    type(field_line_input) :: line
    type(field_line_contact) :: foot, none
    type(fixed_reservoir_input) :: plain
    real(dp) :: slope, descent
    line = field_line_input(1737.4e3_dp, n, te, 400.e3_dp, 1.5e13_dp, tph)
    line%secondaries = crossflow_secondaries(2.0_dp, 400.0_dp, 3.0_dp)
    do i = 1, 2
      call solve_field_line_contact(line, 0.6_dp*(i - 1), foot, status, message, transition='frozen', &
          cone_angle_deg=45.0_dp, side=-1_i32)
      if (status /= SHEATH_OK) then
        print *, trim(message)
        error stop 'resting or descending foot'
      end if
      slope = abs(foot%y_r)
      descent = line%speed_mps*c*foot%x_r/slope
      plain%ion_density_m3 = n
      plain%ion_entry_speed_mps = foot%relative_speed_mps
      plain%electrons = [maxwellian_electrons(n, te, foot%relative_speed_mps)]
      plain%emission = maxwellian_emission(1.0_dp, tph)
      plain%emission = plain%emission%with_outward_flux(foot%source_flux_m2_s/slope, plain%electron_mass_kg)
      plain%ion_mass_kg = line%ion_mass_kg
      law = line%secondaries
      law%approach_ev = -0.5_dp*me*descent**2/qe
      law%release = slope
      call solve_crossflow_layer(plain, s, status, message, exterior='linear', secondaries=law)
      if (status /= SHEATH_OK) error stop 'plain layer'
      if (abs(foot%edge_v - s%edge_potential_v) > 1.e-4_dp .or. abs(foot%wall_v - s%wall_potential_v) > 1.e-4_dp .or. &
          abs(foot%secondary_flux_m2_s/(slope*s%secondary_flux_m2_s) - 1) > 1.e-5_dp) then
        print *, foot%edge_v, s%edge_potential_v, foot%wall_v, s%wall_potential_v, foot%secondary_flux_m2_s, &
            slope*s%secondary_flux_m2_s
        error stop 'foot and plain layer'
      end if
    end do

    ! A zero yield is the surface without secondaries, to the last digit, lit or not.
    line%secondaries%peak_yield = 0
    do i = 1, 2
      if (i == 2) line%zenith_photo_flux_m2_s = 0
      call solve_field_line_contact(line, 0.2_dp, foot, status, message, cone_angle_deg=45.0_dp, side=-1_i32)
      if (status /= SHEATH_OK) error stop 'zero yield'
      line%secondaries = crossflow_secondaries()
      call solve_field_line_contact(line, 0.2_dp, none, status, message, cone_angle_deg=45.0_dp, side=-1_i32)
      if (status /= SHEATH_OK .or. foot%edge_v /= none%edge_v .or. foot%wall_v /= none%wall_v .or. &
          foot%secondary_flux_m2_s /= 0) error stop 'zero yield changes the contact'
    end do
    ! Without photoelectrons the secondaries alone leave the surface, and it charges less.
    line%secondaries = crossflow_secondaries(1.0_dp, 400.0_dp, 3.0_dp)
    call solve_field_line_contact(line, 0.2_dp, foot, status, message, cone_angle_deg=45.0_dp, side=-1_i32)
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'dark contact'
    end if
    if (abs(foot%electron_flux_m2_s - foot%escaping_flux_m2_s - foot%ion_flux_m2_s) > 1.e-5_dp*foot%ion_flux_m2_s .or. &
        foot%escaping_flux_m2_s <= 0 .or. foot%escaping_flux_m2_s > foot%secondary_flux_m2_s*(1 + 1.e-6_dp)) &
        error stop 'wall current of the dark contact'
    if (foot%wall_v <= none%wall_v) error stop 'wall of the dark contact'

    line%secondaries%release = -1
    call solve_field_line_contact(line, 0.2_dp, foot, status, message, cone_angle_deg=45.0_dp, side=-1_i32)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'negative release'
  end block

contains

  subroutine check_layer(l, label)
    type(inner_layer), intent(in) :: l
    character(*), intent(in) :: label
    integer, parameter :: m = 40000
    real(dp), allocatable :: normal(:), flux(:), t(:)
    real(dp) :: barrier, cut, secondary, x, u, w, sigma, past, b, h, escaping
    integer :: j
    barrier = l%wall_potential_v - l%minimum_potential_v
    cut = l%edge_potential_v - l%minimum_potential_v
    normal = 0.5_dp*me/qe*l%inward_speed_mps**2 - cut
    flux = pack(l%inward_speed_mps*l%inward_vdf_s_m4*l%speed_weights_mps, normal > 0)
    normal = pack(normal, normal > 0) + barrier
    ! Speeds at the surface less the speed of the layer; perpendicular energy te*x, weight exp(-x), midpoints.
    w = sign(sqrt(2*qe*abs(law%approach_ev)/me), law%approach_ev)
    normal = 0.5_dp*me/qe*(sqrt(2*qe*normal/me) - w)**2
    secondary = 0
    h = 30.0_dp/m
    do j = 1, m
      x = (j - 0.5_dp)*h
      t = (normal + te*x)/law%peak_energy_ev
      secondary = secondary + h*exp(-x)*sum(flux*7.4_dp*law%peak_yield*t*exp(-2*sqrt(t)))
    end do
    secondary = law%release*secondary
    if (abs(l%secondary_flux_m2_s/secondary - 1) > 1.e-6_dp) then
      print *, label, l%secondary_flux_m2_s, secondary
      error stop 'secondary flux'
    end if
    ! Speeds v of the half-Maxwellian at the surface, v - w in the layer, against the barrier. A layer that moves
    ! towards the surface takes all of them as they are.
    sigma = sqrt(qe*law%temperature_ev/me)
    b = max(0.0_dp, w)/sigma
    past = 0
    h = 1.e-4_dp
    do j = 1, 120000
      u = sqrt(2*barrier/law%temperature_ev) + (j - 0.5_dp)*h
      past = past + h*u*exp(-0.5_dp*(u + b)**2)
    end do
    escaping = photo*exp(-barrier/tph) + secondary*past
    if (abs(l%escaping_flux_m2_s/escaping - 1) > 1.e-6_dp) then
      print *, label, l%escaping_flux_m2_s, escaping
      error stop 'escaping flux'
    end if
    if (abs(sum(flux) - escaping - n*wind%ion_entry_speed_mps) > 1.e-5_dp*n*wind%ion_entry_speed_mps) then
      print *, label, sum(flux), escaping, n*wind%ion_entry_speed_mps
      error stop 'wall current'
    end if
  end subroutine check_layer
end program test_contact_secondaries
