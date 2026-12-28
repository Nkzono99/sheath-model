! SPDX-License-Identifier: MIT
!> The floating layer solved together with the exterior: against the layers whose edge condition is solved first, and
!! where electrons come back from the wall as well as from the exterior.
program test_joint_layer
  use sheath_model
  use sheath_model_valley, only: valley_model, fit_valley
  use sheath_model_joint_layer, only: joint_state, joint_solve, joint_modes, joint_potential, joint_knots
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp
  ! Electron temperature [eV] and photoelectron current [uA/m2] of a valley, of a layer rising from the wall and of
  ! one falling to the edge.
  real(dp), parameter :: te(3) = [12.0_dp, 12.0_dp, 3.0_dp], current(3) = [36.0_dp, 0.4_dp, 36.0_dp]
  character(1), parameter :: branch(3) = ['A', 'C', 'B']
  type(fixed_reservoir_input) :: wind
  type(valley_model) :: m
  type(inner_layer) :: layer, reference, start
  type(joint_state) :: e
  type(crossflow_reflection) :: slow
  integer(i32) :: status
  character(len=256) :: message
  integer :: i

  do i = 1, 3
    wind = flow(20.e6_dp, 400.e3_dp, te(i), current(i))
    call solve_crossflow_layer(wind, reference, status, message)
    if (status /= SHEATH_OK .or. reference%branch /= branch(i)) error stop 'reference layer'
    call fit_valley(wind, .false., m, layer, status, message)
    call joint_solve(m, reference, e, layer, status, message)
    call solved(layer, 'absorbing')
    if (layer%branch /= branch(i)) error stop 'branch'
    if (abs(layer%edge_potential_v - reference%edge_potential_v) > 0.03_dp) error stop 'edge potential'
    if (differ(layer%wall_potential_v - layer%minimum_potential_v, reference%wall_potential_v - &
        reference%minimum_potential_v)) error stop 'wall above the minimum'
    if (differ(layer%edge_potential_v - layer%minimum_potential_v, reference%edge_potential_v - &
        reference%minimum_potential_v)) error stop 'edge above the minimum'
    call same_wall(layer, reference)
  end do

  ! A wall that returns part of the electrons, more of the slow ones, among them emitted electrons that fell back. While
  ! the valley lasts the layer is the known one.
  slow = crossflow_reflection([0.0_dp, 2.0_dp, 5.0_dp, 30.0_dp], [0.7_dp, 0.4_dp, 0.3_dp, 0.2_dp])
  wind = flow(7.5e6_dp, 400.e3_dp*sqrt(0.5_dp), 12.0_dp, 4.5_dp*sqrt(0.5_dp))
  call solve_crossflow_layer(wind, reference, status, message, reflection=slow)
  if (status /= SHEATH_OK) error stop 'reference layer with reflection'
  call fit_valley(wind, .true., m, start, status, message)
  if (status /= SHEATH_OK) error stop 'start'
  m%linear_exterior = .false.
  m%reflection = slow
  call joint_solve(m, start, e, layer, status, message)
  call solved(layer, 'reflecting')
  if (layer%branch /= 'A') error stop 'valley with reflection'
  if (abs(layer%edge_potential_v - reference%edge_potential_v) > 0.03_dp) error stop 'edge potential with reflection'
  call same_wall(layer, reference)

  ! A layer that rises from an absorbing wall. Its minimum leaves the wall once enough of the electrons return.
  wind = flow(20.e6_dp, 400.e3_dp, 12.0_dp, 0.6_dp)
  call solve_crossflow_layer(wind, reference, status, message, reflection=crossflow_reflection([0.0_dp], [0.3_dp]))
  if (status /= SHEATH_OK .or. reference%branch /= 'A') error stop 'reference off the wall'
  call fit_valley(wind, .true., m, start, status, message)
  if (status /= SHEATH_OK .or. start%branch /= 'C') error stop 'start at the wall'
  m%linear_exterior = .false.
  m%reflection = crossflow_reflection([0.0_dp], [0.3_dp])
  call joint_solve(m, start, e, layer, status, message)
  call solved(layer, 'off the wall')
  if (layer%branch /= 'A') error stop 'minimum at the wall'
  if (maxval(abs([layer%wall_potential_v - reference%wall_potential_v, layer%minimum_potential_v - &
      reference%minimum_potential_v, layer%edge_potential_v - reference%edge_potential_v])) > 0.01_dp) &
      error stop 'layer off the wall'
  call same_wall(layer, reference)

  ! The other way round: from the valley of a stronger emission to a layer that rises from the wall.
  call fit_valley(flow(20.e6_dp, 400.e3_dp, 12.0_dp, 2.0_dp), .true., m, start, status, message)
  if (status /= SHEATH_OK .or. start%branch /= 'A') error stop 'start with a valley'
  wind = flow(20.e6_dp, 400.e3_dp, 12.0_dp, 0.6_dp)
  call solve_crossflow_layer(wind, reference, status, message)
  if (status /= SHEATH_OK .or. reference%branch /= 'C') error stop 'reference at the wall'
  call fit_valley(wind, .false., m, layer, status, message)
  call joint_solve(m, start, e, layer, status, message)
  call solved(layer, 'back at the wall')
  if (layer%branch /= 'C') error stop 'minimum off the wall'
  if (maxval(abs([layer%wall_potential_v - reference%wall_potential_v, layer%edge_potential_v - &
      reference%edge_potential_v])) > 0.01_dp) error stop 'layer back at the wall'
  call same_wall(layer, reference)

  ! A layer that falls to the edge, where electrons come back from the wall and from the exterior any number of times.
  ! The edge rises above the wind. An exterior that rises a little before it falls and one that falls at once both
  ! exist here, with edges 0.03 V apart.
  wind = flow(20.e6_dp, 400.e3_dp, 4.0_dp, 36.0_dp)
  call solve_crossflow_layer(wind, reference, status, message)
  if (status /= SHEATH_OK .or. reference%branch /= 'B' .or. reference%edge_potential_v > 0) error stop 'falling reference'
  call fit_valley(wind, .false., m, layer, status, message)
  m%reflection = crossflow_reflection([0.0_dp], [0.2_dp])
  call joint_solve(m, reference, e, layer, status, message)
  call solved(layer, 'falling, reflecting')
  if (layer%branch /= 'B' .or. abs(layer%edge_potential_v - 0.83_dp) > 0.05_dp) error stop 'falling layer with reflection'

contains

  function flow(density, speed, temperature, photo) result(wind)
    real(dp), intent(in) :: density, speed, temperature, photo
    type(fixed_reservoir_input) :: wind
    wind%ion_density_m3 = density
    wind%ion_entry_speed_mps = speed
    wind%ion_temperature_ev = 10
    wind%electrons = [maxwellian_electrons(density, temperature, speed)]
    wind%emission = maxwellian_emission(1.0_dp, 2.2_dp)
    wind%emission = wind%emission%with_outward_flux(photo*1.e-6_dp/qe, wind%electron_mass_kg)
  end function flow

  logical function differ(a, b)
    real(dp), intent(in) :: a, b
    differ = abs(a - b) > 0.01_dp*max(abs(b), 0.1_dp)
  end function differ

  !> The density of the emission at the wall, which counts every return from there, and the field that all the charge
  !! below the minimum makes.
  subroutine same_wall(s, r)
    type(inner_layer), intent(in) :: s, r
    if (abs(s%emitted_electron_density_m3(1)/r%emitted_electron_density_m3(1) - 1) > 1.e-4_dp) error stop 'emission at the wall'
    if (abs(s%electric_field_v_m(1)/r%electric_field_v_m(1) - 1) > 1.e-4_dp) error stop 'field at the wall'
  end subroutine same_wall

  !> The residuals, the wall current of the returned quadrature, and the modes: they add up to the edge potential and
  !! carry the escaping and the reflected electrons.
  subroutine solved(s, name)
    type(inner_layer), intent(in) :: s
    character(*), intent(in) :: name
    real(dp), allocatable :: speed(:), weights(:), steps(:), outgoing(:), reflected(:), phi(:), xi(:)
    real(dp) :: passing, unit
    print *, name, ' ', s%branch, s%edge_potential_v, e%density_error, e%pressure_error, e%current_error, e%iterations
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'joint layer'
    end if
    if (e%density_error > 5.e-3_dp .or. e%pressure_error > 1.e-2_dp .or. e%current_error > 1.e-4_dp) error stop 'residuals'
    unit = m%n0*m%v0
    passing = sum(s%inward_speed_mps*s%speed_weights_mps*s%inward_vdf_s_m4, mask=s%inward_speed_mps > e%b*m%v0)/unit
    if (abs(passing - (s%reflected_flux_m2_s + s%escaping_flux_m2_s)/unit - m%drift) > 1.e-4_dp) error stop 'wall current'
    if (any(s%z_m(2:) <= s%z_m(:size(s%z_m) - 1))) error stop 'heights'
    ! From the edge, now number 1, to the wind.
    phi = joint_potential(e)
    xi = joint_knots(e)
    if (any(xi(2:) <= xi(:size(xi) - 1))) error stop 'knots'
    call joint_modes(m, e, speed, weights, steps, outgoing, reflected)
    if (abs(sum(steps) - phi(1)) > 1.e-10_dp) error stop 'modes add up'
    if (abs(phi(1)*m%temp - s%edge_potential_v) > 1.e-10_dp) error stop 'edge'
    if (abs(sum(weights*speed*(outgoing - reflected), mask=speed > e%b) - s%escaping_flux_m2_s/unit) > 1.e-5_dp) &
        error stop 'escaping flux of the modes'
    ! Two quadratures over different speeds. Where electrons come back many times they agree to 9e-5 (2e-6 with twice
    ! the points).
    if (abs(sum(weights*speed*reflected) - s%reflected_flux_m2_s/unit) > 1.e-4_dp) error stop 'reflected flux of the modes'
  end subroutine solved
end program test_joint_layer
