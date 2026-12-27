! SPDX-License-Identifier: MIT
!> A wall that sends back part of the electrons striking it. The layer is checked through its own
!! incident quadrature: zero wall current, neutrality and the pressure balance at the edge.
program test_wall_reflection
  use sheath_model
  implicit none
  type(fixed_reservoir_input) :: wind
  type(inner_layer) :: bare, s, previous
  type(crossflow_sheath) :: sphere
  type(crossflow_reflection) :: wall, absorbing, slow
  integer(i32) :: status
  character(len=256) :: message
  real(dp), parameter :: qe = 1.602176634e-19_dp, pi = acos(-1.0_dp), c = sqrt(0.5_dp), n = 7.5e6_dp
  ! 4.5 uA/m2 at the zenith, seen 45 degrees from it.
  real(dp), parameter :: te = 12.0_dp, tph = 2.2_dp, photo = 4.5e-6_dp/qe*c
  real(dp) :: v0, d
  integer :: i, k
  character(len=9) :: exterior

  ! The table is a monotone cubic through its entries and constant outside them.
  wall = crossflow_reflection([10.0_dp, 30.0_dp, 100.0_dp, 300.0_dp], [0.4_dp, 0.3_dp, 0.2_dp, 0.2_dp])
  if (.not. wall%valid() .or. .not. wall%active()) error stop 'table'
  if (any(abs(wall%at([0.0_dp, 10.0_dp, 30.0_dp, 100.0_dp, 300.0_dp, 1.e4_dp]) - &
      [0.4_dp, 0.4_dp, 0.3_dp, 0.2_dp, 0.2_dp, 0.2_dp]) > 1.e-15_dp)) error stop 'table entries'
  block
    real(dp) :: energy(400), value(400)
    energy = [(i*1.0_dp, i=1, 400)]
    value = wall%at(energy)
    if (any(value(2:) > value(:399) + 1.e-15_dp)) error stop 'monotone table'
    if (any(abs(value(101:299) - 0.2_dp) > 1.e-15_dp)) error stop 'flat interval'
    ! Continuous slope at an interior entry.
    if (abs((wall%at(30.001_dp) - wall%at(30.0_dp)) - (wall%at(30.0_dp) - wall%at(29.999_dp))) > 1.e-7_dp) &
        error stop 'slope at an entry'
  end block
  if (absorbing%active() .or. .not. absorbing%valid()) error stop 'absorbing wall'

  wind%ion_density_m3 = n
  wind%ion_entry_speed_mps = 400.e3_dp*c
  wind%ion_temperature_ev = 10.0_dp
  wind%electrons = [maxwellian_electrons(n, te, wind%ion_entry_speed_mps)]
  wind%emission = maxwellian_emission(1.0_dp, tph)
  wind%emission = wind%emission%with_outward_flux(photo, wind%electron_mass_kg)
  v0 = sqrt(qe*te/wind%electron_mass_kg)
  d = wind%ion_entry_speed_mps/v0

  do k = 1, 2
    exterior = merge('linear   ', 'nonlinear', k == 1)
    call solve_crossflow_layer(wind, bare, status, message, exterior=exterior)
    if (status /= SHEATH_OK) error stop 'absorbing layer'
    ! No reflection is the absorbing wall, to the last digit.
    call solve_crossflow_layer(wind, s, status, message, exterior=exterior, reflection=absorbing)
    if (status /= SHEATH_OK) error stop 'empty table'
    if (s%edge_potential_v /= bare%edge_potential_v .or. s%wall_potential_v /= bare%wall_potential_v) &
        error stop 'empty table changes the layer'
    call solve_crossflow_layer(wind, s, status, message, exterior=exterior, &
        reflection=crossflow_reflection([0.0_dp, 50.0_dp], [0.0_dp, 0.0_dp]))
    if (status /= SHEATH_OK) error stop 'zero table'
    if (s%edge_potential_v /= bare%edge_potential_v .or. s%reflected_flux_m2_s /= 0) error stop 'zero table changes the layer'
    call check_layer(bare, absorbing, 'absorbing', 0.0_dp)

    ! The edge rises towards the wind as the wall returns more of it: fewer electrons are missing from the
    ! outgoing half. The absorbed electrons must still carry the ion flux, which here is about half of the
    ! electron flux onto the wall, so the constant fractions stay below that.
    previous = bare
    do i = 1, 4
      call solve_crossflow_layer(wind, s, status, message, exterior=exterior, &
          reflection=crossflow_reflection([0.0_dp], [0.1_dp*i]))
      if (status /= SHEATH_OK) then
        print *, exterior, i, trim(message)
        error stop 'constant reflection'
      end if
      call check_layer(s, crossflow_reflection([0.0_dp], [0.1_dp*i]), 'constant', 0.0_dp)
      if (s%edge_potential_v <= previous%edge_potential_v) error stop 'edge potential does not rise'
      if (s%reflected_flux_m2_s <= previous%reflected_flux_m2_s) error stop 'reflected flux does not grow'
      previous = s
    end do
    if (abs(s%edge_potential_v + merge(1.3789_dp, 1.2735_dp, k == 1)) > 2.e-4_dp) error stop 'edge potential at 40 percent'
    ! No steady layer when the wall returns more electrons than the ions leave room for.
    call solve_crossflow_layer(wind, s, status, message, exterior=exterior, &
        reflection=crossflow_reflection([0.0_dp], [0.8_dp]))
    if (status == SHEATH_OK .or. status == SHEATH_INVALID_ARGUMENT) error stop 'layer without enough absorbed electrons'

    call solve_crossflow_layer(wind, s, status, message, exterior=exterior, reflection=wall)
    if (status /= SHEATH_OK) then
      print *, exterior, trim(message)
      error stop 'tabulated reflection'
    end if
    call check_layer(s, wall, 'tabulated', 1.e-5_dp)
    if (abs(s%edge_potential_v + merge(2.0638_dp, 1.9046_dp, k == 1)) > 2.e-4_dp) error stop 'tabulated edge potential'

    ! A fraction that changes over the energies of the emitted electrons that fall back.
    slow = crossflow_reflection([0.0_dp, 2.0_dp, 5.0_dp, 30.0_dp], [0.7_dp, 0.4_dp, 0.3_dp, 0.2_dp])
    call solve_crossflow_layer(wind, s, status, message, exterior=exterior, reflection=slow)
    if (status /= SHEATH_OK) then
      print *, exterior, trim(message)
      error stop 'reflection of slow electrons'
    end if
    call check_layer(s, slow, 'slow electrons', 1.e-5_dp)
  end do

  ! The measured high-energy tail of the photoelectrons enters as a binned spectrum next to the reflection.
  block
    type(fixed_reservoir_input) :: tailed
    real(dp) :: edges(41), flux(40)
    tailed = wind
    edges = [(60.0_dp*(real(i, dp)/40)**2, i=0, 40)]
    ! 2.2 eV Maxwellian carrying 98 percent of the flux and a 15 eV one carrying the rest.
    flux = 0.98_dp*(exp(-edges(:40)/tph) - exp(-edges(2:)/tph)) + 0.02_dp*(exp(-edges(:40)/15) - exp(-edges(2:)/15))
    tailed%emission = binned_emission(edges, photo*flux/sum(flux))
    call solve_crossflow_layer(tailed, s, status, message, exterior='linear')
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'binned emission'
    end if
    call solve_crossflow_layer(tailed, s, status, message, exterior='linear', reflection=wall)
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'binned emission with reflection'
    end if
    call check_currents(s, wall, 'binned', 1.e-5_dp)
  end block

  ! Secondaries follow the absorbed electrons only.
  block
    type(inner_layer) :: half
    call solve_crossflow_layer(wind, s, status, message, exterior='linear', &
        secondaries=crossflow_secondaries(1.0_dp, 350.0_dp, 3.0_dp))
    if (status /= SHEATH_OK) error stop 'secondaries'
    call solve_crossflow_layer(wind, half, status, message, exterior='linear', &
        secondaries=crossflow_secondaries(1.0_dp, 350.0_dp, 3.0_dp), reflection=crossflow_reflection([0.0_dp], [0.3_dp]))
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'secondaries with reflection'
    end if
    if (.not. (half%secondary_flux_m2_s > 0 .and. half%secondary_flux_m2_s < 0.85_dp*s%secondary_flux_m2_s)) &
        error stop 'secondaries of reflected electrons'
  end block

  ! The outgoing half of the linear exterior carries the reflected wind, and its modes still add up to the edge.
  call solve_crossflow_sphere(wind, sphere, status, message, transverse_speed_mps=400.e3_dp*c, solar_cosine=c, &
      reflection=wall)
  if (status /= SHEATH_OK) then
    print *, trim(message)
    error stop 'sphere with reflection'
  end if
  if (abs(sum(sphere%mode_voltage_v) - sphere%layer%edge_potential_v) > 1.e-4_dp) error stop 'modes of the reflecting wall'
  block
    real(dp) :: b, a, v, expected, f, t
    integer :: j, checked
    b = sqrt(2*(sphere%layer%edge_potential_v - sphere%layer%minimum_potential_v)/te)
    a = (sphere%layer%wall_potential_v - sphere%layer%minimum_potential_v)/te
    ! Above b the outgoing distribution is the emission plus the reflected fraction of the incident one at
    ! the same speed, here interpolated between the incident nodes (linearly in the logarithm).
    checked = 0
    associate (u => sphere%layer%inward_speed_mps, fin => sphere%layer%inward_vdf_s_m4)
      do j = 1, size(sphere%outward_speed_mps)
        v = sphere%outward_speed_mps(j)
        if (v/v0 < 1.05_dp*b + 0.05_dp .or. v/v0 > 3) cycle
        i = count(u < v)
        t = (v - u(i))/(u(i + 1) - u(i))
        f = exp((1 - t)*log(fin(i)) + t*log(fin(i + 1)))
        expected = wall%at(te*(a + 0.5_dp*((v/v0)**2 - b*b)))*f + &
            (n/v0)*te*sphere%layer%escaping_flux_m2_s/(n*v0)/tph*exp(-0.5_dp*te*((v/v0)**2 - b*b)/tph)
        if (abs(sphere%outward_vdf_s_m4(j) - expected) > 1.e-2_dp*expected) error stop 'outgoing half'
        checked = checked + 1
      end do
    end associate
    if (checked < 20) error stop 'outgoing half not sampled'
  end block
  call solve_crossflow_sphere(wind, sphere, status, message, exterior='nonlinear', reflection=wall)
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'nonlinear sphere with reflection'

  ! A layer that moves over the surface: outward it catches up with the slowest electrons sent back, and towards the
  ! surface it takes them up faster than they struck it. The limit is the layer at rest.
  block
    real(dp), parameter :: climb(*) = [0.4_dp, 0.1_dp, -0.05_dp, -0.15_dp]
    type(crossflow_reflection) :: moving
    type(inner_layer) :: rest
    slow = crossflow_reflection([0.0_dp, 2.0_dp, 5.0_dp, 30.0_dp], [0.7_dp, 0.4_dp, 0.3_dp, 0.2_dp])
    do k = 1, 2
      call solve_crossflow_layer(wind, rest, status, message, exterior='linear', reflection=slow)
      if (status /= SHEATH_OK) error stop 'layer at rest'
      do i = 1, size(climb)
        moving = slow
        if (k == 2) moving = crossflow_reflection([0.0_dp], [0.3_dp])
        moving%approach_ev = 0.5_dp*te*climb(i)*abs(climb(i))
        call solve_crossflow_layer(wind, s, status, message, exterior='linear', reflection=moving)
        if (status /= SHEATH_OK) then
          print *, climb(i), trim(message)
          error stop 'moving layer'
        end if
        call check_moving(s, moving, climb(i))
      end do
    end do
    do i = 1, 2
      moving = slow
      moving%approach_ev = 0.5_dp*te*1.e-10_dp*(3 - 2*i)
      call solve_crossflow_layer(wind, s, status, message, exterior='linear', reflection=moving)
      if (status /= SHEATH_OK) error stop 'slow layer'
      if (abs(s%edge_potential_v - rest%edge_potential_v) > 1.e-3_dp) error stop 'limit of the layer at rest'
    end do
  end block

  ! A moving field-line contact over a reflecting surface: the edge rises, and the absorbed electrons still
  ! balance the ions and the escaping photoelectrons.
  block
    type(field_line_input) :: line
    type(field_line_contact) :: lit, back
    real(dp), parameter :: place(*) = [-0.9_dp, -0.45_dp, 0.5_dp, 0.6_dp, 0.95_dp]
    line = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp, 1.58822518786716e13_dp)
    call solve_field_line_contact(line, -0.5_dp, lit, status, message)
    if (status /= SHEATH_OK) error stop 'field-line contact'
    line%reflection = crossflow_reflection([0.0_dp], [0.2_dp])
    call solve_field_line_contact(line, -0.5_dp, back, status, message)
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'reflecting field-line contact'
    end if
    if (back%edge_v < lit%edge_v + 0.3_dp) error stop 'edge of the reflecting contact'
    if (back%electron_flux_m2_s >= lit%electron_flux_m2_s) error stop 'absorbed electrons of the reflecting contact'
    if (abs(back%electron_flux_m2_s - back%escaping_flux_m2_s - back%ion_flux_m2_s) > 1.e-5_dp*back%ion_flux_m2_s) &
        error stop 'wall current of the reflecting contact'
    ! Contacts that leave the surface fast, and that approach it with and without a valley.
    line%reflection = crossflow_reflection([0.0_dp], [0.3_dp])
    do i = 1, size(place)
      call solve_field_line_contact(line, place(i), back, status, message, transition='poisson', cone_angle_deg=45.0_dp, &
          side=-1)
      if (status /= SHEATH_OK) then
        print *, place(i), trim(message)
        error stop 'contact in an oblique field'
      end if
      if (abs(back%electron_flux_m2_s - back%escaping_flux_m2_s - back%ion_flux_m2_s) > 1.e-5_dp*back%ion_flux_m2_s) &
          error stop 'wall current in an oblique field'
    end do
    line%reflection = crossflow_reflection([0.0_dp], [2.0_dp])
    call solve_field_line_contact(line, -0.5_dp, back, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'invalid surface reflection'
  end block

  call solve_crossflow_layer(wind, s, status, message, reflection=crossflow_reflection([0.0_dp, 1.0_dp], [0.5_dp]))
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'table sizes'
  call solve_crossflow_layer(wind, s, status, message, reflection=crossflow_reflection([1.0_dp, 1.0_dp], [0.5_dp, 0.4_dp]))
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'repeated energy'
  call solve_crossflow_layer(wind, s, status, message, reflection=crossflow_reflection([1.0_dp], [1.5_dp]))
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'fraction above one'
  call solve_crossflow_layer(wind, s, status, message, reflection=crossflow_reflection([1.0_dp], [1.0_dp]))
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'fraction of one'
  call solve_crossflow_layer(wind, s, status, message, reflection=crossflow_reflection([-1.0_dp], [0.5_dp]))
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'negative energy'

contains

  !> Wall current alone: absorbed wind less the escaping emission equals the ion flux. The sums here run over
  !! the incident nodes, which do not resolve the entries of a table: loose is the allowance for that.
  subroutine check_currents(layer, law, label, loose)
    type(inner_layer), intent(in) :: layer
    type(crossflow_reflection), intent(in) :: law
    character(*), intent(in) :: label
    real(dp), intent(in) :: loose
    real(dp) :: a, b, u, w, f, r, inward, back
    integer :: j
    a = (layer%wall_potential_v - layer%minimum_potential_v)/te
    b = sqrt(2*(layer%edge_potential_v - layer%minimum_potential_v)/te)
    inward = 0
    back = 0
    do j = 1, size(layer%inward_speed_mps)
      u = layer%inward_speed_mps(j)/v0
      if (u <= b) cycle
      w = layer%speed_weights_mps(j)/v0
      f = layer%inward_vdf_s_m4(j)*v0/n
      r = law%at(te*(a + 0.5_dp*(u*u - b*b)))
      inward = inward + w*u*f
      back = back + r*w*u*f
    end do
    if (abs(back - layer%reflected_flux_m2_s/(n*v0)) > 1.e-9_dp + loose) then
      print *, label, back, layer%reflected_flux_m2_s/(n*v0)
      error stop 'reflected flux'
    end if
    if (abs(inward - back - layer%escaping_flux_m2_s/(n*v0) - d) > 1.e-7_dp + loose) then
      print *, label, inward, back, layer%escaping_flux_m2_s/(n*v0), d
      error stop 'wall current'
    end if
  end subroutine check_currents

  !> With the Maxwellian emission of wind, also neutrality and the pressure balance at the edge, and the density of the
  !! emission between the wall and the minimum.
  subroutine check_layer(layer, law, label, loose)
    type(inner_layer), intent(in) :: layer
    type(crossflow_reflection), intent(in) :: law
    character(*), intent(in) :: label
    real(dp), intent(in) :: loose
    real(dp) :: a, b, u, w, f, r, tau, flux, density, stress, passing, v, step, below, above
    integer, parameter :: steps = 4000
    integer :: i, j
    call check_currents(layer, law, label, loose)
    a = (layer%wall_potential_v - layer%minimum_potential_v)/te
    b = sqrt(2*(layer%edge_potential_v - layer%minimum_potential_v)/te)
    tau = tph/te
    flux = layer%escaping_flux_m2_s/(n*v0)
    ! Emitted zeroth and second moments at the edge, integrated analytically.
    density = flux*sqrt(pi/(2*tau))*erfc_scaled(b/sqrt(2*tau))
    stress = tau*density + b*flux
    do j = 1, size(layer%inward_speed_mps)
      u = layer%inward_speed_mps(j)/v0
      w = layer%speed_weights_mps(j)/v0
      f = layer%inward_vdf_s_m4(j)*v0/n
      passing = merge(1.0_dp, 0.0_dp, u > b)
      r = 0
      if (u > b) r = law%at(te*(a + 0.5_dp*(u*u - b*b)))
      density = density + (2 - passing + r)*w*f
      stress = stress + (2 - passing + r)*w*u*u*f
    end do
    if (abs(density - 1) > 1.e-7_dp + loose) then
      print *, label, density
      error stop 'edge neutrality'
    end if
    ! Edge potential over Te is the electron normal stress less that of the wind, 1 + d^2.
    if (abs(stress - (1 + d*d) - layer%edge_potential_v/te) > 1.e-7_dp + loose) then
      print *, label, stress - (1 + d*d), layer%edge_potential_v/te
      error stop 'edge pressure'
    end if
    if (layer%branch == 'A') then
      if (abs(layer%electron_density_m3(size(layer%z_m))/n - 1) > 1.e-2_dp) error stop 'profile at the edge'
    end if
    ! Emission from the wall to the minimum: what escapes passes a point once, what turns before the minimum twice, and
    ! again with every return from the wall. The fraction that returns is that of the energy at the wall.
    do i = 1, minloc(layer%potential_v, dim=1), 8
      below = (layer%wall_potential_v - layer%potential_v(i))/te
      above = max(0.0_dp, a - below)
      density = sqrt(0.5_dp*pi*tau)*erfc(sqrt(above/tau))
      step = sqrt(2*above)/steps
      do j = 1, steps
        v = step*(j - 0.5_dp)
        density = density + step*2*exp(-0.5_dp*v*v/tau)/(1 - law%at(te*(below + 0.5_dp*v*v)))
      end do
      density = density*flux/tau*exp(above/tau)
      if (abs(layer%emitted_electron_density_m3(i)/(n*density) - 1) > 1.e-4_dp + loose) then
        print *, label, i, layer%emitted_electron_density_m3(i)/n, density
        error stop 'emission above the wall'
      end if
    end do
  end subroutine check_layer

  !> A layer that moves outward over the surface at the speed climb: each speed p at the wall is followed back through
  !! the returns from there, in which the electron struck at p + 2 climb, to the edge or to its emission.
  subroutine check_moving(layer, law, climb)
    type(inner_layer), intent(in) :: layer
    type(crossflow_reflection), intent(in) :: law
    real(dp), intent(in) :: climb
    integer, parameter :: steps = 40000
    real(dp) :: a, b, tau, height, p, speed, share, g, v, h, density, flux, stress, wall, released, u, w, f
    integer :: i, j
    a = (layer%wall_potential_v - layer%minimum_potential_v)/te
    b = sqrt(2*(layer%edge_potential_v - layer%minimum_potential_v)/te)
    tau = tph/te
    height = layer%escaping_flux_m2_s/(n*v0)*exp(a/tau)/tau
    density = 0
    flux = 0
    stress = 0
    wall = 0
    released = 0
    h = 9.0_dp/steps
    do i = 1, steps
      p = h*(i - 0.5_dp)
      speed = p
      share = 1
      g = 0
      do
        g = g + share*height*exp(-0.5_dp*speed**2/tau)
        share = share*law%at(0.5_dp*te*(speed + climb)**2)
        speed = speed + 2*climb
        if (speed <= 0 .or. share < 1.e-12_dp) exit
        if (speed**2 <= 2*a) cycle
        g = g + share*arriving(layer, sqrt(b*b + speed**2 - 2*a))
        exit
      end do
      if (p**2 > 2*a) then
        v = sqrt(b*b + p*p - 2*a)
        density = density + h*g*p/v
        flux = flux + h*g*p
        stress = stress + h*g*p*v
        wall = wall + h*g
        released = released + h*p*height*exp(-0.5_dp*p**2/tau)
      else
        wall = wall + 2*h*g
      end if
    end do
    if (abs((flux - released) - layer%reflected_flux_m2_s/(n*v0)) > 1.e-3_dp*flux) error stop 'flux sent back'
    do j = 1, size(layer%inward_speed_mps)
      u = layer%inward_speed_mps(j)/v0
      w = layer%speed_weights_mps(j)/v0
      f = layer%inward_vdf_s_m4(j)*v0/n
      density = density + merge(1, 2, u > b)*w*f
      stress = stress + merge(1, 2, u > b)*w*u*u*f
      if (.not. u > b) cycle
      flux = flux - w*u*f
      wall = wall + w*u*f/sqrt(2*a + u*u - b*b)
    end do
    print '(a,f6.2,1x,a,2f9.4,4es10.2)', ' moving', climb, layer%branch, layer%edge_potential_v, layer%wall_potential_v, &
        density - 1, flux + d, stress - (1 + d*d) - layer%edge_potential_v/te, wall*n/layer%electron_density_m3(1) - 1
    if (abs(density - 1) > 1.e-3_dp) error stop 'neutrality of the moving layer'
    if (abs(flux + d) > 1.e-3_dp*d) error stop 'wall current of the moving layer'
    if (abs(stress - (1 + d*d) - layer%edge_potential_v/te) > 1.e-3_dp) error stop 'pressure of the moving layer'
    if (abs(wall*n/layer%electron_density_m3(1) - 1) > 3.e-3_dp) error stop 'density at the wall of the moving layer'
  end subroutine check_moving

  !> Incident distribution at the speed u, by its logarithm between the nodes.
  real(dp) function arriving(layer, u) result(f)
    type(inner_layer), intent(in) :: layer
    real(dp), intent(in) :: u
    real(dp) :: t
    integer :: i, last
    last = size(layer%inward_speed_mps)
    f = 0
    if (u*v0 >= layer%inward_speed_mps(last)) return
    i = max(1, count(layer%inward_speed_mps <= u*v0))
    associate (x => layer%inward_speed_mps(i:i + 1), y => layer%inward_vdf_s_m4(i:i + 1)*v0/n)
      if (.not. minval(y) > 0) return
      t = (u*v0 - x(1))/(x(2) - x(1))
      f = exp((1 - t)*log(y(1)) + t*log(y(2)))
    end associate
  end function arriving
end program test_wall_reflection
