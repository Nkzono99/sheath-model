! SPDX-License-Identifier: MIT
!> Moments of the electrons above a layer from their orbits in a given potential, one electron at a time.
module layer_orbits
  use sheath_model, only: dp
  use sheath_model_valley, only: valley_model
  implicit none
  private
  public :: orbits
  real(dp), parameter :: pi = acos(-1.0_dp)

contains

  !> Density, inward flux and stress at the height over time height. tph is the temperature of the photoelectrons in that
  !! of the electrons. An orbit is integrated backwards in small steps until it reaches the edge or the wind. What came
  !! to the edge before depends on the speed there alone: a table holds where these orbits come from.
  !! leaving, on request, is the distribution at the edge speeds q above b of all the electrons that the wall sends up,
  !! before the mirror turns some of them.
  subroutine orbits(m, ratio, phi, xi, a, b, back, climb, emission, tph, height, n, flux, stress, q, leaving)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: ratio(:), phi(:), xi(:), a, b, back, climb, emission, tph, height
    real(dp), intent(out) :: n, flux, stress
    real(dp), intent(in), optional :: q(:)
    real(dp), intent(out), optional :: leaving(:)
    integer, parameter :: panels = 2500, energies = 100, order = 3, entries = 12000
    real(dp), parameter :: node(order) = 0.5_dp + [-0.5_dp, 0.0_dp, 0.5_dp]*sqrt(0.6_dp), &
        weight(order) = [5.0_dp, 8.0_dp, 5.0_dp]/18
    real(dp) :: lo, hi, y, w, value, across, wide, edge, far, before(0:entries), wind(0:entries)
    integer :: i, j, k, side, line
    !$omp parallel do schedule(dynamic, 64)
    do i = 0, entries
      call trace(0.0_dp, max(1.e-5_dp, 9*(real(i, dp)/entries)**1.5_dp), before(i), wind(i))
    end do
    !$omp end parallel do
    n = 0
    flux = 0
    stress = 0
    do side = 1, 2
      !$omp parallel do schedule(dynamic, 16) reduction(+:n, flux, stress) &
      !$omp private(lo, hi, j, y, w, value, across, wide, edge, far, i, line)
      do k = 1, panels
        lo = 7*(real(k - 1, dp)/panels)**1.5_dp
        hi = 7*(real(k, dp)/panels)**1.5_dp
        do j = 1, order
          ! y = u + xi, towards the surface where positive.
          y = merge(1, -1, side == 1)*(lo + (hi - lo)*node(j))
          call trace(height, y - height, edge, far)
          value = 0
          do i = 1, energies
            across = 14*((i - 0.5_dp)/energies)**2
            wide = 14*(2*i - 1)/real(energies, dp)**2/size(ratio)
            do line = 1, size(ratio)
              value = value + wide*electrons(edge, far, across, ratio(line))
            end do
          end do
          w = (hi - lo)*weight(j)*value
          n = n + w
          flux = flux + w*(y - height)
          stress = stress + w*(y - height)**2
        end do
      end do
    end do
    if (.not. present(q)) return
    do i = 1, size(q)
      leaving(i) = sent_up(sqrt(2*a + q(i)**2 - b*b))
    end do

  contains

    !> The electrons that leave the wall with the speed p: emitted, or returned after they had struck it with the speed
    !! p + 2*climb. That one had come from the edge, or had left the wall before and turned in the layer.
    real(dp) function sent_up(p) result(f)
      real(dp), intent(in) :: p
      real(dp) :: speed, share, across, wide, before_it, far
      integer :: i, line
      f = 0
      share = 1
      speed = p
      do
        f = f + share*emission/tph*exp(-0.5_dp*speed**2/tph)
        share = back*share
        speed = speed + 2*climb
        if (speed <= 0 .or. share < 1.e-9_dp) return
        if (speed**2 > 2*a) exit
      end do
      call trace(0.0_dp, sqrt(speed**2 - 2*a + b*b), before_it, far)
      do i = 1, energies
        across = 14*((i - 0.5_dp)/energies)**2
        wide = 14*(2*i - 1)/real(energies, dp)**2/size(ratio)
        do line = 1, size(ratio)
          f = f + share*wide*electrons(before_it, far, across, ratio(line))
        end do
      end do
    end function sent_up

    !> Backwards in time from the height x0 with the speed u0 towards the surface, d xi/ds = u + xi and du/ds = dphi/dxi:
    !! the speed at the edge, or that in the wind. The other one is negative.
    subroutine trace(x0, u0, edge, far)
      real(dp), intent(in) :: x0, u0
      real(dp), intent(out) :: edge, far
      real(dp), parameter :: step = 4.e-3_dp
      real(dp) :: x, u, t, k1(2), k2(2)
      integer :: round
      edge = -1
      far = -huge(1.0_dp)
      x = x0
      u = u0
      if (x <= 0 .and. u < 0) edge = -u
      if (edge > 0) return
      do round = 1, 200000
        if (x >= xi(size(xi)) .and. u + x > 0) then
          far = u
          return
        end if
        t = min(step, 0.02_dp*max(abs(u + x), 1.e-3_dp)/(abs(pull(x, xi, phi)) + 1.e-3_dp))
        k1 = [u + x, pull(x, xi, phi)]
        k2 = [u + 0.5_dp*t*k1(2) + x + 0.5_dp*t*k1(1), pull(max(x + 0.5_dp*t*k1(1), 0.0_dp), xi, phi)]
        if (x + t*k2(1) < 0) then
          edge = abs(u + x/(-t*k2(1))*t*k2(2))
          return
        end if
        x = x + t*k2(1)
        u = u + t*k2(2)
      end do
    end subroutine trace

    !> Distribution at the edge speed edge, or far in the wind, of the electrons with the energy across along a line of
    !! this ratio. At the edge a slow one is turned by the barrier or the mirror. The others struck the wall.
    real(dp) function electrons(edge, far, across, ratio) result(f)
      real(dp), intent(in) :: edge, far, across, ratio
      real(dp) :: speed, wind_speed, share, along, wall
      integer :: visits
      f = 0
      share = 1
      speed = edge
      wind_speed = far
      do visits = 1, 400
        if (speed < 0) then
          if (wind_speed > -100) f = f + share*exp(-0.5_dp*(wind_speed - m%drift)**2 - across)/sqrt(2*pi)
          return
        end if
        along = 0.5_dp*(speed**2 - b*b) - (ratio - 1)*across
        if (along > 0) then
          wall = sqrt(2*(a + along))
          do
            f = f + share*emission/tph**2*exp(-(0.5_dp*wall**2 + ratio*across)/tph)
            share = back*share
            ! The surface returns it with the speed it had relative to the surface.
            wall = wall + 2*climb
            if (wall <= 0 .or. share < 1.e-9_dp) return
            along = 0.5_dp*wall**2 - a
            if (along > 0) exit
          end do
          speed = sqrt(b*b + 2*(along + (ratio - 1)*across))
        end if
        call look_up(speed, wind_speed)
      end do
    end function electrons

    !> From the speed towards the surface at the edge to the one with which the electron had left it, or that in the wind.
    subroutine look_up(speed, wind_speed)
      real(dp), intent(inout) :: speed
      real(dp), intent(out) :: wind_speed
      real(dp) :: t, found
      integer :: i
      t = min(entries*(speed/9)**(2.0_dp/3), entries - 1.e-6_dp)
      i = int(t)
      t = t - i
      if ((before(i) < 0) .neqv. (before(i + 1) < 0)) t = nint(t)
      found = (1 - t)*before(i) + t*before(i + 1)
      wind_speed = -huge(1.0_dp)
      if (.not. found > 0) wind_speed = (1 - t)*wind(i) + t*wind(i + 1)
      speed = merge(found, -1.0_dp, found > 0)
    end subroutine look_up
  end subroutine orbits

  pure real(dp) function pull(x, xi, phi)
    real(dp), intent(in) :: x, xi(:), phi(:)
    integer :: i
    pull = 0
    if (x >= xi(size(xi))) return
    i = max(1, count(xi <= x))
    pull = (phi(i + 1) - phi(i))/(xi(i + 1) - xi(i))
  end function pull
end module layer_orbits

!> Layers solved together with their exterior against orbits integrated step by step, with the perpendicular energy of
!! every electron: below field lines that narrow towards the surface, over a wall that sends some electrons back, at rest
!! or moving under the layer, and under an exterior with a step.
program test_layer_orbits
  use sheath_model
  use sheath_model_valley, only: valley_model, fit_valley, set_reflection
  use sheath_model_joint_layer, only: joint_state, joint_solve, joint_potential, joint_knots
  use layer_orbits, only: orbits
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp
  real(dp), parameter :: narrow(2) = [1.0_dp, 3.0_dp], parallel(1) = [1.0_dp]

  ! Speed of the wind [km/s], electron temperature [eV], photoelectron current [uA/m2] and temperature [eV], share that
  ! the wall sends back, and the speed of the layer away from the surface [v0].
  call contact(narrow, 283.0_dp, 12.0_dp, 3.0_dp, 2.2_dp, 0.1_dp, 0.0_dp, 'A', .false.)
  call contact(narrow, 283.0_dp, 5.0_dp, 6.0_dp, 2.2_dp, 0.0_dp, 0.0_dp, 'B', .false.)
  call contact(narrow, 283.0_dp, 12.0_dp, 3.0_dp, 2.2_dp, 0.3_dp, 0.3_dp, 'A', .false.)
  call contact(narrow, 283.0_dp, 5.0_dp, 5.0_dp, 2.2_dp, 0.1_dp, -0.15_dp, 'B', .false.)
  call contact(parallel, 283.0_dp, 12.0_dp, 3.0_dp, 2.2_dp, 0.2_dp, -0.15_dp, 'A', .false.)
  ! Cold photoelectrons leave as a dense beam, and no smooth exterior is neutral at the speeds just below it. The search
  ! needs the step here for winds of 64 to 76 km/s.
  call contact(parallel, 70.0_dp, 12.0_dp, 2.0_dp, 1.5_dp, 0.0_dp, 0.0_dp, 'A', .true.)

contains

  !> The layer and its exterior in a wind along the field. The photoelectrons are Maxwellian in the frame of the layer.
  subroutine contact(ratio, speed, temperature, photo, photo_ev, back, climb, branch, stepped)
    real(dp), intent(in) :: ratio(:), speed, temperature, photo, photo_ev, back, climb
    character(1), intent(in) :: branch
    logical, intent(in) :: stepped
    type(fixed_reservoir_input) :: wind
    type(valley_model) :: m
    type(inner_layer) :: start, layer
    type(joint_state) :: e
    integer(i32) :: status
    character(256) :: message
    real(dp) :: unit, passing, n, flux, stress, emission, leaving(5)
    real(dp), allocatable :: phi(:), xi(:)
    integer :: k, at(5)
    wind%ion_density_m3 = 7.5e6_dp
    wind%ion_entry_speed_mps = speed*1.e3_dp
    wind%ion_temperature_ev = 10
    wind%electrons = [maxwellian_electrons(wind%ion_density_m3, temperature, wind%ion_entry_speed_mps)]
    emission = photo*1.e-6_dp/qe
    wind%emission = maxwellian_emission(1.0_dp, photo_ev)
    wind%emission = wind%emission%with_outward_flux(emission, wind%electron_mass_kg)
    call fit_valley(wind, .true., m, start, status, message)
    if (status /= SHEATH_OK) error stop 'start'
    m%linear_exterior = .false.
    if (back > 0) call set_reflection(m, crossflow_reflection([0.0_dp], [back], 0.5_dp*temperature*climb*abs(climb)))
    if (any(ratio > 1)) m%mirror%ratio = ratio
    m%mirror%temperature_ev = photo_ev
    call joint_solve(m, start, e, layer, status, message)
    if (status /= SHEATH_OK) then
      print *, trim(message)
      error stop 'layer'
    end if
    print '(1x,a,l2,3f9.3,3es10.2)', layer%branch, e%stepped, layer%edge_potential_v, layer%wall_potential_v, &
        layer%minimum_potential_v, e%density_error, e%pressure_error, e%current_error
    if (layer%branch /= branch .or. (e%stepped .neqv. stepped)) error stop 'shape'
    unit = m%n0*m%v0
    passing = sum(layer%inward_speed_mps*layer%speed_weights_mps*layer%inward_vdf_s_m4, &
        mask=layer%inward_speed_mps > e%b*m%v0)/unit
    if (abs(passing - (layer%reflected_flux_m2_s + layer%escaping_flux_m2_s)/unit - m%drift) > 1.e-4_dp) &
        error stop 'wall current'
    phi = joint_potential(e)
    xi = joint_knots(e)
    at = [(minloc(abs(e%q - e%b - 0.4_dp*k), dim=1), k=1, 5)]
    do k = 1, 13, 6
      call orbits(m, ratio, phi, xi, e%a, e%b, back, climb, emission/unit, photo_ev/m%temp, xi(k), n, flux, stress, &
          e%q(at), leaving)
      print '(a,f7.3,3es10.2)', '   orbits', xi(k), n - 1, flux - m%drift, phi(k) - (stress - m%far_stress)
      ! The orbits have the residuals of the solution, and errors of their own where a population begins between two
      ! speeds. A density off by up to d changes the flux at the height xi by 2 xi d at most (continuity).
      if (abs(n - 1) > e%density_error + 1.e-3_dp .or. abs(flux - m%drift) > 2*xi(k)*e%density_error + 1.e-3_dp .or. &
          abs(phi(k) - (stress - m%far_stress)) > e%pressure_error + 1.e-3_dp) error stop 'moments of the orbits'
    end do
    ! The field vanishes at the minimum with these electrons below the mirror.
    print '(a,5f9.5,es10.2)', '   sent up', leaving, maxval(abs(e%foot(at) - leaving))
    if (any(abs(e%foot(at) - leaving) > 1.e-4_dp)) error stop 'electrons that the wall sends up'
  end subroutine contact
end program test_layer_orbits
