! SPDX-License-Identifier: MIT
!> Layers solved together with their exterior against orbits integrated step by step, with the perpendicular energy of
!! every electron: below field lines that narrow towards the surface, over a wall that sends some electrons back, and
!! under an exterior with a step.
program test_layer_orbits
  use sheath_model
  use sheath_model_valley, only: valley_model, fit_valley
  use sheath_model_joint_layer, only: joint_state, joint_solve, joint_potential, joint_knots
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, pi = acos(-1.0_dp)
  real(dp), parameter :: narrow(2) = [1.0_dp, 3.0_dp], parallel(1) = [1.0_dp]

  ! Speed of the wind [km/s], electron temperature [eV], photoelectron current [uA/m2] and temperature [eV], share that
  ! the wall sends back.
  call contact(narrow, 283.0_dp, 12.0_dp, 3.0_dp, 2.2_dp, 0.1_dp, 'A', .false.)
  call contact(narrow, 283.0_dp, 5.0_dp, 6.0_dp, 2.2_dp, 0.0_dp, 'B', .false.)
  ! Cold photoelectrons leave as a dense beam, and no smooth exterior is neutral at the speeds just below it. The search
  ! needs the step here for winds of 64 to 76 km/s.
  call contact(parallel, 70.0_dp, 12.0_dp, 2.0_dp, 1.5_dp, 0.0_dp, 'A', .true.)

contains

  !> The layer and its exterior in a wind along the field.
  subroutine contact(ratio, speed, temperature, photo, photo_ev, back, branch, stepped)
    real(dp), intent(in) :: ratio(:), speed, temperature, photo, photo_ev, back
    character(1), intent(in) :: branch
    logical, intent(in) :: stepped
    type(fixed_reservoir_input) :: wind
    type(valley_model) :: m
    type(inner_layer) :: start, layer
    type(joint_state) :: e
    integer(i32) :: status
    character(256) :: message
    real(dp) :: unit, passing, n, flux, stress, emission
    real(dp), allocatable :: phi(:), xi(:)
    integer :: k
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
    if (back > 0) m%reflection = crossflow_reflection([0.0_dp], [back])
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
    do k = 1, 13, 6
      call orbits(m, ratio, phi, xi, e%a, e%b, back, emission/unit, photo_ev/m%temp, xi(k), n, flux, stress)
      print '(a,f7.3,3es10.2)', '   orbits', xi(k), n - 1, flux - m%drift, phi(k) - (stress - m%far_stress)
      ! The orbits have the residuals of the solution, and errors of their own where a population begins between two
      ! speeds. A density off by up to d changes the flux at the height xi by 2 xi d at most (continuity).
      if (abs(n - 1) > e%density_error + 1.e-3_dp .or. abs(flux - m%drift) > 2*xi(k)*e%density_error + 1.e-3_dp .or. &
          abs(phi(k) - (stress - m%far_stress)) > e%pressure_error + 1.e-3_dp) error stop 'moments of the orbits'
    end do
  end subroutine contact

  !> Density, inward flux and stress at the height over time height. tph is the temperature of the photoelectrons in that
  !! of the electrons. An orbit is integrated backwards in small steps, d xi/ds = u + xi and du/ds = dphi/dxi. At the edge
  !! each line and each perpendicular energy decides by itself.
  subroutine orbits(m, ratio, phi, xi, a, b, back, emission, tph, height, n, flux, stress)
    type(valley_model), intent(in) :: m
    real(dp), intent(in) :: ratio(:), phi(:), xi(:), a, b, back, emission, tph, height
    real(dp), intent(out) :: n, flux, stress
    integer, parameter :: panels = 7680, energies = 200, order = 3
    real(dp), parameter :: node(order) = 0.5_dp + [-0.5_dp, 0.0_dp, 0.5_dp]*sqrt(0.6_dp), &
        weight(order) = [5.0_dp, 8.0_dp, 5.0_dp]/18
    real(dp), parameter :: step = 4.e-3_dp
    real(dp), dimension(energies) :: across, wide, share, f
    real(dp) :: t, x, u, k1(2), k2(2), wall, speed, lo, hi, y, total, value, w
    real(dp) :: seen(400)
    integer :: i, j, k, side, visits, line, round
    wall = a - 0.5_dp*b*b
    across = [(14*((i - 0.5_dp)/energies)**2, i=1, energies)]
    wide = [(14*(2*i - 1)/real(energies, dp)**2, i=1, energies)]
    n = 0
    flux = 0
    stress = 0
    do side = 1, 2
      !$omp parallel do schedule(dynamic, 16) reduction(+:n, flux, stress) &
      !$omp private(lo, hi, j, y, x, u, speed, visits, seen, round, t, k1, k2, value, line, share, f, i, total, w)
      do k = 1, panels
        lo = 7*(real(k - 1, dp)/panels)**1.5_dp
        hi = 7*(real(k, dp)/panels)**1.5_dp
        do j = 1, order
          ! y = u + xi, towards the surface where positive.
          y = merge(1, -1, side == 1)*(lo + (hi - lo)*node(j))
          x = height
          u = y - height
          speed = u
          visits = 0
          if (x <= 0 .and. u < 0) call arrive(visits, seen, u, b)
          do round = 1, 200000
            if (x >= xi(size(xi)) .and. u + x > 0) exit
            t = min(step, 0.02_dp*max(abs(u + x), 1.e-3_dp)/(abs(pull(x, xi, phi)) + 1.e-3_dp))
            k1 = [u + x, pull(x, xi, phi)]
            k2 = [u + 0.5_dp*t*k1(2) + x + 0.5_dp*t*k1(1), pull(max(x + 0.5_dp*t*k1(1), 0.0_dp), xi, phi)]
            if (x + t*k2(1) < 0) then
              u = u + x/(-t*k2(1))*t*k2(2)
              x = 0
              call arrive(visits, seen, u, b)
            else
              x = x + t*k2(1)
              u = u + t*k2(2)
            end if
          end do
          value = 0
          do line = 1, size(ratio)
            share = 1
            f = 0
            do i = 1, visits
              total = 0.5_dp*seen(i)**2
              where (total - (ratio(line) - 1)*across > 0.5_dp*b*b)
                f = f + share*emission/tph**2*exp(-(total + wall + across)/tph)
                share = back*share
              end where
            end do
            f = f + share*exp(-0.5_dp*(u - m%drift)**2 - across)/sqrt(2*pi)
            value = value + sum(f*wide)/size(ratio)
          end do
          w = (hi - lo)*weight(j)*value
          n = n + w
          flux = flux + w*speed
          stress = stress + w*speed**2
        end do
      end do
    end do
  end subroutine orbits

  subroutine arrive(visits, seen, u, b)
    integer, intent(inout) :: visits
    real(dp), intent(inout) :: seen(:), u
    real(dp), intent(in) :: b
    u = abs(u)
    ! The barrier of a valley turns every electron slower than b.
    if (u < b) return
    visits = visits + 1
    if (visits > size(seen)) error stop 'an orbit returns too often'
    seen(visits) = u
  end subroutine arrive

  pure real(dp) function pull(x, xi, phi)
    real(dp), intent(in) :: x, xi(:), phi(:)
    integer :: i
    pull = 0
    if (x >= xi(size(xi))) return
    i = max(1, count(xi <= x))
    pull = (phi(i + 1) - phi(i))/(xi(i + 1) - xi(i))
  end function pull
end program test_layer_orbits
