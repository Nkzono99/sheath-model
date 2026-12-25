! SPDX-License-Identifier: MIT
!> Field lines that narrow towards the surface: the shares of the wind and of the emission that pass, and the
!! combinations that a contact refuses. The layers below them are in test_layer_orbits.
program test_mirror
  use sheath_model
  implicit none
  real(dp), parameter :: ratio(4) = [1.0_dp, 1.2_dp, 1.6_dp, 3.0_dp]
  type(magnetic_mirror) :: mirror

  call shares()
  call options()

contains

  subroutine shares()
    real(dp) :: held, sent, slope, above, energy, reach, direct
    integer :: i, k
    mirror%ratio = ratio
    ! A surface at the potential of the edge that emits the wind itself completes the Maxwellian at every energy.
    mirror%temperature_ev = 12
    do i = 1, 5
      energy = 0.03_dp*7.0_dp**(i - 1)
      call mirror%held(energy, 12.0_dp, held, slope)
      call mirror%released(energy, energy, sent, slope)
      if (abs(held + sent - 1) > 1.e-13_dp) error stop 'the Maxwellian is not completed'
    end do
    ! Against the integral over the perpendicular energy, for a layer that moves over the surface, at energies where
    ! there still is emission.
    do k = 1, 2
      mirror%temperature_ev = merge(2.2_dp, 0.75_dp, k == 1)
      mirror%kappa = merge(0.0_dp, 3.3_dp, k == 1)
      do i = 1, 4
        mirror%approach_ev = 0.4_dp*(i - 1)
        reach = 0.05_dp*4.0_dp**(i - 1)
        energy = reach + 6
        call mirror%released(reach, energy, sent, slope)
        direct = integral(reach, energy)
        print '(a,2f8.3,3f12.8)', ' released', reach, energy, sent, direct
        if (abs(sent - direct) > 5.e-3_dp*direct) error stop 'released share'
        call mirror%released(reach*1.0001_dp, energy, above, held)
        if (abs((above - sent)/(1.e-4_dp*reach) - slope) > 0.02_dp*slope) error stop 'slope of the released share'
      end do
    end do
    mirror%raised = 0
    call mirror%held(1.0_dp, 12.0_dp, held, slope)
    call mirror%released(1.0_dp, 7.0_dp, sent, slope)
    if (held /= 0 .or. sent /= 1) error stop 'no line has its ratio yet'
  end subroutine shares

  !> Share of the emission with x = (ratio - 1) times the perpendicular energy above below reach.
  real(dp) function integral(reach, energy) result(total)
    real(dp), intent(in) :: reach, energy
    integer, parameter :: n = 200000
    real(dp) :: across, most, start, along
    integer :: i, j
    total = 0
    start = (sqrt(energy) + sqrt(mirror%approach_ev))**2
    do j = 1, size(ratio)
      if (ratio(j) == 1) then
        total = total + 1
        cycle
      end if
      most = reach/(ratio(j) - 1)
      do i = 1, n
        across = most*((i - 0.5_dp)/n)**2
        along = (sqrt(energy - (ratio(j) - 1)*across) + sqrt(mirror%approach_ev))**2
        total = total + most*(2*i - 1)/real(n, dp)**2*density(along + ratio(j)*across - start, start)
      end do
    end do
    total = total/size(ratio)
  end function integral

  real(dp) function density(excess, start)
    real(dp), intent(in) :: excess, start
    associate (t => mirror%temperature_ev, k => mirror%kappa)
      if (k > 0) then
        density = k/(k*t + start)*((k*t + start + excess)/(k*t + start))**(-k - 1)
      else
        density = exp(-excess/t)/t
      end if
    end associate
  end function density

  !> Combinations that a contact refuses.
  subroutine options()
    type(field_line_input) :: input
    type(field_line_contact) :: point
    integer(i32) :: status
    character(256) :: message
    input = field_line_input(1.7374e6_dp, 5.e6_dp, 10.0_dp, 400.e3_dp, 5.e13_dp)
    input%mirror%ratio = [1.5_dp]
    call solve_field_line_contact(input, -0.5_dp, point, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'mirror below the linear exterior'
    input%exterior = 'nonlinear'
    input%mirror%ratio = [0.5_dp]
    call solve_field_line_contact(input, -0.5_dp, point, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'ratio below one'
    input%mirror%ratio = [1.5_dp]
    input%reflection = crossflow_reflection([1.0_dp, 10.0_dp], [0.1_dp, 0.2_dp])
    call solve_field_line_contact(input, -0.5_dp, point, status, message)
    if (status /= SHEATH_INVALID_ARGUMENT) error stop 'reflection that depends on the energy'
  end subroutine options
end program test_mirror
