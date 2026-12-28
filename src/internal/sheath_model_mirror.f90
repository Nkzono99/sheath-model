! SPDX-License-Identifier: MIT
!> Field lines that narrow between the plasma above and the layer at the surface, as over a magnetised crust.
!!
!! An electron keeps its magnetic moment and, in the frame of the layer, its energy; the potential along the mirror is
!! neglected. Let E and P be its energies along and across the field above the mirror and R the field at the surface
!! over that above. It passes the mirror and the barrier of the layer where x = (R - 1) P is below its reach, E less
!! the barrier. Of the wind, with the mean perpendicular energy T, the share exp(-reach/((R - 1) T)) is mirrored.
!! An emitted electron with this x left the surface with the energy (sqrt(W - x) + sqrt(A))**2 + x R/(R - 1), where W
!! is E above the potential of the wall and A the energy at which the layer overtakes an electron at rest on it.
module sheath_model_mirror
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp
  implicit none
  private
  public :: magnetic_mirror

  !> ratio holds R of the field lines, which have equal shares of the area above the mirror and the potential in
  !! common. The other components are set for each contact: the emission is Maxwellian, or with kappa > 0 falls as
  !! (1 + energy/(kappa temperature_ev))**(-kappa - 1), and approach_ev is A. raised is the fraction of the lines that
  !! have their ratio already while a solution is followed from the layer without a mirror.
  type :: magnetic_mirror
    real(dp), allocatable :: ratio(:)
    real(dp) :: temperature_ev = 1.0_dp, kappa = 0.0_dp, approach_ev = 0.0_dp, raised = 1.0_dp
  contains
    procedure :: valid
    procedure :: active
    procedure :: held
    procedure :: band
    procedure :: released
  end type magnetic_mirror

contains

  pure logical function valid(self)
    class(magnetic_mirror), intent(in) :: self
    valid = .true.
    if (.not. allocated(self%ratio)) return
    valid = size(self%ratio) > 0 .and. all(ieee_is_finite(self%ratio))
    if (valid) valid = all(self%ratio >= 1)
  end function valid

  pure logical function active(self)
    class(magnetic_mirror), intent(in) :: self
    active = .false.
    if (allocated(self%ratio)) active = any(self%ratio > 1)
  end function active

  !> Share of the electrons with the mean perpendicular energy temp that is mirrored at this reach > 0, and its
  !! derivative with respect to the reach. Energies in eV.
  pure subroutine held(self, reach, temp, share, slope)
    class(magnetic_mirror), intent(in) :: self
    real(dp), intent(in) :: reach, temp
    real(dp), intent(out) :: share, slope
    real(dp) :: scale, term
    integer :: i
    share = 0
    slope = 0
    do i = 1, size(self%ratio)
      scale = (self%ratio(i) - 1)*temp
      if (.not. scale > 0) cycle
      term = exp(-reach/scale)
      share = share + term
      slope = slope - term/scale
    end do
    share = self%raised*share/size(self%ratio)
    slope = self%raised*slope/size(self%ratio)
  end subroutine held

  !> Share of the same electrons with low < x < high, where low = 0 includes those on lines of ratio one, and their mean
  !! x. dshare and dmean are the derivatives with respect to low and high. Energies in eV.
  pure subroutine band(self, low, high, temp, share, mean, dshare, dmean)
    class(magnetic_mirror), intent(in) :: self
    real(dp), intent(in) :: low, high, temp
    real(dp), intent(out) :: share, mean, dshare(2), dmean(2)
    real(dp) :: scale, above, density
    integer :: i
    call self%held(high, temp, above, density)
    share = 1 - above
    dshare = [0.0_dp, -density]
    if (low > 0) then
      call self%held(low, temp, above, density)
      share = share - (1 - above)
      dshare(1) = density
    end if
    mean = low
    dmean = 0
    if (high > 1.e100_dp .or. .not. share > 0) return
    mean = 0
    do i = 1, size(self%ratio)
      scale = (self%ratio(i) - 1)*temp
      if (.not. scale > 0) cycle
      mean = mean + (low + scale)*exp(-low/scale) - (high + scale)*exp(-high/scale)
    end do
    ! The difference of nearly equal numbers has to stay within a narrow band.
    mean = min(max(self%raised*mean/size(self%ratio)/share, low), high)
    dmean = [-dshare(1)*(mean - low), dshare(2)*(high - mean)]/share
  end subroutine band

  !> Of the electrons that a surface under a uniform field would send up with the energy W = energy, the share
  !! that comes through the mirror with x below reach > 0, and its derivative with respect to the reach. The energy at
  !! the surface is taken linear in x between the ends of pieces, which is exact for a layer at rest. shift takes the
  !! place of sqrt(A): it is negative for electrons that the surface sent up slower than they leave it now.
  pure subroutine released(self, reach, energy, share, slope, shift)
    class(magnetic_mirror), intent(in) :: self
    real(dp), intent(in) :: reach, energy
    real(dp), intent(out) :: share, slope
    real(dp), intent(in), optional :: shift
    real(dp), parameter :: pieces(*) = [0.0625_dp, 0.25_dp, 1.0_dp]
    ! The surface energy bends little over a reach below this fraction of W, and one piece is enough.
    real(dp), parameter :: straight = 0.05_dp
    real(dp) :: rise, root, wide, gain, k(2), tail(2), x(2), mean
    integer :: i, j
    root = sqrt(self%approach_ev)
    if (present(shift)) root = shift
    ! Scale of the tail: that of its logarithm for a Maxwellian, else kappa T plus the energy.
    wide = self%temperature_ev
    if (self%kappa > 0) wide = self%kappa*self%temperature_ev + (sqrt(energy) + root)**2
    share = 0
    slope = 0
    do i = 1, size(self%ratio)
      rise = self%ratio(i) - 1
      if (.not. rise > 0) then
        share = share + 1
        cycle
      end if
      gain = 0
      x(1) = 0
      k(1) = 0
      tail(1) = 1
      do j = merge(size(pieces), 1, reach < straight*energy), size(pieces)
        x(2) = pieces(j)*reach
        ! Energy at the surface over that of x = 0, without the difference of large numbers.
        k(2) = x(2)/rise - 2*root*x(2)/(sqrt(energy) + sqrt(max(energy - x(2), 0.0_dp)))
        tail(2) = left(k(2))
        if (abs(k(2) - k(1)) > 1.e-4_dp*wide) then
          mean = (tail(1) - tail(2))/(k(2) - k(1))
        else
          mean = density(0.5_dp*(k(1) + k(2)), 0.5_dp*(tail(1) + tail(2)))
        end if
        gain = gain + (x(2) - x(1))/rise*mean
        x(1) = x(2)
        k(1) = k(2)
        tail(1) = tail(2)
      end do
      share = share + gain
      slope = slope + density(k(2), tail(2))/rise
    end do
    share = 1 - self%raised + self%raised*share/size(self%ratio)
    slope = self%raised*slope/size(self%ratio)

  contains

    !> Emission above the surface energy excess over the lowest one, relative to all of it.
    pure real(dp) function left(excess)
      real(dp), intent(in) :: excess
      if (self%kappa > 0) then
        left = (1 + excess/wide)**(-self%kappa)
      else
        left = exp(min(-excess/wide, 700.0_dp))
      end if
    end function left

    !> Its density in energy where value is left there.
    pure real(dp) function density(excess, value)
      real(dp), intent(in) :: excess, value
      density = value/wide
      if (self%kappa > 0) density = self%kappa*value/(wide + excess)
    end function density
  end subroutine released
end module sheath_model_mirror
