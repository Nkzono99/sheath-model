! SPDX-License-Identifier: MIT
!> Emission at the floating wall of a cross-flow layer. The prescribed and impact-driven
!! populations share a barrier but have distinct Maxwellian normal energy spectra.
module sheath_model_crossflow_emission
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, pi
  use sheath_model_emission, only: sternglass_yield
  use sheath_model_fixed_emission, only: fixed_emission
  use sheath_model_quadrature, only: gauss_legendre_unit
  implicit none
  private
  public :: crossflow_secondaries, crossflow_reflection, crossflow_emission, impact_flux, tail_flux

  !> A positive perpendicular temperature is common to the incoming wind; zero gives each
  !! incoming Maxwellian component its own isotropic temperature. No transverse bulk energy.
  !! approach_ev is the energy m w**2/2e of an electron at rest on the surface when the layer moves outward
  !! over it at the speed w, as the foot of a convected field line does, and minus that energy when the layer
  !! moves towards the surface. The electrons strike the surface with their speed in the layer less w (struck).
  !! Only the secondaries faster than w enter a layer that moves outward; all of them enter one that moves
  !! towards the surface, with the energies they have there. release is the fraction of the emission that a
  !! magnetic field inclined to the surface guides away from it.
  type :: crossflow_secondaries
    real(dp) :: peak_yield = 0.0_dp, peak_energy_ev = 350.0_dp, temperature_ev = 3.0_dp
    real(dp) :: perpendicular_temperature_ev = 0.0_dp
    real(dp) :: approach_ev = 0.0_dp, release = 1.0_dp
  contains
    procedure :: valid
    procedure :: struck
    procedure :: outrun
  end type

  !> Fraction of the electrons striking the wall, wherever they come from, that leave it again with the same
  !! normal energy, tabulated against that energy at the wall and below 1. Between the tabulated energies the
  !! fraction is a monotone cubic with zero slope at both ends; outside them it keeps the end values. One
  !! entry is a constant fraction and an unallocated table an absorbing wall.
  !! The energy is that in the frame of the surface. approach_ev is the motion of the layer over it, as in
  !! crossflow_secondaries: over a surface that the layer leaves at the speed w, the electrons that leave the wall at
  !! the speed p in the layer had struck it at p + 2w.
  type :: crossflow_reflection
    real(dp), allocatable :: energy_ev(:), fraction(:)
    real(dp) :: approach_ev = 0.0_dp
  contains
    procedure :: valid => valid_reflection
    procedure :: active
    procedure :: at
  end type

  type, extends(fixed_emission) :: crossflow_emission
    type(crossflow_secondaries) :: law
    ! Gross secondary flux in units of n0 v0, before the layer overtakes the slowest of them.
    real(dp) :: secondary = 0.0_dp
  contains
    procedure :: silent
    procedure :: differential
    procedure :: differential_with_slope
    procedure :: energy_scale
    procedure :: flux_above
    procedure :: tail_temperature
  end type

contains

  pure logical function valid(self)
    class(crossflow_secondaries), intent(in) :: self
    valid = all(ieee_is_finite([self%peak_yield, self%peak_energy_ev, self%temperature_ev, &
        self%perpendicular_temperature_ev, self%approach_ev, self%release])) .and. &
        min(self%peak_yield, self%perpendicular_temperature_ev, self%release) >= 0 .and. &
        min(self%peak_energy_ev, self%temperature_ev) > 0 .and. self%release <= 1
  end function

  !> Normal energy with which an electron strikes the surface, from the one it has in the layer at the wall [eV].
  elemental real(dp) function struck(self, energy)
    class(crossflow_secondaries), intent(in) :: self
    real(dp), intent(in) :: energy
    struck = (sqrt(energy) - sign(sqrt(abs(self%approach_ev)), self%approach_ev))**2
  end function

  !> Square root of the energy [eV] below which the secondaries do not enter the layer.
  elemental real(dp) function outrun(self)
    class(crossflow_secondaries), intent(in) :: self
    outrun = sqrt(max(0.0_dp, self%approach_ev))
  end function

  !> Surface-rest Maxwellian crossing a point moving at b thermal
  !! speeds. Integrate u exp(-(u+b)^2/2) from threshold z to infinity.
  !! Use the positive Stieltjes continued fraction for Mill's ratio at
  !! large z + b to avoid catastrophic cancellation near zenith.
  pure elemental real(dp) function tail_flux(b, z) result(g)
    real(dp), intent(in) :: b, z
    real(dp) :: x, d
    integer :: k
    x = z + b
    if (x >= 3.5_dp .and. b >= 0._dp .and. z >= 0._dp) then
      d = 0._dp
      do k = 28, 1, -1
        d = real(k, dp)/(x + d)
      end do
      g = exp(-0.5_dp*x*x)*(d + z)/(x + d)
    else
      g = max(0._dp, exp(-0.5_dp*x*x) - b*sqrt(pi/2)*erfc(x/sqrt(2._dp)))
    end if
  end function

  pure logical function silent(self)
    class(crossflow_emission), intent(in) :: self
    silent = self%total == 0 .and. self%secondary == 0
  end function

  pure logical function active(self)
    class(crossflow_reflection), intent(in) :: self
    active = .false.
    if (allocated(self%fraction)) active = any(self%fraction > 0)
  end function

  pure logical function valid_reflection(self) result(valid)
    class(crossflow_reflection), intent(in) :: self
    integer :: n
    valid = (allocated(self%energy_ev) .eqv. allocated(self%fraction)) .and. ieee_is_finite(self%approach_ev)
    if (.not. valid .or. .not. allocated(self%fraction)) return
    n = size(self%fraction)
    valid = n > 0 .and. size(self%energy_ev) == n
    if (.not. valid) return
    valid = all(ieee_is_finite(self%energy_ev)) .and. all(ieee_is_finite(self%fraction))
    if (.not. valid) return
    valid = self%energy_ev(1) >= 0 .and. all(self%energy_ev(2:) > self%energy_ev(:n - 1)) .and. &
        minval(self%fraction) >= 0 .and. maxval(self%fraction) < 1
  end function

  !> Reflected fraction at wall normal energy energy [eV].
  elemental real(dp) function at(self, energy) result(value)
    class(crossflow_reflection), intent(in) :: self
    real(dp), intent(in) :: energy
    real(dp) :: h, t, d(2)
    integer :: i, j, n
    value = 0
    if (.not. allocated(self%fraction)) return
    n = size(self%fraction)
    associate (x => self%energy_ev, y => self%fraction)
      if (energy <= x(1)) then
        value = y(1)
      else if (energy >= x(n)) then
        value = y(n)
      else
        i = 1
        j = n
        do while (j - i > 1)
          if (x((i + j)/2) <= energy) then
            i = (i + j)/2
          else
            j = (i + j)/2
          end if
        end do
        d = [knot_slope(x, y, i), knot_slope(x, y, j)]
        h = x(j) - x(i)
        t = (energy - x(i))/h
        value = y(i)*(1 + 2*t)*(1 - t)**2 + y(j)*t*t*(3 - 2*t) + h*t*(1 - t)*(d(1)*(1 - t) - d(2)*t)
      end if
    end associate
  end function

  ! Fritsch-Carlson slope at knot i: the weighted harmonic mean of the two secants where they agree in sign.
  pure real(dp) function knot_slope(x, y, i) result(d)
    real(dp), intent(in) :: x(:), y(:)
    integer, intent(in) :: i
    real(dp) :: left, right, hl, hr
    d = 0
    if (i == 1 .or. i == size(x)) return
    hl = x(i) - x(i - 1)
    hr = x(i + 1) - x(i)
    left = (y(i) - y(i - 1))/hl
    right = (y(i + 1) - y(i))/hr
    if (left*right > 0) d = 3*(hl + hr)/((2*hr + hl)/left + (hr + 2*hl)/right)
  end function

  pure real(dp) function tail_temperature(self) result(t)
    class(crossflow_emission), intent(in) :: self
    t = self%temperature
    if (self%secondary > 0) t = max(t, self%law%temperature_ev)
  end function

  pure real(dp) function energy_scale(self) result(energy)
    class(crossflow_emission), intent(in) :: self
    energy = self%fixed_emission%energy_scale()
    if (self%secondary > 0) energy = max(energy, self%law%temperature_ev)
  end function

  pure real(dp) function differential(self, energy) result(value)
    class(crossflow_emission), intent(in) :: self
    real(dp), intent(in) :: energy
    value = self%fixed_emission%differential(energy)
    if (self%secondary > 0 .and. energy >= 0) then
      value = value + self%secondary/self%law%temperature_ev* &
          exp(-(sqrt(energy) + self%law%outrun())**2/self%law%temperature_ev)
    end if
  end function

  pure subroutine differential_with_slope(self, energy, value, derivative)
    class(crossflow_emission), intent(in) :: self
    real(dp), intent(in) :: energy
    real(dp), intent(out) :: value
    real(dp), intent(out), optional :: derivative
    real(dp) :: sec
    call self%fixed_emission%differential_with_slope(energy, value, derivative)
    if (self%secondary > 0 .and. energy >= 0) then
      sec = self%secondary/self%law%temperature_ev* &
          exp(-(sqrt(energy) + self%law%outrun())**2/self%law%temperature_ev)
      value = value + sec
      if (present(derivative)) derivative = derivative - sec/self%law%temperature_ev* &
          (1 + self%law%outrun()/sqrt(max(energy, tiny(1.0_dp))))
    end if
  end subroutine

  pure real(dp) function flux_above(self, energy) result(value)
    class(crossflow_emission), intent(in) :: self
    real(dp), intent(in) :: energy
    value = self%fixed_emission%flux_above(energy)
    if (self%secondary > 0) value = value + self%secondary*tail_flux(self%law%outrun()*sqrt(2/self%law%temperature_ev), &
        sqrt(2*max(energy, 0.0_dp)/self%law%temperature_ev))
  end function

  !> Secondaries released by the incident flux weights on the transmitted wind nodes, whose normal energies
  !! normal_ev are those in the frame of the layer. Integrate the independent perpendicular energy
  !! K = T_perp x^2, with probability 2 x exp(-x^2) dx.
  subroutine impact_flux(law, normal_ev, flux, emitted, perpendicular_ev)
    type(crossflow_secondaries), intent(in) :: law
    real(dp), intent(in) :: normal_ev(:), flux(:)
    real(dp), intent(out) :: emitted
    real(dp), intent(in), optional :: perpendicular_ev
    real(dp), parameter :: edges(*) = [0.0_dp, 0.5_dp, 1.5_dp, 3.0_dp, 6.5_dp]
    real(dp) :: nodes(12), weights(12), x, width, energy, temp
    integer :: i, j
    temp = law%perpendicular_temperature_ev
    if (present(perpendicular_ev)) temp = perpendicular_ev
    call gauss_legendre_unit(size(nodes), nodes, weights)
    emitted = 0
    do i = 1, size(edges) - 1
      width = edges(i + 1) - edges(i)
      do j = 1, size(nodes)
        x = edges(i) + width*nodes(j)
        energy = temp*x*x
        emitted = emitted + width*weights(j)*2*x*exp(-x*x)*dot_product(flux, &
            sternglass_yield(law%struck(normal_ev) + energy, law%peak_yield, law%peak_energy_ev))
      end do
    end do
    emitted = law%release*emitted
  end subroutine
end module sheath_model_crossflow_emission
