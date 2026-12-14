! SPDX-License-Identifier: MIT
!> Estimate of the finite field at the entrance to a cold-ion layer
!! on a curved, moving absorber. For the field-line experiment only.
module sheath_model_sonic_transition
  use sheath_model_constants, only: dp, pi
  use sheath_model_quadrature, only: gauss_legendre_unit
  implicit none
  private
  public :: sonic_field

  ! Non-oscillatory solution of u'' = u**2 - r followed from the fan
  ! (large positive r) to the first u=0. At large r,
  ! u = -sqrt(r) - 1/(8 r**2) + 49/(128 r**4.5) + ...
  ! The crossing is at r=-0.71535940739. Use the magnitude of u' there.
  real(dp), parameter :: sonic_slope = 0.960083025106_dp

contains

  !> Field magnitude in Te/lambda_D. curvature = 2 |dw/dt| lambda_D/d**2
  !! and chi = (cs/d)**2 with relative ion speed d >= cs. At sonic
  !! incidence the leading cold, isothermal transition has D = q u and
  !! z/lambda_D = r/sqrt(q), q = curvature**(2/5), D the positive drop.
  !!
  !! Away from sonic incidence retain the regular linear restoring term
  !! in the reduced first integral. Close by keeping its integrated
  !! distance to large drop equal to the sonic one. This continuation
  !! is a model assumption. The actual kinetic first integral must be
  !! checked separately at every resolved point.
  pure real(dp) function sonic_field(curvature, chi) result(field)
    real(dp), intent(in) :: curvature, chi
    real(dp), parameter :: length = (1.5_dp/sonic_slope)**(1._dp/3)*gamma(1._dp/3)*gamma(1._dp/6)/(3*sqrt(pi))
    real(dp) :: k, lo, hi, y, start, dx, distance, x(16), w(16), t(16)
    integer :: i, j, n

    field = 0
    if (curvature <= 0) return
    if (chi >= 1) then
      field = sonic_slope*curvature**0.6_dp
      return
    end if

    ! Solve integral_0^infty du / sqrt(f**2 + k u**2 + 2 u**3/3)
    ! = length, using y = log(f) and t = log(u). The length is strictly
    ! decreasing in f. For k>1, splitting at u=k bounds the integral
    ! at f=exp(-38) by (38 + asinh(1) + 1.5 log(k) + sqrt(6))/sqrt(k).
    k = (1 - chi)/curvature**0.4_dp
    if (k > 1) then
      if (42 + 1.5_dp*log(k) < length*sqrt(k)) return
    end if
    call gauss_legendre_unit(size(x), x, w)
    lo = -38
    hi = log(sonic_slope)
    do i = 1, 52
      y = (lo + hi)/2
      ! Neglected tails < exp(-32) + sqrt(6) exp(-34).
      start = y - 32
      n = ceiling((68 - start)/4)
      dx = (68 - start)/n
      distance = 0
      do j = 1, n
        t = start + (j - 1 + x)*dx
        distance = distance + dx*sum(w/sqrt(exp(2*(y - t)) + k + 2*exp(t)/3))
      end do
      if (distance > length) then
        lo = y
      else
        hi = y
      end if
    end do
    field = exp((lo + hi)/2)*curvature**0.6_dp
  end function sonic_field

end module sheath_model_sonic_transition
