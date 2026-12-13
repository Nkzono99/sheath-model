! SPDX-License-Identifier: MIT
!> Electrostatic perturbation of a dielectric plane or sphere, zero at
!! infinity. Supply the actual free surface and plasma charge coefficients
!! of one real harmonic. There is no prescribed shielding length.
module sheath_model_modes
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, eps0
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION, SHEATH_NUMERICAL_FAILURE
  implicit none
  private
  public :: mode_field, planar_charge_mode, spherical_charge_mode

  !> Normal field immediately above each sheet. The weighted charge of
  !! strictly higher sheets is eps0*(kappa*Phi - E_n), where kappa = k
  !! on a plane and (degree+1)/r on a sphere.
  type :: mode_field
    real(dp), allocatable :: potential_v(:), normal_field_v_m(:), exterior_charge_c_m2(:)
  end type mode_field

contains

  pure logical function valid_sheets(z, q, er)
    real(dp), intent(in) :: z(:), q(:), er
    valid_sheets = .false.
    if (size(z) /= size(q) .or. size(z) == 0) return
    if (.not. ieee_is_finite(er) .or. .not. all(ieee_is_finite(z)) .or. .not. all(ieee_is_finite(q))) return
    valid_sheets = er > 0 .and. z(1) == 0 .and. all(z(2:) > z(:size(z) - 1))
  end function valid_sheets

  pure elemental real(dp) function log_ratio(x)
    ! log(1+x) even for altitudes much smaller than the radius.
    real(dp), intent(in) :: x
    real(dp) :: y
    y = 1 + x
    log_ratio = x
    if (y /= 1) log_ratio = log(y)*(x/(y - 1))
  end function log_ratio

  pure elemental real(dp) function loss(x)
    real(dp), intent(in) :: x
    if (x < 0.5_dp) then
      loss = 2*exp(-x/2)*sinh(x/2)
    else
      loss = 1 - exp(-x)
    end if
  end function loss

  pure subroutine accumulate(s, err, x)
    real(dp), intent(inout) :: s, err
    real(dp), intent(in) :: x
    real(dp) :: t
    t = s + x
    if (abs(s) >= abs(x)) then
      err = err + ((s - t) + x)
    else
      err = err + ((x - t) + s)
    end if
    s = t
  end subroutine accumulate

  pure real(dp) function wall_numerator(q, x)
    ! Sum nearly cancelling charges before their small attenuation
    ! corrections. Avoid subtracting a distant charge from itself.
    real(dp), intent(in) :: q(:), x(:)
    real(dp) :: s, err
    integer :: i
    s = 0
    err = 0
    do i = 1, size(q)
      if (x(i) < 0.5_dp) then
        call accumulate(s, err, q(i))
        call accumulate(s, err, -loss(x(i))*q(i))
      else
        call accumulate(s, err, exp(-x(i))*q(i))
      end if
    end do
    wall_numerator = s + err
  end function wall_numerator

  subroutine propagate(q, decay, transfer, wall, result)
    ! Sweep down with the exterior load and up with the potential.
    ! Both passes avoid growing exponentials.
    real(dp), intent(in) :: q(:), decay(:), transfer(:), wall
    type(mode_field), intent(out) :: result
    integer :: i, n
    n = size(q)
    allocate (result%potential_v(n), result%exterior_charge_c_m2(n))
    associate (outer => result%exterior_charge_c_m2, phi => result%potential_v)
      outer(n) = 0
      do i = n - 1, 1, -1
        outer(i) = decay(i)*(outer(i + 1) + q(i + 1))
      end do
      phi(1) = wall
      do i = 2, n
        phi(i) = decay(i - 1)*phi(i - 1) + transfer(i - 1)*((outer(i) + q(i))/eps0)
      end do
    end associate
  end subroutine propagate

  subroutine check_field(result, status, message)
    type(mode_field), intent(in) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    status = SHEATH_NUMERICAL_FAILURE
    message = 'Nonfinite electrostatic mode.'
    if (.not. all(ieee_is_finite(result%potential_v))) return
    if (.not. all(ieee_is_finite(result%normal_field_v_m))) return
    if (.not. all(ieee_is_finite(result%exterior_charge_c_m2))) return
    status = SHEATH_OK
    message = ''
  end subroutine check_field

  !> Transverse Fourier wavenumber magnitude k [rad/m]. Supply a real
  !! cosine or sine coefficient of sheet charge [C/m^2] at each height
  !! starting with the surface at zero. Zero charge adds a sample point.
  subroutine planar_charge_mode(wavenumber_rad_m, relative_permittivity, height_m, charge_c_m2, result, status, message)
    real(dp), intent(in) :: wavenumber_rad_m, relative_permittivity, height_m(:), charge_c_m2(:)
    type(mode_field), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    integer :: i, n
    real(dp) :: k, wall, s, err
    real(dp), allocatable :: step(:)
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require finite charge sheets from height zero, increasing heights and positive relative permittivity.'
    if (.not. valid_sheets(height_m, charge_c_m2, relative_permittivity)) return
    message = 'Require a finite nonnegative wavenumber.'
    k = wavenumber_rad_m
    if (.not. ieee_is_finite(k)) return
    if (k < 0) return
    n = size(height_m)
    step = height_m(2:) - height_m(:n - 1)
    if (k == 0) then
      s = 0
      err = 0
      do i = 1, n
        call accumulate(s, err, charge_c_m2(i))
      end do
      status = SHEATH_NO_PHYSICAL_SOLUTION
      message = 'A planar mean mode with nonzero total charge has no bounded exterior.'
      if (abs(s + err) > 64*epsilon(k)*sum(abs(charge_c_m2))) return
      allocate (result%potential_v(n), result%exterior_charge_c_m2(n))
      associate (outer => result%exterior_charge_c_m2, phi => result%potential_v)
        outer(n) = 0
        phi(n) = 0
        do i = n - 1, 1, -1
          outer(i) = outer(i + 1) + charge_c_m2(i + 1)
          phi(i) = phi(i + 1) - step(i)*(outer(i)/eps0)
        end do
      end associate
    else
      wall = wall_numerator(charge_c_m2, k*height_m)/(1 + relative_permittivity)/k/eps0
      call propagate(charge_c_m2, exp(-k*step), 0.5_dp*loss(2*k*step)/k, wall, result)
    end if
    result%normal_field_v_m = k*result%potential_v - result%exterior_charge_c_m2/eps0
    call check_field(result, status, message)
  end subroutine planar_charge_mode

  !> One real harmonic of a dielectric sphere. All charges are per unit
  !! area at the surface R. A volume element contributes rho(r)*(r/R)^2 dr.
  !! Start with the surface at height zero. Degree zero can carry net charge.
  subroutine spherical_charge_mode(radius_m, degree, relative_permittivity, height_m, charge_c_m2, result, status, message)
    real(dp), intent(in) :: radius_m, relative_permittivity, height_m(:), charge_c_m2(:)
    integer(i32), intent(in) :: degree
    type(mode_field), intent(out) :: result
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp), allocatable :: r(:), step(:), transfer(:)
    real(dp) :: l, wall
    integer :: n
    status = SHEATH_INVALID_ARGUMENT
    message = 'Require finite charge sheets from height zero, increasing heights and positive relative permittivity.'
    if (.not. valid_sheets(height_m, charge_c_m2, relative_permittivity)) return
    message = 'Require positive finite radius, finite radial coordinates and nonnegative degree.'
    if (.not. ieee_is_finite(radius_m)) return
    if (radius_m <= 0 .or. degree < 0) return
    r = radius_m + height_m
    if (.not. all(ieee_is_finite(r))) return
    n = size(r)
    l = real(degree, dp)
    step = log_ratio((height_m(2:) - height_m(:n - 1))/r(:n - 1))
    wall = wall_numerator(charge_c_m2, (l + 1)*log_ratio(height_m/radius_m))
    wall = wall*radius_m/(1 + l*(1 + relative_permittivity))/eps0
    transfer = (radius_m/r(2:))*radius_m*(loss((2*l + 1)*step)/(2*l + 1))
    call propagate(charge_c_m2, exp(-(l + 1)*step), transfer, wall, result)
    result%exterior_charge_c_m2 = result%exterior_charge_c_m2*(radius_m/r)**2
    result%normal_field_v_m = ((l + 1)/r)*result%potential_v - result%exterior_charge_c_m2/eps0
    call check_field(result, status, message)
  end subroutine spherical_charge_mode
end module sheath_model_modes
