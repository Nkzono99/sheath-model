! SPDX-License-Identifier: MIT
! Exercise numerical kernels with analytic problems independent of sheath physics.
program test_numerics
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use sheath_model_constants, only: dp
  use sheath_model_numerics, only: solve_guarded_system, residual_norm, solve_one_extra_row
  use sheath_model_search, only: sheath_search_options
  implicit none
  type(sheath_search_options) :: options
  real(dp) :: x(3), scalar(1), norm, nan
  integer :: iterations, method
  character(len=6), parameter :: methods(*) = [character(len=6) :: 'newton', 'lm', 'auto']
  logical :: success

  do method = 1, 24
    call extra_row(method)
  end do

  ! The zero leading diagonal requires pivoting; the exact solution is known.
  options%method = 'newton'
  call solve_guarded_system(3, [0.0_dp, 0.0_dp, 0.0_dp], guarded_linear_residual, options, x, norm, iterations, success)
  call check(success .and. maxval(abs(x - [1.0_dp, 2.0_dp, -1.0_dp])) < 1e-8_dp, 'pivoted linear system')
  options%method = 'lm'
  call solve_guarded_system(3, [0.0_dp, 0.0_dp, 0.0_dp], guarded_linear_residual, options, x, norm, iterations, success)
  call check(success .and. maxval(abs(x - [1.0_dp, 2.0_dp, -1.0_dp])) < 1e-8_dp, 'LM linear system')
  options%method = 'auto'

  ! At x=0 the central difference crosses the domain boundary; use one side.
  call solve_guarded_system(1, [0.0_dp], square_root_residual, options, scalar, norm, iterations, success)
  call check(success .and. abs(scalar(1) - 4.0_dp) < 1e-8_dp, 'one-sided derivative at domain boundary')
  ! A full Newton step from x=10 leaves the log domain; backtracking recovers it.
  do method = 1, size(methods)
    options%method = methods(method)
    call solve_guarded_system(1, [10.0_dp], logarithm_residual, options, scalar, norm, iterations, success)
    call check(success .and. abs(scalar(1) - 1.0_dp) < 1e-8_dp .and. norm <= 1e-10_dp, &
        'backtracking rejects invalid trials')
  end do
  options%method = 'lm'
  call solve_guarded_system(1, [0.0_dp], stationary_residual, options, scalar, norm, iterations, success)
  call check(.not. success .and. norm == 1.0_dp, 'a nonzero least-squares minimum is not a root')
  options%method = 'auto'

  call solve_guarded_system(1, [-1.0_dp], square_root_residual, options, scalar, norm, iterations, success)
  call check(.not. success .and. iterations == 0 .and. scalar(1) == -1.0_dp, 'invalid initial state')
  call check(norm == huge(1.0_dp), 'invalid state residual is unresolved')
  call solve_guarded_system(1, [0.0_dp], isolated_residual, options, scalar, norm, iterations, success)
  call check(.not. success .and. iterations == 0 .and. norm == 1.0_dp, 'no valid derivative direction')

  nan = ieee_value(0.0_dp, ieee_quiet_nan)
  call check(residual_norm([3.0_dp, 4.0_dp]) == 5.0_dp, 'Euclidean norm')
  call check(residual_norm([nan]) == huge(1.0_dp), 'non-finite residual cannot converge')
  print *, 'Generic numerical kernel checks passed.'
contains
  subroutine extra_row(n)
    integer, intent(in) :: n
    real(dp) :: a(n + 1, n), b(n + 1), truth(n), solution(n)
    integer :: i, j
    logical :: ok
    ! Columns have zero sum, so a constant residual is orthogonal
    ! to their span. Make the dominant pivots cross panel boundaries.
    do j = 1, n
      do i = 1, n
        a(i, j) = sin(real(i*j, dp))/n
      end do
      a(n + 1 - j, j) = a(n + 1 - j, j) + 2
      a(n + 1, j) = -sum(a(:n, j))
      truth(j) = (-1._dp)**j/j
    end do
    b = matmul(a, truth) + .375_dp
    call solve_one_extra_row(a, b, solution, ok)
    call check(ok .and. maxval(abs(solution - truth)) < 1.e-12_dp, 'orthogonal least squares residual')
    a(:, n) = 0
    call solve_one_extra_row(a, b, solution, ok)
    call check(.not. ok, 'rank deficient rectangular system')
  end subroutine extra_row

  subroutine linear_residual(value, residual)
    real(dp), intent(in) :: value(:)
    real(dp), intent(out) :: residual(:)
    residual(1) = 2.0_dp*value(2) + value(3) - 3.0_dp
    residual(2) = value(1) - value(2) + value(3) + 2.0_dp
    residual(3) = 2.0_dp*value(1) + value(2) + 3.0_dp*value(3) - 1.0_dp
  end subroutine linear_residual

  subroutine guarded_linear_residual(value, residual, valid)
    real(dp), intent(in) :: value(:)
    real(dp), intent(out) :: residual(:)
    logical, intent(out) :: valid
    call linear_residual(value, residual)
    valid = all(ieee_is_finite(residual))
  end subroutine guarded_linear_residual

  subroutine square_root_residual(value, residual, valid)
    real(dp), intent(in) :: value(:)
    real(dp), intent(out) :: residual(:)
    logical, intent(out) :: valid
    residual = 0.0_dp
    valid = all(value >= 0.0_dp)
    if (valid) residual = sqrt(value) - 2.0_dp
  end subroutine square_root_residual

  subroutine logarithm_residual(value, residual, valid)
    real(dp), intent(in) :: value(:)
    real(dp), intent(out) :: residual(:)
    logical, intent(out) :: valid
    residual = 0.0_dp
    valid = all(value > 0.0_dp)
    if (valid) residual = log(value)
  end subroutine logarithm_residual

  subroutine stationary_residual(value, residual, valid)
    real(dp), intent(in) :: value(:)
    real(dp), intent(out) :: residual(:)
    logical, intent(out) :: valid
    residual = 1.0_dp + value**2
    valid = .true.
  end subroutine stationary_residual

  subroutine isolated_residual(value, residual, valid)
    real(dp), intent(in) :: value(:)
    real(dp), intent(out) :: residual(:)
    logical, intent(out) :: valid
    residual = 1.0_dp
    valid = all(value == 0.0_dp)
  end subroutine isolated_residual

  subroutine check(condition, label)
    logical, intent(in) :: condition
    character(len=*), intent(in) :: label
    if (.not. condition) then
      print *, 'FAIL: ', label
      error stop 1
    end if
  end subroutine check
end program test_numerics
