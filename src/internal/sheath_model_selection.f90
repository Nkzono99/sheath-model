! SPDX-License-Identifier: MIT
!> Combined field/current selection over exterior candidates, shared by the Zhao and fixed-reservoir conditions.
module sheath_model_selection
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NO_PHYSICAL_SOLUTION
  implicit none
  private
  public :: select_combined_candidate

contains

  !> target is the candidate with the smallest hypot of the field mismatch over sigma_field and the current
  !! J/(e Gamma_i) over sigma_current; selected is the candidate of the target's branch nearest the potential
  !! relaxed from previous_potential toward the target (step capped by max_step unless it is 0), with a 1e-3 weight on
  !! the electron path minimum. Ties go to the earlier candidate.
  subroutine select_combined_candidate(valid, potential, field, current, ion_current, path_minimum, branch, &
      previous_valid, previous_potential, inner_field, sigma_field, sigma_current, relaxation, max_step, &
      selected, target, status, message)
    logical, intent(in) :: valid(:), previous_valid
    real(dp), intent(in) :: potential(:), field(:), current(:), ion_current(:), path_minimum(:)
    character(len=*), intent(in) :: branch(:)
    real(dp), intent(in) :: previous_potential, inner_field, sigma_field, sigma_current, relaxation, max_step
    integer, intent(out) :: selected, target
    integer(i32), intent(out) :: status
    character(len=*), intent(out) :: message
    real(dp) :: score, best, step, proposed, distance, closest
    integer :: i
    logical :: usable(size(valid))

    selected = 0
    target = 0
    status = SHEATH_INVALID_ARGUMENT
    message = 'Combined matching requires a valid previous state and finite field/current scales and update controls.'
    if (.not. previous_valid) return
    if (.not. all(ieee_is_finite([inner_field, sigma_field, sigma_current, relaxation, max_step, &
        previous_potential]))) return
    if (min(sigma_field, sigma_current) <= 0.0_dp .or. max_step < 0.0_dp) return
    if (relaxation <= 0.0_dp .or. relaxation > 1.0_dp) return

    best = huge(1.0_dp)
    usable = .false.
    do i = 1, size(valid)
      if (.not. valid(i)) cycle
      if (.not. (ion_current(i) > 0.0_dp)) cycle
      if (.not. all(ieee_is_finite([ion_current(i), field(i), current(i), potential(i), path_minimum(i)]))) cycle
      score = hypot((field(i) - inner_field)/sigma_field, (current(i)/ion_current(i))/sigma_current)
      if (.not. ieee_is_finite(score)) cycle
      usable(i) = .true.
      if (score >= best) cycle
      best = score
      target = i
    end do
    status = SHEATH_NO_PHYSICAL_SOLUTION
    message = 'No finite, valid exterior candidate for combined matching.'
    if (target == 0) return

    step = relaxation*(potential(target) - previous_potential)
    if (max_step > 0.0_dp) step = sign(min(abs(step), max_step), step)
    proposed = previous_potential + step
    closest = huge(1.0_dp)
    do i = 1, size(valid)
      if (.not. usable(i) .or. branch(i) /= branch(target)) cycle
      distance = abs(potential(i) - proposed) + 1e-3_dp*abs(path_minimum(i) - path_minimum(target))
      if (distance >= closest) cycle
      closest = distance
      selected = i
    end do
    if (selected == 0) return
    status = SHEATH_OK
    message = ''
  end subroutine select_combined_candidate

end module sheath_model_selection
