! SPDX-License-Identifier: MIT
program field_line
  use sheath_model
  implicit none
  type(field_line_input) :: wind
  type(field_line_contact) :: point(4)
  type(field_line_profile) :: layer(4)
  type(field_line_history) :: history
  type(field_line_slice) :: wake
  integer(i32) :: code(4), status
  integer :: i
  character(256) :: message

  wind = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp, 1.58822518786716e13_dp)
  call solve_field_line_contacts(wind, [-.5_dp, 0._dp, .3_dp, .5_dp], point, code, status, message, profiles=layer)
  if (status /= SHEATH_OK) error stop message
  do i = 1, size(point)
    if (code(i) /= SHEATH_OK) then
      print '(a,f5.2,a,i0)', 'X = ', point(i)%x_r, '  unresolved, code ', code(i)
      cycle
    end if
    print '(a,f5.2,2x,a,a,f9.4,a,f9.4,a)', 'X = ', point(i)%x_r, point(i)%branch, &
        '  wall ', layer(i)%potential_v(1), ' V, edge ', point(i)%edge_v, ' V'
  end do

  ! Omit missing launches explicitly and report the missing arcs.
  call prepare_field_line(wind, 12, history, status, message, allow_partial=.true.)
  if (status /= SHEATH_OK) error stop message
  print '(a,i0,a,i0)', 'Omitted day panels ', history%missed_day, ', night panels ', history%missed_night
  call sample_field_line(history, 4._dp, .002_dp, 1024, wake, status, message)
  if (status /= SHEATH_OK) error stop message
  print '(a,es12.4,a)', 'Ion density near the wake axis ', wake%ion_density_m3(1), ' m^-3'
end program field_line
