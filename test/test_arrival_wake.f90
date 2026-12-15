! SPDX-License-Identifier: MIT
program test_arrival_wake
  use sheath_model
  use sheath_model_constants, only: qe
  implicit none
  type(field_line_input) :: w
  type(arrival_wake_result) :: r, paired
  type(wake_ion_fan_result) :: fans
  character(256) :: message
  integer(i32) :: status
  integer :: i
  real(dp) :: density(2, 2), flux(3, 1)
  real(dp) :: faces(401), y(400), edges(3)
  w = field_line_input(1737.4e3_dp, 8.7e6_dp, 12._dp, 468.e3_dp)
  faces = [(.005_dp*i, i=0, 400)]
  y = faces(2:) - .0025_dp
  edges = [-20._dp, 0._dp, 20._dp]*sqrt(qe*12/w%electron_mass_kg)
  call solve_arrival_wake(w, 1._dp, faces, r, status, message, velocity_edges_mps=edges)
  if (status /= SHEATH_OK) then
    print *, message
    error stop 'rear tangent'
  end if
  if (any(r%opposite_electron_m3 /= 0)) error stop 'lower reservoir before arrival'
  if (maxval(abs(r%electron_bins_m3(1, :) - r%inward_electron_m3)) > 1.e-8_dp*w%density_m3) error stop 'arrival direction'
  if (maxval(abs(sum(r%electron_bins_m3, 1) - r%electron_density_m3)) > 1.e-8_dp*w%density_m3) error stop 'density'
  if (r%reflected_electron_m3(400) <= 0) error stop 'no reflected population'
  if (r%potential_v(1) >= 0 .or. r%gauss_error >= 1.e-9_dp) error stop 'rear potential'
  call wake_ion_fans(w, 2._dp, y, 0._dp, fans, status, message)
  if (status /= SHEATH_OK) error stop 'cold fans'
  if (fans%plus_flux_m2_s(1) >= 0 .or. any(fans%minus_flux_m2_s <= 0)) error stop 'fan flux signs'
  if (fans%plus_flux_m2_s(400) /= 0) error stop 'undisturbed perpendicular wind'
  call solve_arrival_wake(w, 2._dp, faces, r, status, message)
  if (status /= SHEATH_OK .or. size(r%electron_bins_m3) /= 0) error stop 'independent supply'
  if (r%opposite_electron_m3(1) <= 0) error stop 'lower reservoir after arrival'
  call solve_arrival_wake(w, 2._dp, faces, paired, status, message, &
      fans%plus_density_m3 + fans%minus_density_m3, quadrature_order=80)
  if (status /= SHEATH_OK) error stop 'paired solve'
  if (maxval(abs(r%potential_v - paired%potential_v)) > 1.e-6_dp) error stop 'quadrature'
  call solve_arrival_wake(w, 3._dp, faces, r, status, message, velocity_edges_mps=edges, potential_weighted=.true.)
  if (status /= SHEATH_OK .or. r%gauss_error > 1.e-9_dp) error stop 'weighted Poisson'
  if (maxval(abs(r%electron_bins_m3(1, :) - r%inward_electron_m3)) > 1.e-8_dp*w%density_m3) error stop 'weighted inward'
  if (maxval(abs(sum(r%electron_bins_m3, 1) - r%electron_density_m3)) > 1.e-8_dp*w%density_m3) error stop 'weighted bins'
  call solve_arrival_wake(w, 1._dp, faces, paired, status, message, potential_weighted=.true.)
  if (status /= SHEATH_OK) error stop 'weighted rear'
  if (any(paired%opposite_electron_m3 /= 0)) error stop 'weighted flight constraint'
  call solve_arrival_wake(w, 1._dp, faces, r, status, message, fans%plus_density_m3(2:))
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'short density'
  call solve_arrival_wake(w, 1._dp, faces, r, status, message, velocity_edges_mps=edges(2:1:-1))
  if (status /= SHEATH_INVALID_ARGUMENT) error stop 'reversed bins'
  density(:, 1) = [0._dp, 2._dp]
  density(:, 2) = [2._dp, 1._dp]
  call wake_continuity_flux(2._dp, [1._dp, 1.5_dp], [0._dp, 1._dp, 3._dp], density, flux, status, message)
  if (status /= SHEATH_OK .or. any(flux(:, 1) /= [0._dp, -8._dp, 0._dp])) error stop 'continuity'
end program
