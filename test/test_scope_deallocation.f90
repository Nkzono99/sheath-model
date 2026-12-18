program test_scope_deallocation
  ! A binned source nested in a local input or in the internal Zhao parameters must be freed when the variable goes
  ! out of scope. Intel Fortran skipped that deallocation for a source component with an explicit initializer, so a
  ! simulator coupling that evaluates the outer sheath hundreds of times per update grew by one spectrum per evaluation.
  ! The resident set size is read from /proc/self/status; elsewhere the test only runs the calls.
  use sheath_model
  implicit none
  integer, parameter :: copies = 4000, evaluations = 400
  real(dp), allocatable :: edges(:), flux(:)
  type(plasma_input) :: plasma
  type(fixed_reservoir_input) :: reservoir
  type(rarefaction_input) :: wind
  type(sheath_state_result) :: state
  integer(i32) :: status
  character(len=256) :: message
  integer :: i
  integer(8) :: before, growth
  real(dp) :: energy

  edges = log_energy_edges()
  allocate (flux(size(edges) - 1))
  do i = 1, size(flux)
    energy = 0.5_dp*(edges(i) + edges(i + 1))
    flux(i) = 3.0e13_dp*exp(-min(energy/2.2_dp, 600.0_dp))*(edges(i + 1) - edges(i))/2.2_dp + 1.0_dp
  end do
  plasma = plasma_input(ion_density_m3=5.0e6_dp, electron_temperature_ev=10.0_dp, ion_temperature_ev=10.0_dp, &
      electron_drift_mps=2.8284e5_dp, ion_entry_speed_mps=2.8284e5_dp, emission=binned_emission(edges, flux))
  reservoir%emission = plasma%emission
  wind = rarefaction_input(electrons=[maxwellian_electrons(5.0e6_dp, 10.0_dp)], ion_speed_mps=-2.8284e5_dp)
  wind%emission = plasma%emission

  ! About 2.3 kB of spectrum per copy: a leak would add about 9 MB per loop.
  before = resident_kb()
  do i = 1, copies
    call copy_inputs()
  end do
  growth = resident_kb() - before
  if (before > 0 .and. growth > 1024) then
    print *, 'resident growth [kB] over local input copies:', growth
    error stop 'local inputs with a binned source are not deallocated'
  end if

  ! evaluate_sheath_state prepares local Zhao parameters holding a copy of the source (about 0.9 MB if leaked).
  call evaluate_sheath_state(plasma, 'B', 2.0_dp, state, status, message)
  if (status /= SHEATH_OK) error stop 'binned B state must evaluate'
  before = resident_kb()
  do i = 1, evaluations
    call evaluate_sheath_state(plasma, 'B', 2.0_dp, state, status, message)
  end do
  growth = resident_kb() - before
  if (before > 0 .and. growth > 400) then
    print *, 'resident growth [kB] over state evaluations:', growth
    error stop 'Zhao parameters with a binned source are not deallocated'
  end if
  print *, 'test_scope_deallocation passed'

contains

  subroutine copy_inputs()
    type(plasma_input) :: local_plasma
    type(fixed_reservoir_input) :: local_reservoir
    type(rarefaction_input) :: local_wind
    local_plasma = plasma
    local_reservoir = reservoir
    local_wind = wind
    if (.not. local_plasma%emission%is_binned()) error stop 'copied plasma source must stay binned'
    if (.not. local_reservoir%emission%is_binned()) error stop 'copied reservoir source must stay binned'
    if (.not. local_wind%emission%is_binned()) error stop 'copied wind source must stay binned'
  end subroutine copy_inputs

  !> VmRSS [kB] from /proc/self/status, or 0 when it cannot be read.
  integer(8) function resident_kb() result(kb)
    character(len=256) :: line
    integer :: unit, ios
    kb = 0
    open (newunit=unit, file='/proc/self/status', action='read', status='old', iostat=ios)
    if (ios /= 0) return
    do
      read (unit, '(a)', iostat=ios) line
      if (ios /= 0) exit
      if (line(1:6) == 'VmRSS:') then
        read (line(7:), *, iostat=ios) kb
        if (ios /= 0) kb = 0
        exit
      end if
    end do
    close (unit)
  end function resident_kb
end program test_scope_deallocation
