! SPDX-License-Identifier: MIT
!> Collisionless orbit moments shared by the fixed-reservoir solvers (port of sheath_model/_fixed_orbits.py).
!! Densities are per far ion density, fluxes per speed unit times ion density, and velocities in sqrt(eV).
!! An emitted electron with wall normal energy K has far energy E = K - W at wall potential W; at local
!! potential phi its normal kinetic energy is E + phi. A depth psi is a potential -psi below 0 V.
module sheath_model_fixed_orbits
  use sheath_model_constants, only: dp, pi, qe
  use sheath_model_ions, only: ion_density_ratio, ion_critical_potential
  use sheath_model_reservoir, only: fixed_reservoir_input, reservoir_electrons, &
      reservoir_inward_flux, reservoir_speed_unit
  use sheath_model_fixed_emission, only: fixed_emission
  use sheath_model_quadrature, only: gauss_legendre_unit, scalar_function, brent_root
  implicit none
  private
  public :: fixed_orbits, relax, returning, huge_energy

  real(dp), parameter :: huge_energy = huge(1.0_dp)/8.0_dp

  type :: orbit_component
    real(dp) :: amplitude, scale, drift, kappa, log_beta
  end type orbit_component

  type :: fixed_orbits
    type(reservoir_electrons), allocatable :: electrons(:)
    type(orbit_component), allocatable, private :: components(:)
    logical, private :: has_drift, has_kappa
    type(fixed_emission) :: emission
    real(dp) :: speed = 0.0_dp, density = 0.0_dp, source = 0.0_dp, ion_flux = 0.0_dp, ion_limit = 0.0_dp
    real(dp) :: ion_energy = 0.0_dp, ion_pressure = 0.0_dp
    real(dp), allocatable :: x(:), w(:), q(:), qw(:)
    real(dp), allocatable, private :: panel_sin(:), panel_cos(:)
  contains
    procedure :: initialize => orbits_initialize
    procedure :: wind
    procedure :: wind_difference
    procedure :: ions
    procedure :: influx
    procedure :: escape => escape_for_zero_current
    procedure :: barrier => zero_current_barrier
    procedure :: passing
    procedure :: panel
    procedure :: split_panel
    procedure :: photo
    procedure :: photo_density
    procedure :: trapped_density
    procedure :: upstream_edge_excess
    procedure :: surface_excess
    procedure :: targets => replacement_targets
    procedure :: rich_valleys
  end type fixed_orbits

contains

  !> Prepare scales and quadrature of the given order from a validated input.
  subroutine orbits_initialize(self, input, order)
    class(fixed_orbits), intent(out) :: self
    type(fixed_reservoir_input), intent(in) :: input
    integer, intent(in) :: order
    real(dp), allocatable :: qx(:), qw(:)
    real(dp) :: scale
    integer :: nq, i
    self%electrons = input%electrons
    self%speed = reservoir_speed_unit(input%electron_mass_kg)
    self%has_drift = any(input%electrons%drift_mps /= 0.0_dp)
    self%has_kappa = any(input%electrons%kappa /= 0.0_dp)
    allocate (self%components(size(input%electrons)))
    do i = 1, size(input%electrons)
      associate (c => input%electrons(i), orbit => self%components(i))
        orbit%kappa = c%kappa
        orbit%drift = c%drift_mps/self%speed
        if (c%kappa == 0.0_dp) then
          orbit%scale = c%temperature_ev
          orbit%amplitude = c%density_m3/sqrt(pi*c%temperature_ev)
          orbit%log_beta = 0.0_dp
        else
          orbit%scale = c%kappa*c%temperature_ev
          orbit%amplitude = c%density_m3/sqrt(orbit%scale)
          orbit%log_beta = log_gamma(0.5_dp) + log_gamma(c%kappa - 0.5_dp) - log_gamma(c%kappa)
        end if
      end associate
    end do
    self%density = input%ion_density_m3
    call self%emission%initialize(input%emission, input%electron_mass_kg, self%speed*self%density)
    self%source = self%emission%total
    self%ion_flux = input%ion_density_m3*input%ion_entry_speed_mps/(self%speed*self%density)
    self%ion_energy = 0.5_dp*input%ion_mass_kg*input%ion_entry_speed_mps**2/qe
    self%ion_pressure = input%ion_pressure_factor*input%ion_temperature_ev
    self%ion_limit = ion_critical_potential(self%ion_energy, self%ion_pressure)
    allocate (self%x(order), self%w(order))
    call gauss_legendre_unit(order, self%x, self%w)
    self%panel_sin = sin(0.5_dp*pi*self%x)
    self%panel_cos = cos(0.5_dp*pi*self%x)
    nq = max(160, 2*order)
    allocate (qx(nq), qw(nq))
    call gauss_legendre_unit(nq, qx, qw)
    scale = sqrt(maxval(input%electrons%temperature_ev))
    self%q = scale*qx/(1.0_dp - qx)
    self%qw = scale*qw/(1.0_dp - qx)**2
  end subroutine orbits_initialize

  !> Far distribution per ion density at far energy E toward (+1) or away from (-1) the wall.
  pure real(dp) function wind(self, energy, direction) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: energy
    integer, intent(in) :: direction
    value = phase_at_speed(self, direction*sqrt(max(energy, 0.0_dp)))/self%density
  end function wind

  pure real(dp) function phase_at_speed(self, u) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: u
    integer :: i
    value = 0.0_dp
    do i = 1, size(self%components)
      value = value + component_phase(self%components(i), u)
    end do
  end function phase_at_speed

  pure real(dp) function component_phase(c, u) result(value)
    type(orbit_component), intent(in) :: c
    real(dp), intent(in) :: u
    if (c%kappa == 0.0_dp) then
      value = c%amplitude*exp(-(u - c%drift)**2/c%scale)
    else
      value = c%amplitude*exp(-c%log_beta - c%kappa*log(1.0_dp + u*u/c%scale))
    end if
  end function component_phase

  pure subroutine wind_pair(self, energy, outward, inward)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: energy
    real(dp), intent(out) :: outward, inward
    real(dp) :: u, phase_in, phase_out
    integer :: i
    u = sqrt(max(energy, 0.0_dp))
    inward = 0.0_dp
    outward = 0.0_dp
    do i = 1, size(self%components)
      phase_in = component_phase(self%components(i), u)
      phase_out = phase_in
      if (self%components(i)%drift /= 0.0_dp) phase_out = component_phase(self%components(i), -u)
      inward = inward + phase_in
      outward = outward + phase_out
    end do
    inward = inward/self%density
    outward = outward/self%density
  end subroutine wind_pair

  !> Directional difference of the far reduced distribution.
  pure real(dp) function wind_difference(self, energy) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: energy
    real(dp) :: outward, inward
    value = 0.0_dp
    if (.not. self%has_drift) return
    call wind_pair(self, energy, outward, inward)
    value = inward - outward
  end function wind_difference

  !> Ion density per far ion density at potential phi [V]; NaN beyond the upstream-connected fluid root.
  pure real(dp) function ions(self, potential) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: potential
    value = ion_density_ratio(potential, self%ion_energy, self%ion_pressure)
  end function ions

  pure real(dp) function influx(self, depth) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: depth
    value = reservoir_inward_flux(self%electrons, self%speed, depth)/(self%speed*self%density)
  end function influx

  !> Escaping emission that a collisionless return path needs for zero current.
  pure real(dp) function escape_for_zero_current(self, depth) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: depth
    value = influx(self, depth) - self%ion_flux
  end function escape_for_zero_current

  !> Wall-to-valley barrier [V] that lets out the zero-current escaping flux at a valley depth [V].
  subroutine zero_current_barrier(self, depth, barrier, ok)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: depth
    real(dp), intent(out) :: barrier
    logical, intent(out) :: ok
    call self%emission%barrier(escape_for_zero_current(self, depth), barrier, ok)
  end subroutine zero_current_barrier

  !> Density at local depth psi of far electrons moving in direction whose far energy exceeds cutoff.
  pure real(dp) function passing(self, depth, cutoff, direction) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: depth, cutoff
    integer, intent(in) :: direction
    real(dp) :: low, energy, half_density
    integer :: j
    low = sqrt(max(cutoff - depth, 0.0_dp))
    value = 0.0_dp
    if (.not. self%has_drift .and. max(depth, cutoff) >= 0.0_dp .and. &
        (.not. self%has_kappa .or. low == 0.0_dp)) then
      do j = 1, size(self%components)
        associate (c => self%electrons(j), orbit => self%components(j))
          half_density = 0.5_dp*c%density_m3
          if (c%kappa == 0.0_dp) then
            ! Combine the depth exponential with erfc to avoid overflow for positive local potentials.
            value = value + half_density*exp(-max(depth, cutoff)/orbit%scale)*erfc_scaled(low/sqrt(orbit%scale))
          else
            value = value + half_density*exp((0.5_dp - c%kappa)*log(1.0_dp + depth/orbit%scale))
          end if
        end associate
      end do
      value = value/self%density
      return
    end if
    do j = 1, size(self%q)
      energy = depth + low**2 + self%q(j)*(2.0_dp*low + self%q(j))
      value = value + self%qw(j)*(phase_at_speed(self, direction*sqrt(max(energy, 0.0_dp)))/self%density)
    end do
  end function passing

  !> Integral of f over [low, high]; the sine map removes a square-root cusp at either end.
  real(dp) function panel(self, f, low, high) result(value)
    class(fixed_orbits), intent(in) :: self
    procedure(scalar_function) :: f
    real(dp), intent(in) :: low, high
    real(dp) :: width
    integer :: j
    value = 0.0_dp
    width = high - low
    if (width == 0.0_dp) return
    do j = 1, size(self%x)
      value = value + f(low + width*self%panel_sin(j)**2)*width*pi*self%panel_sin(j)*self%panel_cos(j)*self%w(j)
    end do
  end function panel

  !> Panel integral over a speed v with far energy v*v - offset, split at emission bin edges.
  real(dp) function split_panel(self, f, low, high, offset, wall) result(value)
    class(fixed_orbits), intent(in) :: self
    procedure(scalar_function) :: f
    real(dp), intent(in) :: low, high, offset, wall
    real(dp), allocatable :: energies(:)
    real(dp) :: left, right
    integer :: k
    if (.not. self%emission%binned) then
      value = panel(self, f, low, high)
      return
    end if
    energies = self%emission%breaks(wall, low*low - offset, high*high - offset)
    value = 0.0_dp
    left = low
    do k = 1, size(energies)
      right = min(max(sqrt(max(energies(k) + offset, 0.0_dp)), low), high)
      value = value + panel(self, f, left, right)
      left = right
    end do
    value = value + panel(self, f, left, high)
  end function split_panel

  !> Emitted phase-space density per ion density at far energy E for wall potential wall.
  pure real(dp) function photo(self, energy, wall) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: energy, wall
    value = self%emission%phase(energy + wall)
  end function photo

  pure real(dp) function photo_density(self, wall, potential, low, high) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: wall, potential
    real(dp), intent(in), optional :: low, high
    real(dp) :: lo, hi
    lo = -huge_energy
    hi = huge_energy
    if (present(low)) lo = low
    if (present(high)) hi = high
    value = self%emission%density(wall, potential, lo, hi)
  end function photo_density

  !> Both directions of the far energies -phi <= E < 0 at a positive potential [V]. These orbits turn on both sides of
  !! the potential hill, so any replacement fills them with the zero-speed far value.
  pure real(dp) function trapped_density(self, potential) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: potential
    value = 2.0_dp*wind(self, 0.0_dp, 1)*sqrt(max(potential, 0.0_dp))
  end function trapped_density

  !> Electron excess on the upstream side of a valley at depth, h above the valley. Far electrons with
  !! 0 <= E < depth reflect at the valley, and above 0 V the band -phi <= E < 0 is trapped.
  real(dp) function upstream_edge_excess(self, h, depth, wall) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: h, depth, wall
    real(dp) :: psi
    psi = depth - h
    value = passing(self, psi, 0.0_dp, 1) &
        + panel(self, reflected, sqrt(max(-psi, 0.0_dp)), sqrt(max(h, 0.0_dp))) &
        + trapped_density(self, -psi) + photo_density(self, wall, -psi, depth) - ions(self, -psi)
  contains
    real(dp) function reflected(v)
      real(dp), intent(in) :: v
      reflected = wind(self, psi + v*v, 1)
    end function reflected
  end function upstream_edge_excess

  !> Electron excess between the wall and a valley at depth, h above the valley.
  pure real(dp) function surface_excess(self, h, depth, wall) result(value)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: h, depth, wall
    real(dp) :: potential
    potential = h - depth
    value = passing(self, depth - h, depth, 1) + photo_density(self, wall, potential) &
        + photo_density(self, wall, potential, high=depth) - ions(self, potential)
  end function surface_excess

  !> Outward and inward replacement targets per ion density at far energy E; negative energy uses the zero-speed
  !! value, and below an outer valley of depth outer_depth (> 0) the reflected orbits mix linearly.
  pure subroutine replacement_targets(self, energy, outer_depth, outward, inward)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: energy, outer_depth
    real(dp), intent(out) :: outward, inward
    real(dp) :: e, exchange
    e = max(energy, 0.0_dp)
    call wind_pair(self, e, outward, inward)
    if (outer_depth > 0.0_dp) then
      exchange = 0.5_dp*min(max(1.0_dp - e/outer_depth, 0.0_dp), 1.0_dp)*(inward - outward)
      outward = outward + exchange
      inward = inward - exchange
    end if
  end subroutine replacement_targets

  !> Depth intervals [lows(k), highs(k)] [V] where a valley below the prescribed wall potential is electron rich
  !! (positive excess at the valley with the emission above the barrier wall + depth escaping). The depths start at
  !! max(0, -wall) and are sampled at geometrically spaced offsets from 1e-4 V past the reservoir temperatures and the
  !! emission energies that carry flux, so an electron-poor shallow valley does not hide a deeper electron-rich one.
  !! A finite sample can miss narrow intervals.
  subroutine rich_valleys(self, wall, lows, highs)
    class(fixed_orbits), intent(in) :: self
    real(dp), intent(in) :: wall
    real(dp), allocatable, intent(out) :: lows(:), highs(:)
    integer, parameter :: samples = 400
    real(dp), parameter :: first_offset = 1e-4_dp
    real(dp) :: lo, span, energy, left, right, f_left, f_right, root
    integer :: i
    logical :: ok
    allocate (lows(0), highs(0))
    lo = max(0.0_dp, -wall)
    span = 1.0_dp
    do while (valley(lo + span) > 0.0_dp .and. span < 1e4_dp)
      span = 2.0_dp*span
    end do
    span = max(span, 10.0_dp*maxval(self%electrons%temperature_ev))
    if (self%source > 0.0_dp) then
      call self%emission%barrier(1e-12_dp*self%source, energy, ok)
      if (ok) span = max(span, energy - wall - lo)
    end if
    span = max(span, 10.0_dp*first_offset)
    left = lo
    f_left = valley(lo)
    if (f_left > 0.0_dp) lows = [lo]
    do i = 1, samples
      right = lo + first_offset*(span/first_offset)**(real(i - 1, dp)/real(samples - 1, dp))
      f_right = valley(right)
      if (ieee_finite(f_left) .and. ieee_finite(f_right)) then
        if ((f_left > 0.0_dp) .neqv. (f_right > 0.0_dp)) then
          call brent_root(valley, left, right, 1e-14_dp, root, ok, f_left, f_right)
          if (.not. ok) root = 0.5_dp*(left + right)
          if (f_left > 0.0_dp) then
            highs = [highs, root]
          else
            lows = [lows, root]
          end if
        end if
      end if
      left = right
      f_left = f_right
    end do
    if (size(highs) < size(lows)) highs = [highs, lo + span]
  contains
    real(dp) function valley(d)
      real(dp), intent(in) :: d
      valley = upstream_edge_excess(self, 0.0_dp, d, wall)
    end function valley

    logical function ieee_finite(x)
      real(dp), intent(in) :: x
      ieee_finite = abs(x) <= huge(x)
    end function ieee_finite
  end subroutine rich_valleys

  !> Relax a phase-space density toward target over an optical distance.
  pure elemental real(dp) function relax(initial, target, distance) result(value)
    real(dp), intent(in) :: initial, target, distance
    value = initial + (target - initial)*(-expm1(-distance))
  end function relax

  !> Density returning after an outward leg to turning_tau and back to tau.
  pure elemental real(dp) function returning(initial, out_target, in_target, turning_tau, tau) result(value)
    real(dp), intent(in) :: initial, out_target, in_target, turning_tau, tau
    value = relax(relax(initial, out_target, turning_tau), in_target, turning_tau - tau)
  end function returning

  pure elemental real(dp) function expm1(x) result(value)
    real(dp), intent(in) :: x
    if (abs(x) < 1e-5_dp) then
      value = x*(1.0_dp + x*(0.5_dp + x*(1.0_dp/6.0_dp + x/24.0_dp)))
    else
      value = exp(x) - 1.0_dp
    end if
  end function expm1

end module sheath_model_fixed_orbits
