! SPDX-License-Identifier: MIT
!> Electron moments on a quasi-neutral outer profile with electron replacement (port of _outer_kinetics.py).
!! The outer potential is linear in the distance tau between nodes, starting at the sheath edge (tau = 0), and
!! returns linearly to the far 0 V over a tail. Along an orbit the phase density relaxes toward its replacement target
!! as exp(-theta). With residence-time replacement the rate is fixed in time, theta = int sqrt(T_ref) dtau /
!! sqrt(E + phi), so a slow orbit is replaced over a shorter distance than a fast one; with distance replacement the
!! rate is fixed per length, theta = int dtau along the path, the same for every orbit. A time share a between 0 and 1
!! on a segment mixes the two, theta = int [(1 - a) + a sqrt(T_ref) / sqrt(E + phi)] dtau. The targets are the far
!! outward and inward distributions for a far normal energy E >= 0 and the far zero-speed value below. A profile with
!! amplitudes multiplies the targets of every electron but the incoming far ones by an amplitude per segment.
!!
!! Every orbit is classified on the profile. Its accessible interval around a node ends at a turning point or, toward
!! the wall, at the sheath edge, and away from the wall at a turning point or the far reservoir. At the edge an orbit
!! with E >= -floor (floor: the lowest sheath potential) comes from and goes to the wall, so it leaves with the wall
!! emission; a lower one turns inside the collisionless sheath and comes back unchanged. An orbit closed on both sides
!! carries the periodic solution of the two replacement legs.
!!
!! Units follow fixed_orbits: densities per far ion density, speeds in sqrt(eV), energies in eV.
module sheath_model_outer_kinetics
  use sheath_model_constants, only: dp, pi
  use sheath_model_fixed_orbits, only: fixed_orbits
  use sheath_model_quadrature, only: gauss_legendre_unit, sort_unique
  implicit none
  private
  public :: outer_returns, profile_returns, local_returns, segment_exponent

  integer, parameter :: panel_order = 8
  integer, parameter :: table_points = 8

  !> Return law of the electrons entering the sheath at its edge: the outer profile, or the local closure (local).
  !! Orbits with E < -floor turn inside the sheath; above top every far inward electron reaches the sheath unchanged.
  !! cuts are the energies where the return law has a kink, at most top. share is the time share of each segment.
  !!
  !! With scaled, amplitude(k) multiplies, between nodes k and k + 1, the replacement target of the outward electrons
  !! with E >= 0 and of both legs with E < 0 (the band bound to the wall side). The incoming far electrons (inward,
  !! E >= 0) keep their far target, and so does every electron on the tail beyond the last node (amplitude 1 there).
  !! With every amplitude 1 the moments are those of the profile without amplitudes. high_left marks the segments
  !! whose higher end is toward the wall: the accessible part of a segment with a turning point lies on that side.
  type :: outer_returns
    logical :: local = .false.
    logical :: scaled = .false.
    real(dp) :: eta = 0.0_dp
    real(dp) :: wall = 0.0_dp, floor = 0.0_dp, top = 0.0_dp, turning_top = 0.0_dp
    real(dp), allocatable :: tau(:), potential(:), low(:), high(:), dtau(:), share(:), cuts(:), amplitude(:)
    logical, allocatable :: high_left(:)
    real(dp) :: px(panel_order) = 0.0_dp, pw(panel_order) = 0.0_dp
  contains
    procedure :: legs
    procedure :: edge_return
    procedure :: returning_density
    procedure :: wall_flux
    procedure :: return_table
    procedure :: node_density
    procedure :: node_fluxes
  end type outer_returns

contains

  !> Replacement exponent of one linear segment between the potentials low and high for far energy E, with the time
  !! share of the segment. With residence-time replacement (share 1) a crossed segment contributes
  !! 2 c dtau / (sqrt(E+low) + sqrt(E+high)) and one with a turning point the time from it to the high end,
  !! 2 c dtau sqrt(E+high) / (high-low); with distance replacement (share 0) they contribute dtau and the length from
  !! the turning point, dtau (E+high) / (high-low). A share in between weights the two. An inaccessible segment
  !! contributes nothing.
  elemental real(dp) function segment_exponent(energy, low, high, dtau, clock, share) result(theta)
    real(dp), intent(in) :: energy, low, high, dtau, clock, share
    real(dp) :: k0, k1, length, time
    k0 = energy + low
    k1 = energy + high
    if (share == 0.0_dp) then
      if (k0 >= 0.0_dp) then
        theta = dtau
      else if (k1 > 0.0_dp) then
        theta = dtau*k1/max(high - low, 1e-150_dp)
      else
        theta = 0.0_dp
      end if
      return
    end if
    ! An orbit at rest on a flat segment stays there: the floors make its exponent huge but finite.
    if (k0 >= 0.0_dp) then
      length = dtau
      time = 2.0_dp*clock*dtau/max(sqrt(k0) + sqrt(max(k1, 0.0_dp)), 1e-150_dp)
    else if (k1 > 0.0_dp) then
      length = dtau*k1/max(high - low, 1e-150_dp)
      time = 2.0_dp*clock*dtau*sqrt(k1)/max(high - low, 1e-150_dp)
    else
      theta = 0.0_dp
      return
    end if
    if (share == 1.0_dp) then
      theta = time
    else
      theta = (1.0_dp - share)*length + share*time
    end if
  end function segment_exponent

  !> Return law of the outer profile potential(tau) (from the sheath edge, tau(1) = 0) with a tail back to 0 V, for a
  !! wall potential and the lowest sheath potential floor [V]. amplitude gives the replacement targets an amplitude on
  !! every interval between nodes (size(tau) - 1 values, from the edge).
  subroutine profile_returns(model, tau, potential, tail, wall, floor, returns, amplitude)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: tau(:), potential(:), tail, wall, floor
    type(outer_returns), intent(out) :: returns
    real(dp), intent(in), optional :: amplitude(:)
    real(dp), allocatable :: ends(:), cuts(:)
    integer :: n
    n = size(potential)
    returns%tau = tau
    returns%potential = potential
    ends = [potential, 0.0_dp]
    returns%low = min(ends(:n), ends(2:))
    returns%high = max(ends(:n), ends(2:))
    ! Distances are lengths along the path, also for an intermediate collocation iterate that folds back.
    returns%dtau = [abs(tau(2:) - tau(:n - 1)), tail]
    returns%share = model%time_share(returns%low, returns%high)
    if (present(amplitude)) then
      returns%scaled = .true.
      returns%amplitude = [amplitude, 1.0_dp]
      returns%high_left = ends(:n) >= ends(2:)
    end if
    returns%wall = wall
    returns%floor = floor
    ! Highest far energy that turns in the outer region, and the highest one with any kink.
    returns%turning_top = max(0.0_dp, -minval(potential))
    returns%top = max(returns%turning_top, -floor)
    cuts = [-potential, 0.0_dp, -floor]
    cuts = [cuts, model%emission%breaks(wall, minval(cuts), returns%top)]
    returns%cuts = sort_unique(pack(cuts, cuts <= returns%top))
    call gauss_legendre_unit(panel_order, returns%px, returns%pw)
  end subroutine profile_returns

  !> Local closure: an emitted electron that turns in the outer region returns as the fraction eta of the far
  !! zero-speed value and 1 - eta of its own emission; an orbit closed between the sheath and the outer region holds
  !! the far zero-speed value, and every far electron reaches the sheath unchanged.
  subroutine local_returns(model, wall, floor, eta, returns)
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: wall, floor, eta
    type(outer_returns), intent(out) :: returns
    real(dp), allocatable :: cuts(:)
    returns%local = .true.
    returns%eta = eta
    returns%wall = wall
    returns%floor = floor
    returns%turning_top = 0.0_dp
    returns%top = max(0.0_dp, -floor)
    cuts = [0.0_dp, -floor]
    returns%cuts = sort_unique([cuts, model%emission%breaks(wall, minval(cuts), returns%top)])
    call gauss_legendre_unit(panel_order, returns%px, returns%pw)
  end subroutine local_returns

  !> Outward and inward phase densities at a node for a far energy the node can reach.
  subroutine legs(self, model, energy, node, outward, inward)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: energy
    integer, intent(in) :: node
    real(dp), intent(out) :: outward, inward
    real(dp) :: before, after, outward_target, inward_target, decay, start, turned
    integer :: k
    logical :: from_edge, far
    if (self%scaled) then
      call scaled_legs(self, model, energy, node, outward, inward)
      return
    end if
    ! Toward the wall the interval ends at the last turning point before the node, or at the sheath edge.
    before = 0.0_dp
    from_edge = .true.
    do k = node - 1, 1, -1
      before = before + segment_exponent(energy, self%low(k), self%high(k), self%dtau(k), model%clock, self%share(k))
      if (energy + self%low(k) < 0.0_dp) then
        from_edge = .false.
        exit
      end if
    end do
    ! Away from the wall it ends at the first turning point, or the orbit reaches the far reservoir.
    after = 0.0_dp
    far = .true.
    do k = node, size(self%low)
      after = after + segment_exponent(energy, self%low(k), self%high(k), self%dtau(k), model%clock, self%share(k))
      if (energy + self%low(k) < 0.0_dp) then
        far = .false.
        exit
      end if
    end do
    call model%targets(energy, outward_target, inward_target)
    if (far) then
      after = 0.0_dp
      decay = 0.0_dp
    else
      decay = exp(-(before + after))
    end if
    if (from_edge .and. energy >= -self%floor) then
      start = model%photo(energy, self%wall)
    else if (far) then
      start = inward_target
    else
      ! A closed orbit (between two turning points, or a turning point and a sheath reflection) repeats both legs.
      start = (inward_target + outward_target*decay)/(1.0_dp + decay)
    end if
    outward = outward_target + (start - outward_target)*exp(-before)
    if (far) then
      inward = inward_target
    else
      turned = outward_target + (start - outward_target)*decay
      inward = inward_target + (turned - inward_target)*exp(-after)
    end if
  end subroutine legs

  !> legs of a profile with amplitudes: one node of sweep.
  subroutine scaled_legs(self, model, energy, node, outward, inward)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: energy
    integer, intent(in) :: node
    real(dp), intent(out) :: outward, inward
    real(dp) :: all_outward(size(self%potential)), all_inward(size(self%potential))
    call sweep(self, model, energy, all_outward, all_inward)
    outward = all_outward(node)
    inward = all_inward(node)
  end subroutine scaled_legs

  !> Outward and inward phase densities at every node for a far energy on a profile with amplitudes; a node the energy
  !! does not reach holds an unused value. The orbit is followed by three sweeps over the segments: the outward leg as
  !! an affine function of the value it starts with, the inward leg as one of the value at its far end, and then the
  !! two ends of each accessible interval are closed (wall emission, sheath reflection or turning point on the wall
  !! side; far reservoir or turning point on the other).
  subroutine sweep(self, model, energy, outward, inward)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: energy
    real(dp), intent(out) :: outward(:), inward(:)
    real(dp), dimension(size(self%dtau)) :: decay, gain_out, gain_in, a_node, b_node, a_turn, b_turn, c_node, d_node, &
        c_turn, d_turn, a_far_node, b_far_node
    logical, dimension(size(self%dtau)) :: crossed, far_node
    real(dp) :: theta, gain, outward_target, inward_target, a, b, c, d, a_far, b_far, next_a, next_b, next_c, next_d, &
        photo, c_left, d_left, start, turned
    integer :: n, k
    logical :: far, from_wall
    n = size(self%dtau)
    call model%targets(energy, outward_target, inward_target)
    do k = 1, n
      theta = segment_exponent(energy, self%low(k), self%high(k), self%dtau(k), model%clock, self%share(k))
      crossed(k) = energy + self%low(k) >= 0.0_dp
      decay(k) = exp(-theta)
      gain = one_minus_exp(theta)
      gain_out(k) = self%amplitude(k)*outward_target*gain
      gain_in(k) = merge(self%amplitude(k), 1.0_dp, energy < 0.0_dp)*inward_target*gain
    end do
    ! Outward: value = a x + b with x the value where the accessible interval starts on the wall side.
    a = 1.0_dp
    b = 0.0_dp
    do k = 1, n
      a_node(k) = a
      b_node(k) = b
      next_a = a*decay(k)
      next_b = b*decay(k) + gain_out(k)
      a_turn(k) = 0.0_dp
      b_turn(k) = 0.0_dp
      if (crossed(k)) then
        a = next_a
        b = next_b
      else if (self%high_left(k)) then
        ! The outward leg ends at a turning point of this segment.
        a_turn(k) = next_a
        b_turn(k) = next_b
        a = 1.0_dp
        b = 0.0_dp
      else
        ! An accessible interval starts at a turning point of this segment.
        a = decay(k)
        b = gain_out(k)
      end if
    end do
    ! Inward: value = c y + d with y the value where the inward leg starts (far reservoir or outer turning point).
    c = 1.0_dp
    d = 0.0_dp
    far = .true.
    a_far = 0.0_dp
    b_far = 0.0_dp
    do k = n, 1, -1
      next_c = c*decay(k)
      next_d = d*decay(k) + gain_in(k)
      c_turn(k) = 0.0_dp
      d_turn(k) = 0.0_dp
      if (crossed(k)) then
        c = next_c
        d = next_d
      else if (self%high_left(k)) then
        ! The inward leg starts where the outward leg turned in this segment.
        c = decay(k)
        d = gain_in(k)
        far = .false.
        a_far = a_turn(k)
        b_far = b_turn(k)
      else
        ! The inward leg ends at a turning point of this segment.
        c_turn(k) = next_c
        d_turn(k) = next_d
        c = 1.0_dp
        d = 0.0_dp
        far = .false.
        a_far = 0.0_dp
        b_far = 0.0_dp
      end if
      c_node(k) = c
      d_node(k) = d
      far_node(k) = far
      a_far_node(k) = a_far
      b_far_node(k) = b_far
    end do
    ! Wall side of each accessible interval: the wall emission (E >= -floor), a reflection inside the sheath, or a
    ! turning point. A closed orbit repeats both legs.
    photo = model%photo(energy, self%wall)
    from_wall = energy >= -self%floor
    c_left = c_node(1)
    d_left = d_node(1)
    do k = 1, n
      if (from_wall) then
        start = photo
      else if (far_node(k)) then
        start = c_left*inward_target + d_left
      else
        start = (c_left*b_far_node(k) + d_left)/max(1.0_dp - c_left*a_far_node(k), 1e-300_dp)
      end if
      if (far_node(k)) then
        turned = inward_target
      else
        turned = a_far_node(k)*start + b_far_node(k)
      end if
      outward(k) = a_node(k)*start + b_node(k)
      inward(k) = c_node(k)*turned + d_node(k)
      ! A turning point in the segment after this node starts the interval of the next one.
      if (.not. crossed(k)) then
        from_wall = .false.
        c_left = c_turn(k)
        d_left = d_turn(k)
      end if
    end do
  end subroutine sweep

  !> 1 - exp(-x) without cancellation for small x >= 0.
  pure real(dp) function one_minus_exp(x) result(value)
    real(dp), intent(in) :: x
    if (x < 1e-3_dp) then
      value = x*(1.0_dp - x/2.0_dp*(1.0_dp - x/3.0_dp*(1.0_dp - x/4.0_dp*(1.0_dp - x/5.0_dp))))
    else
      value = 1.0_dp - exp(-x)
    end if
  end function one_minus_exp

  !> Inward phase density entering the sheath at its edge for far energy E.
  real(dp) function edge_return(self, model, energy) result(value)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: energy
    real(dp) :: outward, trapped
    if (self%local) then
      trapped = model%wind(0.0_dp, 1)
      if (energy < -self%floor) then
        value = trapped
      else if (energy < 0.0_dp) then
        value = (1.0_dp - self%eta)*model%photo(energy, self%wall) + self%eta*trapped
      else
        value = model%wind(energy, 1)
      end if
      return
    end if
    call self%legs(model, energy, 1, outward, value)
  end function edge_return

  !> Density at a sheath potential [V] of the edge return for E >= low_energy, counted twice below double_below.
  real(dp) function returning_density(self, model, potential, low_energy, double_below) result(value)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: potential, low_energy, double_below
    real(dp), allocatable :: speeds(:)
    real(dp) :: low, width, angle, speed, weight, energy
    integer :: i, j
    low = max(low_energy, -potential)
    ! Cuts below the lowest energy of the potential give empty panels.
    speeds = sqrt(max([low, max(self%cuts, low)] + potential, 0.0_dp))
    value = 0.0_dp
    do i = 1, size(speeds) - 1
      width = speeds(i + 1) - speeds(i)
      if (width <= 0.0_dp) cycle
      do j = 1, panel_order
        angle = 0.5_dp*pi*self%px(j)
        speed = speeds(i) + width*sin(angle)**2
        weight = width*pi*sin(angle)*cos(angle)*self%pw(j)
        energy = speed*speed - potential
        if (energy < double_below) weight = 2.0_dp*weight
        value = value + weight*self%edge_return(model, energy)
      end do
    end do
    value = value + model%passing(-potential, self%top, 1)
  end function returning_density

  !> Electron flux reaching the wall, per far ion density and speed unit.
  real(dp) function wall_flux(self, model) result(value)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    real(dp), allocatable :: energies(:)
    energies = [-self%floor, pack(self%cuts, self%cuts > -self%floor)]
    value = 0.5_dp*energy_integral(self, model, energies) + model%influx(self%top)
  end function wall_flux

  !> Far energies [eV] and edge-return phase densities of the electrons that turn in the outer region, and the
  !! normalized number flux (1/2 int g dE) between consecutive energies. Empty when no emitted electron turns there.
  subroutine return_table(self, model, energy, phase, interval_flux)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    real(dp), allocatable, intent(out) :: energy(:), phase(:), interval_flux(:)
    real(dp), allocatable :: edges(:)
    real(dp) :: top
    integer :: i, k, m
    top = self%turning_top
    if (top <= -self%floor) then
      allocate (energy(0), phase(0), interval_flux(0))
      return
    end if
    edges = [-self%floor, pack(self%cuts, self%cuts > -self%floor .and. self%cuts < top), top]
    m = size(edges) - 1
    allocate (energy(m*table_points + 1))
    do i = 1, m
      do k = 0, table_points - 1
        energy((i - 1)*table_points + k + 1) = edges(i) + (edges(i + 1) - edges(i)) &
            *sin(pi*real(k, dp)/real(2*table_points, dp))**2
      end do
    end do
    energy(size(energy)) = top
    allocate (phase(size(energy)), interval_flux(size(energy) - 1))
    do i = 1, size(energy)
      phase(i) = self%edge_return(model, energy(i))
    end do
    do i = 1, size(interval_flux)
      interval_flux(i) = 0.5_dp*energy_integral(self, model, energy(i:i + 1))
    end do
  end subroutine return_table

  !> Integral of the edge return over far energy between consecutive energies (sine-mapped Gauss panels).
  real(dp) function energy_integral(self, model, energies) result(value)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    real(dp), intent(in) :: energies(:)
    real(dp) :: width, angle
    integer :: i, j
    value = 0.0_dp
    do i = 1, size(energies) - 1
      width = energies(i + 1) - energies(i)
      if (width <= 0.0_dp) cycle
      do j = 1, panel_order
        angle = 0.5_dp*pi*self%px(j)
        value = value + width*pi*sin(angle)*cos(angle)*self%pw(j) &
            *self%edge_return(model, energies(i) + width*sin(angle)**2)
      end do
    end do
  end function energy_integral

  !> Electron density at an outer node.
  real(dp) function node_density(self, model, node) result(value)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    integer, intent(in) :: node
    real(dp), allocatable :: speeds(:)
    real(dp) :: potential, width, angle, speed, weight, energy, outward, inward, base, theta
    integer :: i, j, k
    if (self%scaled) then
      value = scaled_density(self, model, node)
      return
    end if
    potential = self%potential(node)
    speeds = sqrt(max([-potential, pack(self%cuts, self%cuts > -potential)] + potential, 0.0_dp))
    value = 0.0_dp
    do i = 1, size(speeds) - 1
      width = speeds(i + 1) - speeds(i)
      if (width <= 0.0_dp) cycle
      do j = 1, panel_order
        angle = 0.5_dp*pi*self%px(j)
        speed = speeds(i) + width*sin(angle)**2
        weight = width*pi*sin(angle)*cos(angle)*self%pw(j)
        call self%legs(model, speed*speed - potential, node, outward, inward)
        value = value + weight*(outward + inward)
      end do
    end do
    ! Above the cut energies every orbit runs from the wall to the far reservoir: only the emission relaxes.
    base = sqrt(max(self%top + potential, 0.0_dp))
    do j = 1, size(model%tail_q)
      speed = base + model%tail_q(j)
      energy = speed*speed - potential
      theta = 0.0_dp
      do k = 1, node - 1
        theta = theta + segment_exponent(energy, self%low(k), self%high(k), self%dtau(k), model%clock, self%share(k))
      end do
      value = value + model%tail_w(j)*(model%photo(energy, self%wall) - model%wind(energy, -1))*exp(-theta)
    end do
    value = value + model%passing(-potential, self%top, 1) + model%passing(-potential, self%top, -1)
  end function node_density

  !> node_density of a profile with amplitudes.
  real(dp) function scaled_density(self, model, node) result(value)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    integer, intent(in) :: node
    real(dp), allocatable :: speeds(:)
    real(dp) :: outward(size(self%potential)), inward(size(self%potential))
    real(dp) :: potential, width, angle, speed, weight, energy, base
    integer :: i, j
    potential = self%potential(node)
    speeds = sqrt(max([-potential, pack(self%cuts, self%cuts > -potential)] + potential, 0.0_dp))
    value = 0.0_dp
    do i = 1, size(speeds) - 1
      width = speeds(i + 1) - speeds(i)
      if (width <= 0.0_dp) cycle
      do j = 1, panel_order
        angle = 0.5_dp*pi*self%px(j)
        speed = speeds(i) + width*sin(angle)**2
        weight = width*pi*sin(angle)*cos(angle)*self%pw(j)
        call sweep(self, model, speed*speed - potential, outward, inward)
        value = value + weight*(outward(node) + inward(node))
      end do
    end do
    ! Above the cut energies the incoming far electrons keep their far value.
    base = sqrt(max(self%top + potential, 0.0_dp))
    do j = 1, size(model%tail_q)
      speed = base + model%tail_q(j)
      energy = speed*speed - potential
      call sweep(self, model, energy, outward, inward)
      value = value + model%tail_w(j)*(outward(node) - model%wind(energy, -1))
    end do
    value = value + model%passing(-potential, self%top, 1) + model%passing(-potential, self%top, -1)
  end function scaled_density

  !> Net electron flux toward the wall at every node, 1/2 int (inward - outward) dE over the far energies the node
  !! reaches, per far ion density and speed unit. The flux needs no speed weight, so one set of far-energy panels
  !! between the cut energies serves every node; -potential of each node is a cut, so a panel lies wholly above or
  !! below it. Per energy the segment exponents are summed once and every node takes its legs from the sums.
  subroutine node_fluxes(self, model, flux)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    real(dp), allocatable, intent(out) :: flux(:)
    real(dp), allocatable :: times(:), prefix(:)
    integer, allocatable :: left(:), right(:)
    real(dp) :: width, angle, energy, weight, outward_target, inward_target, photo, before, after, decay, start, &
        turned, outward, inward, speed, theta, wind_in, wind_out
    integer :: n, i, j, k, last
    logical :: far
    n = size(self%potential)
    if (self%scaled) then
      call scaled_fluxes(self, model, flux)
      return
    end if
    allocate (flux(n), times(n), prefix(n + 1), left(n), right(n))
    flux = 0.0_dp
    do i = 1, size(self%cuts) - 1
      width = self%cuts(i + 1) - self%cuts(i)
      if (width <= 0.0_dp) cycle
      do j = 1, panel_order
        angle = 0.5_dp*pi*self%px(j)
        energy = self%cuts(i) + width*sin(angle)**2
        weight = width*pi*sin(angle)*cos(angle)*self%pw(j)
        times = segment_exponent(energy, self%low, self%high, self%dtau, model%clock, self%share)
        prefix(1) = 0.0_dp
        do k = 1, n
          prefix(k + 1) = prefix(k) + times(k)
        end do
        ! Last turning segment before each node (0: the sheath edge) and the first one at or after it (n + 1: far).
        last = 0
        do k = 1, n
          left(k) = last
          if (energy + self%low(k) < 0.0_dp) last = k
        end do
        last = n + 1
        do k = n, 1, -1
          if (energy + self%low(k) < 0.0_dp) last = k
          right(k) = last
        end do
        call model%targets(energy, outward_target, inward_target)
        photo = model%photo(energy, self%wall)
        do k = 1, n
          if (self%cuts(i) < -self%potential(k) - 1e-12_dp*(1.0_dp + abs(self%potential(k)))) cycle
          before = prefix(k) - prefix(max(left(k), 1))
          far = right(k) > n
          if (far) then
            after = 0.0_dp
            decay = 0.0_dp
          else
            after = prefix(right(k) + 1) - prefix(k)
            decay = exp(-(before + after))
          end if
          if (left(k) == 0 .and. energy >= -self%floor) then
            start = photo
          else if (far) then
            start = inward_target
          else
            start = (inward_target + outward_target*decay)/(1.0_dp + decay)
          end if
          outward = outward_target + (start - outward_target)*exp(-before)
          if (far) then
            inward = inward_target
          else
            turned = outward_target + (start - outward_target)*decay
            inward = inward_target + (turned - inward_target)*exp(-after)
          end if
          flux(k) = flux(k) + 0.5_dp*weight*(inward - outward)
        end do
      end do
    end do
    ! Above the cut energies every orbit runs from the wall to the far reservoir: only the emission relaxes.
    do j = 1, size(model%tail_q)
      speed = model%tail_q(j)
      energy = self%top + speed*speed
      photo = model%photo(energy, self%wall)
      wind_in = model%wind(energy, 1)
      wind_out = model%wind(energy, -1)
      theta = 0.0_dp
      do k = 1, n
        flux(k) = flux(k) + model%tail_w(j)*speed*(wind_in - wind_out - (photo - wind_out)*exp(-theta))
        theta = theta + segment_exponent(energy, self%low(k), self%high(k), self%dtau(k), model%clock, self%share(k))
      end do
    end do
  end subroutine node_fluxes

  !> node_fluxes of a profile with amplitudes.
  subroutine scaled_fluxes(self, model, flux)
    class(outer_returns), intent(in) :: self
    type(fixed_orbits), intent(in) :: model
    real(dp), allocatable, intent(out) :: flux(:)
    real(dp) :: outward(size(self%potential)), inward(size(self%potential))
    real(dp) :: width, angle, weight, speed
    integer :: n, i, j, k
    n = size(self%potential)
    allocate (flux(n))
    flux = 0.0_dp
    do i = 1, size(self%cuts) - 1
      width = self%cuts(i + 1) - self%cuts(i)
      if (width <= 0.0_dp) cycle
      do j = 1, panel_order
        angle = 0.5_dp*pi*self%px(j)
        weight = width*pi*sin(angle)*cos(angle)*self%pw(j)
        call sweep(self, model, self%cuts(i) + width*sin(angle)**2, outward, inward)
        do k = 1, n
          if (self%cuts(i) < -self%potential(k) - 1e-12_dp*(1.0_dp + abs(self%potential(k)))) cycle
          flux(k) = flux(k) + 0.5_dp*weight*(inward(k) - outward(k))
        end do
      end do
    end do
    do j = 1, size(model%tail_q)
      speed = model%tail_q(j)
      call sweep(self, model, self%top + speed*speed, outward, inward)
      flux = flux + model%tail_w(j)*speed*(inward - outward)
    end do
  end subroutine scaled_fluxes

end module sheath_model_outer_kinetics
