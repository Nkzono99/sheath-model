! SPDX-License-Identifier: MIT
!> Cold ions on a newly open line. Both reservoirs see the same field.
!! Electrons adjust to each new ion density through solve_arrival_wake.
module sheath_model_wake_evolution
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, qe, eps0
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  use sheath_model_field_line, only: field_line_input, validate_field_wind, log_density
  use sheath_model_wake_arrival, only: arrival_wake_result, solve_arrival_wake
  use sheath_model_wake_trace, only: interpolate_wake_field
  implicit none
  private
  public :: arrival_evolution, evolve_arrival_wake

  type :: arrival_evolution
    ! (cell, X), except for the field at faces and the column per X.
    real(dp), allocatable :: potential_v(:, :), field_v_m(:, :)
    real(dp), allocatable :: ion_source_m3(:, :), ion_field_v_m(:, :)
    real(dp), allocatable :: plus_density_m3(:, :), minus_density_m3(:, :)
    real(dp), allocatable :: plus_flux_m2_s(:, :), minus_flux_m2_s(:, :)
    real(dp), allocatable :: electron_density_m3(:, :), inward_electron_m3(:, :), electron_flux_m2_s(:, :)
    real(dp), allocatable :: escaped_column_m2(:)
    ! With a finite front, follow the first +Y marker even after Y=0.
    real(dp), allocatable :: front_y_r(:), front_velocity_mps(:)
    real(dp) :: min_stretch = 1, max_gauss_error = 0, max_mass_error = 0
    ! X=0 denotes no crossing. Count columns in strips with negative dY/dz.
    real(dp) :: first_fold_x_r = 0, max_inverted_fraction = 0
    integer :: steps = 0
  end type

  ! One Lagrangian sheet suffices by symmetry. z labels initial positions.
  ! Y = y(z,X), v = dY/dX = v_parallel/U and rho(z) = n(z,1)/n0.
  type :: cold_sheet
    real(dp), allocatable :: z(:), y(:), v(:), rho(:)
    real(dp) :: column
  end type

contains
  !> Estimate the limit of the quasi-neutral simple wave on the opening
  !! line. As in the planar front estimate (Mora, PRL 90, 185002), compare
  !! the local Debye length with the density scale length. Here the latter
  !! follows from the circular tangent, ell = M*(Y-1/Y)/2 - 1.
  !! lambda_D/L_n decreases strictly up to the fan head. A zero result
  !! means that even the head is outside the requested range.
  pure real(dp) function front_position(wind, mach, ratio) result(front)
    type(field_line_input), intent(in) :: wind
    real(dp), intent(in) :: mach, ratio
    real(dp) :: lo, hi, mid, scale, test
    integer :: j
    scale = log(sqrt(eps0*wind%electron_temperature_ev/(qe*wind%density_m3))/wind%radius_m) &
        + log(mach/2) - log(ratio)
    lo = 0
    hi = sqrt(1 + 1/mach**2) + 1/mach
    front = 0
    if (scale + log(1 + 1/hi**2) >= 0) return
    do j = 1, 64
      mid = (lo + hi)/2
      test = scale + log(1 + 1/mid**2) - log_density(mach, 1._dp, mid)/2
      if (test > 0) then
        lo = mid
      else
        hi = mid
      end if
    end do
    front = (lo + hi)/2
  end function

  subroutine initialize(sheet, faces, mach, sub, front, wind, density, velocity)
    type(cold_sheet), intent(out) :: sheet
    real(dp), intent(in) :: faces(:), mach, front
    integer, intent(in) :: sub
    type(field_line_input), intent(in) :: wind
    real(dp), intent(in), optional :: density(:), velocity(:)
    integer :: i, k, m, skip
    real(dp) :: ell, d
    m = (size(faces) - 1)*sub + 1
    skip = 0
    if (front > 0) then
      ! Move the nearest initial marker to the exact front. Omit the
      ! upstream extrapolation into the void without piling it at the tip.
      i = count(faces <= front)
      skip = min(m - 2, (i - 1)*sub + nint(sub*(front - faces(i))/(faces(i + 1) - faces(i))))
      m = m - skip
    end if
    allocate (sheet%z(m), sheet%y(m), sheet%v(m), sheet%rho(m))
    do k = 2, m - 1
      i = (skip + k - 1)/sub + 1
      sheet%z(k) = faces(i) + (faces(i + 1) - faces(i))*mod(skip + k - 1, sub)/sub
    end do
    sheet%z(m) = faces(size(faces))
    sheet%z(1) = front
    if (present(density)) then
      ! A prescribed state is specified at the grid faces. Subdividing
      ! its linear segments preserves both mass and integrated flux.
      do k = 1, m - 1
        i = (k - 1)/sub + 1
        d = real(mod(k - 1, sub), dp)/sub
        sheet%rho(k) = ((1 - d)*density(i) + d*density(i + 1))/wind%density_m3
        sheet%v(k) = ((1 - d)*velocity(i) + d*velocity(i + 1))/wind%speed_mps
      end do
      sheet%rho(m) = density(size(faces))/wind%density_m3
      sheet%v(m) = 0
    else
      ! No finite velocity at z=0. Start where exp(ell) underflows.
      if (front == 0) then
        d = 749/mach
        sheet%z(1) = min(.5_dp*sheet%z(2), 1/(sqrt(1 + d*d) + d))
      end if
      do k = 1, m
        ell = log_density(mach, 1._dp, sheet%z(k))
        sheet%rho(k) = exp(ell)
        sheet%v(k) = ell/mach
      end do
    end if
    sheet%y = sheet%z
    sheet%column = sum((sheet%z(2:) - sheet%z(:m - 1))*(sheet%rho(2:) + sheet%rho(:m - 1)))/2
  end subroutine

  ! Sweep from -Ymax to Ymax. Mirror the part of the upper sheet below
  ! zero to obtain the lower-reservoir stream above zero. A strip crossing
  ! zero contributes to both. Integrate linearly interpolated rho and v
  ! in z, including the quadratic term of their product.
  subroutine project(s, f, plus, minus, fp, fm, escaped, folded)
    type(cold_sheet), intent(in) :: s
    real(dp), intent(in) :: f(:)
    real(dp), intent(out) :: plus(:), minus(:), fp(:), fm(:), escaped
    logical, intent(in) :: folded
    real(dp) :: left, right, lo, hi, dy, dt, dz, t, rho, vel, mass, flux
    integer :: n, j, i, k, m
    if (folded) then
      call project_folded(s, f, plus, minus, fp, fm, escaped)
      return
    end if
    n = size(f) - 1
    m = size(s%z)
    k = 1
    do j = -n - 1, n
      if (j == 0) cycle
      i = abs(j)
      if (j == -n - 1) then
        left = min(s%y(1), -f(n + 1))
        right = -f(n + 1)
      else if (j < 0) then
        left = -f(i + 1)
        right = -f(i)
      else
        left = f(i)
        right = f(i + 1)
      end if
      mass = 0
      flux = 0
      do while (k < m)
        if (s%y(k) >= right) exit
        lo = max(left, s%y(k))
        hi = min(right, s%y(k + 1))
        if (hi > lo) then
          dy = s%y(k + 1) - s%y(k)
          dt = (hi - lo)/dy
          dz = dt*(s%z(k + 1) - s%z(k))
          t = (lo - s%y(k))/dy + dt/2
          rho = (1 - t)*s%rho(k) + t*s%rho(k + 1)
          vel = (1 - t)*s%v(k) + t*s%v(k + 1)
          mass = mass + dz*rho
          flux = flux + dz*(rho*vel + (s%rho(k + 1) - s%rho(k))*(s%v(k + 1) - s%v(k))*dt**2/12)
        end if
        if (s%y(k + 1) > right) exit
        k = k + 1
      end do
      if (j == -n - 1) then
        escaped = mass
      else if (j < 0) then
        minus(i) = mass/(right - left)
        fm(i) = -flux/(right - left)
      else
        plus(i) = mass/(right - left)
        fp(i) = flux/(right - left)
      end if
    end do
  end subroutine

  ! Collisionless continuation past a fold. A strip remains straight in
  ! phase space and retains its mass, even when the order of its two ends
  ! in Y reverses. Split each strip at the signed faces it crosses. The
  ! integration variable is its initial label; never divide by a signed
  ! Jacobian or merge velocities of different strips in the particle push.
  subroutine project_folded(s, f, plus, minus, fp, fm, escaped)
    type(cold_sheet), intent(in) :: s
    real(dp), intent(in) :: f(:)
    real(dp), intent(out) :: plus(:), minus(:), fp(:), fm(:), escaped
    real(dp) :: edge(-size(plus):size(plus)), left, right, lo, hi, width
    real(dp) :: dt, dz, t, rho, vel, mass, flux
    integer :: j, k, n
    n = size(plus)
    edge(0:n) = f
    edge(-n:-1) = -f(n + 1:2:-1)
    plus = 0
    minus = 0
    fp = 0
    fm = 0
    escaped = 0
    j = 0
    do k = 1, size(s%z) - 1
      lo = min(s%y(k), s%y(k + 1))
      hi = max(s%y(k), s%y(k + 1))
      width = hi - lo
      ! Walk from the previous cell. Outside cells are -n-1 and n.
      do while (j >= -n)
        if (edge(j) <= lo) exit
        j = j - 1
      end do
      do while (j < n)
        if (edge(j + 1) > lo) exit
        j = j + 1
      end do
      left = lo
      do
        right = hi
        if (j < n) right = min(hi, edge(j + 1))
        if (width > 0) then
          dt = (right - left)/width
          t = ((left - lo)/width + (right - lo)/width)/2
          if (s%y(k) > s%y(k + 1)) t = 1 - t
        else
          ! Exactly collapsed strip. Treat it as a point mass.
          dt = 1
          t = .5_dp
        end if
        dz = dt*(s%z(k + 1) - s%z(k))
        rho = (1 - t)*s%rho(k) + t*s%rho(k + 1)
        vel = (1 - t)*s%v(k) + t*s%v(k + 1)
        mass = dz*rho
        flux = dz*(rho*vel + (s%rho(k + 1) - s%rho(k))*(s%v(k + 1) - s%v(k))*dt**2/12)
        if (j < -n .or. j == n) then
          escaped = escaped + mass
        else if (width == 0 .and. lo == 0) then
          plus(1) = plus(1) + mass/2
          minus(1) = minus(1) + mass/2
          fp(1) = fp(1) + flux/2
          fm(1) = fm(1) - flux/2
        else if (j < 0) then
          minus(-j) = minus(-j) + mass
          fm(-j) = fm(-j) - flux
        else
          plus(j + 1) = plus(j + 1) + mass
          fp(j + 1) = fp(j + 1) + flux
        end if
        if (right >= hi) exit
        left = right
        j = j + 1
      end do
    end do
    do j = 1, n
      width = f(j + 1) - f(j)
      plus(j) = plus(j)/width
      minus(j) = minus(j)/width
      fp(j) = fp(j)/width
      fm(j) = fm(j)/width
    end do
  end subroutine

  !> Average cell values to faces with volume weights, then back to cells.
  !! The operator S preserves the column and is self-adjoint in the cell
  !! volumes: sum(h*n*S(phi)) = sum(h*S(n)*phi). On a uniform grid its
  !! stencil [1,2,1]/4 cancels the alternating grid mode. Use S for both
  !! the charge passed to Poisson and the potential acting on the ions.
  !! Each pass adds h**2/2 to the variance of the interior averaging
  !! kernel on a uniform grid. Apply equal powers for charge and force.
  pure subroutine transfer_cells(h, value, passes, averaged)
    real(dp), intent(in) :: h(:), value(:)
    integer, intent(in) :: passes
    real(dp), intent(out) :: averaged(:)
    real(dp) :: left, right
    integer :: j, n, k
    n = size(h)
    averaged = value
    do k = 0, passes - 1
      left = averaged(1)
      do j = 1, n - 1
        right = (h(j)*averaged(j) + h(j + 1)*averaged(j + 1))/(h(j) + h(j + 1))
        averaged(j) = (left + right)/2
        left = right
      end do
      averaged(n) = (left + averaged(n))/2
    end do
  end subroutine

  !> Advance from X=1. The exterior must include the undisturbed reservoir.
  !! A step cannot pass a requested output or exceed a half-cell acoustic
  !! transit. Markers of one origin must stay ordered unless allow_folds
  !! is true. The two origins may always interpenetrate without collisions.
  !! To transfer a known opening state, supply the upper density and signed
  !! parallel speed at all faces. Both are piecewise linear. The opposite
  !! side follows by reflection. The outer marker must remain stationary.
  !! transfer_passes defaults to one. To compare at fixed RMS averaging
  !! length away from the ends, quadruple it when halving a uniform mesh.
  subroutine evolve_arrival_wake(wind, x_r, faces_r, result, status, message, max_step_r, subdivisions, &
      quadrature_order, potential_weighted, front_debye_ratio, opening_density_m3, opening_velocity_mps, &
      allow_folds, transfer_passes)
    type(field_line_input), intent(in) :: wind
    real(dp), intent(in) :: x_r(:), faces_r(:)
    type(arrival_evolution), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp), intent(in), optional :: max_step_r, front_debye_ratio
    real(dp), intent(in), optional :: opening_density_m3(:), opening_velocity_mps(:)
    integer, intent(in), optional :: subdivisions, quadrature_order, transfer_passes
    logical, intent(in), optional :: potential_weighted, allow_folds
    logical :: multistream
    type(cold_sheet) :: s
    type(arrival_wake_result) :: a
    real(dp), allocatable :: h(:), plus(:), minus(:), fp(:), fm(:), source(:), phi(:), field(:), acc(:)
    real(dp) :: mach, u, n0, radius, limit, dx, x, factor, escaped, stretch, intervals, front, inverted
    integer :: nx, n, sub, m, j, k, step, count, passes
    character(256) :: why, detail
    call validate_field_wind(wind, status, message)
    if (status /= SHEATH_OK) return
    status = SHEATH_INVALID_ARGUMENT
    u = wind%speed_mps
    n0 = wind%density_m3
    radius = wind%radius_m
    mach = u/sqrt(qe*wind%electron_temperature_ev/wind%ion_mass_kg)
    factor = qe*radius/(wind%ion_mass_kg*u**2)
    multistream = .false.
    if (present(allow_folds)) multistream = allow_folds
    passes = 1
    if (present(transfer_passes)) passes = transfer_passes
    message = 'Use a positive number of paired transfer passes.'
    if (passes < 1) return
    nx = size(x_r)
    n = size(faces_r) - 1
    message = 'Use increasing X starting at 1, and supersonic perpendicular wind.'
    if (nx < 2 .or. mach <= 1 .or. .not. all(ieee_is_finite(x_r))) return
    if (x_r(1) /= 1 .or. any(x_r(2:) <= x_r(:nx - 1))) return
    message = 'Use an increasing half-grid from zero extending beyond the outermost fan head.'
    if (n < 2 .or. .not. all(ieee_is_finite(faces_r))) return
    if (faces_r(1) /= 0 .or. faces_r(n + 1) <= sqrt(1 + 1/mach**2) + x_r(nx)/mach) return
    h = faces_r(2:) - faces_r(:n)
    if (any(h <= 0)) return
    limit = .005_dp
    if (present(max_step_r)) limit = max_step_r
    sub = 4
    if (present(subdivisions)) sub = subdivisions
    message = 'Use a positive maximum X step and positive initial subdivisions per cell.'
    if (.not. ieee_is_finite(limit)) return
    if (limit <= 0 .or. sub < 1 .or. sub > (huge(n) - 1)/n) return
    limit = min(limit, .5_dp*mach*minval(h))
    message = 'Too many steps or initial markers for the specified grid.'
    if (limit < (x_r(nx) - 1)/real(huge(n) - nx, dp)) return
    if (minval(h) <= epsilon(1._dp)*faces_r(n + 1)*sub) return
    front = 0
    message = 'Provide both opening ion density and velocity, without a simple-wave front.'
    if (present(opening_density_m3) .neqv. present(opening_velocity_mps)) return
    if (present(opening_density_m3)) then
      if (present(front_debye_ratio)) return
      message = 'Provide finite ion data on all faces, nonnegative density, and a populated, stationary outer edge.'
      if (size(opening_density_m3) /= n + 1 .or. size(opening_velocity_mps) /= n + 1) return
      if (.not. all(ieee_is_finite(opening_density_m3)) .or. .not. all(ieee_is_finite(opening_velocity_mps))) return
      if (any(opening_density_m3 < 0) .or. opening_density_m3(n + 1) <= 0 .or. opening_velocity_mps(n + 1) /= 0) return
    else if (present(front_debye_ratio)) then
      message = 'Specify a positive Debye-to-gradient ratio with a crossing inside the initial fan.'
      if (.not. ieee_is_finite(front_debye_ratio)) return
      if (front_debye_ratio <= 0) return
      front = front_position(wind, mach, front_debye_ratio)
      if (front <= 0) return
      allocate (result%front_y_r(nx), result%front_velocity_mps(nx))
    end if
    call initialize(s, faces_r, mach, sub, front, wind, opening_density_m3, opening_velocity_mps)
    message = 'The initial ion column must be finite and positive.'
    if (.not. ieee_is_finite(s%column)) return
    if (s%column <= 0) return
    m = size(s%y)
    allocate (plus(n), minus(n), fp(n), fm(n), source(n), phi(n), field(n + 1), acc(m))
    allocate (result%potential_v(n, nx), result%field_v_m(n + 1, nx), result%escaped_column_m2(nx))
    allocate (result%ion_source_m3(n, nx), result%ion_field_v_m(n + 1, nx))
    allocate (result%plus_density_m3(n, nx), result%minus_density_m3(n, nx))
    allocate (result%plus_flux_m2_s(n, nx), result%minus_flux_m2_s(n, nx))
    allocate (result%electron_density_m3(n, nx), result%inward_electron_m3(n, nx), result%electron_flux_m2_s(n, nx))
    dx = 0
    x = 1
    stretch = 1
    do j = 1, nx
      count = 1
      if (j > 1) then
        intervals = (x_r(j) - x_r(j - 1))/limit
        count = max(1, ceiling(intervals - 8*spacing(intervals)))
        dx = (x_r(j) - x_r(j - 1))/count
      end if
      do step = 1, count
        x = x_r(j) - (count - step)*dx
        if (j > 1) then
          s%v = s%v + .5_dp*dx*acc
          s%y = s%y + dx*s%v
          if (.not. all(ieee_is_finite(s%y))) then
            status = SHEATH_NUMERICAL_FAILURE
            message = 'Nonfinite ion trajectory.'
            return
          end if
          stretch = minval((s%y(2:) - s%y(:m - 1))/(s%z(2:) - s%z(:m - 1)))
          if (stretch <= 0 .and. .not. multistream) then
            status = SHEATH_NUMERICAL_FAILURE
            k = minloc(s%y(2:) - s%y(:m - 1), dim=1)
            write (detail, '(3(a,es16.8))') 'Cold ion trajectories of one origin lost ordering at X = ', x, &
                ', Y = ', s%y(k), ', initial Y = ', s%z(k)
            message = trim(detail)
            return
          end if
          if (stretch <= 0) then
            if (result%first_fold_x_r == 0) result%first_fold_x_r = x
            inverted = sum((s%z(2:) - s%z(:m - 1))*(s%rho(2:) + s%rho(:m - 1)), &
                mask=s%y(2:) < s%y(:m - 1))/2
            result%max_inverted_fraction = max(result%max_inverted_fraction, inverted/s%column)
          end if
          result%min_stretch = min(result%min_stretch, stretch)
          result%steps = result%steps + 1
        end if
        call project(s, faces_r, plus, minus, fp, fm, escaped, stretch <= 0)
        result%max_mass_error = max(result%max_mass_error, abs(dot_product(h, plus + minus) + escaped - s%column)/s%column)
        call transfer_cells(h, plus + minus, passes, source)
        result%max_mass_error = max(result%max_mass_error, abs(dot_product(h, source) + escaped - s%column)/s%column)
        call solve_arrival_wake(wind, x, faces_r, a, status, why, n0*source, &
            quadrature_order=quadrature_order, potential_weighted=potential_weighted)
        if (status /= SHEATH_OK) then
          write (detail, '(a,es16.8,a)') 'Electron response at X = ', x, ': '
          message = trim(detail)//' '//trim(why)
          return
        end if
        result%max_gauss_error = max(result%max_gauss_error, a%gauss_error)
        ! The fixed outer marker is in the undisturbed reservoir.
        call transfer_cells(h, a%potential_v, passes, phi)
        field(1) = 0
        field(2:n) = 2*(phi(:n - 1) - phi(2:))/(radius*(h(:n - 1) + h(2:)))
        field(n + 1) = 0
        do k = 1, m
          acc(k) = factor*interpolate_wake_field(s%y(k), faces_r, field)
        end do
        if (j > 1) s%v = s%v + .5_dp*dx*acc
      end do
      ! Sample fluxes at a full step, after the second kick.
      if (j > 1) call project(s, faces_r, plus, minus, fp, fm, escaped, stretch <= 0)
      result%potential_v(:, j) = a%potential_v
      result%field_v_m(1, j) = 0
      result%field_v_m(2:n, j) = 2*(a%potential_v(:n - 1) - a%potential_v(2:))/(radius*(h(:n - 1) + h(2:)))
      result%field_v_m(n + 1, j) = 2*a%potential_v(n)/(radius*h(n))
      result%ion_source_m3(:, j) = n0*source
      result%ion_field_v_m(:, j) = field
      result%electron_density_m3(:, j) = a%electron_density_m3
      result%inward_electron_m3(:, j) = a%inward_electron_m3
      result%electron_flux_m2_s(:, j) = a%electron_flux_m2_s
      result%plus_density_m3(:, j) = n0*plus
      result%minus_density_m3(:, j) = n0*minus
      result%plus_flux_m2_s(:, j) = n0*u*fp
      result%minus_flux_m2_s(:, j) = n0*u*fm
      result%escaped_column_m2(j) = n0*radius*escaped
      if (present(front_debye_ratio)) then
        result%front_y_r(j) = s%y(1)
        result%front_velocity_mps(j) = u*s%v(1)
      end if
    end do
    status = SHEATH_OK
    message = ''
  end subroutine
end module sheath_model_wake_evolution
