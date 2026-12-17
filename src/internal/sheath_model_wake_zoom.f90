! SPDX-License-Identifier: MIT
!> Periodic 1D electrostatic Vlasov-Poisson zoom-in solver for two equal
!! counterstreaming warm ion beams along B. Resolves sub-km Debye scales,
!! linear kinetic growth driven by electron Landau resonance, and nonlinear
!! ion trapping saturation.
module sheath_model_wake_zoom
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sheath_model_constants, only: dp, i32, pi, qe, eps0
  use sheath_model_field_line, only: field_line_input, validate_field_wind
  use sheath_model_status, only: SHEATH_OK, SHEATH_INVALID_ARGUMENT, SHEATH_NUMERICAL_FAILURE
  implicit none
  private
  public :: wake_beam_vlasov, solve_wake_beam_vlasov

  type :: wake_beam_vlasov
    real(dp) :: wavelength_m = 0._dp, box_length_m = 0._dp
    real(dp) :: fitted_growth_rate_per_s = 0._dp, fitted_frequency_rad_s = 0._dp
    real(dp) :: max_potential_span_v = 0._dp, mass_error = 0._dp
    real(dp), allocatable :: time_s(:), mode_amplitude_v(:), mode_phase_rad(:)
    real(dp), allocatable :: potential_span_v(:), field_energy_j_m3(:)
    real(dp), allocatable :: y_m(:), velocity_mps(:)
    real(dp), allocatable :: final_potential_v(:), final_ion_density_m3(:), final_electron_density_m3(:)
    real(dp), allocatable :: final_ion_vdf_s_m4(:, :)
  end type

contains

  !> 6-point (5th-order) periodic conservative Lagrange shift: out(j,l) = f(y_j - shift_l, v_l).
  pure subroutine advect_y_periodic(f, dy, shift, out)
    real(dp), intent(in) :: f(:, :), dy, shift(:)
    real(dp), intent(out) :: out(size(f, 1), size(f, 2))
    integer :: ny, nv, j, l, offset, idx(-2:3), m
    real(dp) :: pos0, xi, w(-2:3)
    ny = size(f, 1)
    nv = size(f, 2)
    do l = 1, nv
      pos0 = -shift(l)/dy
      offset = floor(pos0)
      xi = pos0 - real(offset, dp)
      w(-2) = -xi*(xi - 1._dp)*(xi - 2._dp)*(xi - 3._dp)*(xi + 1._dp)/120._dp
      w(-1) = xi*(xi - 1._dp)*(xi - 2._dp)*(xi - 3._dp)*(xi + 2._dp)/24._dp
      w(0) = -(xi - 1._dp)*(xi - 2._dp)*(xi - 3._dp)*(xi + 1._dp)*(xi + 2._dp)/12._dp
      w(1) = xi*(xi - 2._dp)*(xi - 3._dp)*(xi + 1._dp)*(xi + 2._dp)/12._dp
      w(2) = -xi*(xi - 1._dp)*(xi - 3._dp)*(xi + 1._dp)*(xi + 2._dp)/24._dp
      w(3) = xi*(xi - 1._dp)*(xi - 2._dp)*(xi + 1._dp)*(xi + 2._dp)/120._dp
      do j = 1, ny
        do m = -2, 3
          idx(m) = modulo(j - 1 + offset + m, ny) + 1
        end do
        out(j, l) = w(-2)*f(idx(-2), l) + w(-1)*f(idx(-1), l) + w(0)*f(idx(0), l) + &
            w(1)*f(idx(1), l) + w(2)*f(idx(2), l) + w(3)*f(idx(3), l)
      end do
    end do
  end subroutine

  !> 6-point (5th-order) conservative Lagrange shift in velocity: out(j,l) = f(y_j, v_l - shift_j).
  pure subroutine advect_v_clamped(f, dv, shift, out)
    real(dp), intent(in) :: f(:, :), dv, shift(:)
    real(dp), intent(out) :: out(size(f, 1), size(f, 2))
    integer :: ny, nv, j, l, offset, m, idx
    real(dp) :: pos0, xi, w(-2:3), acc
    ny = size(f, 1)
    nv = size(f, 2)
    do j = 1, ny
      pos0 = -shift(j)/dv
      offset = floor(pos0)
      xi = pos0 - real(offset, dp)
      w(-2) = -xi*(xi - 1._dp)*(xi - 2._dp)*(xi - 3._dp)*(xi + 1._dp)/120._dp
      w(-1) = xi*(xi - 1._dp)*(xi - 2._dp)*(xi - 3._dp)*(xi + 2._dp)/24._dp
      w(0) = -(xi - 1._dp)*(xi - 2._dp)*(xi - 3._dp)*(xi + 1._dp)*(xi + 2._dp)/12._dp
      w(1) = xi*(xi - 2._dp)*(xi - 3._dp)*(xi + 1._dp)*(xi + 2._dp)/12._dp
      w(2) = -xi*(xi - 1._dp)*(xi - 3._dp)*(xi + 1._dp)*(xi + 2._dp)/24._dp
      w(3) = xi*(xi - 1._dp)*(xi - 2._dp)*(xi + 1._dp)*(xi + 2._dp)/120._dp
      do l = 1, nv
        acc = 0._dp
        do m = -2, 3
          idx = l - 1 + offset + m + 1
          if (idx >= 1 .and. idx <= nv) acc = acc + w(m)*f(j, idx)
        end do
        out(j, l) = acc
      end do
    end do
  end subroutine

  pure subroutine dft_modes(field, cos_tab, sin_tab, coeff)
    real(dp), intent(in) :: field(:), cos_tab(:, :), sin_tab(:, :)
    complex(dp), intent(out) :: coeff(:)
    integer :: m, ny
    real(dp) :: inv_n
    ny = size(field)
    inv_n = 1._dp/real(ny, dp)
    do m = 1, size(coeff)
      coeff(m) = cmplx(dot_product(field, cos_tab(:, m))*inv_n, -dot_product(field, sin_tab(:, m))*inv_n, dp)
    end do
  end subroutine

  pure subroutine idft_modes(coeff, k_vec, cos_tab, sin_tab, psi, grad_psi)
    complex(dp), intent(in) :: coeff(:)
    real(dp), intent(in) :: k_vec(:), cos_tab(:, :), sin_tab(:, :)
    real(dp), intent(out) :: psi(:), grad_psi(:)
    integer :: m
    real(dp) :: cr, ci
    psi = 0._dp
    grad_psi = 0._dp
    do m = 1, size(coeff)
      cr = 2._dp*real(coeff(m), dp)
      ci = 2._dp*aimag(coeff(m))
      psi = psi + cr*cos_tab(:, m) - ci*sin_tab(:, m)
      grad_psi = grad_psi - k_vec(m)*(cr*sin_tab(:, m) + ci*cos_tab(:, m))
    end do
  end subroutine

  subroutine solve_wake_beam_vlasov(wind, local_density_m3, beam_speed_mps, ion_temperature_ev, k_lambda, &
      end_time_s, result, status, message, seed_amplitude, cells, velocity_nodes, wavelengths, snapshots, &
      kinetic_electrons)
    type(field_line_input), intent(in) :: wind
    real(dp), intent(in) :: local_density_m3, beam_speed_mps, ion_temperature_ev, k_lambda, end_time_s
    type(wake_beam_vlasov), intent(out) :: result
    integer(i32), intent(out) :: status
    character(*), intent(out) :: message
    real(dp), intent(in), optional :: seed_amplitude
    integer, intent(in), optional :: cells, velocity_nodes, wavelengths, snapshots
    logical, intent(in), optional :: kinetic_electrons

    integer :: ny, nv, nw, nsnap, mk, steps, snap_stride, step, j, l, m, it, s_idx, i1, i2, nfit
    real(dp) :: eps_seed, cs, vti, vte2, lambda_d, wl, box_l, dy, vmax, dv, dt, h_step
    real(dp) :: initial_mass, current_mass, te, wpi, mean_exp, t_cur, m_beam, v_slow, v_damp, df0_dv, norm_eig
    real(dp) :: denom, sum_t, sum_y, sum_tt, sum_ty, sum_p, sum_tp, phase_prev, phase_now, phase_acc, dphase
    logical :: use_kinetic
    complex(dp) :: eig_v
    real(dp), allocatable :: f(:, :), work(:, :), f0(:), eig_re(:), eig_im(:)
    real(dp), allocatable :: ni(:), ne_norm(:), psi(:), grad_psi(:), e_field(:)
    real(dp), allocatable :: cos_tab(:, :), sin_tab(:, :), k_vec(:), kappa2(:), tau1(:), tau2(:)
    real(dp), allocatable :: nl_excess(:)
    complex(dp), allocatable :: nu_hat(:), chi(:), eta(:), psi_hat(:), nl_hat(:), nl_trial(:), r_old(:), chi_new(:)

    call validate_field_wind(wind, status, message)
    if (status /= SHEATH_OK) return

    eps_seed = 1.e-4_dp
    if (present(seed_amplitude)) eps_seed = seed_amplitude
    ny = 64
    if (present(cells)) ny = cells
    nv = 256
    if (present(velocity_nodes)) nv = velocity_nodes
    nw = 1
    if (present(wavelengths)) nw = wavelengths
    nsnap = 161
    if (present(snapshots)) nsnap = snapshots
    use_kinetic = .true.
    if (present(kinetic_electrons)) use_kinetic = kinetic_electrons

    status = SHEATH_INVALID_ARGUMENT
    message = 'Require positive density, supersonic beam speed, positive ion temperature, k_lambda and duration.'
    if (.not. all(ieee_is_finite([local_density_m3, beam_speed_mps, ion_temperature_ev, k_lambda, end_time_s, eps_seed]))) return
    te = wind%electron_temperature_ev
    cs = sqrt(qe*te/wind%ion_mass_kg)
    if (local_density_m3 <= 0._dp .or. beam_speed_mps <= cs .or. ion_temperature_ev <= 0._dp) return
    if (k_lambda <= 0._dp .or. end_time_s <= 0._dp .or. eps_seed <= 0._dp .or. eps_seed >= 0.5_dp) return
    message = 'Require cells >= 16, velocity_nodes >= 64, wavelengths >= 1 and snapshots >= 5.'
    if (ny < 16 .or. nv < 64 .or. nw < 1 .or. nsnap < 5) return

    lambda_d = sqrt(eps0*te/(qe*local_density_m3))
    wpi = cs/lambda_d
    vti = sqrt(qe*ion_temperature_ev/wind%ion_mass_kg)
    vte2 = sqrt(2._dp*qe*te/wind%electron_mass_kg)
    wl = 2._dp*pi*lambda_d/k_lambda
    box_l = nw*wl
    dy = box_l/real(ny, dp)
    vmax = beam_speed_mps + max(7.5_dp*vti, 2.5_dp*cs)
    nv = max(nv, min(1024, 2*ceiling(vmax/max(0.32_dp*vti, 1._dp)) + 1))
    dv = 2._dp*vmax/real(nv - 1, dp)

    snap_stride = max(1, ceiling((end_time_s/(nsnap - 1))/min(0.04_dp/wpi, 0.8_dp*dy/vmax)))
    steps = (nsnap - 1)*snap_stride
    dt = end_time_s/real(steps, dp)
    mk = min(max(nw*8, 12), ny/2 - 1)

    allocate (result%y_m(ny), result%velocity_mps(nv))
    allocate (result%time_s(nsnap), result%mode_amplitude_v(nsnap), result%mode_phase_rad(nsnap))
    allocate (result%potential_span_v(nsnap), result%field_energy_j_m3(nsnap))
    allocate (f(ny, nv), work(ny, nv), f0(nv), eig_re(nv), eig_im(nv))
    allocate (ni(ny), ne_norm(ny), psi(ny), grad_psi(ny), e_field(ny), nl_excess(ny))
    allocate (cos_tab(ny, mk), sin_tab(ny, mk), k_vec(mk), kappa2(mk), tau1(mk), tau2(mk))
    allocate (nu_hat(mk), chi(mk), eta(mk), psi_hat(mk), nl_hat(mk), nl_trial(mk), r_old(mk), chi_new(mk))

    result%wavelength_m = wl
    result%box_length_m = box_l
    result%y_m = [(real(j - 1, dp)*dy, j=1, ny)]
    result%velocity_mps = [(-vmax + real(l - 1, dp)*dv, l=1, nv)]

    do m = 1, mk
      k_vec(m) = 2._dp*pi*real(m, dp)/box_l
      kappa2(m) = (k_vec(m)*lambda_d)**2
      if (use_kinetic) then
        tau1(m) = sqrt(pi)/(k_vec(m)*vte2)
        tau2(m) = (pi - 2._dp)/(k_vec(m)*vte2)**2
      else
        tau1(m) = 0._dp
        tau2(m) = 0._dp
      end if
      cos_tab(:, m) = cos(k_vec(m)*result%y_m)
      sin_tab(:, m) = sin(k_vec(m)*result%y_m)
    end do

    do l = 1, nv
      f0(l) = 0.5_dp*local_density_m3/(sqrt(2._dp*pi)*vti)*( &
          exp(-0.5_dp*((result%velocity_mps(l) - beam_speed_mps)/vti)**2) + &
          exp(-0.5_dp*((result%velocity_mps(l) + beam_speed_mps)/vti)**2))
    end do
    f0 = f0*(local_density_m3/max(sum(f0)*dv, tiny(1._dp)))

    ! Seed a forward-propagating slow-beam Vlasov eigenmode perturbation so counter-propagating
    ! and fast-beam beats are suppressed from t = 0.
    m_beam = beam_speed_mps/cs
    v_slow = cs*m_beam*sqrt(max(0.04_dp, 1._dp - 4._dp/(1._dp + sqrt(1._dp + 8._dp*(1._dp + k_lambda**2)*m_beam**2))))
    v_damp = max(1.25_dp*vti, 0.04_dp*beam_speed_mps)
    do l = 1, nv
      df0_dv = -0.5_dp*local_density_m3/(sqrt(2._dp*pi)*vti**3)*( &
          (result%velocity_mps(l) - beam_speed_mps)*exp(-0.5_dp*((result%velocity_mps(l) - beam_speed_mps)/vti)**2) + &
          (result%velocity_mps(l) + beam_speed_mps)*exp(-0.5_dp*((result%velocity_mps(l) + beam_speed_mps)/vti)**2))
      eig_v = (cs**2*df0_dv)/cmplx(result%velocity_mps(l) - v_slow, -v_damp, dp)
      eig_re(l) = real(eig_v, dp)
      eig_im(l) = aimag(eig_v)
    end do
    norm_eig = max(sqrt((sum(eig_re)*dv)**2 + (sum(eig_im)*dv)**2)/local_density_m3, tiny(1._dp))
    eig_re = eig_re/norm_eig
    eig_im = eig_im/norm_eig

    do l = 1, nv
      do j = 1, ny
        f(j, l) = f0(l) + eps_seed*(eig_re(l)*cos_tab(j, nw) - eig_im(l)*sin_tab(j, nw))
      end do
    end do
    initial_mass = sum(f)*dy*dv

    ! Initial electrostatic state at t = 0 (with linear Landau velocity derivative initialized to -i k0 v_slow).
    ni = sum(f, dim=2)*dv/local_density_m3 - 1._dp
    call dft_modes(ni, cos_tab, sin_tab, nu_hat)
    psi_hat = nu_hat/(1._dp + kappa2)
    nl_hat = (0._dp, 0._dp)
    do it = 1, 5
      call idft_modes(psi_hat, k_vec, cos_tab, sin_tab, psi, grad_psi)
      ne_norm = exp(max(-30._dp, min(30._dp, psi)))
      mean_exp = sum(ne_norm)/real(ny, dp)
      nl_excess = (ne_norm - mean_exp) - psi
      call dft_modes(nl_excess, cos_tab, sin_tab, nl_hat)
      psi_hat = (nu_hat - nl_hat)/(1._dp + kappa2)
    end do
    call idft_modes(psi_hat, k_vec, cos_tab, sin_tab, psi, grad_psi)
    e_field = -te*grad_psi
    chi = psi_hat + nl_hat
    if (use_kinetic) then
      do m = 1, mk
        eta(m) = cmplx(0._dp, -k_vec(m)*v_slow, dp)*chi(m)
      end do
    else
      eta = (0._dp, 0._dp)
    end if

    phase_prev = atan2(aimag(psi_hat(nw)), real(psi_hat(nw), dp))
    phase_acc = phase_prev
    call record_snapshot(1, 0._dp)

    s_idx = 1
    do step = 1, steps
      ! 1. First half spatial stream: t_n -> t_{n+1/2}
      call advect_y_periodic(f, dy, 0.5_dp*dt*result%velocity_mps, work)

      ! 2. Time-centered Poisson + 2-pole Landau electron advance to t_{n+1/2}
      h_step = merge(0.25_dp*dt, 0.5_dp*dt, step == 1)
      ni = sum(work, dim=2)*dv/local_density_m3 - 1._dp
      call dft_modes(ni, cos_tab, sin_tab, nu_hat)
      r_old = psi_hat + nl_hat - chi - tau1*eta
      nl_trial = nl_hat
      do it = 1, 3
        do m = 1, mk
          if (use_kinetic) then
            denom = tau2(m)/(h_step*h_step) + tau1(m)/h_step + 1._dp + 1._dp/kappa2(m)
            chi_new(m) = (nu_hat(m)/kappa2(m) + nl_trial(m) + &
                (tau2(m)/(h_step*h_step) + tau1(m)/h_step)*chi(m) + &
                (2._dp*tau2(m)/h_step + tau1(m))*eta(m) + r_old(m))/denom
            psi_hat(m) = (nu_hat(m) - chi_new(m))/kappa2(m)
          else
            psi_hat(m) = (nu_hat(m) - nl_trial(m))/(1._dp + kappa2(m))
            chi_new(m) = psi_hat(m) + nl_trial(m)
          end if
        end do
        call idft_modes(psi_hat, k_vec, cos_tab, sin_tab, psi, grad_psi)
        ne_norm = exp(max(-30._dp, min(30._dp, psi)))
        mean_exp = sum(ne_norm)/real(ny, dp)
        nl_excess = (ne_norm - mean_exp) - psi
        call dft_modes(nl_excess, cos_tab, sin_tab, nl_trial)
      end do
      if (.not. all(ieee_is_finite(psi))) then
        status = SHEATH_NUMERICAL_FAILURE
        message = 'Vlasov-Poisson potential became non-finite.'
        return
      end if
      if (use_kinetic) eta = (chi_new - chi)/h_step - eta
      chi = chi_new
      nl_hat = nl_trial
      e_field = -te*grad_psi
      phase_now = atan2(aimag(psi_hat(nw)), real(psi_hat(nw), dp))
      dphase = phase_now - phase_prev
      dphase = dphase - 2._dp*pi*nint(dphase/(2._dp*pi))
      phase_acc = phase_acc + dphase
      phase_prev = phase_now

      ! 3. Full velocity kick at t_{n+1/2} and second half spatial stream to t_{n+1}
      call advect_v_clamped(work, dv, (qe/wind%ion_mass_kg)*dt*e_field, f)
      call advect_y_periodic(f, dy, 0.5_dp*dt*result%velocity_mps, work)
      f = work

      if (mod(step, snap_stride) == 0) then
        s_idx = s_idx + 1
        t_cur = real(step, dp)*dt
        ! Evaluate instantaneous field at t_{n+1} for exact snapshot diagnostics without mutating staggered state
        call snapshot_at_full_step(s_idx, t_cur)
      end if
    end do

    current_mass = sum(f)*dy*dv
    result%mass_error = abs(current_mass - initial_mass)/initial_mass
    result%max_potential_span_v = maxval(result%potential_span_v)
    result%final_potential_v = te*psi
    result%final_ion_density_m3 = sum(f, dim=2)*dv
    ne_norm = exp(max(-30._dp, min(30._dp, psi)))
    result%final_electron_density_m3 = local_density_m3*ne_norm/(sum(ne_norm)/real(ny, dp))
    result%final_ion_vdf_s_m4 = f

    i1 = max(2, nint(0.20_dp*nsnap))
    i2 = nsnap
    do j = i1 + 6, nsnap
      if (result%potential_span_v(j) > 0.10_dp*te) then
        i2 = j - 1
        exit
      end if
    end do
    if (i2 - i1 < 6) i2 = min(nsnap, i1 + 6)
    nfit = i2 - i1 + 1
    sum_t = sum(result%time_s(i1:i2))
    sum_tt = sum(result%time_s(i1:i2)**2)
    sum_y = sum(log(max(result%mode_amplitude_v(i1:i2), tiny(1._dp))))
    sum_ty = dot_product(result%time_s(i1:i2), log(max(result%mode_amplitude_v(i1:i2), tiny(1._dp))))
    sum_p = sum(result%mode_phase_rad(i1:i2))
    sum_tp = dot_product(result%time_s(i1:i2), result%mode_phase_rad(i1:i2))
    denom = max(real(nfit, dp)*sum_tt - sum_t**2, tiny(1._dp))
    result%fitted_growth_rate_per_s = (real(nfit, dp)*sum_ty - sum_t*sum_y)/denom
    result%fitted_frequency_rad_s = -(real(nfit, dp)*sum_tp - sum_t*sum_p)/denom

    status = SHEATH_OK
    message = ''

  contains

    subroutine record_snapshot(idx, time_val)
      integer, intent(in) :: idx
      real(dp), intent(in) :: time_val
      result%time_s(idx) = time_val
      result%mode_amplitude_v(idx) = 2._dp*te*abs(psi_hat(nw))
      result%mode_phase_rad(idx) = phase_acc
      result%potential_span_v(idx) = te*(maxval(psi) - minval(psi))
      result%field_energy_j_m3(idx) = 0.5_dp*eps0*sum(e_field**2)/real(ny, dp)
    end subroutine

    subroutine snapshot_at_full_step(idx, time_val)
      integer, intent(in) :: idx
      real(dp), intent(in) :: time_val
      real(dp) :: ni_snap(ny), psi_snap(ny), grad_snap(ny), e_snap(ny), h_quarter, den_m, ph_snap, dp_snap
      complex(dp) :: nu_snap(mk), chi_snap(mk), psi_h_snap(mk)
      integer :: mm
      ni_snap = sum(f, dim=2)*dv/local_density_m3 - 1._dp
      call dft_modes(ni_snap, cos_tab, sin_tab, nu_snap)
      h_quarter = 0.25_dp*dt
      do mm = 1, mk
        if (use_kinetic) then
          den_m = tau2(mm)/(h_quarter*h_quarter) + tau1(mm)/h_quarter + 1._dp + 1._dp/kappa2(mm)
          chi_snap(mm) = (nu_snap(mm)/kappa2(mm) + nl_hat(mm) + &
              (tau2(mm)/(h_quarter*h_quarter) + tau1(mm)/h_quarter)*chi(mm) + &
              (2._dp*tau2(mm)/h_quarter + tau1(mm))*eta(mm) + &
              (psi_hat(mm) + nl_hat(mm) - chi(mm) - tau1(mm)*eta(mm)))/den_m
          psi_h_snap(mm) = (nu_snap(mm) - chi_snap(mm))/kappa2(mm)
        else
          psi_h_snap(mm) = (nu_snap(mm) - nl_hat(mm))/(1._dp + kappa2(mm))
        end if
      end do
      call idft_modes(psi_h_snap, k_vec, cos_tab, sin_tab, psi_snap, grad_snap)
      e_snap = -te*grad_snap
      ph_snap = atan2(aimag(psi_h_snap(nw)), real(psi_h_snap(nw), dp))
      dp_snap = ph_snap - phase_prev
      dp_snap = dp_snap - 2._dp*pi*nint(dp_snap/(2._dp*pi))
      result%time_s(idx) = time_val
      result%mode_amplitude_v(idx) = 2._dp*te*abs(psi_h_snap(nw))
      result%mode_phase_rad(idx) = phase_acc + dp_snap
      result%potential_span_v(idx) = te*(maxval(psi_snap) - minval(psi_snap))
      result%field_energy_j_m3(idx) = 0.5_dp*eps0*sum(e_snap**2)/real(ny, dp)
      if (idx == nsnap) then
        psi = psi_snap
        e_field = e_snap
      end if
    end subroutine
  end subroutine solve_wake_beam_vlasov

end module sheath_model_wake_zoom
