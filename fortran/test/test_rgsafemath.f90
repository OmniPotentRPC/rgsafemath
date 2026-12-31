! MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
program test_rgsafemath
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: iso_c_binding, only: c_int32_t, c_int64_t
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan, ieee_negative_inf, ieee_quiet_nan, ieee_value
  use rgsafemath
  implicit none

  real(wp) :: xs(4), ys(4), val, bnd, r, p1, p2, sp, cp
  real(wp) :: v_in(9), v_out1(9), v_out2(9), sh_v, sh_e, gc, gs, gr, q1, q2
  real(wp) :: r_sum, r_dot, f_sum, fab1, fab2
  real(wp) :: cheb_c(2)
  real(wp) :: under_a(2), under_b(2), over_x(3), over_y(3)
  real(wp) :: nan_xs(2), nan_xsr(2), nan_ys(2)
  real(wp) :: s_fwd, s_rev, d_fwd, d_rev
  real(wp) :: ga(2, 2), gb(2, 2), gx(2, 1), glam(1), gres(2, 1)
  real(wp) :: g_lam, g_xax, g_xbx, g_orth, g_rel, g_bwd
  real(wp) :: g_weyl(1), g_kato(1), gq(2, 2)
  real(wp) :: sa(2, 2), sb(2, 1), sx(2, 1)
  real(wp) :: ga3(3, 3), gb3(3, 3), gx3(3, 2), glam3(2), gres3(3, 2), gres3_ref(3, 2)
  real(wp) :: sb3(3, 2), sx3(3, 2)
  real(wp) :: b2_a(2, 2), b2_s11(1, 1), b2_l11(1, 1), b2_d(1)
  real(wp) :: b2_x(2, 1), b2_lam(1), b2_weyl(1), b2_kato(1), b2_rel
  real(wp) :: cm_a(2, 3), cm_b(3, 2), cm_x(3), cm_y(2)
  real(wp) :: cm_c(2, 2), cm_oz(2, 2), cm_ozb(2, 2), cm_ex(2, 2), cm_res(2, 2)
  real(wp) :: cm_ruiz(2, 2), cm_dr(2), cm_dc(2)
  integer :: g_iters, b2_iters
  integer(int64) :: nan_bits, canon_bits
  type(rgsafemath_sum2_t) :: acc
  integer :: ierr, idx

  if (.not. verify_no_fp_contraction()) then
    error stop "FP contraction guard failed in Fortran test"
  end if

  xs = [1.0e16_wp, 1.0_wp, -1.0e16_wp, 2.0_wp]
  if (abs(sum2(xs) - 3.0_wp) > 0.0_wp) then
    error stop "sum2 cancellation failed"
  end if

  ys = [1.0_wp, 3.0_wp, 1.0_wp, 2.0_wp]
  if (abs(dot2(xs, ys) - 7.0_wp) > 0.0_wp) then
    error stop "dot2 cancellation failed"
  end if

  ! An infinite term gives the infinity of plain arithmetic.
  xs(2) = ieee_value(1.0_wp, ieee_negative_inf)
  f_sum = sum2(xs)
  r_dot = dot2(xs, ys)
  fab1 = dot_k(xs, ys, 3)
  fab2 = sum_k(xs, 3)
  if (f_sum > -huge(1.0_wp) .or. ieee_is_nan(f_sum) .or. &
      r_dot > -huge(1.0_wp) .or. ieee_is_nan(r_dot) .or. &
      ieee_is_nan(fab1) .or. ieee_is_nan(fab2)) then
    error stop "a compensated sum lost an infinity"
  end if

  ! The error of the last addition overflows, and the sum does not.
  xs(1:2) = [-3.5594711432566133e307_wp, huge(1.0_wp)]
  f_sum = xs(1) + xs(2)
  r_sum = sum2(xs(1:2))
  r_dot = dot2(xs(1:2), [1.0_wp, 1.0_wp])
  fab1 = sum_k(xs(1:2), 3)
  fab2 = dot_k(xs(1:2), [1.0_wp, 1.0_wp], 3)
  if (transfer(r_sum, nan_bits) /= transfer(f_sum, nan_bits) .or. &
      transfer(r_dot, nan_bits) /= transfer(f_sum, nan_bits) .or. &
      transfer(fab1, nan_bits) /= transfer(f_sum, nan_bits) .or. &
      transfer(fab2, nan_bits) /= transfer(f_sum, nan_bits)) then
    error stop "a compensated sum of large numbers failed"
  end if
  xs(1:2) = [1.0e16_wp, 1.0_wp]

  call ozaki2_dot(xs, ys, val, bnd, ierr)
  if (ierr /= 0 .or. abs(val - 7.0_wp) > bnd) then
    error stop "ozaki2_dot failed"
  end if

  acc = rgsafemath_sum2_init()
  call rgsafemath_sum2_add(acc, 1.0e16_wp)
  call rgsafemath_sum2_add(acc, 1.0_wp)
  call rgsafemath_sum2_add(acc, -1.0e16_wp)
  if (abs(rgsafemath_sum2_value(acc) - 1.0_wp) > 0.0_wp) then
    error stop "streaming Sum2 failed"
  end if

  r = ln_certified(exp(1.0_wp))
  if (abs(r - 1.0_wp) > 1.0e-15_wp) then
    error stop "ln_certified failed"
  end if

  if (abs(exp_certified(1.0_wp) - exp(1.0_wp)) > 1.0e-15_wp) then
    error stop "exp_certified failed"
  end if

  if (abs(expm1_certified(1.0e-12_wp) - 1.0e-12_wp) > 1.0e-23_wp) then
    error stop "expm1_certified failed"
  end if

  if (abs(atan_certified(1.0_wp) - atan(1.0_wp)) > 1.0e-15_wp) then
    error stop "atan_certified failed"
  end if

  if (abs(asin_certified(0.5_wp) - asin(0.5_wp)) > 1.0e-15_wp) then
    error stop "asin_certified failed"
  end if

  if (abs(acos_certified(0.5_wp) - acos(0.5_wp)) > 1.0e-15_wp) then
    error stop "acos_certified failed"
  end if

  if (abs(atan2_certified(1.0_wp, 1.0_wp) - atan2(1.0_wp, 1.0_wp)) > 1.0e-15_wp) then
    error stop "atan2_certified failed"
  end if
  if (abs(atan2_certified(1.0_wp, -1.0_wp) - atan2(1.0_wp, -1.0_wp)) > 1.0e-15_wp) then
    error stop "atan2_certified failed past pi / 2"
  end if

  if (abs(one_minus_sum([1.0_wp - 2.0_wp**(-20), 2.0_wp**(-21)]) - 2.0_wp**(-21)) > 0.0_wp) then
    error stop "one_minus_sum failed"
  end if

  if (abs(erfcx_certified(1.0_wp) - 0.42758357615580706_wp) > 1.0e-15_wp) then
    error stop "erfcx_certified failed"
  end if

  if (abs(erfc_certified(1.0_wp) - 0.15729920705028513_wp) > 1.0e-15_wp) then
    error stop "erfc_certified failed"
  end if

  if (abs(lambert_w0_certified(1.0_wp) - 0.5671432904097838_wp) > 1.0e-15_wp) then
    error stop "lambert_w0_certified failed"
  end if

  p1 = phi1_certified(0.0_wp)
  p2 = phi2_certified(0.0_wp)
  if (abs(p1 - 1.0_wp) > 0.0_wp .or. abs(p2 - 0.5_wp) > 0.0_wp) then
    error stop "phi1/phi2 failed"
  end if

  sp = sinpi_certified(3.0_wp)
  cp = cospi_certified(2.5_wp)
  if (abs(sp) > 0.0_wp .or. abs(cp) > 0.0_wp) then
    error stop "sinpi/cospi exact zero failed"
  end if

  if (abs(log_add_exp_certified(1000.0_wp, 1000.0_wp) - (1000.0_wp + log(2.0_wp))) > 1.0e-12_wp) then
    error stop "log_add_exp_certified failed"
  end if

  if (abs(log_sum_exp_certified([1000.0_wp, 1000.0_wp]) - (1000.0_wp + log(2.0_wp))) > 1.0e-12_wp) then
    error stop "log_sum_exp_certified failed"
  end if

  if (abs(ln1p_certified(1.0e-12_wp) - 1.0e-12_wp) > 1.0e-23_wp) then
    error stop "ln1p_certified failed"
  end if

  p1 = log2_certified(0.125_wp)
  p2 = log10_certified(1.0e22_wp)
  if (.not. (abs(p1 + 3.0_wp) <= 0.0_wp .and. abs(p2 - 22.0_wp) <= 0.0_wp)) then
    error stop "log2_certified or log10_certified failed"
  end if

  call sincospi_certified(0.25_wp, sp, cp)
  if (abs(sp - sqrt(0.5_wp)) > 1.0e-15_wp .or. abs(cp - sqrt(0.5_wp)) > 1.0e-15_wp) then
    error stop "sincospi_certified failed"
  end if

  do idx = 1, 9
    v_in(idx) = 0.25_wp * real(idx - 5, wp)
  end do
  call sincospi_certified_slice(v_in, v_out1, v_out2)
  do idx = 1, 9
    if (abs(v_out1(idx) - sinpi_certified(v_in(idx))) > 1.0e-15_wp) then
      error stop "sincospi_certified_slice sin failed"
    end if
    if (abs(v_out2(idx) - cospi_certified(v_in(idx))) > 1.0e-15_wp) then
      error stop "sincospi_certified_slice cos failed"
    end if
  end do

  v_out1 = [sin_certified(0.5_wp), cos_certified(0.5_wp), tan_certified(0.5_wp), &
            sinh_certified(0.5_wp), cosh_certified(0.5_wp), tanh_certified(0.5_wp), &
            asinh_certified(0.5_wp), acosh_certified(1.5_wp), atanh_certified(0.5_wp)]
  v_out2 = [sin(0.5_wp), cos(0.5_wp), tan(0.5_wp), sinh(0.5_wp), cosh(0.5_wp), tanh(0.5_wp), &
            asinh(0.5_wp), acosh(1.5_wp), atanh(0.5_wp)]
  if (any(abs(v_out1 - v_out2) > 1.0e-15_wp)) then
    error stop "circular or hyperbolic functions failed"
  end if
  v_out1(1:3) = [pow_certified(2.0_wp, 10.0_wp), hypot_certified(3.0_wp, 4.0_wp), &
                 cbrt_certified(-27.0_wp)]
  if (any(abs(v_out1(1:3) - [1024.0_wp, 5.0_wp, -3.0_wp]) > 0.0_wp)) then
    error stop "pow, hypot or cbrt failed"
  end if
  call sincos_certified_slice(v_in, v_out1, v_out2)
  do idx = 1, 9
    call sincos_certified(v_in(idx), sp, cp)
    if (abs(v_out1(idx) - sp) > 0.0_wp .or. abs(v_out2(idx) - cp) > 0.0_wp) then
      error stop "sincos_certified_slice failed"
    end if
  end do
  call sinhcosh_certified_slice(v_in, v_out1, v_out2)
  do idx = 1, 9
    call sinhcosh_certified(v_in(idx), sp, cp)
    if (abs(v_out1(idx) - sp) > 0.0_wp .or. abs(v_out2(idx) - cp) > 0.0_wp) then
      error stop "sinhcosh_certified_slice failed"
    end if
  end do

  call exp_certified_slice(v_in, v_out1)
  do idx = 1, 9
    if (abs(v_out1(idx) - exp_certified(v_in(idx))) > 1.0e-15_wp * max(1.0_wp, exp(v_in(idx)))) then
      error stop "exp_certified_slice failed"
    end if
  end do

  do idx = 1, 9
    v_in(idx) = 0.5_wp * real(idx, wp)
  end do
  call ln_certified_slice(v_in, v_out1)
  do idx = 1, 9
    if (abs(v_out1(idx) - ln_certified(v_in(idx))) > 0.0_wp) then
      error stop "ln_certified_slice failed"
    end if
  end do
  call ln_fast_slice(v_in, v_out1)
  do idx = 1, 9
    if (abs(v_out1(idx) - ln_fast(v_in(idx))) > 0.0_wp) then
      error stop "ln_fast_slice failed"
    end if
  end do

  do idx = 1, 9
    v_in(idx) = 0.25_wp * real(idx - 5, wp)
  end do
  call erfcx_certified_slice(v_in, v_out1)
  call erfcx_deriv_slice(v_in, v_out1, v_out2)
  do idx = 1, 9
    if (abs(v_out2(idx) - (2.0_wp * v_in(idx) * v_out1(idx) - 2.0_wp / sqrt(acos(-1.0_wp)))) > &
        4.0e-15_wp) then
      error stop "erfcx_deriv_slice failed"
    end if
  end do

  call erfcx_deriv_certified_slice(v_in, v_out1)
  do idx = 1, 9
    if (abs(v_out1(idx) - v_out2(idx)) > 4.0e-15_wp) then
      error stop "erfcx_deriv_certified_slice failed"
    end if
    if (abs(v_out1(idx) - erfcx_deriv_certified(v_in(idx))) > 0.0_wp) then
      error stop "erfcx_deriv_certified failed"
    end if
  end do

  call sinhc_pair_certified(0.0_wp, sh_v, sh_e)
  if (abs(sh_v - 1.0_wp) > 0.0_wp .or. abs(sh_e - 1.0_wp / 3.0_wp) > 0.0_wp) then
    error stop "sinhc_pair_certified(0) failed"
  end if
  call sinhc_pair_certified(0.5_wp, sh_v, sh_e)
  if (abs(sh_v - sinh(0.5_wp) / 0.5_wp) > 1.0e-15_wp) then
    error stop "sinhc_pair_certified(0.5) failed"
  end if

  cheb_c = [1.0_wp, 2.0_wp]
  call comp_clenshaw(cheb_c, 0.25_wp, val, bnd)
  if (abs(val - 1.5_wp) > 1.0e-15_wp .or. bnd <= 0.0_wp) then
    error stop "comp_clenshaw failed"
  end if

  if (abs(blue_norm2([3.0e305_wp, 4.0e305_wp]) / 5.0e305_wp - 1.0_wp) > 1.0e-15_wp) then
    error stop "blue_norm2 failed"
  end if
  if (transfer(blue_norm2_tuned([3.0e305_wp, 4.0e305_wp]), 0_int64) /= &
      transfer(blue_norm2([3.0e305_wp, 4.0e305_wp]), 0_int64)) then
    error stop "blue_norm2_tuned failed"
  end if
  if (transfer(blue_norm2_tuned([3.0_wp, 4.0_wp], 2048, 0), 0_int64) /= &
      transfer(blue_norm2([3.0_wp, 4.0_wp]), 0_int64)) then
    error stop "blue_norm2_tuned options failed"
  end if
  if (transfer(dot2_tuned([3.0_wp, 4.0_wp], [3.0_wp, 4.0_wp], 2048, 0), 0_int64) /= &
      transfer(dot2([3.0_wp, 4.0_wp], [3.0_wp, 4.0_wp]), 0_int64)) then
    error stop "dot2_tuned failed"
  end if
  if (transfer(dot2_tuned([3.0_wp, 4.0_wp], [3.0_wp, 4.0_wp], proof=2), 0_int64) /= &
      transfer(dot2([3.0_wp, 4.0_wp], [3.0_wp, 4.0_wp]), 0_int64)) then
    error stop "dot2_tuned proof failed"
  end if
  if (transfer(dot2_tuned_floor([3.0_wp, 4.0_wp], [3.0_wp, 4.0_wp]), 0_int64) /= &
      transfer(dot2_tuned([3.0_wp, 4.0_wp], [3.0_wp, 4.0_wp]), 0_int64)) then
    error stop "dot2_tuned_floor failed"
  end if
  if (transfer(dot2_tuned_floor([3.0_wp, 4.0_wp], [3.0_wp, 4.0_wp], product_floor=5), 0_int64) /= &
      transfer(dot2([3.0_wp, 4.0_wp], [3.0_wp, 4.0_wp]), 0_int64)) then
    error stop "dot2_tuned_floor bits failed"
  end if
  if (transfer(blue_norm2_tuned([3.0_wp, 4.0_wp], share=1, proof=1), 0_int64) /= &
      transfer(blue_norm2([3.0_wp, 4.0_wp]), 0_int64)) then
    error stop "blue_norm2_tuned schedule failed"
  end if

  call safe_givens(3.0e305_wp, 4.0e305_wp, gc, gs, gr)
  if (abs(gc - 0.6_wp) > 1.0e-15_wp .or. abs(gs - 0.8_wp) > 1.0e-15_wp .or. &
      abs(gr / 5.0e305_wp - 1.0_wp) > 1.0e-15_wp) then
    error stop "safe_givens failed"
  end if

  r_sum = repro_sum(xs)
  r_dot = repro_dot(xs, ys)
  if (abs(r_sum - 3.0_wp) > 0.0_wp .or. abs(r_dot - 7.0_wp) > 0.0_wp) then
    error stop "repro_sum/repro_dot failed"
  end if

  f_sum = fast_acc_sum(xs)
  fab1 = fab_sum(xs, 1)
  fab2 = fab_sum([1.0_wp, 2.0_wp, 3.0_wp, 4.0_wp], 2)
  if (abs(f_sum - 3.0_wp) > 0.0_wp .or. &
      abs(fab1 - 3.0_wp) > 0.0_wp .or. &
      abs(fab2 - 10.0_wp) > 0.0_wp) then
    error stop "fast_acc_sum/fab_sum failed"
  end if

  call solve_quadratic_real(1.0_wp, -3.0_wp, 2.0_wp, q1, q2, ierr)
  if (ierr /= 0 .or. abs(q1 - 1.0_wp) > 1.0e-15_wp .or. abs(q2 - 2.0_wp) > 1.0e-15_wp) then
    error stop "solve_quadratic_real failed"
  end if

  if (abs(comp_horner([1.0_wp, -2.0_wp, 1.0_wp], 3.0_wp) - 4.0_wp) > 1.0e-15_wp) then
    error stop "comp_horner failed"
  end if

  if (abs(log1mexp(log(2.0_wp)) - log(0.5_wp)) > 1.0e-15_wp) then
    error stop "log1mexp failed"
  end if

  if (abs(log_sinh_positive(1000.0_wp) - (1000.0_wp - log(2.0_wp))) > 1.0e-12_wp) then
    error stop "log_sinh_positive failed"
  end if

  under_a = [scale(1.0_wp, -1022), scale(1.0_wp, -1022)]
  under_b = [scale(1.0_wp, -53), scale(1.0_wp, -53)]
  if (transfer(repro_dot(under_a, under_b), nan_bits) /= transfer(scale(1.0_wp, -1074), nan_bits)) then
    error stop "repro_dot subnormal product underflow failed"
  end if

  over_x = [huge(1.0_wp), -huge(1.0_wp), huge(1.0_wp)]
  over_y = [2.0_wp, 2.0_wp, 1.0_wp]
  if (transfer(repro_dot(over_x, over_y), nan_bits) /= transfer(huge(1.0_wp), nan_bits)) then
    error stop "repro_dot overflow cancellation failed"
  end if

  canon_bits = int(z'7FF8000000000000', int64)
  nan_xs(1) = transfer(int(z'7FF8000000000001', int64), 0.0_wp)
  nan_xs(2) = transfer(int(z'7FF8000000000002', int64), 0.0_wp)
  nan_xsr(1) = nan_xs(2)
  nan_xsr(2) = nan_xs(1)
  nan_ys = [1.0_wp, 1.0_wp]
  s_fwd = repro_sum(nan_xs)
  s_rev = repro_sum(nan_xsr)
  d_fwd = repro_dot(nan_xs, nan_ys)
  d_rev = repro_dot(nan_xsr, nan_ys)
  if (transfer(s_fwd, nan_bits) /= canon_bits .or. &
      transfer(s_rev, nan_bits) /= canon_bits .or. &
      transfer(d_fwd, nan_bits) /= canon_bits .or. &
      transfer(d_rev, nan_bits) /= canon_bits) then
    error stop "repro NaN payload is not canonical"
  end if

  ga = reshape([2.0_wp, 0.0_wp, 0.0_wp, 3.0_wp], [2, 2])
  gb = reshape([1.0_wp, 0.0_wp, 0.0_wp, 1.0_wp], [2, 2])
  gq = reshape([3.0_wp, 0.0_wp, 0.0_wp, 4.0_wp], [2, 2])
  call sym_gev_b_orthonormalize(gb, gq, g_orth, ierr)
  if (ierr /= 0 .or. g_orth > 1.0e-12_wp) then
    error stop "sym_gev_b_orthonormalize failed"
  end if

  gx(:, 1) = [1.0_wp, 1.0e-4_wp]
  glam(1) = 1.0_wp
  call sym_gev_exact_residual(ga, gb, gx, glam, gres, ierr)
  if (ierr /= 0) error stop "sym_gev_exact_residual failed"
  call sym_gev_exact_rayleigh(ga, gb, gx(:, 1), g_lam, g_xax, g_xbx, ierr)
  if (ierr /= 0 .or. g_xbx <= 0.0_wp) error stop "sym_gev_exact_rayleigh failed"
  call sym_gev_subset_refine(ga, gb, gx, glam, 8, 1.0e-12_wp, g_weyl, g_kato, &
       g_rel, g_iters, ierr)
  if (ierr /= 0 .or. g_rel > 1.0e-12_wp .or. abs(glam(1) - 2.0_wp) > 1.0e-8_wp) then
    error stop "sym_gev_subset_refine failed"
  end if

  gb = reshape([1.0_wp, 2.0_wp, 2.0_wp, 1.0_wp], [2, 2])
  gx(:, 1) = [1.0_wp, 0.0_wp]
  call sym_gev_subset_refine(ga, gb, gx, glam, 2, 1.0e-8_wp, g_weyl, g_kato, &
       g_rel, g_iters, ierr)
  if (ierr /= 4) error stop "expected SPD pivot breakdown"

  sa = reshape([4.0_wp, 1.0_wp, 1.0_wp, 3.0_wp], [2, 2])
  sb(:, 1) = [1.0_wp, 1.0_wp]
  sx = 0.0_wp
  call spd_solve_refine(sa, sb, sx, 4, 1.0e-14_wp, g_bwd, g_iters, ierr)
  if (ierr /= 0 .or. abs(sx(1, 1) - 2.0_wp / 11.0_wp) > 1.0e-10_wp .or. &
      abs(sx(2, 1) - 3.0_wp / 11.0_wp) > 1.0e-10_wp) then
    error stop "spd_solve_refine failed"
  end if

  ! Rectangular (3x2) column-major layout verification for eig_cert and spd_solve_refine
  ga3 = reshape([4.0_wp, 1.0_wp, 2.0_wp, &
                 1.0_wp, 5.0_wp, 0.0_wp, &
                 2.0_wp, 0.0_wp, 6.0_wp], [3, 3])
  gb3 = reshape([2.0_wp, 0.0_wp, 1.0_wp, &
                 0.0_wp, 3.0_wp, 0.0_wp, &
                 1.0_wp, 0.0_wp, 4.0_wp], [3, 3])
  gx3(:, 1) = [1.0_wp, 2.0_wp, 3.0_wp]
  gx3(:, 2) = [4.0_wp, -1.0_wp, 2.0_wp]
  glam3 = [2.0_wp, 1.0_wp]
  gres3_ref(:, 1) = [2.0_wp, -1.0_wp, -6.0_wp]
  gres3_ref(:, 2) = [9.0_wp, 2.0_wp, 8.0_wp]
  call sym_gev_exact_residual(ga3, gb3, gx3, glam3, gres3, ierr)
  if (ierr /= 0 .or. maxval(abs(gres3 - gres3_ref)) > 0.0_wp) then
    error stop "sym_gev_exact_residual 3x2 col-major layout failed"
  end if

  sb3(:, 1) = [12.0_wp, 11.0_wp, 20.0_wp]
  sb3(:, 2) = [19.0_wp, -1.0_wp, 20.0_wp]
  sx3 = 0.0_wp
  call spd_solve_refine(ga3, sb3, sx3, 4, 1.0e-14_wp, g_bwd, g_iters, ierr)
  if (ierr /= 0 .or. maxval(abs(sx3 - gx3)) > 1.0e-12_wp) then
    error stop "spd_solve_refine 3x2 col-major layout failed"
  end if

  b2_a = reshape([2.0_wp, 0.0_wp, 0.0_wp, 3.0_wp], [2, 2])
  b2_s11 = reshape([1.0_wp], [1, 1])
  b2_l11 = reshape([1.0_wp], [1, 1])
  b2_d = [1.0_wp]
  b2_x(:, 1) = [1.0_wp, 0.2_wp]
  b2_lam = 0.0_wp
  call sym_gev_subset_refine_block2(b2_a, b2_s11, b2_l11, b2_d, b2_x, b2_lam, &
       8, 1.0e-12_wp, b2_weyl, b2_kato, b2_rel, b2_iters, ierr)
  if (ierr /= 0 .or. b2_rel > 1.0e-12_wp .or. abs(b2_lam(1) - 2.0_wp) > 1.0e-8_wp) then
    error stop "sym_gev_subset_refine_block2 failed"
  end if
  call sym_gev_subset_refine_block2(b2_a, b2_s11, b2_l11, b2_d, b2_x, b2_lam, &
       -1, 1.0e-12_wp, b2_weyl, b2_kato, b2_rel, b2_iters, ierr)
  if (ierr /= 1) error stop "negative max_iters must return ierr 1"

  ! v0.10.0 zero-copy column-major dense operations
  cm_a = reshape([1.0e8_wp, 1.0_wp, 2.0_wp, 3.0_wp, -1.0e8_wp, 4.0_wp], [2, 3])
  cm_b = reshape([1.0e8_wp, 1.5_wp, 1.0e8_wp, 1.0_wp, 2.0_wp, 1.0_wp], [3, 2])
  cm_x = [1.0e8_wp, 1.5_wp, 1.0e8_wp]
  call gemv_dot2(cm_a, cm_x, cm_y, ierr)
  if (ierr /= 0 .or. abs(cm_y(1) - 3.0_wp) > 0.0_wp) error stop "Fortran gemv_dot2 failed"
  call gemm_dot2(cm_a, cm_b, cm_c, ierr)
  if (ierr /= 0 .or. abs(cm_c(1, 1) - 3.0_wp) > 0.0_wp .or. &
      abs(cm_c(1, 2) - 4.0_wp) > 0.0_wp .or. abs(cm_c(2, 2) - 11.0_wp) > 0.0_wp) then
    error stop "Fortran gemm_dot2 failed"
  end if
  call ozaki2_gemm(cm_a, cm_b, cm_oz, cm_ozb, ierr)
  if (ierr /= 0 .or. abs(cm_oz(1, 1) - 3.0_wp) > cm_ozb(1, 1)) error stop "Fortran ozaki2_gemm failed"
  call exact_gemm(cm_a, cm_b, cm_ex, ierr=ierr)
  if (ierr /= 0 .or. abs(cm_ex(1, 1) - 3.0_wp) > 0.0_wp .or. &
      abs(cm_ex(1, 2) - 4.0_wp) > 0.0_wp) then
    error stop "Fortran exact_gemm failed"
  end if
  call gemm_exact_residual(cm_a, cm_b, cm_ex, cm_res, ierr)
  if (ierr /= 0 .or. maxval(abs(cm_res)) > 0.0_wp) error stop "Fortran gemm_exact_residual failed"
  cm_ruiz = reshape([1.0e6_wp, 1.0_wp, 1.0_wp, 1.0e-6_wp], [2, 2])
  call ruiz_equilibrate(cm_ruiz, 32, 1.0e-12_wp, cm_dr, cm_dc, ierr)
  if (ierr /= 0 .or. minval(cm_dr) <= 0.0_wp .or. minval(cm_dc) <= 0.0_wp) then
    error stop "Fortran ruiz_equilibrate failed"
  end if
  cm_ruiz(2, 1) = ieee_value(1.0_wp, ieee_quiet_nan)
  call ruiz_equilibrate(cm_ruiz, 32, 1.0e-12_wp, cm_dr, cm_dc, ierr)
  if (ierr /= 0 .or. .not. (all(ieee_is_nan(cm_ruiz)) .and. all(ieee_is_nan(cm_dr)) .and. &
      all(ieee_is_nan(cm_dc)))) then
    error stop "Fortran ruiz_equilibrate lost a NaN"
  end if

  block
    type(rgsafemath_binary128_t) :: qone, qtwo
    integer(c_int64_t) :: one_hi, two_hi
    one_hi = int(z'3fff000000000000', c_int64_t)
    two_hi = int(z'4000000000000000', c_int64_t)
    qone%lo = 0_c_int64_t
    qone%hi = one_hi
    ierr = rgsafemath_binary128_add(qone, qone, qtwo)
    if (ierr /= 0 .or. qtwo%lo /= 0_c_int64_t .or. qtwo%hi /= two_hi) then
      error stop "Fortran binary128 add failed"
    end if
  end block

  block
    real(wp) :: cut, wdot, mlo(9), mhi(9), glo, ghi, llo, lhi
    real(wp) :: p3(3), q3(3), h3(3, 3)
    integer(c_int32_t) :: s3(3)
    integer :: cmp, meth
    cut = division_cutoff_ge(1.0_wp, 3.0_wp)
    if (cut / 3.0_wp < 1.0_wp) error stop "Fortran division_cutoff_ge failed"

    p3 = [3.0_wp, 4.0_wp, 0.0_wp]
    q3 = [0.0_wp, 0.0_wp, 0.0_wp]
    h3 = reshape([1.0_wp, 0.0_wp, 0.0_wp, &
                  0.0_wp, 1.0_wp, 0.0_wp, &
                  0.0_wp, 0.0_wp, 1.0_wp], [3, 3])
    s3 = [0_c_int32_t, 0_c_int32_t, 0_c_int32_t]
    call affine_norm_sq_cmp(p3, q3, h3, s3, 5.0_wp, cmp, ierr)
    if (ierr /= 0 .or. cmp /= 0) error stop "Fortran affine_norm_sq_cmp equality failed"

    call exact_weighted_dot([1.0e8_wp, 1.0_wp, -1.0e8_wp], &
         [1.0e8_wp, 2.0_wp, 1.0e8_wp], [1.0_wp, 3.0_wp, 1.0_wp], wdot, ierr)
    if (ierr /= 0 .or. abs(wdot - 6.0_wp) > 0.0_wp) error stop "Fortran exact_weighted_dot failed"

    call logdet_moment_bounds(0.1_wp, 0.1_wp, 0.01_wp, 0.01_wp, 0.2_wp, llo, lhi, ierr)
    if (ierr /= 0 .or. llo > lhi) error stop "Fortran logdet_moment_bounds failed"

    call erfcx_moments_certified(1.25_wp, 8, mlo, mhi, meth, ierr)
    if (ierr /= 0 .or. any(mlo > mhi) .or. mhi(9) - mlo(9) > 1.0e-12_wp * mlo(9)) then
      error stop "Fortran erfcx_moments_certified failed"
    end if
    call erfcx_gap_certified(1.25_wp, glo, ghi, meth, ierr)
    if (ierr /= 0 .or. ghi >= 0.0_wp .or. glo > ghi) then
      error stop "Fortran erfcx_gap_certified failed"
    end if
  end block

  block
    real(wp) :: ra(2, 2), rz(2, 2), rid(2, 2), rres(2, 2), rerr(2, 2), rrow(2)
    real(wp) :: r_inf, z_inf, inv_err
    ra = reshape([4.0_wp, 1.0_wp, 1.0_wp, 3.0_wp], [2, 2])
    rz = reshape([3.0_wp / 11.0_wp, -1.0_wp / 11.0_wp, &
                  -1.0_wp / 11.0_wp, 4.0_wp / 11.0_wp], [2, 2])
    rid = reshape([1.0_wp, 0.0_wp, 0.0_wp, 1.0_wp], [2, 2])
    call row_abs_upper(ra, rrow, ierr)
    if (ierr /= 0 .or. rrow(1) < 5.0_wp .or. rrow(2) < 4.0_wp) then
      error stop "Fortran row_abs_upper failed"
    end if
    call fma_residual_bound(ra, rz, rid, rrow, rres, rerr, ierr)
    if (ierr /= 0 .or. any(abs(rres) > rerr + 1.0e-14_wp)) then
      error stop "Fortran fma_residual_bound failed"
    end if
    call inverse_residual_bound(ra, rz, r_inf, z_inf, inv_err, ierr)
    if (ierr /= 0 .or. r_inf >= 1.0e-13_wp .or. inv_err >= 1.0e-13_wp) then
      error stop "Fortran inverse_residual_bound failed"
    end if
  end block

  print *, "Fortran rgsafemath tests PASSED"
end program test_rgsafemath
