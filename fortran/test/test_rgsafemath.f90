! MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
program test_rgsafemath
  use, intrinsic :: iso_fortran_env, only: int64
  use rgsafemath
  implicit none

  real(wp) :: xs(4), ys(4), val, bnd, r, p1, p2, sp, cp
  real(wp) :: v_in(9), v_out1(9), v_out2(9), sh_v, sh_e, gc, gs, gr, q1, q2
  real(wp) :: r_sum, r_dot, f_sum, fab1, fab2
  real(wp) :: cheb_c(2)
  real(wp) :: under_a(2), under_b(2), over_x(3), over_y(3)
  real(wp) :: nan_xs(2), nan_xsr(2), nan_ys(2)
  real(wp) :: s_fwd, s_rev, d_fwd, d_rev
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

  call exp_certified_slice(v_in, v_out1)
  do idx = 1, 9
    if (abs(v_out1(idx) - exp_certified(v_in(idx))) > 1.0e-15_wp * max(1.0_wp, exp(v_in(idx)))) then
      error stop "exp_certified_slice failed"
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

  print *, "Fortran rgsafemath tests PASSED"
end program test_rgsafemath
