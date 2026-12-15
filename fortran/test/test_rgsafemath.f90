! MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
program test_rgsafemath
  use rgsafemath
  implicit none

  real(wp) :: xs(4), ys(4), val, bnd, r, p1, p2, sp, cp
  type(rgsafemath_sum2_t) :: acc
  integer :: ierr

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

  print *, "Fortran rgsafemath tests PASSED"
end program test_rgsafemath
