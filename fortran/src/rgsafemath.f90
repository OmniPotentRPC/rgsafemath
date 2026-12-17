! MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
!> High-level idiomatic Fortran 2008 interface for rgsafemath.
module rgsafemath
  use, intrinsic :: iso_c_binding, only: c_double, c_size_t, c_int32_t
  use rgsafemath_ffi
  implicit none
  private

  integer, parameter, public :: wp = c_double

  public :: verify_no_fp_contraction
  public :: sum2, sum_k, dot2, dot_k
  public :: exact_fma
  public :: ozaki2_dot
  public :: ln_certified, ln1p_certified, exp_certified, expm1_certified, atan_certified
  public :: half_minus_atan_over_pi, one_minus_sum
  public :: erfcx_certified, erfc_certified, erf_certified
  public :: lambert_w0_certified, lambert_wm1_certified
  public :: phi1_certified, phi2_certified, sinpi_certified, cospi_certified
  public :: sincospi_certified, sinhc_pair_certified
  public :: log_add_exp_certified, log_sum_exp_certified
  public :: exp_certified_slice, erfcx_certified_slice
  public :: phi1_certified_slice, phi2_certified_slice
  public :: sinpi_certified_slice, cospi_certified_slice, sincospi_certified_slice
  public :: repro_sum, repro_dot, fast_acc_sum, fab_sum
  public :: blue_norm2, safe_givens, solve_quadratic_real
  public :: comp_horner, comp_clenshaw
  public :: log1mexp, log_sinh_positive
  public :: rgsafemath_sum2_t, rgsafemath_sum2_init, rgsafemath_sum2_add
  public :: rgsafemath_sum2_add_prod, rgsafemath_sum2_merge, rgsafemath_sum2_value

contains

  logical function verify_no_fp_contraction() result(ok)
    ok = (rgsafemath_verify_no_fp_contraction() /= 0_c_int32_t)
  end function

  real(wp) function sum2(x) result(s)
    real(wp), intent(in) :: x(:)
    if (size(x) == 0) then
      s = 0.0_wp
    else
      s = rgsafemath_sum2(x, int(size(x), c_size_t))
    end if
  end function

  real(wp) function sum_k(x, k) result(s)
    real(wp), intent(in) :: x(:)
    integer, intent(in) :: k
    if (size(x) == 0) then
      s = 0.0_wp
    else
      s = rgsafemath_sum_k(x, int(size(x), c_size_t), int(k, c_size_t))
    end if
  end function

  real(wp) function dot2(x, y) result(d)
    real(wp), intent(in) :: x(:), y(:)
    if (size(x) == 0 .or. size(x) /= size(y)) then
      d = 0.0_wp
    else
      d = rgsafemath_dot2(x, y, int(size(x), c_size_t))
    end if
  end function

  real(wp) function dot_k(x, y, k) result(d)
    real(wp), intent(in) :: x(:), y(:)
    integer, intent(in) :: k
    if (size(x) == 0 .or. size(x) /= size(y)) then
      d = 0.0_wp
    else
      d = rgsafemath_dot_k(x, y, int(size(x), c_size_t), int(k, c_size_t))
    end if
  end function

  real(wp) function exact_fma(a, b, c) result(r)
    real(wp), intent(in) :: a, b, c
    r = rgsafemath_exact_fma(a, b, c)
  end function

  subroutine ozaki2_dot(x, y, val, abs_bound, ierr)
    real(wp), intent(in) :: x(:), y(:)
    real(wp), intent(out) :: val, abs_bound
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    if (size(x) /= size(y)) then
      val = 0.0_wp
      abs_bound = 0.0_wp
      if (present(ierr)) ierr = 2
      return
    end if
    rc = rgsafemath_ozaki2_dot(x, y, int(size(x), c_size_t), val, abs_bound)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  real(wp) function ln_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_ln_certified(x)
  end function

  real(wp) function ln1p_certified(t) result(r)
    real(wp), intent(in) :: t
    r = rgsafemath_ln1p_certified(t)
  end function

  real(wp) function exp_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_exp_certified(x)
  end function

  real(wp) function expm1_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_expm1_certified(x)
  end function

  real(wp) function atan_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_atan_certified(x)
  end function

  real(wp) function half_minus_atan_over_pi(t) result(r)
    real(wp), intent(in) :: t
    r = rgsafemath_half_minus_atan_over_pi(t)
  end function

  real(wp) function one_minus_sum(probs) result(r)
    real(wp), intent(in) :: probs(:)
    if (size(probs) == 0) then
      r = 1.0_wp
    else
      r = rgsafemath_one_minus_sum(probs, int(size(probs), c_size_t))
    end if
  end function

  real(wp) function erfcx_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_erfcx_certified(x)
  end function

  real(wp) function erfc_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_erfc_certified(x)
  end function

  real(wp) function erf_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_erf_certified(x)
  end function

  real(wp) function lambert_w0_certified(z) result(r)
    real(wp), intent(in) :: z
    r = rgsafemath_lambert_w0_certified(z)
  end function

  real(wp) function lambert_wm1_certified(z) result(r)
    real(wp), intent(in) :: z
    r = rgsafemath_lambert_wm1_certified(z)
  end function

  real(wp) function phi1_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_phi1_certified(x)
  end function

  real(wp) function phi2_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_phi2_certified(x)
  end function

  real(wp) function sinpi_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_sinpi_certified(x)
  end function

  real(wp) function cospi_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_cospi_certified(x)
  end function

  real(wp) function log_add_exp_certified(a, b) result(r)
    real(wp), intent(in) :: a, b
    r = rgsafemath_log_add_exp_certified(a, b)
  end function

  real(wp) function log_sum_exp_certified(xs) result(r)
    real(wp), intent(in) :: xs(:)
    if (size(xs) == 0) then
      r = -huge(1.0_wp)
    else
      r = rgsafemath_log_sum_exp_certified(xs, int(size(xs), c_size_t))
    end if
  end function

  subroutine sincospi_certified(x, s_out, c_out)
    real(wp), intent(in) :: x
    real(wp), intent(out) :: s_out, c_out
    call rgsafemath_sincospi(x, s_out, c_out)
  end subroutine

  subroutine sinhc_pair_certified(x, sinhc_out, e_out)
    real(wp), intent(in) :: x
    real(wp), intent(out) :: sinhc_out, e_out
    call rgsafemath_sinhc_pair(x, sinhc_out, e_out)
  end subroutine

  subroutine exp_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_exp_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine erfcx_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_erfcx_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine phi1_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_phi1_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine phi2_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_phi2_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine sinpi_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_sinpi_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine cospi_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_cospi_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine sincospi_certified_slice(xs, s_out, c_out)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: s_out(:), c_out(:)
    integer :: n
    n = min(size(xs), size(s_out), size(c_out))
    if (n > 0) then
      call rgsafemath_sincospi_slice(xs, int(n, c_size_t), s_out, c_out)
    end if
  end subroutine

  real(wp) function repro_sum(xs) result(r)
    real(wp), intent(in) :: xs(:)
    if (size(xs) == 0) then
      r = 0.0_wp
    else
      r = rgsafemath_repro_sum(xs, int(size(xs), c_size_t))
    end if
  end function

  real(wp) function repro_dot(x, y) result(r)
    real(wp), intent(in) :: x(:), y(:)
    if (size(x) == 0 .or. size(x) /= size(y)) then
      r = 0.0_wp
    else
      r = rgsafemath_repro_dot(x, y, int(size(x), c_size_t))
    end if
  end function

  real(wp) function fast_acc_sum(xs) result(r)
    real(wp), intent(in) :: xs(:)
    if (size(xs) == 0) then
      r = 0.0_wp
    else
      r = rgsafemath_fast_acc_sum(xs, int(size(xs), c_size_t))
    end if
  end function

  real(wp) function fab_sum(xs, block_size) result(r)
    real(wp), intent(in) :: xs(:)
    integer, intent(in) :: block_size
    if (size(xs) == 0) then
      r = 0.0_wp
    else
      r = rgsafemath_fab_sum(xs, int(size(xs), c_size_t), int(max(block_size, 1), c_size_t))
    end if
  end function

  real(wp) function blue_norm2(x) result(r)
    real(wp), intent(in) :: x(:)
    if (size(x) == 0) then
      r = 0.0_wp
    else
      r = rgsafemath_blue_norm2(x, int(size(x), c_size_t))
    end if
  end function

  subroutine safe_givens(f, g, c_out, s_out, r_out, ierr)
    real(wp), intent(in) :: f, g
    real(wp), intent(out) :: c_out, s_out, r_out
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    rc = rgsafemath_safe_givens(f, g, c_out, s_out, r_out)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine solve_quadratic_real(a, b, c, r1, r2, ierr)
    real(wp), intent(in) :: a, b, c
    real(wp), intent(out) :: r1, r2
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    rc = rgsafemath_solve_quadratic_real(a, b, c, r1, r2)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  real(wp) function comp_horner(coeffs, x) result(r)
    real(wp), intent(in) :: coeffs(:)
    real(wp), intent(in) :: x
    if (size(coeffs) == 0) then
      r = 0.0_wp
    else
      r = rgsafemath_comp_horner(coeffs, int(size(coeffs), c_size_t), x)
    end if
  end function

  subroutine comp_clenshaw(coeffs, x, val_out, err_out)
    real(wp), intent(in) :: coeffs(:)
    real(wp), intent(in) :: x
    real(wp), intent(out) :: val_out
    real(wp), intent(out), optional :: err_out
    real(wp) :: eb
    if (size(coeffs) == 0) then
      val_out = 0.0_wp
      eb = 0.0_wp
    else
      val_out = rgsafemath_comp_clenshaw(coeffs, int(size(coeffs), c_size_t), x, eb)
    end if
    if (present(err_out)) err_out = eb
  end subroutine

  real(wp) function log1mexp(a) result(r)
    real(wp), intent(in) :: a
    r = rgsafemath_log1mexp(a)
  end function

  real(wp) function log_sinh_positive(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_log_sinh_positive(x)
  end function

end module rgsafemath
