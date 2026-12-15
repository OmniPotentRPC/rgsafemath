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

end module rgsafemath
