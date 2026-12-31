! MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
!> High-level idiomatic Fortran 2008 interface for rgsafemath.
module rgsafemath
  use, intrinsic :: iso_c_binding, only: c_double, c_size_t, c_int32_t, c_int64_t
  use rgsafemath_ffi
  implicit none
  private

  integer, parameter, public :: wp = c_double

  public :: verify_no_fp_contraction
  public :: sum2, sum_k, dot2, dot_k
  public :: exact_fma
  public :: ozaki2_dot
  public :: ln_certified, ln_fast, ln1p_certified, exp_certified, expm1_certified, atan_certified
  public :: asin_certified, acos_certified, atan2_certified
  public :: log2_certified, log10_certified
  public :: half_minus_atan_over_pi, one_minus_sum
  public :: erfcx_certified, erfcx_deriv_certified, erfc_certified, erf_certified
  public :: lambert_w0_certified, lambert_wm1_certified
  public :: phi1_certified, phi2_certified, sinpi_certified, cospi_certified
  public :: sincospi_certified, sinhc_pair_certified
  public :: sin_certified, cos_certified, tan_certified, sinh_certified, cosh_certified
  public :: tanh_certified, asinh_certified, acosh_certified, atanh_certified, cbrt_certified
  public :: pow_certified, hypot_certified, sincos_certified, sinhcosh_certified
  public :: log_add_exp_certified, log_sum_exp_certified
  public :: exp_certified_slice, ln_certified_slice, ln_fast_slice, erfcx_certified_slice, erfcx_deriv_slice
  public :: expm1_certified_slice, ln1p_certified_slice, atan_certified_slice, atan2_certified_slice
  public :: asin_certified_slice, acos_certified_slice, erf_certified_slice, erfc_certified_slice
  public :: expm1_certified_slice_parallel, ln1p_certified_slice_parallel, atan_certified_slice_parallel
  public :: atan2_certified_slice_parallel, asin_certified_slice_parallel, acos_certified_slice_parallel
  public :: erf_certified_slice_parallel, erfc_certified_slice_parallel
  public :: erfcx_deriv_certified_slice
  public :: phi1_certified_slice, phi2_certified_slice
  public :: sinpi_certified_slice, cospi_certified_slice, sincospi_certified_slice
  public :: sin_certified_slice, cos_certified_slice, sinh_certified_slice, cosh_certified_slice
  public :: tanh_certified_slice, sincos_certified_slice, sinhcosh_certified_slice
  public :: repro_sum, repro_dot, fast_acc_sum, fab_sum
  public :: blue_norm2, blue_norm2_tuned, dot2_tuned, dot2_tuned_floor
  public :: safe_givens, solve_quadratic_real
  public :: comp_horner, comp_clenshaw
  public :: log1mexp, log_sinh_positive
  public :: sym_gev_exact_residual, sym_gev_exact_rayleigh, sym_gev_b_orthonormalize
  public :: sym_gev_subset_refine, sym_gev_subset_refine_block2
  public :: ogita_aishima_sygev_refine, spd_solve_refine
  public :: gemv_dot2, gemm_dot2, ozaki2_gemm, gemm_exact_residual, exact_gemm, ruiz_equilibrate
  public :: rgsafemath_binary128_t, rgsafemath_binary128_opts_t
  public :: rgsafemath_binary128_add, rgsafemath_binary128_sub
  public :: rgsafemath_binary128_mul, rgsafemath_binary128_div
  public :: rgsafemath_binary128_sqrt, rgsafemath_binary128_fma
  public :: rgsafemath_binary128_from_f64, rgsafemath_binary128_to_f64
  public :: rgsafemath_binary128_sum, rgsafemath_binary128_dot
  public :: rgsafemath_binary128_norm2
  public :: rgsafemath_binary128_gemv, rgsafemath_binary128_gemm
  public :: rgsafemath_sum2_t, rgsafemath_sum2_init, rgsafemath_sum2_add
  public :: rgsafemath_sum2_add_prod, rgsafemath_sum2_merge, rgsafemath_sum2_value
  public :: division_cutoff_ge, affine_norm_sq_cmp, exact_weighted_dot
  public :: logdet_moment_bounds, erfcx_moments_certified, erfcx_gap_certified
  public :: row_abs_upper, fma_residual_bound, inverse_residual_bound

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

  real(wp) function ln_fast(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_ln_fast(x)
  end function

  real(wp) function ln1p_certified(t) result(r)
    real(wp), intent(in) :: t
    r = rgsafemath_ln1p_certified(t)
  end function

  real(wp) function log2_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_log2_certified(x)
  end function

  real(wp) function log10_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_log10_certified(x)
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

  real(wp) function asin_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_asin_certified(x)
  end function

  real(wp) function acos_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_acos_certified(x)
  end function

  real(wp) function atan2_certified(y, x) result(r)
    real(wp), intent(in) :: y, x
    r = rgsafemath_atan2_certified(y, x)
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

  !> Derivative of erfcx.
  real(wp) function erfcx_deriv_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_erfcx_deriv_certified(x)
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

  real(wp) function sin_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_sin_certified(x)
  end function

  real(wp) function cos_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_cos_certified(x)
  end function

  real(wp) function tan_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_tan_certified(x)
  end function

  real(wp) function sinh_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_sinh_certified(x)
  end function

  real(wp) function cosh_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_cosh_certified(x)
  end function

  real(wp) function tanh_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_tanh_certified(x)
  end function

  real(wp) function asinh_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_asinh_certified(x)
  end function

  real(wp) function acosh_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_acosh_certified(x)
  end function

  real(wp) function atanh_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_atanh_certified(x)
  end function

  real(wp) function cbrt_certified(x) result(r)
    real(wp), intent(in) :: x
    r = rgsafemath_cbrt_certified(x)
  end function

  real(wp) function pow_certified(x, y) result(r)
    real(wp), intent(in) :: x, y
    r = rgsafemath_pow_certified(x, y)
  end function

  real(wp) function hypot_certified(x, y) result(r)
    real(wp), intent(in) :: x, y
    r = rgsafemath_hypot_certified(x, y)
  end function

  subroutine sincos_certified(x, s_out, c_out)
    real(wp), intent(in) :: x
    real(wp), intent(out) :: s_out, c_out
    call rgsafemath_sincos(x, s_out, c_out)
  end subroutine

  subroutine sinhcosh_certified(x, s_out, c_out)
    real(wp), intent(in) :: x
    real(wp), intent(out) :: s_out, c_out
    call rgsafemath_sinhcosh(x, s_out, c_out)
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

  subroutine ln_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_ln_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine expm1_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_expm1_slice, xs, out_y, ierr)
  end subroutine

  subroutine expm1_certified_slice_parallel(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_expm1_slice_parallel, xs, out_y, ierr)
  end subroutine

  subroutine ln1p_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_ln1p_slice, xs, out_y, ierr)
  end subroutine

  subroutine ln1p_certified_slice_parallel(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_ln1p_slice_parallel, xs, out_y, ierr)
  end subroutine

  subroutine atan_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_atan_slice, xs, out_y, ierr)
  end subroutine

  subroutine atan_certified_slice_parallel(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_atan_slice_parallel, xs, out_y, ierr)
  end subroutine

  subroutine asin_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_asin_slice, xs, out_y, ierr)
  end subroutine

  subroutine asin_certified_slice_parallel(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_asin_slice_parallel, xs, out_y, ierr)
  end subroutine

  subroutine acos_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_acos_slice, xs, out_y, ierr)
  end subroutine

  subroutine acos_certified_slice_parallel(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_acos_slice_parallel, xs, out_y, ierr)
  end subroutine

  subroutine erf_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_erf_slice, xs, out_y, ierr)
  end subroutine

  subroutine erf_certified_slice_parallel(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_erf_slice_parallel, xs, out_y, ierr)
  end subroutine

  subroutine erfc_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_erfc_slice, xs, out_y, ierr)
  end subroutine

  subroutine erfc_certified_slice_parallel(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice1(rgsafemath_erfc_slice_parallel, xs, out_y, ierr)
  end subroutine

  subroutine atan2_certified_slice(ys, xs, out_y, ierr)
    real(wp), intent(in) :: ys(:), xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice2(rgsafemath_atan2_slice, ys, xs, out_y, ierr)
  end subroutine

  subroutine atan2_certified_slice_parallel(ys, xs, out_y, ierr)
    real(wp), intent(in) :: ys(:), xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    call slice2(rgsafemath_atan2_slice_parallel, ys, xs, out_y, ierr)
  end subroutine

  subroutine slice1(kernel, xs, out_y, ierr)
    interface
      function kernel(xs, out_y, n) bind(C) result(rc)
        import :: c_double, c_size_t, c_int32_t
        real(c_double), intent(in) :: xs(*)
        real(c_double), intent(out) :: out_y(*)
        integer(c_size_t), value :: n
        integer(c_int32_t) :: rc
      end function
    end interface
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = kernel(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine slice2(kernel, ys, xs, out_y, ierr)
    interface
      function kernel(ys, xs, out_y, n) bind(C) result(rc)
        import :: c_double, c_size_t, c_int32_t
        real(c_double), intent(in) :: ys(*), xs(*)
        real(c_double), intent(out) :: out_y(*)
        integer(c_size_t), value :: n
        integer(c_int32_t) :: rc
      end function
    end interface
    real(wp), intent(in) :: ys(:), xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(ys), size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = kernel(ys, xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine ln_fast_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_ln_fast_slice(xs, out_y, int(n, c_size_t))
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

  !> Derivative of erfcx at xs.
  subroutine erfcx_deriv_certified_slice(xs, out_d, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_d(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_d))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_erfcx_deriv_certified_slice(xs, out_d, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Derivative of erfcx at xs, given ys = erfcx(xs).
  subroutine erfcx_deriv_slice(xs, ys, out_d, ierr)
    real(wp), intent(in) :: xs(:), ys(:)
    real(wp), intent(out) :: out_d(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(ys), size(out_d))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_erfcx_deriv_slice(xs, ys, out_d, int(n, c_size_t))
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

  subroutine sin_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_sin_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine cos_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_cos_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine sinh_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_sinh_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine cosh_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_cosh_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine tanh_certified_slice(xs, out_y, ierr)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: out_y(:)
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    integer :: n
    n = min(size(xs), size(out_y))
    rc = 0_c_int32_t
    if (n > 0) then
      rc = rgsafemath_tanh_slice(xs, out_y, int(n, c_size_t))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine sincos_certified_slice(xs, s_out, c_out)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: s_out(:), c_out(:)
    integer :: n
    n = min(size(xs), size(s_out), size(c_out))
    if (n > 0) then
      call rgsafemath_sincos_slice(xs, int(n, c_size_t), s_out, c_out)
    end if
  end subroutine

  subroutine sinhcosh_certified_slice(xs, s_out, c_out)
    real(wp), intent(in) :: xs(:)
    real(wp), intent(out) :: s_out(:), c_out(:)
    integer :: n
    n = min(size(xs), size(s_out), size(c_out))
    if (n > 0) then
      call rgsafemath_sinhcosh_slice(xs, int(n, c_size_t), s_out, c_out)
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

  !> Certified norm. An omitted prefix is 256 and an omitted tail is two steps.
  !> norm_tail 0 is one AVX-512 step.
  !> share, proof, merge, workers, parallel_from, block_elems, prefetch_bytes,
  !> prefetch, and lane_split use the codes of rgsafemath_blue_norm2_tuned.
  !> Serial and lanes keep the bits of blue_norm2.
  real(wp) function blue_norm2_tuned(x, twosum_prefix, norm_tail, share, proof, &
      merge, workers, parallel_from, block_elems, prefetch_bytes, prefetch, &
      lane_split) result(r)
    real(wp), intent(in) :: x(:)
    integer, intent(in), optional :: twosum_prefix, norm_tail, share, proof
    integer, intent(in), optional :: merge, workers, parallel_from, block_elems
    integer, intent(in), optional :: prefetch_bytes, prefetch, lane_split
    integer(c_size_t) :: prefix, from_n, block_n
    integer(c_int32_t) :: tail, share_c, proof_c, merge_c, workers_c
    integer(c_int32_t) :: bytes_c, pref_c, split_c
    prefix = 256_c_size_t
    tail = 1_c_int32_t
    share_c = 0_c_int32_t
    proof_c = 0_c_int32_t
    merge_c = 0_c_int32_t
    workers_c = 0_c_int32_t
    from_n = 16384_c_size_t
    block_n = 0_c_size_t
    bytes_c = 0_c_int32_t
    pref_c = 0_c_int32_t
    split_c = 0_c_int32_t
    if (present(twosum_prefix)) prefix = int(twosum_prefix, c_size_t)
    if (present(norm_tail)) tail = int(norm_tail, c_int32_t)
    if (present(share)) share_c = int(share, c_int32_t)
    if (present(proof)) proof_c = int(proof, c_int32_t)
    if (present(merge)) merge_c = int(merge, c_int32_t)
    if (present(workers)) workers_c = int(workers, c_int32_t)
    if (present(parallel_from)) from_n = int(parallel_from, c_size_t)
    if (present(block_elems)) block_n = int(block_elems, c_size_t)
    if (present(prefetch_bytes)) bytes_c = int(prefetch_bytes, c_int32_t)
    if (present(prefetch)) pref_c = int(prefetch, c_int32_t)
    if (present(lane_split)) split_c = int(lane_split, c_int32_t)
    if (size(x) == 0) then
      r = 0.0_wp
    else
      r = rgsafemath_blue_norm2_tuned(x, int(size(x), c_size_t), &
        share_c, proof_c, merge_c, workers_c, &
        from_n, block_n, bytes_c, pref_c, &
        split_c, prefix, tail)
    end if
  end function

  !> Certified dot. The default proof uses the proved tail.
  !> A non-default prefix on that proof is honored.
  !> Proof 1 keeps the previous two-sum tail on the serial dot.
  !> Proof 2 runs the dominating dot on the calling thread.
  !> That dot uses the proved tail and applies the prefix.
  !> An omitted prefix is 256 and an omitted tail is two steps.
  !> The schedule arguments use the codes of blue_norm2_tuned.
  real(wp) function dot2_tuned(x, y, twosum_prefix, norm_tail, share, proof, &
      merge, workers, parallel_from, block_elems, prefetch_bytes, prefetch, &
      lane_split) result(d)
    real(wp), intent(in) :: x(:), y(:)
    integer, intent(in), optional :: twosum_prefix, norm_tail, share, proof
    integer, intent(in), optional :: merge, workers, parallel_from, block_elems
    integer, intent(in), optional :: prefetch_bytes, prefetch, lane_split
    integer(c_size_t) :: prefix, from_n, block_n
    integer(c_int32_t) :: tail, share_c, proof_c, merge_c, workers_c
    integer(c_int32_t) :: bytes_c, pref_c, split_c
    prefix = 256_c_size_t
    tail = 1_c_int32_t
    share_c = 0_c_int32_t
    proof_c = 0_c_int32_t
    merge_c = 0_c_int32_t
    workers_c = 0_c_int32_t
    from_n = 16384_c_size_t
    block_n = 0_c_size_t
    bytes_c = 0_c_int32_t
    pref_c = 0_c_int32_t
    split_c = 0_c_int32_t
    if (present(twosum_prefix)) prefix = int(twosum_prefix, c_size_t)
    if (present(norm_tail)) tail = int(norm_tail, c_int32_t)
    if (present(share)) share_c = int(share, c_int32_t)
    if (present(proof)) proof_c = int(proof, c_int32_t)
    if (present(merge)) merge_c = int(merge, c_int32_t)
    if (present(workers)) workers_c = int(workers, c_int32_t)
    if (present(parallel_from)) from_n = int(parallel_from, c_size_t)
    if (present(block_elems)) block_n = int(block_elems, c_size_t)
    if (present(prefetch_bytes)) bytes_c = int(prefetch_bytes, c_int32_t)
    if (present(prefetch)) pref_c = int(prefetch, c_int32_t)
    if (present(lane_split)) split_c = int(lane_split, c_int32_t)
    if (size(x) == 0 .or. size(x) /= size(y)) then
      d = 0.0_wp
    else
      d = rgsafemath_dot2_tuned(x, y, int(size(x), c_size_t), &
        share_c, proof_c, merge_c, workers_c, &
        from_n, block_n, bytes_c, pref_c, &
        split_c, prefix, tail)
    end if
  end function

  !> Certified dot with a product-floor code.
  !> 0 is the decremented-magnitude minimum.
  !> 1 compares the product and the two factors.
  !> 2 keeps a raw minimum and scans when that minimum is zero.
  !> 3 is the repaired product step, and it is the default.
  !> 4 records a lane whose sum did not keep the product.
  !> 5 xors the magnitude bits of the lane step and the product.
  !> Any other code selects the repaired step.
  !> dot2_tuned is unchanged.
  real(wp) function dot2_tuned_floor(x, y, twosum_prefix, norm_tail, share, proof, &
      merge, workers, parallel_from, block_elems, prefetch_bytes, prefetch, &
      lane_split, product_floor) result(d)
    real(wp), intent(in) :: x(:), y(:)
    integer, intent(in), optional :: twosum_prefix, norm_tail, share, proof
    integer, intent(in), optional :: merge, workers, parallel_from, block_elems
    integer, intent(in), optional :: prefetch_bytes, prefetch, lane_split
    integer, intent(in), optional :: product_floor
    integer(c_size_t) :: prefix, from_n, block_n
    integer(c_int32_t) :: tail, share_c, proof_c, merge_c, workers_c
    integer(c_int32_t) :: bytes_c, pref_c, split_c, floor_c
    prefix = 256_c_size_t
    tail = 1_c_int32_t
    share_c = 0_c_int32_t
    proof_c = 0_c_int32_t
    merge_c = 0_c_int32_t
    workers_c = 0_c_int32_t
    from_n = 16384_c_size_t
    block_n = 0_c_size_t
    bytes_c = 0_c_int32_t
    pref_c = 0_c_int32_t
    split_c = 0_c_int32_t
    floor_c = 3_c_int32_t
    if (present(twosum_prefix)) prefix = int(twosum_prefix, c_size_t)
    if (present(norm_tail)) tail = int(norm_tail, c_int32_t)
    if (present(share)) share_c = int(share, c_int32_t)
    if (present(proof)) proof_c = int(proof, c_int32_t)
    if (present(merge)) merge_c = int(merge, c_int32_t)
    if (present(workers)) workers_c = int(workers, c_int32_t)
    if (present(parallel_from)) from_n = int(parallel_from, c_size_t)
    if (present(block_elems)) block_n = int(block_elems, c_size_t)
    if (present(prefetch_bytes)) bytes_c = int(prefetch_bytes, c_int32_t)
    if (present(prefetch)) pref_c = int(prefetch, c_int32_t)
    if (present(lane_split)) split_c = int(lane_split, c_int32_t)
    if (present(product_floor)) floor_c = int(product_floor, c_int32_t)
    if (size(x) == 0 .or. size(x) /= size(y)) then
      d = 0.0_wp
    else
      d = rgsafemath_dot2_tuned_floor(x, y, int(size(x), c_size_t), &
        share_c, proof_c, merge_c, workers_c, &
        from_n, block_n, bytes_c, pref_c, &
        split_c, prefix, tail, floor_c)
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

  subroutine sym_gev_exact_residual(a, b, x, lambda, r_out, ierr)
    real(wp), intent(in) :: a(:, :), b(:, :), x(:, :), lambda(:)
    real(wp), intent(out) :: r_out(:, :)
    integer, intent(out), optional :: ierr
    integer :: n, m
    integer(c_int32_t) :: rc
    n = size(a, 1)
    m = size(x, 2)
    if (size(a, 2) /= n .or. size(b, 1) /= n .or. size(b, 2) /= n .or. &
        size(x, 1) /= n .or. size(lambda) < m .or. size(r_out, 1) /= n .or. &
        size(r_out, 2) < m) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (n == 0 .or. m == 0) then
      rc = 0_c_int32_t
    else
      rc = rgsafemath_sym_gev_exact_residual_cm(a, b, x, lambda, &
           int(n, c_size_t), int(m, c_size_t), r_out)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine sym_gev_exact_rayleigh(a, b, x, lambda_out, xax_out, xbx_out, ierr)
    real(wp), intent(in) :: a(:, :), b(:, :), x(:)
    real(wp), intent(out) :: lambda_out, xax_out, xbx_out
    integer, intent(out), optional :: ierr
    integer :: n
    integer(c_int32_t) :: rc
    n = size(a, 1)
    lambda_out = 0.0_wp
    xax_out = 0.0_wp
    xbx_out = 0.0_wp
    if (size(a, 2) /= n .or. size(b, 1) /= n .or. size(b, 2) /= n .or. size(x) /= n) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (n == 0) then
      rc = 3_c_int32_t
    else
      rc = rgsafemath_sym_gev_exact_rayleigh(a, b, x, int(n, c_size_t), &
           lambda_out, xax_out, xbx_out)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine sym_gev_b_orthonormalize(b, x, orth_err_out, ierr)
    real(wp), intent(in) :: b(:, :)
    real(wp), intent(inout) :: x(:, :)
    real(wp), intent(out) :: orth_err_out
    integer, intent(out), optional :: ierr
    integer :: n, m
    integer(c_int32_t) :: rc
    n = size(b, 1)
    m = size(x, 2)
    orth_err_out = 0.0_wp
    if (size(b, 2) /= n .or. size(x, 1) /= n) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (m == 0) then
      rc = 0_c_int32_t
    else if (n == 0) then
      rc = 3_c_int32_t
    else
      rc = rgsafemath_sym_gev_b_orthonormalize_cm(b, x, int(n, c_size_t), &
           int(m, c_size_t), orth_err_out)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine sym_gev_subset_refine(a, b, x, lambda, max_iters, tol, weyl_bounds, &
      kato_bounds, max_rel_res, iters_used, ierr)
    real(wp), intent(in) :: a(:, :), b(:, :)
    real(wp), intent(inout) :: x(:, :), lambda(:)
    integer, intent(in) :: max_iters
    real(wp), intent(in) :: tol
    real(wp), intent(out) :: weyl_bounds(:), kato_bounds(:)
    real(wp), intent(out) :: max_rel_res
    integer, intent(out) :: iters_used
    integer, intent(out), optional :: ierr
    integer :: n, m, iters_in
    integer(c_size_t) :: iters_c
    integer(c_int32_t) :: rc
    n = size(a, 1)
    m = size(x, 2)
    max_rel_res = 0.0_wp
    iters_used = 0
    iters_c = 0_c_size_t
    weyl_bounds = 0.0_wp
    kato_bounds = 0.0_wp
    if (size(a, 2) /= n .or. size(b, 1) /= n .or. size(b, 2) /= n .or. &
        size(x, 1) /= n .or. size(lambda) < m .or. size(weyl_bounds) < m .or. &
        size(kato_bounds) < m) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (m == 0) then
      rc = 0_c_int32_t
    else if (n == 0) then
      rc = 3_c_int32_t
    else
      iters_in = max(max_iters, 0)
      rc = rgsafemath_sym_gev_subset_refine_cm(a, b, x, lambda, &
           int(n, c_size_t), int(m, c_size_t), int(iters_in, c_size_t), tol, &
           weyl_bounds, kato_bounds, max_rel_res, iters_c)
      iters_used = int(iters_c)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine sym_gev_subset_refine_block2(a, s11, l11, d_scale, x, lambda, &
      max_iters, tol, weyl_bounds, kato_bounds, max_rel_res, iters_used, ierr)
    real(wp), intent(in) :: a(:, :), s11(:, :), l11(:, :), d_scale(:)
    real(wp), intent(inout) :: x(:, :), lambda(:)
    integer, intent(in) :: max_iters
    real(wp), intent(in) :: tol
    real(wp), intent(out) :: weyl_bounds(:), kato_bounds(:)
    real(wp), intent(out) :: max_rel_res
    integer, intent(out) :: iters_used
    integer, intent(out), optional :: ierr
    integer :: n, nb, m
    integer(c_size_t) :: iters_c
    integer(c_int32_t) :: rc
    nb = size(s11, 1)
    n = size(a, 1)
    m = size(x, 2)
    max_rel_res = 0.0_wp
    iters_used = 0
    iters_c = 0_c_size_t
    weyl_bounds = 0.0_wp
    kato_bounds = 0.0_wp
    if (max_iters < 0) then
      if (present(ierr)) ierr = 1
      return
    end if
    if (size(a, 2) /= n .or. n /= 2 * nb .or. size(s11, 2) /= nb .or. &
        size(l11, 1) /= nb .or. size(l11, 2) /= nb .or. size(d_scale) /= nb .or. &
        size(x, 1) /= n .or. size(lambda) < m .or. size(weyl_bounds) < m .or. &
        size(kato_bounds) < m) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (m == 0) then
      rc = 0_c_int32_t
    else if (nb == 0) then
      rc = 2_c_int32_t
    else
      rc = rgsafemath_sym_gev_subset_refine_block2_cm(a, s11, l11, d_scale, x, lambda, &
           int(nb, c_size_t), int(m, c_size_t), int(max_iters, c_size_t), tol, &
           weyl_bounds, kato_bounds, max_rel_res, iters_c)
      iters_used = int(iters_c)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine ogita_aishima_sygev_refine(a, b, x, lambda, max_iters, tol, weyl_bounds, &
      max_rel_res, iters_used, ierr)
    real(wp), intent(in) :: a(:, :), b(:, :)
    real(wp), intent(inout) :: x(:, :), lambda(:)
    integer, intent(in) :: max_iters
    real(wp), intent(in) :: tol
    real(wp), intent(out) :: weyl_bounds(:)
    real(wp), intent(out) :: max_rel_res
    integer, intent(out) :: iters_used
    integer, intent(out), optional :: ierr
    integer :: n, iters_in
    integer(c_size_t) :: iters_c
    integer(c_int32_t) :: rc
    real(wp), allocatable :: kato_bounds(:)
    n = size(a, 1)
    max_rel_res = 0.0_wp
    iters_used = 0
    iters_c = 0_c_size_t
    weyl_bounds = 0.0_wp
    if (size(a, 2) /= n .or. size(b, 1) /= n .or. size(b, 2) /= n .or. &
        size(x, 1) /= n .or. size(x, 2) /= n .or. size(lambda) < n .or. &
        size(weyl_bounds) < n) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (n == 0) then
      rc = 0_c_int32_t
    else
      allocate(kato_bounds(n))
      iters_in = max(max_iters, 0)
      rc = rgsafemath_ogita_aishima_sygev_refine_cm(a, b, x, lambda, &
           int(n, c_size_t), int(iters_in, c_size_t), tol, &
           weyl_bounds, kato_bounds, max_rel_res, iters_c)
      iters_used = int(iters_c)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine spd_solve_refine(a, b, x, max_iters, tol, max_bwd_err, iters_used, ierr)
    real(wp), intent(in) :: a(:, :), b(:, :)
    real(wp), intent(inout) :: x(:, :)
    integer, intent(in) :: max_iters
    real(wp), intent(in) :: tol
    real(wp), intent(out) :: max_bwd_err
    integer, intent(out) :: iters_used
    integer, intent(out), optional :: ierr
    integer :: n, nrhs, iters_in
    integer(c_size_t) :: iters_c
    integer(c_int32_t) :: rc
    n = size(a, 1)
    nrhs = size(b, 2)
    max_bwd_err = 0.0_wp
    iters_used = 0
    iters_c = 0_c_size_t
    if (size(a, 2) /= n .or. size(b, 1) /= n .or. size(x, 1) /= n .or. size(x, 2) /= nrhs) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (n == 0 .or. nrhs == 0) then
      rc = 0_c_int32_t
    else
      iters_in = max(max_iters, 0)
      rc = rgsafemath_spd_solve_refine_cm(a, b, x, int(n, c_size_t), &
           int(nrhs, c_size_t), int(iters_in, c_size_t), tol, max_bwd_err, iters_c)
      iters_used = int(iters_c)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine gemv_dot2(a, x, y, ierr)
    real(wp), intent(in) :: a(:, :), x(:)
    real(wp), intent(out) :: y(:)
    integer, intent(out), optional :: ierr
    integer :: m, k
    integer(c_int32_t) :: rc
    m = size(a, 1)
    k = size(a, 2)
    if (size(x) /= k .or. size(y) /= m) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (m == 0) then
      rc = 0_c_int32_t
    else
      rc = rgsafemath_gemv_dot2_cm(a, int(m, c_size_t), int(k, c_size_t), x, y)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine gemm_dot2(a, b, c, ierr)
    real(wp), intent(in) :: a(:, :), b(:, :)
    real(wp), intent(out) :: c(:, :)
    integer, intent(out), optional :: ierr
    integer :: m, k, n
    integer(c_int32_t) :: rc
    m = size(a, 1)
    k = size(a, 2)
    n = size(b, 2)
    if (size(b, 1) /= k .or. size(c, 1) /= m .or. size(c, 2) /= n) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (m == 0 .or. n == 0) then
      rc = 0_c_int32_t
    else
      rc = rgsafemath_gemm_dot2_cm(a, b, int(m, c_size_t), int(k, c_size_t), int(n, c_size_t), c)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine ozaki2_gemm(a, b, val, abs_bound, ierr)
    real(wp), intent(in) :: a(:, :), b(:, :)
    real(wp), intent(out) :: val(:, :), abs_bound(:, :)
    integer, intent(out), optional :: ierr
    integer :: m, k, n
    integer(c_int32_t) :: rc
    m = size(a, 1)
    k = size(a, 2)
    n = size(b, 2)
    if (size(b, 1) /= k .or. size(val, 1) /= m .or. size(val, 2) /= n .or. &
        size(abs_bound, 1) /= m .or. size(abs_bound, 2) /= n) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (m == 0 .or. n == 0) then
      rc = 0_c_int32_t
    else
      rc = rgsafemath_ozaki2_gemm_cm(a, b, int(m, c_size_t), int(k, c_size_t), &
           int(n, c_size_t), val, abs_bound)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine gemm_exact_residual(a, b, c, out, ierr)
    real(wp), intent(in) :: a(:, :), b(:, :), c(:, :)
    real(wp), intent(out) :: out(:, :)
    integer, intent(out), optional :: ierr
    integer :: m, k, n
    integer(c_int32_t) :: rc
    m = size(a, 1)
    k = size(a, 2)
    n = size(b, 2)
    if (size(b, 1) /= k .or. size(c, 1) /= m .or. size(c, 2) /= n .or. &
        size(out, 1) /= m .or. size(out, 2) /= n) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (m == 0 .or. n == 0) then
      rc = 0_c_int32_t
    else
      rc = rgsafemath_gemm_exact_residual_cm(a, b, c, int(m, c_size_t), &
           int(k, c_size_t), int(n, c_size_t), out)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine exact_gemm(a, b, out, backend, ierr)
    real(wp), intent(in) :: a(:, :), b(:, :)
    real(wp), intent(out) :: out(:, :)
    integer, intent(in), optional :: backend
    integer, intent(out), optional :: ierr
    integer :: m, k, n, b_id
    integer(c_int32_t) :: rc
    m = size(a, 1)
    k = size(a, 2)
    n = size(b, 2)
    b_id = 0
    if (present(backend)) b_id = backend
    if (size(b, 1) /= k .or. size(out, 1) /= m .or. size(out, 2) /= n .or. b_id < 0) then
      if (present(ierr)) ierr = 2
      return
    end if
    if (m == 0 .or. n == 0) then
      rc = 0_c_int32_t
    else
      rc = rgsafemath_exact_gemm_cm(a, b, int(m, c_size_t), int(k, c_size_t), &
           int(n, c_size_t), int(b_id, c_int32_t), out)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  ! A matrix with a NaN or an infinity gives NaN in a, dr and dc, with ierr = 0.
  subroutine ruiz_equilibrate(a, max_iters, tol, dr, dc, ierr)
    real(wp), intent(inout) :: a(:, :)
    integer, intent(in) :: max_iters
    real(wp), intent(in) :: tol
    real(wp), intent(out) :: dr(:), dc(:)
    integer, intent(out), optional :: ierr
    integer :: m, n
    integer(c_int32_t) :: rc
    m = size(a, 1)
    n = size(a, 2)
    if (m == 0 .or. n == 0 .or. max_iters < 0 .or. size(dr) /= m .or. size(dc) /= n) then
      if (present(ierr)) ierr = 2
      return
    end if
    rc = rgsafemath_ruiz_equilibrate_cm(a, int(m, c_size_t), int(n, c_size_t), &
         int(max_iters, c_size_t), tol, dr, dc)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  real(wp) function division_cutoff_ge(bound, divisor) result(res)
    real(wp), intent(in) :: bound, divisor
    res = rgsafemath_division_cutoff_ge(bound, divisor)
  end function

  subroutine affine_norm_sq_cmp(p, q, h, s, radius, cmp, ierr)
    real(wp), intent(in) :: p(3), q(3), h(3, 3), radius
    integer(c_int32_t), intent(in) :: s(3)
    integer, intent(out) :: cmp
    integer, intent(out), optional :: ierr
    real(wp) :: h_flat(9)
    integer :: i, j
    integer(c_int32_t) :: c_cmp, rc
    do j = 1, 3
      do i = 1, 3
        h_flat(i + 3 * (j - 1)) = h(i, j)
      end do
    end do
    rc = rgsafemath_affine_norm_sq_cmp(p, q, h_flat, s, radius, c_cmp)
    cmp = int(c_cmp)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine exact_weighted_dot(a, b, w, val, ierr)
    real(wp), intent(in) :: a(:), b(:), w(:)
    real(wp), intent(out) :: val
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    if (size(a) /= size(b) .or. size(a) /= size(w)) then
      val = 0.0_wp
      if (present(ierr)) ierr = 2
      return
    end if
    rc = rgsafemath_exact_weighted_dot(a, b, w, int(size(a), c_size_t), val)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine logdet_moment_bounds(trace_lo, trace_hi, sq_lo, sq_hi, rho, lo, hi, ierr)
    real(wp), intent(in) :: trace_lo, trace_hi, sq_lo, sq_hi, rho
    real(wp), intent(out) :: lo, hi
    integer, intent(out), optional :: ierr
    integer(c_int32_t) :: rc
    rc = rgsafemath_logdet_moment_bounds(trace_lo, trace_hi, sq_lo, sq_hi, rho, lo, hi)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine erfcx_moments_certified(x, max_order, lo, hi, method, ierr)
    real(wp), intent(in) :: x
    integer, intent(in) :: max_order
    real(wp), intent(out) :: lo(:), hi(:)
    integer, intent(out), optional :: method, ierr
    integer(c_int32_t) :: c_method, rc
    if (max_order < 0 .or. size(lo) < max_order + 1 .or. size(hi) < max_order + 1) then
      if (present(ierr)) ierr = 2
      return
    end if
    rc = rgsafemath_erfcx_moments_certified(x, int(max_order, c_size_t), lo, hi, c_method)
    if (present(method)) method = int(c_method)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine erfcx_gap_certified(x, lo, hi, method, ierr)
    real(wp), intent(in) :: x
    real(wp), intent(out) :: lo, hi
    integer, intent(out), optional :: method, ierr
    integer(c_int32_t) :: c_method, rc
    rc = rgsafemath_erfcx_gap_certified(x, lo, hi, c_method)
    if (present(method)) method = int(c_method)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine row_abs_upper(a, row_out, ierr)
    real(wp), intent(in) :: a(:, :)
    real(wp), intent(out) :: row_out(:)
    integer, intent(out), optional :: ierr
    integer :: m, k
    integer(c_int32_t) :: rc
    m = size(a, 1)
    k = size(a, 2)
    if (size(row_out) /= m) then
      if (present(ierr)) ierr = 2
      return
    end if
    rc = rgsafemath_row_abs_upper_cm(int(m, c_size_t), int(k, c_size_t), a, row_out)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine fma_residual_bound(a, b, c, row_abs, r_out, e_out, ierr)
    real(wp), intent(in) :: a(:, :), b(:, :), c(:, :), row_abs(:)
    real(wp), intent(out) :: r_out(:, :), e_out(:, :)
    integer, intent(out), optional :: ierr
    integer :: m, k, n
    integer(c_int32_t) :: rc
    m = size(a, 1)
    k = size(a, 2)
    n = size(b, 2)
    if (size(b, 1) /= k .or. size(c, 1) /= m .or. size(c, 2) /= n .or. &
        size(row_abs) /= m .or. size(r_out, 1) /= m .or. size(r_out, 2) /= n .or. &
        size(e_out, 1) /= m .or. size(e_out, 2) /= n) then
      if (present(ierr)) ierr = 2
      return
    end if
    rc = rgsafemath_fma_residual_bound_cm(int(m, c_size_t), int(k, c_size_t), &
         int(n, c_size_t), a, b, c, row_abs, r_out, e_out)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine inverse_residual_bound(a, z, r_inf, z_inf, inv_error, ierr)
    real(wp), intent(in) :: a(:, :), z(:, :)
    real(wp), intent(out) :: r_inf, z_inf, inv_error
    integer, intent(out), optional :: ierr
    integer :: n, i, j
    integer(c_int32_t) :: rc
    real(wp), allocatable :: a_rm(:, :), z_rm(:, :)
    n = size(a, 1)
    if (n == 0 .or. size(a, 2) /= n .or. size(z, 1) /= n .or. size(z, 2) /= n) then
      r_inf = 0.0_wp
      z_inf = 0.0_wp
      inv_error = 0.0_wp
      if (present(ierr)) ierr = 2
      return
    end if
    ! rgsafemath_inverse_residual_bound expects row-major storage; transpose from
    ! column-major Fortran arrays so memory layout matches C row-major order.
    allocate(a_rm(n, n), z_rm(n, n))
    do j = 1, n
      do i = 1, n
        a_rm(j, i) = a(i, j)
        z_rm(j, i) = z(i, j)
      end do
    end do
    rc = rgsafemath_inverse_residual_bound(int(n, c_size_t), a_rm, z_rm, r_inf, z_inf, inv_error)
    deallocate(a_rm, z_rm)
    if (present(ierr)) ierr = int(rc)
  end subroutine

end module rgsafemath
