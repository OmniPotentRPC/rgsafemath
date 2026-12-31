! MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
!> Low-level ISO_C_BINDING declarations for librgsafemath.
module rgsafemath_ffi
  use, intrinsic :: iso_c_binding, only: c_double, c_int32_t, c_int64_t, c_ptr, c_size_t
  implicit none
  private

  type, bind(C), public :: rgsafemath_eft_pair_t
    real(c_double) :: hi
    real(c_double) :: lo
  end type rgsafemath_eft_pair_t

  type, bind(C), public :: rgsafemath_sum2_t
    real(c_double) :: sum
    real(c_double) :: comp
  end type rgsafemath_sum2_t

  type, bind(C), public :: rgsafemath_binary128_t
    integer(c_int64_t) :: lo
    integer(c_int64_t) :: hi
  end type rgsafemath_binary128_t

  !> Options for the binary128 reductions and products.
  !> Each field is a 32-bit unsigned integer stored in a 32-bit integer.
  !> A zeroed value is the default.
  !> arith: 0 nearest-even, 1 approximate, 2 toward zero.
  !> accumulate: 0 plain, 1 compensated, 2 reproducible.
  !> block: 0 blocked, 1 unblocked.
  !> threads: 0 or 1 runs on the calling thread.
  !> tier: 0 auto, 1 scalar, 2 SSE2, 3 AVX2, 4 AVX-512, 5 NEON.
  !> prefetch and streaming: nonzero turns those on.
  !> share: elements per worker before a split. 0 keeps the built-in floor.
  !> Pass c_loc(opts) for the opts argument of a binary128 call.
  type, bind(C), public :: rgsafemath_binary128_opts_t
    integer(c_int32_t) :: arith = 0
    integer(c_int32_t) :: accumulate = 0
    integer(c_int32_t) :: block = 0
    integer(c_int32_t) :: threads = 0
    integer(c_int32_t) :: tier = 0
    integer(c_int32_t) :: prefetch = 0
    integer(c_int32_t) :: streaming = 0
    integer(c_int32_t) :: share = 0
  end type rgsafemath_binary128_opts_t

  public :: rgsafemath_binary128_add, rgsafemath_binary128_sub
  public :: rgsafemath_binary128_mul, rgsafemath_binary128_div
  public :: rgsafemath_binary128_sqrt, rgsafemath_binary128_fma
  public :: rgsafemath_binary128_from_f64, rgsafemath_binary128_to_f64
  public :: rgsafemath_binary128_sum, rgsafemath_binary128_dot
  public :: rgsafemath_binary128_norm2
  public :: rgsafemath_binary128_gemv, rgsafemath_binary128_gemm
  public :: rgsafemath_division_cutoff_ge, rgsafemath_affine_norm_sq_cmp
  public :: rgsafemath_exact_weighted_dot, rgsafemath_logdet_moment_bounds
  public :: rgsafemath_erfcx_moments_certified, rgsafemath_erfcx_gap_certified
  public :: rgsafemath_row_abs_upper_cm, rgsafemath_fma_residual_bound_cm
  public :: rgsafemath_inverse_residual_bound
  public :: rgsafemath_unit_roundoff
  public :: rgsafemath_verify_no_fp_contraction
  public :: rgsafemath_two_sum
  public :: rgsafemath_fast_two_sum
  public :: rgsafemath_two_prod
  public :: rgsafemath_two_prod_fma
  public :: rgsafemath_exact_fma
  public :: rgsafemath_sum2_init
  public :: rgsafemath_sum2_add
  public :: rgsafemath_sum2_add_prod
  public :: rgsafemath_sum2_merge
  public :: rgsafemath_sum2_value
  public :: rgsafemath_sum2
  public :: rgsafemath_sum_k
  public :: rgsafemath_dot2
  public :: rgsafemath_dot_k
  public :: rgsafemath_gemv_dot2
  public :: rgsafemath_gemm_dot2
  public :: rgsafemath_ozaki2_dot
  public :: rgsafemath_ozaki2_gemm
  public :: rgsafemath_ln_certified
  public :: rgsafemath_ln_fast
  public :: rgsafemath_ln1p_certified
  public :: rgsafemath_log2_certified
  public :: rgsafemath_log10_certified
  public :: rgsafemath_exp_certified
  public :: rgsafemath_expm1_certified
  public :: rgsafemath_atan_certified
  public :: rgsafemath_asin_certified
  public :: rgsafemath_acos_certified
  public :: rgsafemath_atan2_certified
  public :: rgsafemath_half_minus_atan_over_pi
  public :: rgsafemath_one_minus_sum
  public :: rgsafemath_erfcx_certified
  public :: rgsafemath_erfcx_deriv_certified
  public :: rgsafemath_erfc_certified
  public :: rgsafemath_erf_certified
  public :: rgsafemath_lambert_w0_certified
  public :: rgsafemath_lambert_wm1_certified
  public :: rgsafemath_phi1_certified
  public :: rgsafemath_phi2_certified
  public :: rgsafemath_sinpi_certified
  public :: rgsafemath_cospi_certified
  public :: rgsafemath_sincospi
  public :: rgsafemath_sinhc_pair
  public :: rgsafemath_sin_certified
  public :: rgsafemath_cos_certified
  public :: rgsafemath_tan_certified
  public :: rgsafemath_sinh_certified
  public :: rgsafemath_cosh_certified
  public :: rgsafemath_tanh_certified
  public :: rgsafemath_asinh_certified
  public :: rgsafemath_acosh_certified
  public :: rgsafemath_atanh_certified
  public :: rgsafemath_cbrt_certified
  public :: rgsafemath_pow_certified
  public :: rgsafemath_hypot_certified
  public :: rgsafemath_sincos
  public :: rgsafemath_sinhcosh
  public :: rgsafemath_log_add_exp_certified
  public :: rgsafemath_log_sum_exp_certified
  public :: rgsafemath_exp_slice
  public :: rgsafemath_expm1_slice, rgsafemath_expm1_slice_parallel
  public :: rgsafemath_ln1p_slice, rgsafemath_ln1p_slice_parallel
  public :: rgsafemath_atan_slice, rgsafemath_atan_slice_parallel
  public :: rgsafemath_atan2_slice, rgsafemath_atan2_slice_parallel
  public :: rgsafemath_asin_slice, rgsafemath_asin_slice_parallel
  public :: rgsafemath_acos_slice, rgsafemath_acos_slice_parallel
  public :: rgsafemath_erf_slice, rgsafemath_erf_slice_parallel
  public :: rgsafemath_erfc_slice, rgsafemath_erfc_slice_parallel
  public :: rgsafemath_ln_slice
  public :: rgsafemath_ln_fast_slice
  public :: rgsafemath_erfcx_slice
  public :: rgsafemath_erfcx_deriv_certified_slice
  public :: rgsafemath_erfcx_deriv_slice
  public :: rgsafemath_phi1_slice
  public :: rgsafemath_phi2_slice
  public :: rgsafemath_sinpi_slice
  public :: rgsafemath_cospi_slice
  public :: rgsafemath_sincospi_slice
  public :: rgsafemath_sin_slice
  public :: rgsafemath_cos_slice
  public :: rgsafemath_sinh_slice
  public :: rgsafemath_cosh_slice
  public :: rgsafemath_tanh_slice
  public :: rgsafemath_sincos_slice
  public :: rgsafemath_sinhcosh_slice
  public :: rgsafemath_repro_sum
  public :: rgsafemath_repro_dot
  public :: rgsafemath_blue_norm2
  public :: rgsafemath_blue_norm2_tuned
  public :: rgsafemath_dot2_tuned
  public :: rgsafemath_dot2_tuned_floor
  public :: rgsafemath_log1mexp
  public :: rgsafemath_log_sinh_positive
  public :: rgsafemath_fast_acc_sum
  public :: rgsafemath_fab_sum
  public :: rgsafemath_solve_quadratic_real
  public :: rgsafemath_comp_horner
  public :: rgsafemath_comp_clenshaw
  public :: rgsafemath_safe_givens
  public :: rgsafemath_sym_gev_exact_residual
  public :: rgsafemath_sym_gev_exact_residual_cm
  public :: rgsafemath_sym_gev_exact_rayleigh
  public :: rgsafemath_sym_gev_b_orthonormalize_cm
  public :: rgsafemath_sym_gev_subset_refine_cm
  public :: rgsafemath_sym_gev_subset_refine_block2_cm
  public :: rgsafemath_ogita_aishima_sygev_refine_cm
  public :: rgsafemath_spd_solve_refine_cm
  public :: rgsafemath_gemv_dot2_cm
  public :: rgsafemath_gemm_dot2_cm
  public :: rgsafemath_ozaki2_gemm_cm
  public :: rgsafemath_gemm_exact_residual_cm
  public :: rgsafemath_exact_gemm_cm
  public :: rgsafemath_ruiz_equilibrate_cm

  interface
    function rgsafemath_unit_roundoff() bind(C, name="rgsafemath_unit_roundoff") result(u)
      import :: c_double
      real(c_double) :: u
    end function

    function rgsafemath_verify_no_fp_contraction() &
        bind(C, name="rgsafemath_verify_no_fp_contraction") result(ok)
      import :: c_int32_t
      integer(c_int32_t) :: ok
    end function

    function rgsafemath_two_sum(a, b) bind(C, name="rgsafemath_two_sum") result(p)
      import :: c_double, rgsafemath_eft_pair_t
      real(c_double), value :: a, b
      type(rgsafemath_eft_pair_t) :: p
    end function

    function rgsafemath_fast_two_sum(a, b) bind(C, name="rgsafemath_fast_two_sum") result(p)
      import :: c_double, rgsafemath_eft_pair_t
      real(c_double), value :: a, b
      type(rgsafemath_eft_pair_t) :: p
    end function

    function rgsafemath_two_prod(a, b) bind(C, name="rgsafemath_two_prod") result(p)
      import :: c_double, rgsafemath_eft_pair_t
      real(c_double), value :: a, b
      type(rgsafemath_eft_pair_t) :: p
    end function

    function rgsafemath_two_prod_fma(a, b) bind(C, name="rgsafemath_two_prod_fma") result(p)
      import :: c_double, rgsafemath_eft_pair_t
      real(c_double), value :: a, b
      type(rgsafemath_eft_pair_t) :: p
    end function

    function rgsafemath_exact_fma(a, b, c) bind(C, name="rgsafemath_exact_fma") result(r)
      import :: c_double
      real(c_double), value :: a, b, c
      real(c_double) :: r
    end function

    function rgsafemath_sum2_init() bind(C, name="rgsafemath_sum2_init") result(acc)
      import :: rgsafemath_sum2_t
      type(rgsafemath_sum2_t) :: acc
    end function

    subroutine rgsafemath_sum2_add(acc, x) bind(C, name="rgsafemath_sum2_add")
      import :: c_double, rgsafemath_sum2_t
      type(rgsafemath_sum2_t), intent(inout) :: acc
      real(c_double), value :: x
    end subroutine

    subroutine rgsafemath_sum2_add_prod(acc, a, b) bind(C, name="rgsafemath_sum2_add_prod")
      import :: c_double, rgsafemath_sum2_t
      type(rgsafemath_sum2_t), intent(inout) :: acc
      real(c_double), value :: a, b
    end subroutine

    subroutine rgsafemath_sum2_merge(dst, other) bind(C, name="rgsafemath_sum2_merge")
      import :: rgsafemath_sum2_t
      type(rgsafemath_sum2_t), intent(inout) :: dst
      type(rgsafemath_sum2_t), value :: other
    end subroutine

    function rgsafemath_sum2_value(acc) bind(C, name="rgsafemath_sum2_value") result(v)
      import :: c_double, rgsafemath_sum2_t
      type(rgsafemath_sum2_t), value :: acc
      real(c_double) :: v
    end function

    function rgsafemath_sum2(values, n) bind(C, name="rgsafemath_sum2") result(s)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: values(*)
      integer(c_size_t), value :: n
      real(c_double) :: s
    end function

    function rgsafemath_sum_k(values, n, k) bind(C, name="rgsafemath_sum_k") result(s)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: values(*)
      integer(c_size_t), value :: n, k
      real(c_double) :: s
    end function

    function rgsafemath_dot2(x, y, n) bind(C, name="rgsafemath_dot2") result(d)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: x(*), y(*)
      integer(c_size_t), value :: n
      real(c_double) :: d
    end function

    function rgsafemath_dot_k(x, y, n, k) bind(C, name="rgsafemath_dot_k") result(d)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: x(*), y(*)
      integer(c_size_t), value :: n, k
      real(c_double) :: d
    end function

    function rgsafemath_gemv_dot2(a, m, k, x, out_y) &
        bind(C, name="rgsafemath_gemv_dot2") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), x(*)
      integer(c_size_t), value :: m, k
      real(c_double), intent(out) :: out_y(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_gemm_dot2(a, b, m, k, n, out_c) &
        bind(C, name="rgsafemath_gemm_dot2") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*)
      integer(c_size_t), value :: m, k, n
      real(c_double), intent(out) :: out_c(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_ozaki2_dot(x, y, n, out_val, out_bound) &
        bind(C, name="rgsafemath_ozaki2_dot") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: x(*), y(*)
      integer(c_size_t), value :: n
      real(c_double), intent(out) :: out_val, out_bound
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_ozaki2_gemm(a, b, m, k, n, out_val, out_bound) &
        bind(C, name="rgsafemath_ozaki2_gemm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*)
      integer(c_size_t), value :: m, k, n
      real(c_double), intent(out) :: out_val(*), out_bound(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_ln_certified(x) bind(C, name="rgsafemath_ln_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_ln_fast(x) bind(C, name="rgsafemath_ln_fast") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_ln1p_certified(t) bind(C, name="rgsafemath_ln1p_certified") result(r)
      import :: c_double
      real(c_double), value :: t
      real(c_double) :: r
    end function

    function rgsafemath_log2_certified(x) bind(C, name="rgsafemath_log2_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_log10_certified(x) bind(C, name="rgsafemath_log10_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_exp_certified(x) bind(C, name="rgsafemath_exp_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_expm1_certified(x) bind(C, name="rgsafemath_expm1_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_atan_certified(x) bind(C, name="rgsafemath_atan_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_asin_certified(x) bind(C, name="rgsafemath_asin_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_acos_certified(x) bind(C, name="rgsafemath_acos_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_atan2_certified(y, x) bind(C, name="rgsafemath_atan2_certified") result(r)
      import :: c_double
      real(c_double), value :: y, x
      real(c_double) :: r
    end function

    function rgsafemath_half_minus_atan_over_pi(t) &
        bind(C, name="rgsafemath_half_minus_atan_over_pi") result(r)
      import :: c_double
      real(c_double), value :: t
      real(c_double) :: r
    end function

    function rgsafemath_one_minus_sum(probs, n) bind(C, name="rgsafemath_one_minus_sum") result(r)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: probs(*)
      integer(c_size_t), value :: n
      real(c_double) :: r
    end function

    function rgsafemath_erfcx_certified(x) bind(C, name="rgsafemath_erfcx_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_erfcx_deriv_certified(x) &
        bind(C, name="rgsafemath_erfcx_deriv_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_erfc_certified(x) bind(C, name="rgsafemath_erfc_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_erf_certified(x) bind(C, name="rgsafemath_erf_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_lambert_w0_certified(z) &
        bind(C, name="rgsafemath_lambert_w0_certified") result(r)
      import :: c_double
      real(c_double), value :: z
      real(c_double) :: r
    end function

    function rgsafemath_lambert_wm1_certified(z) &
        bind(C, name="rgsafemath_lambert_wm1_certified") result(r)
      import :: c_double
      real(c_double), value :: z
      real(c_double) :: r
    end function

    function rgsafemath_phi1_certified(x) bind(C, name="rgsafemath_phi1_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_phi2_certified(x) bind(C, name="rgsafemath_phi2_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_sinpi_certified(x) bind(C, name="rgsafemath_sinpi_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_cospi_certified(x) bind(C, name="rgsafemath_cospi_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_log_add_exp_certified(a, b) &
        bind(C, name="rgsafemath_log_add_exp_certified") result(r)
      import :: c_double
      real(c_double), value :: a, b
      real(c_double) :: r
    end function

    function rgsafemath_log_sum_exp_certified(xs, n) &
        bind(C, name="rgsafemath_log_sum_exp_certified") result(r)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: xs(*)
      integer(c_size_t), value :: n
      real(c_double) :: r
    end function

    subroutine rgsafemath_sincospi(x, s_out, c_out) &
        bind(C, name="rgsafemath_sincospi")
      import :: c_double
      real(c_double), value :: x
      real(c_double), intent(out) :: s_out, c_out
    end subroutine

    subroutine rgsafemath_sinhc_pair(x, sinhc_out, e_out) &
        bind(C, name="rgsafemath_sinhc_pair")
      import :: c_double
      real(c_double), value :: x
      real(c_double), intent(out) :: sinhc_out, e_out
    end subroutine

    function rgsafemath_sin_certified(x) bind(C, name="rgsafemath_sin_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_cos_certified(x) bind(C, name="rgsafemath_cos_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_tan_certified(x) bind(C, name="rgsafemath_tan_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_sinh_certified(x) bind(C, name="rgsafemath_sinh_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_cosh_certified(x) bind(C, name="rgsafemath_cosh_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_tanh_certified(x) bind(C, name="rgsafemath_tanh_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_asinh_certified(x) bind(C, name="rgsafemath_asinh_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_acosh_certified(x) bind(C, name="rgsafemath_acosh_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_atanh_certified(x) bind(C, name="rgsafemath_atanh_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_cbrt_certified(x) bind(C, name="rgsafemath_cbrt_certified") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_pow_certified(x, y) bind(C, name="rgsafemath_pow_certified") result(r)
      import :: c_double
      real(c_double), value :: x, y
      real(c_double) :: r
    end function

    function rgsafemath_hypot_certified(x, y) bind(C, name="rgsafemath_hypot_certified") result(r)
      import :: c_double
      real(c_double), value :: x, y
      real(c_double) :: r
    end function

    subroutine rgsafemath_sincos(x, s_out, c_out) &
        bind(C, name="rgsafemath_sincos")
      import :: c_double
      real(c_double), value :: x
      real(c_double), intent(out) :: s_out, c_out
    end subroutine

    subroutine rgsafemath_sinhcosh(x, s_out, c_out) &
        bind(C, name="rgsafemath_sinhcosh")
      import :: c_double
      real(c_double), value :: x
      real(c_double), intent(out) :: s_out, c_out
    end subroutine

    function rgsafemath_sin_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_sin_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_cos_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_cos_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_sinh_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_sinh_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_cosh_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_cosh_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_tanh_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_tanh_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    subroutine rgsafemath_sincos_slice(xs, n, s_out, c_out) &
        bind(C, name="rgsafemath_sincos_slice")
      import :: c_double, c_size_t
      real(c_double), intent(in) :: xs(*)
      integer(c_size_t), value :: n
      real(c_double), intent(out) :: s_out(*), c_out(*)
    end subroutine

    subroutine rgsafemath_sinhcosh_slice(xs, n, s_out, c_out) &
        bind(C, name="rgsafemath_sinhcosh_slice")
      import :: c_double, c_size_t
      real(c_double), intent(in) :: xs(*)
      integer(c_size_t), value :: n
      real(c_double), intent(out) :: s_out(*), c_out(*)
    end subroutine

    function rgsafemath_exp_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_exp_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_expm1_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_expm1_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_expm1_slice_parallel(xs, out_y, n) &
        bind(C, name="rgsafemath_expm1_slice_parallel") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_ln1p_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_ln1p_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_ln1p_slice_parallel(xs, out_y, n) &
        bind(C, name="rgsafemath_ln1p_slice_parallel") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_atan_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_atan_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_atan_slice_parallel(xs, out_y, n) &
        bind(C, name="rgsafemath_atan_slice_parallel") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_atan2_slice(ys, xs, out_y, n) &
        bind(C, name="rgsafemath_atan2_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: ys(*), xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_atan2_slice_parallel(ys, xs, out_y, n) &
        bind(C, name="rgsafemath_atan2_slice_parallel") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: ys(*), xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_asin_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_asin_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_asin_slice_parallel(xs, out_y, n) &
        bind(C, name="rgsafemath_asin_slice_parallel") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_acos_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_acos_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_acos_slice_parallel(xs, out_y, n) &
        bind(C, name="rgsafemath_acos_slice_parallel") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_erf_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_erf_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_erf_slice_parallel(xs, out_y, n) &
        bind(C, name="rgsafemath_erf_slice_parallel") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_erfc_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_erfc_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_erfc_slice_parallel(xs, out_y, n) &
        bind(C, name="rgsafemath_erfc_slice_parallel") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_ln_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_ln_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_ln_fast_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_ln_fast_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_erfcx_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_erfcx_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_erfcx_deriv_certified_slice(xs, out_d, n) &
        bind(C, name="rgsafemath_erfcx_deriv_certified_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_d(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_erfcx_deriv_slice(xs, ys, out_d, n) &
        bind(C, name="rgsafemath_erfcx_deriv_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*), ys(*)
      real(c_double), intent(out) :: out_d(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_phi1_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_phi1_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_phi2_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_phi2_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_sinpi_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_sinpi_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_cospi_slice(xs, out_y, n) &
        bind(C, name="rgsafemath_cospi_slice") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: xs(*)
      real(c_double), intent(out) :: out_y(*)
      integer(c_size_t), value :: n
      integer(c_int32_t) :: rc
    end function

    subroutine rgsafemath_sincospi_slice(xs, n, s_out, c_out) &
        bind(C, name="rgsafemath_sincospi_slice")
      import :: c_double, c_size_t
      real(c_double), intent(in) :: xs(*)
      integer(c_size_t), value :: n
      real(c_double), intent(out) :: s_out(*), c_out(*)
    end subroutine

    function rgsafemath_repro_sum(xs, n) &
        bind(C, name="rgsafemath_repro_sum") result(r)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: xs(*)
      integer(c_size_t), value :: n
      real(c_double) :: r
    end function

    function rgsafemath_repro_dot(x, y, n) &
        bind(C, name="rgsafemath_repro_dot") result(r)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: x(*), y(*)
      integer(c_size_t), value :: n
      real(c_double) :: r
    end function

    function rgsafemath_blue_norm2(x, n) &
        bind(C, name="rgsafemath_blue_norm2") result(r)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: x(*)
      integer(c_size_t), value :: n
      real(c_double) :: r
    end function

    function rgsafemath_blue_norm2_tuned(x, n, share, proof, merge, workers, &
        parallel_from, block_elems, prefetch_bytes, prefetch, lane_split, &
        twosum_prefix, norm_tail) &
        bind(C, name="rgsafemath_blue_norm2_tuned") result(r)
      import :: c_double, c_int32_t, c_size_t
      real(c_double), intent(in) :: x(*)
      integer(c_size_t), value :: n, parallel_from, block_elems, twosum_prefix
      integer(c_int32_t), value :: share, proof, merge, workers
      integer(c_int32_t), value :: prefetch_bytes, prefetch, lane_split, norm_tail
      real(c_double) :: r
    end function

    function rgsafemath_dot2_tuned(x, y, n, share, proof, merge, workers, &
        parallel_from, block_elems, prefetch_bytes, prefetch, lane_split, &
        twosum_prefix, norm_tail) &
        bind(C, name="rgsafemath_dot2_tuned") result(r)
      import :: c_double, c_int32_t, c_size_t
      real(c_double), intent(in) :: x(*), y(*)
      integer(c_size_t), value :: n, parallel_from, block_elems, twosum_prefix
      integer(c_int32_t), value :: share, proof, merge, workers
      integer(c_int32_t), value :: prefetch_bytes, prefetch, lane_split, norm_tail
      real(c_double) :: r
    end function

    function rgsafemath_dot2_tuned_floor(x, y, n, share, proof, merge, workers, &
        parallel_from, block_elems, prefetch_bytes, prefetch, lane_split, &
        twosum_prefix, norm_tail, product_floor) &
        bind(C, name="rgsafemath_dot2_tuned_floor") result(r)
      import :: c_double, c_int32_t, c_size_t
      real(c_double), intent(in) :: x(*), y(*)
      integer(c_size_t), value :: n, parallel_from, block_elems, twosum_prefix
      integer(c_int32_t), value :: share, proof, merge, workers
      integer(c_int32_t), value :: prefetch_bytes, prefetch, lane_split, norm_tail
      integer(c_int32_t), value :: product_floor
      real(c_double) :: r
    end function

    function rgsafemath_log1mexp(a) &
        bind(C, name="rgsafemath_log1mexp") result(r)
      import :: c_double
      real(c_double), value :: a
      real(c_double) :: r
    end function

    function rgsafemath_log_sinh_positive(x) &
        bind(C, name="rgsafemath_log_sinh_positive") result(r)
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_fast_acc_sum(xs, n) &
        bind(C, name="rgsafemath_fast_acc_sum") result(r)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: xs(*)
      integer(c_size_t), value :: n
      real(c_double) :: r
    end function

    function rgsafemath_fab_sum(xs, n, block_size) &
        bind(C, name="rgsafemath_fab_sum") result(r)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: xs(*)
      integer(c_size_t), value :: n, block_size
      real(c_double) :: r
    end function

    function rgsafemath_solve_quadratic_real(a, b, c, out_r1, out_r2) &
        bind(C, name="rgsafemath_solve_quadratic_real") result(rc)
      import :: c_double, c_int32_t
      real(c_double), value :: a, b, c
      real(c_double), intent(out) :: out_r1, out_r2
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_comp_horner(coeffs, n_coeffs, x) &
        bind(C, name="rgsafemath_comp_horner") result(r)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: coeffs(*)
      integer(c_size_t), value :: n_coeffs
      real(c_double), value :: x
      real(c_double) :: r
    end function

    function rgsafemath_comp_clenshaw(coeffs, n, x, err_out) &
        bind(C, name="rgsafemath_comp_clenshaw") result(r)
      import :: c_double, c_size_t
      real(c_double), intent(in) :: coeffs(*)
      integer(c_size_t), value :: n
      real(c_double), value :: x
      real(c_double), intent(out) :: err_out
      real(c_double) :: r
    end function

    function rgsafemath_safe_givens(f, g, out_c, out_s, out_r) &
        bind(C, name="rgsafemath_safe_givens") result(rc)
      import :: c_double, c_int32_t
      real(c_double), value :: f, g
      real(c_double), intent(out) :: out_c, out_s, out_r
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_sym_gev_exact_residual(a, b, x, lambda, n, m, r_out) &
        bind(C, name="rgsafemath_sym_gev_exact_residual") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*), x(*), lambda(*)
      integer(c_size_t), value :: n, m
      real(c_double), intent(out) :: r_out(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_sym_gev_exact_residual_cm(a, b, x, lambda, n, m, r_out) &
        bind(C, name="rgsafemath_sym_gev_exact_residual_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*), x(*), lambda(*)
      integer(c_size_t), value :: n, m
      real(c_double), intent(out) :: r_out(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_sym_gev_exact_rayleigh(a, b, x, n, lambda_out, xax_out, xbx_out) &
        bind(C, name="rgsafemath_sym_gev_exact_rayleigh") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*), x(*)
      integer(c_size_t), value :: n
      real(c_double), intent(out) :: lambda_out, xax_out, xbx_out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_sym_gev_b_orthonormalize_cm(b, x, n, m, orth_err_out) &
        bind(C, name="rgsafemath_sym_gev_b_orthonormalize_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: b(*)
      real(c_double), intent(inout) :: x(*)
      integer(c_size_t), value :: n, m
      real(c_double), intent(out) :: orth_err_out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_sym_gev_subset_refine_cm(a, b, x, lambda, n, m, max_iters, tol, &
        out_weyl, out_kato, out_max_rel, out_iters) &
        bind(C, name="rgsafemath_sym_gev_subset_refine_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*)
      real(c_double), intent(inout) :: x(*), lambda(*)
      integer(c_size_t), value :: n, m, max_iters
      real(c_double), value :: tol
      real(c_double), intent(out) :: out_weyl(*), out_kato(*)
      real(c_double), intent(out) :: out_max_rel
      integer(c_size_t), intent(out) :: out_iters
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_sym_gev_subset_refine_block2_cm(a, s11, l11, d_scale, x, lambda, &
        nb, m, max_iters, tol, out_weyl, out_kato, out_max_rel, out_iters) &
        bind(C, name="rgsafemath_sym_gev_subset_refine_block2_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), s11(*), l11(*), d_scale(*)
      real(c_double), intent(inout) :: x(*), lambda(*)
      integer(c_size_t), value :: nb, m, max_iters
      real(c_double), value :: tol
      real(c_double), intent(out) :: out_weyl(*), out_kato(*)
      real(c_double), intent(out) :: out_max_rel
      integer(c_size_t), intent(out) :: out_iters
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_ogita_aishima_sygev_refine_cm(a, b, x, lambda, n, max_iters, tol, &
        out_weyl, out_kato, out_max_rel, out_iters) &
        bind(C, name="rgsafemath_ogita_aishima_sygev_refine_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*)
      real(c_double), intent(inout) :: x(*), lambda(*)
      integer(c_size_t), value :: n, max_iters
      real(c_double), value :: tol
      real(c_double), intent(out) :: out_weyl(*), out_kato(*)
      real(c_double), intent(out) :: out_max_rel
      integer(c_size_t), intent(out) :: out_iters
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_spd_solve_refine_cm(a, b, x, n, nrhs, max_iters, tol, &
        out_max_bwd, out_iters) &
        bind(C, name="rgsafemath_spd_solve_refine_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*)
      real(c_double), intent(inout) :: x(*)
      integer(c_size_t), value :: n, nrhs, max_iters
      real(c_double), value :: tol
      real(c_double), intent(out) :: out_max_bwd
      integer(c_size_t), intent(out) :: out_iters
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_gemv_dot2_cm(a, m, k, x, out) &
        bind(C, name="rgsafemath_gemv_dot2_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), x(*)
      integer(c_size_t), value :: m, k
      real(c_double), intent(out) :: out(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_gemm_dot2_cm(a, b, m, k, n, out) &
        bind(C, name="rgsafemath_gemm_dot2_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*)
      integer(c_size_t), value :: m, k, n
      real(c_double), intent(out) :: out(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_ozaki2_gemm_cm(a, b, m, k, n, out_val, out_bound) &
        bind(C, name="rgsafemath_ozaki2_gemm_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*)
      integer(c_size_t), value :: m, k, n
      real(c_double), intent(out) :: out_val(*), out_bound(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_gemm_exact_residual_cm(a, b, c, m, k, n, out) &
        bind(C, name="rgsafemath_gemm_exact_residual_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*), c(*)
      integer(c_size_t), value :: m, k, n
      real(c_double), intent(out) :: out(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_exact_gemm_cm(a, b, m, k, n, backend, out) &
        bind(C, name="rgsafemath_exact_gemm_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*)
      integer(c_size_t), value :: m, k, n
      integer(c_int32_t), value :: backend
      real(c_double), intent(out) :: out(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_add(a, b, out) &
        bind(C, name="rgsafemath_binary128_add") result(rc)
      import :: c_int32_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: a, b
      type(rgsafemath_binary128_t), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_sub(a, b, out) &
        bind(C, name="rgsafemath_binary128_sub") result(rc)
      import :: c_int32_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: a, b
      type(rgsafemath_binary128_t), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_mul(a, b, out) &
        bind(C, name="rgsafemath_binary128_mul") result(rc)
      import :: c_int32_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: a, b
      type(rgsafemath_binary128_t), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_div(a, b, out) &
        bind(C, name="rgsafemath_binary128_div") result(rc)
      import :: c_int32_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: a, b
      type(rgsafemath_binary128_t), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_sqrt(a, out) &
        bind(C, name="rgsafemath_binary128_sqrt") result(rc)
      import :: c_int32_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: a
      type(rgsafemath_binary128_t), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_fma(a, b, c, out) &
        bind(C, name="rgsafemath_binary128_fma") result(rc)
      import :: c_int32_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: a, b, c
      type(rgsafemath_binary128_t), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_from_f64(x, out) &
        bind(C, name="rgsafemath_binary128_from_f64") result(rc)
      import :: c_double, c_int32_t, rgsafemath_binary128_t
      real(c_double), value :: x
      type(rgsafemath_binary128_t), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_to_f64(x, out) &
        bind(C, name="rgsafemath_binary128_to_f64") result(rc)
      import :: c_double, c_int32_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: x
      real(c_double), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_dot(x, y, n, opts, out) &
        bind(C, name="rgsafemath_binary128_dot") result(rc)
      import :: c_int32_t, c_ptr, c_size_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: x(*), y(*)
      integer(c_size_t), value :: n
      type(c_ptr), value :: opts
      type(rgsafemath_binary128_t), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_sum(values, n, opts, out) &
        bind(C, name="rgsafemath_binary128_sum") result(rc)
      import :: c_int32_t, c_ptr, c_size_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: values(*)
      integer(c_size_t), value :: n
      type(c_ptr), value :: opts
      type(rgsafemath_binary128_t), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_binary128_norm2(values, n, opts, out) &
        bind(C, name="rgsafemath_binary128_norm2") result(rc)
      import :: c_int32_t, c_ptr, c_size_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: values(*)
      integer(c_size_t), value :: n
      type(c_ptr), value :: opts
      type(rgsafemath_binary128_t), intent(out) :: out
      integer(c_int32_t) :: rc
    end function

    !> y = A x with A stored row-major as m rows of k.
    function rgsafemath_binary128_gemv(a, m, k, x, y, opts) &
        bind(C, name="rgsafemath_binary128_gemv") result(rc)
      import :: c_int32_t, c_ptr, c_size_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: a(*), x(*)
      integer(c_size_t), value :: m, k
      type(rgsafemath_binary128_t), intent(out) :: y(*)
      type(c_ptr), value :: opts
      integer(c_int32_t) :: rc
    end function

    !> C = A B with A m by k, B k by n, and C m by n, all row-major.
    !> k is the shared dimension, and C is overwritten.
    function rgsafemath_binary128_gemm(a, b, c, m, n, k, opts) &
        bind(C, name="rgsafemath_binary128_gemm") result(rc)
      import :: c_int32_t, c_ptr, c_size_t, rgsafemath_binary128_t
      type(rgsafemath_binary128_t), intent(in) :: a(*), b(*)
      type(rgsafemath_binary128_t), intent(out) :: c(*)
      integer(c_size_t), value :: m, n, k
      type(c_ptr), value :: opts
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_ruiz_equilibrate_cm(a, m, n, max_iters, tol, out_dr, out_dc) &
        bind(C, name="rgsafemath_ruiz_equilibrate_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(inout) :: a(*)
      integer(c_size_t), value :: m, n, max_iters
      real(c_double), value :: tol
      real(c_double), intent(out) :: out_dr(*), out_dc(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_division_cutoff_ge(bound, divisor) &
        bind(C, name="rgsafemath_division_cutoff_ge") result(res)
      import :: c_double
      real(c_double), value :: bound, divisor
      real(c_double) :: res
    end function

    function rgsafemath_affine_norm_sq_cmp(p, q, h, s, radius, out_cmp) &
        bind(C, name="rgsafemath_affine_norm_sq_cmp") result(rc)
      import :: c_double, c_int32_t
      real(c_double), intent(in) :: p(3), q(3), h(9)
      integer(c_int32_t), intent(in) :: s(3)
      real(c_double), value :: radius
      integer(c_int32_t), intent(out) :: out_cmp
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_exact_weighted_dot(a, b, w, n, out_val) &
        bind(C, name="rgsafemath_exact_weighted_dot") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in) :: a(*), b(*), w(*)
      integer(c_size_t), value :: n
      real(c_double), intent(out) :: out_val
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_logdet_moment_bounds(trace_lo, trace_hi, sq_lo, sq_hi, rho, &
        out_lo, out_hi) bind(C, name="rgsafemath_logdet_moment_bounds") result(rc)
      import :: c_double, c_int32_t
      real(c_double), value :: trace_lo, trace_hi, sq_lo, sq_hi, rho
      real(c_double), intent(out) :: out_lo, out_hi
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_erfcx_moments_certified(x, max_order, out_lo, out_hi, out_method) &
        bind(C, name="rgsafemath_erfcx_moments_certified") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), value :: x
      integer(c_size_t), value :: max_order
      real(c_double), intent(out) :: out_lo(*), out_hi(*)
      integer(c_int32_t), intent(out) :: out_method
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_erfcx_gap_certified(x, out_lo, out_hi, out_method) &
        bind(C, name="rgsafemath_erfcx_gap_certified") result(rc)
      import :: c_double, c_int32_t
      real(c_double), value :: x
      real(c_double), intent(out) :: out_lo, out_hi
      integer(c_int32_t), intent(out) :: out_method
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_row_abs_upper_cm(m, k, a, row_out) &
        bind(C, name="rgsafemath_row_abs_upper_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      integer(c_size_t), value :: m, k
      real(c_double), intent(in) :: a(*)
      real(c_double), intent(out) :: row_out(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_fma_residual_bound_cm(m, k, n, a, b, c, row_abs, r_out, e_out) &
        bind(C, name="rgsafemath_fma_residual_bound_cm") result(rc)
      import :: c_double, c_size_t, c_int32_t
      integer(c_size_t), value :: m, k, n
      real(c_double), intent(in) :: a(*), b(*), c(*), row_abs(*)
      real(c_double), intent(out) :: r_out(*), e_out(*)
      integer(c_int32_t) :: rc
    end function

    function rgsafemath_inverse_residual_bound(n, a, z, out_r_inf, out_z_inf, out_inv_error) &
        bind(C, name="rgsafemath_inverse_residual_bound") result(rc)
      import :: c_double, c_size_t, c_int32_t
      integer(c_size_t), value :: n
      real(c_double), intent(in) :: a(*), z(*)
      real(c_double), intent(out) :: out_r_inf, out_z_inf, out_inv_error
      integer(c_int32_t) :: rc
    end function
  end interface
end module rgsafemath_ffi
