! MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
program b128_fortran_check
  use, intrinsic :: iso_c_binding, only: c_double, c_int32_t, c_int64_t, c_loc, &
       c_null_ptr, c_size_t
  use rgsafemath, only: rgsafemath_binary128_t, rgsafemath_binary128_opts_t, &
       rgsafemath_binary128_add, rgsafemath_binary128_sub, rgsafemath_binary128_mul, &
       rgsafemath_binary128_div, rgsafemath_binary128_sqrt, rgsafemath_binary128_fma, &
       rgsafemath_binary128_sum, rgsafemath_binary128_dot, rgsafemath_binary128_norm2, &
       rgsafemath_binary128_gemv, rgsafemath_binary128_gemm, &
       rgsafemath_binary128_from_f64, rgsafemath_binary128_to_f64
  implicit none
  type(rgsafemath_binary128_t) :: one, two, sum, xs(2), ys(2), prod(4), out4(4), vec(2), tiny
  type(rgsafemath_binary128_opts_t), target :: opts
  real(c_double) :: value
  integer(c_int32_t) :: ierr
  ierr = rgsafemath_binary128_from_f64(1.0_c_double, one)
  ierr = rgsafemath_binary128_from_f64(2.0_c_double, two)
  ierr = rgsafemath_binary128_add(one, two, sum)
  ierr = rgsafemath_binary128_to_f64(sum, value)
  if (ierr /= 0_c_int32_t .or. transfer(value, 0_c_int64_t) /= transfer(3.0_c_double, 0_c_int64_t)) then
    write (*, *) "fortran add failed", value
    error stop 1
  end if
  if (one%hi /= int(z'3fff000000000000', c_int64_t) .or. one%lo /= 0_c_int64_t) then
    write (*, *) "fortran one bits failed"
    error stop 1
  end if
  xs(1) = one
  xs(2) = two
  ys = xs
  ierr = rgsafemath_binary128_dot(xs, ys, 2_c_size_t, c_null_ptr, sum)
  ierr = rgsafemath_binary128_to_f64(sum, value)
  if (ierr /= 0_c_int32_t .or. transfer(value, 0_c_int64_t) /= transfer(5.0_c_double, 0_c_int64_t)) then
    write (*, *) "fortran dot failed", value
    error stop 1
  end if
  ierr = rgsafemath_binary128_sub(two, one, sum)
  call expect(sum, 1.0_c_double, ierr, "sub")
  ierr = rgsafemath_binary128_mul(two, two, sum)
  call expect(sum, 4.0_c_double, ierr, "mul")
  ierr = rgsafemath_binary128_div(one, two, sum)
  call expect(sum, 0.5_c_double, ierr, "div")
  ierr = rgsafemath_binary128_sqrt(one, sum)
  call expect(sum, 1.0_c_double, ierr, "sqrt")
  tiny%lo = 3_c_int64_t
  tiny%hi = 0_c_int64_t
  ierr = rgsafemath_binary128_sqrt(tiny, sum)
  call expect_bits(sum, int(z'a73b25742d7078b8', c_int64_t), &
       int(z'1fc8bb67ae8584ca', c_int64_t), ierr, "sqrt short")
  tiny%lo = 1_c_int64_t
  tiny%hi = int(z'10000', c_int64_t)
  ierr = rgsafemath_binary128_sqrt(tiny, sum)
  call expect_bits(sum, int(z'80000000', c_int64_t), &
       int(z'1ff0000000000000', c_int64_t), ierr, "sqrt wide")
  tiny%lo = 1_c_int64_t
  tiny%hi = 0_c_int64_t
  ierr = rgsafemath_binary128_sqrt(tiny, sum)
  call expect_bits(sum, 0_c_int64_t, &
       int(z'1fc8000000000000', c_int64_t), ierr, "sqrt least")
  ierr = rgsafemath_binary128_fma(two, two, one, sum)
  call expect(sum, 5.0_c_double, ierr, "fma")
  opts%accumulate = 2_c_int32_t
  ierr = rgsafemath_binary128_sum(xs, 2_c_size_t, c_loc(opts), sum)
  call expect(sum, 3.0_c_double, ierr, "sum")
  ierr = rgsafemath_binary128_norm2(xs, 2_c_size_t, c_loc(opts), sum)
  ierr = rgsafemath_binary128_to_f64(sum, value)
  if (ierr /= 0_c_int32_t .or. abs(value - sqrt(5.0_c_double)) > 1.0e-15_c_double) then
    write (*, *) "fortran norm2 failed", value
    error stop 1
  end if
  ! Row-major 2 by 2 product of [[1, 2], [1, 2]] with [[1, 2], [1, 2]].
  prod = [one, two, one, two]
  ierr = rgsafemath_binary128_gemm(prod, prod, out4, 2_c_size_t, 2_c_size_t, 2_c_size_t, &
       c_loc(opts))
  call expect(out4(1), 3.0_c_double, ierr, "gemm")
  call expect(out4(4), 6.0_c_double, ierr, "gemm")
  prod = [one, two, one, two]
  ierr = rgsafemath_binary128_gemv(prod, 2_c_size_t, 2_c_size_t, xs, vec, c_loc(opts))
  call expect(vec(1), 5.0_c_double, ierr, "gemv")
  call expect(vec(2), 5.0_c_double, ierr, "gemv")
  write (*, *) "Fortran binary128 check passed"
contains
  subroutine expect(x, want, rc, what)
    type(rgsafemath_binary128_t), intent(in) :: x
    real(c_double), intent(in) :: want
    integer(c_int32_t), intent(in) :: rc
    character(len=*), intent(in) :: what
    real(c_double) :: got
    integer(c_int32_t) :: rc2
    rc2 = rgsafemath_binary128_to_f64(x, got)
    if (rc /= 0_c_int32_t .or. rc2 /= 0_c_int32_t .or. transfer(got, 0_c_int64_t) /= transfer(want, 0_c_int64_t)) then
      write (*, *) "fortran ", what, " failed", got
      error stop 1
    end if
  end subroutine expect

  subroutine expect_bits(x, lo, hi, rc, what)
    type(rgsafemath_binary128_t), intent(in) :: x
    integer(c_int64_t), intent(in) :: lo, hi
    integer(c_int32_t), intent(in) :: rc
    character(len=*), intent(in) :: what
    if (rc /= 0_c_int32_t .or. x%lo /= lo .or. x%hi /= hi) then
      write (*, *) "fortran ", what, " bits failed"
      error stop 1
    end if
  end subroutine expect_bits
end program b128_fortran_check
