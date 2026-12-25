! The exact sum of these four numbers is 2. Plain addition returns 0.
program consumer
  use rgsafemath, only: wp, sum2
  implicit none
  real(wp) :: total

  total = sum2([1.0_wp, 1.0e100_wp, 1.0_wp, -1.0e100_wp])
  print '(a, f0.1)', 'Fortran: sum ', total
  if (total /= 2.0_wp) error stop 1
end program consumer
