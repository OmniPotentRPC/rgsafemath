# Recovering an integer after a modular matrix product

## Which calculation uses residues?

The Ozaki scheme II examples scale each row and column by powers of two, round the entries to integers and multiply their centered remainders on byte matrix units. This follows the modular approach of Ozaki, Uchino and Imamura . The GPRidge training product and the standalone GPU, AMX and VNNI examples share `q112_recovery.hpp`. The CPU alternative in `prefix64.hpp` uses shorter sums. These headers live in `integrations/gpu_ozaki/` and require a C++17 compiler with `unsigned __int128`.

The separate GPU Cholesky and runtime-compiled examples have their own reconstruction code. Scalar functions and the exact reduction routines also use different algorithms. For a full-range dot of binary64 inputs, see `repro_dot` and the product accumulators in `rgsafemath_exact.hpp`.

## Why one fraction can lose a unit

Take the dot product of $`(1,1,2^{-59})`$ and $`(1,-1,2^{-59})`$. Multiplying both vectors by $`2^{59}`$ is exact. The integer products are $`2^{118},-2^{118},1`$. Every channel gives remainder one. With 16 moduli and product $`P`$, the spacing of a single rescaled 112-bit fraction is $`P/2^{112}`$, about 4622. Even an exact final multiplication cannot represent the answer one on that grid. The first three remainders give the low part of the answer without another matrix multiplication.

Run both examples from the repository root with a C++17 compiler. They need the headers and no linked numerical library.

``` bash
mkdir -p build
c++ -std=c++17 -O2 -ffp-contract=off -Iinclude examples/round_once.cpp -o build/round_once
build/round_once
```

The first example prints a zero numerator for the full fraction. The prefix of three moduli has product 15614208. Combining its fraction with the full fraction gives the scaled integer one and the binary64 answer `0x1p-118`.

The second example forms $`(1,t)\cdot(1,-t)`$ with $`t=2^{-44}`$. The rows and all 24 integer channel sums stay the same for the two queries. `finish` rounds the dot to one, so subtracting that value from one gives zero. `finish_update` takes one as its last argument and returns `0x1p-88`. Here even exact integer recovery cannot repair rounding the dot too soon.

### Inputs and conventions

- The moduli are the first $`s`$ entries of `rgsm::q112::moduli`, in order. The headers accept $`1 \le s \le 24`$. The host matrix examples use $`s`$ in $`\{10,12,14,16\}`$.
- Supply centered residues in $`[-m/2,m/2)`$. The residue 128 modulo 256 is supplied as -128. The result uses $`(-P/2,P/2]`$. To identify a signed dot product unambiguously require $`|Z|<P/2`$. For integer vectors $`x,y`$, one sufficient test is $`4\sum_i x_i^2\sum_i y_i^2<P^2`$, evaluated without overflow.
- Every signed-byte product has magnitude at most $`128^2`$. For a signed-by-signed product with at most 131071 terms, every partial sum fits a signed 32-bit integer. The VNNI example biases the first operand by 128 and corrects column sums. Its wider intermediate bound must also be checked before increasing the default sizes.

### What to send in a reduction

Choose the two input scales before partitioning the terms. Each rank computes the 24 centered residues of its subtotal in the original order. The scale, moduli and channel order must agree across ranks. Keep partial products within the accumulator bound above. A rank can reduce its blocks modulo each channel before combining them.

`wire24.hpp` represents the complete residue vector by the least nonnegative integer below $`P`$, written in 23 bytes with the least significant byte first. The high bit must be zero. The decoder rejects all values at least $`P`$, including some with the high bit clear. Construct the codec once. The following example merges two valid subtotals and rounds the result after applying a shared binary shift.

``` cpp
#include "wire24.hpp"
#include <cassert>

int main() {
  const rgsm::wire24::Codec codec;
  int x[24], y[24];
  for (int i = 0; i < 24; ++i) {
    x[i] = 7;
    y[i] = -5;
  }
  auto sum = codec.combine(codec.encode(x), codec.encode(y));
  rgsm::q112::u64 bits;
  const bool ok = codec.rounded_bits(sum, -1, bits);
  assert(ok && bits == 0x3ff0000000000000ULL);
}
```

`combine` adds modulo $`P`$, so the message for zero is the identity and every ordering and tree gives the same message. A malformed input to `encode` or `combine` gives an invalid message that propagates through the tree. Check the return value of `decode` or `rounded_bits` at the root. A valid message establishes only a residue class. The caller checks the range of the final dot and any input quantization error separately.

For eight independent dots, `pack` writes an array of eight `Message` objects into one `Block` of 183 bytes. The spare high bit of message $`j`$, $`0\le j<7`$, stores bit $`176+j`$ of the last message. `unpack` restores the array. Both functions check every member before writing the output. Use a custom modular operation for an MPI reduction. Adding corresponding bytes over MPI would lose carries.

The full 183-bit field can be necessary even when the consumer asks only for one rounded word. For example, let $`R=P/2-1`$, let the possible sums outside an edge fill $`[-B,B]`$, and let the transmitting subtree independently realize every integer in $`[B-R,R-B]`$. At scale one a binary64 rounding cell contains at most $`2^{129}+1`$ integers in this domain. For $`B=2^{128}`$ an adjacent pair of subtotals and all their translates cover $`2B+2`$ integers, so at least one translate separates the pair. By monotonicity every two different subtotals can be distinguished. The count of distinct subtotals is $`P-1-2B>2^{182}`$. That bound is the worst case for one deterministic message per edge. Smaller known budgets can admit shorter messages.

### Two fractions

Let $`L=2^{112}`$, $`P_j`$ be a prefix product and $`P_0=1`$. For each $`r\le j`$ round $`L w_{jr}/m_r`$ to the nearest integer, where $`w_{jr}`$ is the inverse of $`P_j/m_r`$ modulo $`m_r`$. Multiply by centered remainders, add and take the low 112 bits. Dividing by $`L`$ defines the unsigned fraction $`u_j`$. The division is implicit in the bit shifts. By the Chinese remainder theorem $`u_j=Z/P_j+k_j+e_j`$ for some integer $`k_j`$. The first weight is exact, so $`|e_j|\le H_j/(2L)`$ with $`H_j=\sum_{r=2}^j\lfloor m_r/2\rfloor`$. This error is measured modulo one. Near the signed cut it cannot be used directly as an error on the real line.

Set $`d=\max(0,s-13)`$, $`D=P_d`$ and $`R=P_s/D`$. For the empty prefix take $`u_0=0`$. The plan checks $`D H_d<L`$ and $`R H_s+H_d<L`$. Therefore rounding $`D u_d`$ gives $`Z+k_dD`$ and rounding $`R u_s-u_d`$ gives $`R k_s-k_d`$. Multiplying the second result by $`D`$ and adding the first gives $`Z+k_sP_s`$. Centering recovers the integer even when one fraction crossed zero.

### Shorter sums on the host

`rgsm::prefix64::make_plan` chooses up to four 64-bit fractions. For example, the 24-modulus calculation uses prefixes 3, 10, 17 and 24. With $`L=2^{64}`$, let $`\delta_{jr}=m_r\,\mathrm{round}(Lw_{jr}/m_r)-Lw_{jr}`$ and take $`\delta_{ir}=0`$ for $`r>i`$. A digit from adjacent prefixes $`i,j`$ uses the ratio $`R=P_j/P_i`$. The plan checks

``` math
 2\sum_{r=1}^j \lfloor m_r/2\rfloor
 \left|(R\delta_{jr}-\delta_{ir})/m_r\right| < L .
```

The quotient inside the absolute value is an integer. It multiplies a single shared residue, so its sign matters before taking the magnitude. The bound is attained by aligning residue signs at the odd moduli. The rounded digits telescope when multiplied by their prefix products.

Count one term for each residue used in each sum. For 24 moduli the 64-bit chain uses $`3+10+17+24=54`$ terms. The two 112-bit sums use $`11+24=35`$. Either method reuses the same matrix products. The number of terms alone does not predict the time per output, since the widths differ.

### Tabulating the rounded summands

`lookup64.hpp` trades arithmetic for memory. It rounds the product of each possible centered residue and the exact weight once, then stores that 64-bit value. `rgsm::lookup64::make_plan(s)` builds the tables. Use `rgsm::lookup64::recover(plan, c)` with one centered residue per modulus, in the same order as `q112_recovery.hpp`. Each residue indexes a table directly, so it must lie in $`[-m/2,m/2)`$. For example, supply `-1` at modulus 243 when the nonnegative remainder is 242.

For any odd modulus $`m`$ the defect of the rounded summand visits each centered remainder as the input varies. The table builder checks the bound

``` math
 2\sum_{\substack{r\le j\\m_r\ \mathrm{odd}}}
 \mathrm{round}\left(R\lfloor m_r/2\rfloor/m_r\right) < 2^{64}
```

for each adjacent pair of prefixes. At 24 moduli the prefixes 2, 9, 16 and 24 need 51 lookups in 87,160 bytes of tables. When all 24 residues are available, `rgsm::lookup64::make_reordered24()` uses 49 lookups in 82,440 bytes. The input order is unchanged. The plan moves positions 9 through 11 past position 19 internally, counting from one. It uses prefixes 1, 8, 16 and 24 in that order. All four bounds are below 0.465 units of the digit being rounded. The linear chain reads 54 weights occupying 432 bytes. These counts exclude the indices, radices and unused capacity. A smaller number of terms can increase execution time when they require indexed loads. Reuse the same plan for every entry of a matrix.

``` cpp
#include "integrations/gpu_ozaki/lookup64.hpp"

double from_residues(const int (&c)[24], int shift) {
  static const auto plan = rgsm::lookup64::make_reordered24();
  const auto value = rgsm::lookup64::recover(plan, c);
  return rgsm::q112::rounded(value, shift);
}
```

### When a bound on the dot product saves work

With all 24 moduli, let $`P`$ be their product. The two plans in `range24.hpp` first recover a representative modulo $`P'=P/8`$. They take the 24 centered residues in the original order. The odd channels are unchanged. Only five bits of the residue modulo 256 enter the reduced calculation.

| Constructor | Terms in each 64-bit sum | Stored values |
|----|----|----|
| `rgsm::range24::make_linear_plan()` | 2, 9, 17, 24 | 52 weights, 416 bytes |
| `rgsm::range24::make_plan()` | 8, 16, 24 | 48 lookups, 75000 bytes |

The linear plan uses a factor 16 in the third divisor and 32 in the fourth. The weight for this channel is exact since the denominator is a power of two. The table plan groups consecutive entries selected by the same residue. Both constructors check the digit bounds and the final product. The sizes above count only the stored weights or entries.

Use `recover_reduced(plan, c)` when $`|Z|<P/16`$, or to obtain the representative in $`(-P/16,P/16]`$ itself. For example, suppose both scaled row norms are below $`2^{89}`$ before rounding to integers. With at most 131071 components, rounding adds less than 182 to either norm. Hence $`|Z|<(2^{89}+182)^2<P/16`$. This bound concerns the integer dot product. Input rounding can still change the answer for the original rows.

Use `recover(plan, c)` when the only bound is $`|Z|<P/2`$. It checks the low byte of the reduced answer $`z`$ against the first input residue. Since $`P'`$ is 96 modulo 256, each of the eight candidates $`z+jP'`$ has a distinct low byte. A difference of 96 selects $`j=1`$. The following example supplies exactly the residues of $`P'`$. The two reduced results are zero. Full recovery returns $`P'`$.

``` cpp
#include "integrations/gpu_ozaki/range24.hpp"
#include <cassert>

void check_high_digit() {
  namespace r = rgsm::range24;
  const auto a = r::make_linear_plan();
  const auto b = r::make_plan();
  int c[24] = {96};
  for (const auto &value : {r::recover_reduced(a, c), r::recover_reduced(b, c)}) {
    assert(!value.negative);
    for (auto word : value.word) assert(word == 0);
  }
  for (const auto &value : {r::recover(a, c), r::recover(b, c)}) {
    assert(!value.negative);
    assert(value.word[0] == r::u64(a.product.lo));
    assert(value.word[1] == r::u64(a.product.lo >> 64));
    assert(value.word[2] == a.product.hi);
  }
}
```

### Two sums at 24 moduli

`paired24.hpp` takes 24 centered residues in the original order. Each plan forms a full sum and a second sum over twelve of the residues. The plan picks the twelve indices, so the caller need not reorder a buffer.

| Method | Fractional bits per sum | First twelve | Stored values |
|----|----|----|----|
| `Linear104` | 104 | Given order | One weight per term |
| `Linear101` | 101 | Selected moduli | One weight per term |
| `Table98` | 98 | Given order | Rounded contributions |
| `Table96` | 96 | Odd positions, counting from one | Rounded contributions |

`Linear101` uses 256, 243, 251, 241, 239, 233, 179, 163, 157, 151, 149 and 139. For every plan the constructor checks both digit errors. Divide `first_bound` and `second_bound` by `scale` to obtain the respective bounds in digit units. Both must be strictly below one half. In the linear plans each term is a centered residue times a rounded weight. A table rounds the entire contribution once. The tables store one entry for each magnitude, including zero, and restore the sign on reading. The value at magnitude 128 is needed for the residue -128 modulo 256. `Table96` uses three 32-bit words per entry, or 43296 bytes of entries. `Table98` uses four and takes 60384 bytes. These sizes exclude the offsets and plan metadata.

`paired_coefficients.hpp` generates these same contributions from 36 weights and 36 signed corrections. The 24 full weights precede the 12 prefix weights. Each term uses the rounded weight times the centered residue and adds the correction from `guarded.hpp`. No address depends on a residue. The correction uses 14 fractional bits for both widths.

| Table rule | Stored magnitudes (bytes) | Weights (bytes) | Corrections (bytes) | Coefficients (bytes) |
|----|----|----|----|----|
| `Table96` | 43296 | 432 | 72 | 504 |
| `Table98` | 60384 | 576 | 72 | 648 |

These counts omit the product, radices and bounds. The constructor evaluates the two sharp digit bounds without building a table. The method `fractions` returns the two unsigned fractions on the 112-bit grid. Use `recover` to obtain the complete signed integer. Both reject residues outside the centered interval.

``` cpp
#include "integrations/gpu_ozaki/paired_coefficients.hpp"
#include <cassert>

void check_compact_pair() {
  namespace pair = rgsm::paired24;
  const pair::Coefficients<pair::Method::Table96> plan;
  int residues[24];
  for (auto &c : residues)
    c = 1;
  const auto z = plan.recover(residues);
  assert(!z.negative && z.word[0] == 1 && !z.word[1] && !z.word[2]);
}
```

Each sum uses the indicated number of fractional bits. The converter appends zeros at the low end of the two sums before calling the 112-bit digit arithmetic. This leaves their values unchanged.

For a short test take $`t=2^{-88}`$. The dot product of $`(1,1,zt)`$ and $`(1,-1,t)`$ is $`zt^2`$. Scaling both inputs by $`2^{88}`$ gives integer products $`2^{176},-2^{176},z`$. The first two cancel in every channel. At $`z=5724142`$ a single 192-bit fraction with nearest weights returns 5724141 after integer rounding. At $`z=457950`$ two 103-bit fractions split after the twelfth modulus return 457951. These errors change the final binary64 word.

``` cpp
#include "integrations/gpu_ozaki/paired24.hpp"
#include <cassert>

void check_short_pairs() {
  namespace pair = rgsm::paired24;
  const auto a = pair::make_plan<pair::Method::Linear101>();
  const auto b = pair::make_plan<pair::Method::Table96>();
  for (int z : {5724142, 457950}) {
    int c[24];
    for (int i = 0; i < 24; ++i) {
      const int m = rgsm::q112::moduli[i];
      c[i] = (z + m / 2) % m - m / 2;
    }
    assert(rgsm::q112::rounded(pair::recover(a, c), -176) == z * 0x1p-176);
    assert(rgsm::q112::rounded(pair::recover(b, c), -176) == z * 0x1p-176);
  }
}
```

### Three sums at 24 moduli

`triple24.hpp` recovers the full representative in $`(-P/2,P/2]`$. Use the same input as for two sums. The plan keeps the grouping of the moduli separate from the order of the 24 entries in the input array.

| Method     | Fractional bits | Terms per sum | Stored values | Bytes |
|------------|-----------------|---------------|---------------|-------|
| `Linear72` | 72              | 8, 16, 24     | 48 weights    | 432   |
| `Linear70` | 70              | 9, 16, 24     | 49 weights    | 441   |
| `Table67`  | 67              | 8, 16, 24     | 5112 entries  | 46008 |
| `Table65`  | 65              | 8, 16, 24     | 4883 entries  | 43947 |

Each value occupies one 64-bit word and one byte in separate arrays. The last column counts the payload. The plan also stores the radices, offsets and error bounds. Each table includes zero and reuses magnitudes for the two signs.

`Linear72` and `Table67` use the given prefixes. `Table65` exchanges positions 3 and 13, counting from one, then takes every third modulus starting at positions 1, 2, and 3 sequentially. `Linear70` splits the modulus 256 into factors 2, 64 and 2 in the three successive radices. The given centered residue modulo 256 supplies all three contributions. No extra matrix product is required.

The constructor checks that twice each `bound[k]` is below `scale`. The ratio `bound[k] / scale` in real arithmetic bounds the error in digit $`k`$, including the effect of the preceding fraction. The conversion aligns the fractions with the 112-bit digit arithmetic by a left shift. The extra low bits are zero.

Here a two-term cancellation leaves $`z=962877930137`$ in integer units. With the scaling of the preceding example, both narrower plans recover $`z2^{-176}`$ exactly.

``` cpp
#include "integrations/gpu_ozaki/triple24.hpp"
#include <cassert>

void check_short_triples() {
  namespace t = rgsm::triple24;
  const auto a = t::make_plan<t::Method::Linear70>();
  const auto b = t::make_plan<t::Method::Table65>();
  constexpr rgsm::q112::u64 z = 962877930137ULL;
  int c[24];
  for (int i = 0; i < 24; ++i) {
    const int m = rgsm::q112::moduli[i];
    c[i] = int((z + m / 2) % m) - m / 2;
  }
  for (const auto &v : {t::recover(a, c), t::recover(b, c)}) {
    assert(!v.negative && v.word[0] == z);
    assert(v.word[1] == 0 && v.word[2] == 0);
    assert(rgsm::q112::rounded(v, -176) == z * 0x1p-176);
  }
}
```

### Fixed lengths and table layout

For a calculation that always uses all 24 moduli, the lengths of the four sums are known at compile time. `prefix24.hpp` stores the 54 weights in order of use. `lookup24.hpp` groups the same table values either by digit or by input residue. The latter layout keeps up to four values selected by one input next to each other. The constructors check the prefix lengths against the general plan. All variants use the same digit conversion and take the original input order.

``` cpp
#include "integrations/gpu_ozaki/prefix24.hpp"
#include "integrations/gpu_ozaki/lookup24.hpp"

void compare24(const int (&c)[24], int shift, double &x, double &y) {
  namespace tab = rgsm::lookup64;
  static const auto linear = rgsm::prefix64::make_plan24();
  static const auto table =
      tab::make_plan24<tab::Order::Given, tab::Storage::ByResidue>();
  x = rgsm::q112::rounded(rgsm::prefix64::recover(linear, c), shift);
  y = rgsm::q112::rounded(tab::recover(table, c), shift);
}
```

Use `Order::Reordered` for 49 terms or `Order::Given` for 51. Use `Storage::ByStage` to group terms by digit. The second template argument changes the addresses read for each sum. It leaves the table size unchanged. In six runs on a Xeon Gold 6248R the linear form had the lowest median in each run. For both table orders, storing values by residue gave lower medians than storing them by digit. These timings compare conversions with plans already built.

### Forming entries from two coefficients

For a grid of size $`L`$, an odd modulus $`m`$ and inverse $`w`$, write $`W=\operatorname{nint}(Lw/m)`$ and $`d=Lw-mW`$. Then the nearest entry for centered residue $`c`$ is $`cW+\operatorname{nint}(cd/m)`$. The header `guarded.hpp` chooses an integer $`k`$ so that $`\lfloor ck/2^{14}+1/2\rfloor`$ gives the correction for every centered residue. It tests the adjacent choices for $`k`$ against the open rounding intervals. Taking the nearest slope without this test can fail. For example, when $`m=211`$, $`d=10`$ and $`c=95`$, the nearest 14-bit slope has numerator 776 and gives 4 in place of 5.

`compact24.hpp` uses these coefficients with the same order and stopping tests as the 64-bit lookup plans. Construct `compact24::make_full()` for the full range or `compact24::make_reduced()` with the stricter range $`(-P/16,P/16]`$. Both `recover` functions return the exact representative in their specified range. A count returned by `rounded_bits` counts generated terms. On a 64-bit host the plans occupy 624 and 592 bytes, respectively. The corresponding arrays of stored entries alone occupy 82440 and 75000 bytes.

### One sum for the rounded word

`word187.hpp` exposes `word187::Table` and `word187::Coefficients`. Each object accepts the same 24 centered residues as `wire24::Codec`. The table stores entries for nonnegative magnitudes and restores the sign of the contribution. The coefficient form generates exactly those entries with the short correction. The two objects occupy 57696 and 768 bytes on a 64-bit host.

Use `try_rounded_bits(c, shift, bits)` for the binary64 encoding of $`2^{\mathrm{shift}}Z`$ rounded once. It returns false on invalid input and leaves `bits` unchanged. The verification for this particular modulus set checks the integer inputs within one unit of every possible binary64 rounding boundary, including subnormal and overflow boundaries. A one-unit error in the intermediate integer can disappear on rounding. Use an exact integer plan when the result enters a later subtraction, when communicating a subtotal, or when the integer itself is needed.

### Returning a binary64 word without forming every digit

Suppose the caller needs the bits of $`2^e Z`$ rounded to nearest with ties to even. Here $`Z`$ is the integer represented by the residues. Any error in forming the integer inputs remains a separate question. Use `round24.hpp` with a borrowed table view and pass the 24 centered residues in the original order.

| Function in `rgsm::round24` | Range of $`Z`$   | Lookups      |
|-----------------------------|------------------|--------------|
| `rounded_bits`              | $`(-P/2,P/2]`$   | 24, 40 or 49 |
| `rounded_reduced_bits`      | $`(-P/16,P/16]`$ | 24, 40 or 48 |

The second function needs a separate bound when $`Z`$ is a dot product. For example, a multiple of $`P/8`$ gives the same reduced word as zero at every scale. The full table uses `Order::Reordered` and `Storage::ByResidue`.

``` cpp
#include "integrations/gpu_ozaki/round24.hpp"
#include <cassert>

void rounded_example() {
  namespace t = rgsm::lookup64;
  namespace r = rgsm::range24;
  const auto full = t::make_plan24<t::Order::Reordered,
                                   t::Storage::ByResidue>();
  const auto small = r::make_plan();
  int c[24];
  for (int &v : c)
    v = -1;
  const auto a = rgsm::round24::rounded_bits(
      t::view(full, full.entries.data()), c, -1075);
  const auto b = rgsm::round24::rounded_reduced_bits(
      r::view(small, small.entries.data()), c, -1075);
  assert(a.bits == 0x8000000000000000ULL && a.bits == b.bits);
  assert(a.lookups == 49 && b.lookups == 48);
}
```

The exact value in the example is halfway between negative zero and the smallest negative subnormal. Both calls return negative zero. Comparing floating-point values alone would miss a wrong sign here.

The reader starts with the sum over all 24 channels. The error bound for this sum and a rounded high product give an interval for the magnitude. If the sign is certain and both endpoints round to the same bit pattern, the reader returns that word. Otherwise a sum over 16 channels supplies the next digit and a narrower interval. If this still leaves two possible words, the reader keeps both sums and completes the integer recovery. The `lookups` field counts 64-bit entries used across the sums. Values close to a rounding midpoint can take the longest path. For a uniform workload, measure the time as well as the number of lookups. On a device, different lanes can take different paths.

### Rounding the dot product of the original rows

The grid and the original inputs can give different words even when every residue and every recovered digit is right. The host interface in `scaled_dot24.hpp` accepts finite binary64 rows of length 0 through 131071. It selects the scale from the exact squared norm, packs 24 contiguous arrays of signed bytes and retains the original values. It reads the exponent and significand directly. A small coordinate can round to zero on the grid even though it contributes after cancellation.

Here the first two products add to a midpoint. Rounding the last input from one half to zero puts the grid result exactly on the tie. The third product decides which of the two words the original inputs require.

``` cpp
#include "integrations/gpu_ozaki/scaled_dot24.hpp"
#include <cassert>

void original_example() {
  namespace r = rgsm::range24;
  namespace d = rgsm::round24;
  const auto table = r::make_plan();
  const auto view = r::view(table, table.entries.data());
  const double x[16] = {0x1.8p88, 0x1p87, 0.5};
  const double y[16] = {0x1.8p88, 0x1p87 + 0x1p37, 1.0};
  const d::Row a(x, 16), b(y, 16);
  const auto z = d::dot(view, a, b);
  assert(z.grid.bits == 0x4b04000000000000ULL);
  assert(z.bits == 0x4b04000000000001ULL);
  assert(z.examined == 1 && z.decision == d::Decision::correction);
}
```

Use a C++17 compiler with unsigned 128-bit integers. Pass `-Iinclude -I.` from the repository root. The row constructor takes an optional positive stride in elements. It copies its input and rejects nonfinite entries, invalid lengths, null pointers to nonempty rows and invalid strides. Build the table once and keep it alive while using the view.

For a matrix product, use `a.channel(r)` and `b.channel(r)` for channel `r`, numbered from 0 through 23. Multiply the signed bytes, then sum in a signed 32-bit integer. Even the sum of absolute values is at most $`131071\cdot128^2<2^{31}`$. A partition may reduce each partial sum modulo the channel modulus. Call `finish(view, a, b, sums)` with the 24 congruent sums in the same order. The caller must use the same rows throughout. Recomputing a scale on each partition changes the inputs to this operation. The scalar `dot` function performs the products and calls `finish`.

| Field of the returned `Dot` | Meaning |
|----|----|
| `bits` and `value()` | Encoding and value of the original dot rounded once |
| `grid.bits` | Rounded word before accounting for input errors |
| `grid.lookups` | Entries read in the conversion |
| `examined` | Positions in the union of changed coordinates visited for a tighter bound |
| `decision` | First sufficient test or method of completion |

The first test uses only the two counts of rounded inputs. For counts $`p,q`$, the radius in scaled units is $`2^{88}(\lceil\sqrt p\rceil+\lceil\sqrt q\rceil)+ \lceil\min(p,q)/4\rceil`$. The two scaled norms are below $`2^{89}`$, each changed coordinate contributes at most one half to a residual and at most $`\min(p,q)`$ residual products are nonzero. If that interval crosses a boundary, `finish` visits the changed indices, using the actual magnitude of the opposite grid entry in place of a norm bound. The first two possible decisions are `enclosure` and `coordinate_bound`.

If both tests fail, `correction` subtracts the affected grid products and adds the corresponding original products in an exact accumulator. It starts from the recovered integer, before rounding to binary64. With $`c`$ positions, the correction requires at most $`6+2c`$ products. The `exact` path accumulates all the original pairs if this costs no more products or if a limb cannot be supplied as a product of finite factors. All four paths return the same rounding rule, including signed underflow and overflow. An exact zero is positive.

For a caller with its own input bound, `certify_reduced_bits` in `round24.hpp` accepts an integer radius before rescaling. The caller must certify the range of the grid result and the error bound separately. Inspect `certain` before using the word for the original inputs. On an undecided result the optional final pointer receives the integer. Use `accepts_radius` for a tighter bound or `complete_changed` from `repair24.hpp` for a sparse host correction. Supply each affected pair once in original units. A false return from `complete_changed` leaves the output untouched and requires a full dot product.

### Rounding an update once

For a binary64 entry $`a`$ and exact dot product $`D`$, the two rules $`a-\mathrm{RN}(D)`$ rounded to nearest and $`\mathrm{RN}(a-D)`$ can disagree even when all inputs fit the integer grid. Here $`D=1-2^{-88}`$. The rounded dot is one.

``` cpp
#include "integrations/gpu_ozaki/deferred24.hpp"
#include <cassert>

void update_example() {
  namespace r = rgsm::range24;
  namespace d = rgsm::round24;
  const auto table = r::make_plan();
  const auto view = r::view(table, table.entries.data());
  const double x[] = {1, 0x1p-44}, y[] = {1, -0x1p-44};
  const d::Row a(x, 2), b(y, 2);
  assert(d::dot(view, a, b).value() == 1);
  assert(d::update(view, a, b, 1).value() == 0x1p-88);

  const auto saved = d::defer(view, a, b);
  assert(saved.record.rounded() == 1);
  assert(saved.record.update(1) == 0x1p-88);
  assert(saved.record.update(0) == -1);
}
```

When the entry is available, call `update` or pass the 24 channel sums to `finish_update(view, a, b, sums, entry)`. Both require a finite entry. For an interval $`[l,u]`$ enclosing the dot, the reader tests the rounding of the two exact differences $`a-u`$ and $`a-l`$. The first interval can decide the dot and leave the update uncertain. The reverse can also occur. For an update, `grid.bits` describes the difference on the input grid. If the exact calculation is needed, it includes the matrix entry.

When the entry becomes available only after disposing of the rows, use `defer` or `finish_deferred(view, a, b, sums)`. They test whether the two ends of an interval give the same two-word record, first after 40 lookups, then after 48. They tighten the input bound or use exact products if the codes still differ. The returned `Stored` contains `record`, `lookups`, `decision` and `examined`. Keep the record by value. It owns no pointer to the rows, sums or tables. Use it for any number of finite entries. It cannot take more products. For a distributed dot, finish the reduction first.

### Saving a completed exact dot

With an existing product accumulator, no channel data or tables are needed.

``` cpp
#include "integrations/gpu_ozaki/deferred_dot.hpp"
#include <cassert>

void stored_example() {
  using rgsm::round24::DeferredDot;
  rgsafemath::ExactAccumulator<2> d;
  d.add(1.0);
  d.addProduct(-0x1p-44, 0x1p-44);
  const DeferredDot saved(d);
  static_assert(sizeof saved == 16);
  assert(saved.update(1.0) == 0x1p-88);
}
```

`rounded()` returns the rounded dot and `update(a)` returns the singly rounded difference. Both use nearest rounding with ties to even. An exact zero is positive. An underflow can round to negative zero. The constructor rejects nonfinite terms and `update` rejects a nonfinite entry. A finite dot can round to infinity and a later query can still have a finite answer.

The two words returned by `words()` form one code. Neither is an ordinary binary64 value. Saving the rounded dot and a rounded residual instead can lose a bit. Take $`s=9/4`$ and compare $`D=s+2^{-52}`$ with $`D'=D-2^{-176}`$. The rounded dot and rounded residual agree, yet subtracting the exact dots from $`-2^{-176}`$ gives different words. The encoder distinguishes a distance from the center of the rounding interval from a distance to a boundary. The query reader inverts an integer index within a binade. At an overflow it uses the excess over the overflow threshold instead.

### Subtracting the dot from the two neighbors of its rounded value

If the two entries are the immediate numerical neighbors of the rounded dot, `rgsm::round24::AdjacentDot` stores both answers and the rounded dot in 118 bits. Keep the original `DeferredDot` for other entries. The conversion accepts either signed zero. It rejects both signs of the largest finite value and infinities since they lack two finite neighbors. Compile the example with `-I. -Iinclude` from the repository root.

``` cpp
#include "integrations/gpu_ozaki/adjacent_dot.hpp"
#include <cassert>
#include <cmath>

void neighbor_example(const rgsm::round24::DeferredDot &saved) {
  using rgsm::round24::AdjacentDot;
  const AdjacentDot pair(saved);
  const auto packed = AdjacentDot::pack({pair, pair, pair, pair});
  static_assert(sizeof packed == 59);
  const auto restored = AdjacentDot::unpack(packed)[0];
  const double s = restored.rounded();
  const auto answers = restored.updates();
  assert(answers[0] == saved.update(std::nextafter(s, -INFINITY)));
  assert(answers[1] == saved.update(std::nextafter(s, INFINITY)));
}
```

The first answer is nonpositive and the second nonnegative, preserving the sign of underflow. At either zero the entries are the negative and positive least subnormal. The first word of `words()` contains the literal bits of the rounded dot. The second stores a 54-bit index into the possible answer pairs for this dot. At most $`3\cdot2^{52}+1`$ pairs exist. Both `from_words` and `unpack` check the index against the count for that center.

Only the packed block uses 118 bits per dot. The block starts with four rows of 14 bytes, each with an eight-byte center and the low six bytes of the index. The last three bytes hold four six-bit fields, with the first row in the least significant bits. Fields use little endian byte order.

### Packing a 256-column panel on the device

The CUDA kernel `round24::panel256::pack` uses the same scale and rounding as the host `Row`. It reads a finite column-major panel with $`n`$ rows and 256 columns. The leading dimension `ld` is in elements. Each block computes an exact sum of squares for its row. Each thread splits a square into at most five contributions to base-$`2^{32}`$ columns. No column receives more than 256 contributions below $`2^{32}`$. Addition in a 64-bit word is exact, in any order. A carry pass locates the top bit of the sum. The scale is zero for a zero row.

``` cpp
#include "integrations/gpu_ozaki/pack256.cuh"

namespace panels = rgsm::round24::panel256;

cudaError_t pack_panel(int n, int ld, const double *x, std::int8_t *bytes,
                       panels::RowInfo *info, panels::Mask *masks,
                       int *error) {
  if (n < 1 || n > 0x7fffffff / (24 * 256) || ld < n)
    return cudaErrorInvalidValue;
  const auto status = cudaMemset(error, 0, sizeof(int));
  if (status != cudaSuccess)
    return status;
  panels::pack<<<n, 256>>>(n, ld, x, bytes, info, masks, error);
  return cudaGetLastError();
}
```

Use device storage for all arrays. Pass $`24 n\cdot256`$ signed bytes, $`n`$ records of each kind and one integer for `error`. Check the function result, stream completion and the error flag. Discard the packed data on any failure, including a nonfinite input. The channel at index $`r`$ starts at byte $`256nr`$. Entry $`k`$ of row $`i`$ is at offset $`256i+k`$ within the channel.

For a Gram product, form the 24 channel products and center the integer sums. Pass `input_radius(info[i], info[j])` and the shift `-info[i].scale - info[j].scale` to `certify_reduced_bits`. Supply a pointer to receive the integer on an undecided result. Use `coordinate_radius(x, ld, info, masks, i, j)` to compute the second radius for that integer. The masks contain one bit for every coordinate, set where the input was rounded. The second test reads the other factor only at such coordinates. If `accepts_radius` fails, complete the dot product from the original rows. Keep the original panel unchanged until all entries have been decided.

The test in `tests/pack256.cu` compares both bounds, masks, scales and all 24 byte channels with the host. It includes identical values just below and above each normal power of two, rows of subnormals, signed zeros and inputs with mixed exponents.

### Updating the lower triangle on the device

The `Gram` class in `gram256.cuh` keeps the packing, byte products, rounding tests and exact completions on the device. Here is one update of a column-major matrix $`Y`$ from a panel $`X`$ with 256 columns. Both pointers denote device storage.

``` cpp
#include "integrations/gpu_ozaki/gram256.cuh"

int update_panel(int n, const double *x, int ldx, double *y, int ldy,
                 cudaStream_t stream) {
  namespace p = rgsm::round24::panel256;
  p::Gram plan(n, stream);
  plan.enqueue(n, x, ldx, y, ldy, p::Operation::fused, p::Reader::adaptive);
  return plan.finish();
}
```

Link against cuBLAS. For a sequence of panels put the plan outside the loop and allocate for the largest row count. Use the same device for construction, calls and destruction. The caller keeps the stream alive. Call `finish()` after every successful `enqueue()` and before reading the output, changing the input or reusing the plan. It synchronizes the stream and returns the number of lower entries that needed exact accumulation. Discard the result on an exception. An input error can be reported after part of the matrix has been written.

| Operation  | Value written at $`i\ge j`$, with $`D=X_i X_j^\top`$ |
|------------|------------------------------------------------------|
| `product`  | $`\mathrm{RN}(D)`$, ignoring the old value           |
| `subtract` | $`\mathrm{RN}(Y_{ij}-\mathrm{RN}(D))`$               |
| `fused`    | $`\mathrm{RN}(Y_{ij}-D)`$                            |

Use finite panel entries and, for `fused`, finite entries in the incoming lower triangle. The input and output must be disjoint. Both leading dimensions are in elements and at least $`n`$. The upper triangle and padding are unchanged. The default call uses `product` and `adaptive`. Choose `Reader::fixed` for 48 table entries or `Reader::linear` for 52 linear terms. `Reader::compact` uses up to 48 generated terms. All four readers use the same input checks and rounding rule.

Choose the default reader when constructing the workspace. For instance, `p::Gram gram(n, stream, p::Reader::compact)` allocates no device lookup table. Pass the operation to `enqueue` and omit its last reader argument to use this default. An explicit choice of `fixed` or `adaptive` prepares a cached table on its first use. This includes a transfer and stream synchronization. Subsequent calls may select any reader. The result of `lookup_bytes()` counts device storage for the lookup entries alone, either 0 or 75000 bytes.

For capacity $`1\le c\le9456`$ let $`p=4\lceil c/4\rceil`$. Reserve space for $`24p^2`$ signed 32-bit results, $`24p\cdot256`$ signed bytes and a queue of $`c(c+1)/2`$ 32-bit indices, plus row metadata, tables and library workspace. Each queued entry uses a block of 256 threads. It deposits positive and negative products separately in base $`2^{32}`$ and includes the old entry for a fused subtraction. A carry pass, subtraction and one rounding finish the entry.

``` bash
mkdir -p build
arch=sm_120
nvcc -std=c++17 -O3 -arch="$arch" --fmad=false -Xcompiler=-ffp-contract=off \
  -Iinclude tests/fused256.cu -lcublas -o build/fused256
build/fused256
```

Set `arch` for the target GPU. The tests in `tests/gram256.cu` use the same build options and check the other two operations.

### Keeping the arithmetic order through a solve

A reproducible Gram update consumes two fixed rows. Changing the factorization of the diagonal block or the triangular solve can change the rows passed to the next update. `OrderedCholesky` fixes those operations to the order in `rgsafemath_covariance.hpp` for a dense real matrix and one right hand side.

``` cpp
#include "integrations/gpu_ozaki/ordered256.cuh"

int solve(int n, double *a, int ld, double *b, cudaStream_t stream) {
  namespace p = rgsm::round24::panel256;
  p::OrderedCholesky plan(n, stream);
  return plan.solve(n, a, ld, b, p::Operation::fused);
}
```

Provide the lower triangle of a positive definite matrix in column-major device storage and a disjoint device vector of length $`n`$. The leading dimension is at least $`n`$, and $`n`$ times the leading dimension must fit in a signed 32-bit integer. The plan accepts orders from one to its capacity, at most 9712. Above 256 it reserves a `Gram` workspace for the capacity minus 256. The default reader is `compact`. An optional third constructor argument selects another `Reader`.

A panel contains at most 256 columns. For each entry, visit the preceding columns in increasing order and round the product and subtraction separately. Take the rounded square root on the diagonal. Below it multiply by the rounded reciprocal of that root. The panel code uses explicit binary64 rounding instructions on the device. The two substitutions use division and visit the contributing columns in increasing order in both directions. The trailing updates use `subtract` or `fused`, as specified above. Use round-to-nearest with ties to even, gradual underflow and no contraction for the matching host calculation.

On success the lower triangle stores the factor and `b` stores the solution. The strict upper triangle and padding retain their input values. The call waits for the stream and returns the count of trailing entries completed by exact accumulation. A zero count says nothing about the forward error. Discard the partial results on an exception. Even a positive definite input can give a nonpositive pivot in finite precision. A pivot error reports its one-based position. Neither substitution tests whether the exact solution would round to the computed weights.

``` bash
nvcc -std=c++17 -O3 -arch="$arch" --fmad=false -Xcompiler=-ffp-contract=off \
  -Iinclude tests/ordered256.cu -lcublas -o build/ordered256
build/ordered256
```

The host check forms each trailing update from unscaled binary64 products in an integer accumulator. It compares every entry of the factor, both solutions for the two rounding rules, and the unused regions of the arrays.

### Using a table in a device kernel

Build the plan on the host. The four fixed table layouts in `lookup24.hpp` and the reduced table in `range24.hpp` own their entries in a vector. Allocate the same number of 64-bit entries on the device, then copy the contents of `plan.entries` to that allocation. Calling `view(plan, words)` on the host copies the indices, radices and range into a small object that stores the device pointer `words`. Pass this object by value to a kernel. The allocation must remain valid until the kernel finishes.

The example reads a residue from each of 24 columns. Each thread returns three magnitude words and a sign. It checks the first byte.

``` cuda
#include "integrations/gpu_ozaki/range24.hpp"

__global__ void from_columns(rgsm::range24::TableView plan,
                             const int *columns, std::size_t n,
                             rgsm::q112::Integer *out) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int c[24];
  for (int j = 0; j < 24; ++j) c[j] = columns[j * n + i];
  out[i] = rgsm::range24::recover(plan, c);
}
```

With a bound $`|Z|<P/16`$ the same kernel can call `recover_reduced`. The linear plans from `rgsm::prefix64::make_plan24()` and `rgsm::range24::make_linear_plan()` contain their weights and can be copied directly. Use the table view for the matching layout. Each residue must be centered in $`[-\lfloor m/2\rfloor,\lceil m/2\rceil)`$. In particular, the residue 128 modulo 256 is passed as -128.

### Recovering the unit in C++

Here all 16 centered residues are one and the inverse scale is $`2^{-118}`$. A plan depends only on the modulus count and can be reused across the output matrix. Initialize a fresh sum for each output entry.

``` cpp
#include "q112_recovery.hpp"
#include <cassert>

int main() {
  const auto plan = rgsm::q112::make_plan(16);
  rgsm::q112::Sum sum{};
  for (int r = 0; r < plan.count; ++r) sum.append(plan, r, 1);
  const auto z = sum.recover(plan);
  assert(rgsm::q112::rounded(z, -118) == 0x1p-118);
}
```

Compile with C++17 and add `integrations/gpu_ozaki` to the include path. Passing the uncentered remainder of a negative value to `append` is outside the error bound.

### Running the independent host checks

``` bash
mkdir -p build
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined \
  -fno-sanitize-recover=all tests/q112_recovery.cpp -o build/recovery
build/recovery
```

The test checks the signed range and every modulus, including cases at the sign change, and compares the two widths. It also exercises binary64 ties, underflow and overflow. An optional input file supplies external vectors as specified in the test source.

The following tests exercise all odd byte moduli and the two one-sum word implementations. Both accept a file of scaled 24-residue test vectors as an additional argument.

``` bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined \
  -fno-sanitize-recover=all tests/compact24.cpp -o build/compact24
build/compact24
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined \
  -fno-sanitize-recover=all tests/word187.cpp -o build/word187
build/word187
```

The paired test compares every signed contribution with the stored table. It recomputes both digit peaks and checks the three magnitude words and the sign against a wider plan. With the supplement, pass `integers.txt`, `frequency.txt`, `nearest.txt` and `paired.txt` from the `proof` directory to add the exact integer, scaled rounding and three-product controls.

``` bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined \
  -fno-sanitize-recover=all tests/paired_coefficients.cpp -o build/paired_coefficients
build/paired_coefficients
```

Run the wire checks separately. They reduce the bytes directly modulo each channel and compare two tree shapes. They also exercise the sign cut, both ends of the binary64 exponent range and invalid packed fields.

``` bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined \
  -fno-sanitize-recover=all tests/wire24.cpp -o build/wire24
build/wire24
```

The standalone neighbor test checks both signs at every binary64 exponent. For each dot it packs the record, unpacks it and compares both answers with fresh exact sums of the entry and the negated products. The smallest exact product moves a tie in either direction.

``` bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off \
  -fsanitize=undefined -fno-sanitize-recover=all -Iinclude \
  tests/adjacent_exact.cpp -o build/adjacent_exact
build/adjacent_exact
```

For a second check, set `vectors` to `adjacent.txt` from the numerical supplement. Each line gives seven hexadecimal words. The first three form $`a+b+c/4`$. The next three specify the rounded sum and answers at the lower and upper neighbors. The last gives the number of admissible indices.

``` bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined \
  -fno-sanitize-recover=all -Iinclude tests/adjacent_dot.cpp -o build/adjacent_dot
build/adjacent_dot "$vectors"
```

### GPRidge training product

The plug-in in `integrations/gpridge/rgsafemath_gpr_training_product.cu` uses the same integer recovery through `gpr_training_product_gemm_v1`. It rounds the scaled integer before the multiplication by alpha and the update with beta. The update has its own rounding. For a positive rate of `1e-16`, the dot product of $`(1,1,2^{-52})`$ and $`(1,-1,2^{52}\cdot 10^{-16})`$ retains the rate at 16 moduli. If the caller already rounded one plus the rate to one, the plug-in cannot restore it.

Run the interface test with the host implementation of the device calls.

``` bash
mkdir -p build
c++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off \
  -fno-tree-vectorize -fsanitize=undefined -fno-sanitize-recover=all \
  -DRGSM_WASM_CPU -DRGSM_GPRIDGE_STATIC -Iintegrations/gpridge \
  tests/gpr_training_product.cpp integrations/gpridge/rgsafemath_wasm_cuda.cpp \
  -x c++ integrations/gpridge/rgsafemath_gpr_training_product.cu \
  -o build/training -lm
build/training
```

For CUDA, compile the same test against the device implementation. Set `arch` to the capability of the device.

``` bash
mkdir -p build
arch=sm_120
nvcc -std=c++17 -O3 --fmad=false -arch="$arch" -Xcompiler=-ffp-contract=off \
  integrations/gpridge/rgsafemath_gpr_training_product.cu \
  tests/gpr_training_product.cpp -lcublas -o build/training_cuda
build/training_cuda
```

Both commands check the same entries and padding at 16, 20 and 24 moduli. The test covers the four transpose combinations, with and without an existing output, including a result at the smallest subnormal. When the inner dimension exceeds 131,068 terms, the plug-in splits the product into four-byte-aligned blocks of at most 131,068 terms, reduces each block's signed 32-bit sum modulo its channel, and reconstructs the scaled integer once. `tests/gpr_long_product.cpp` checks short, boundary and multi-block lengths against exact dyadic references. In either command use that filename in place of `tests/gpr_training_product.cpp` to check block boundaries, a short final block and the third block at 294912 terms. The plug-in chooses both scales using the complete dot product. Only the byte panels receive zero padding. It reduces the partial sums before reconstruction, so there is no intermediate binary64 rounding between blocks.

### Certifying a Gram product

The matrix $`G=XX^\top`$ occurs in a Cholesky update $`C-G`$. Rounding the scaled integer gives the correct result for the quantized rows. To check a dot of the original rows, the Gram filter also bounds the error introduced by rounding the inputs. It certifies the product, before the subtraction from $`C`$.

For each row the host forms the integer $`a_i`$ nearest to $`2^{s_i} x_i`$ and the residual $`e_i=2^{s_i} x_i-a_i`$. The first enclosure around $`a_i^\top a_j`$ has radius

``` math
 \|a_i\| \|e_j\| + \|e_i\| \|a_j\| + \|e_i\| \|e_j\|.
```

Set `correction` to 1 to append one matrix product to the batch. It multiplies bytes approximating the residuals by bytes approximating the leading parts. Reading that result and its transpose supplies both cross terms. The filter tries the corrected enclosure only if the first one is inconclusive. It accepts a result when both endpoints, rescaled by $`2^{-s_i-s_j}`$, round to the same binary64 word, including the sign of zero.

The inputs are finite and column-major, with $`1\le k\le131068`$ columns. Use disjoint input and output arrays, nearest rounding with ties to even, and gradual underflow. At workspace creation `RGSAFEMATH_MODULI` selects 8 through 24 moduli (default 14). `RGSAFEMATH_CS_L2` defaults to 1 for Euclidean scaling. Use one workspace per concurrent caller.

The host row check reads the exponent and fraction before scaling. It rejects a nonfinite entry or a shift that discards a nonzero bit. For example, multiplying the least positive binary64 number by one half would erase the whole input. If the exact scaled magnitude lies strictly between zero and $`2^{-42}`$, the two byte planes take zero and each residual sum of squares receives one unit of $`2^{-84}`$. Three such coordinates therefore give a residual norm bound of $`2\cdot 2^{-42}`$, even when the coordinates are subnormal.

- `rgsafemath_gram_filter_v1` in `rgsafemath_gram.h` writes a quiet NaN for each undecided entry and reports their count. This count covers both triangles. A nonzero return code indicates an error.
- `rgsafemath::certified_gram` in `rgsafemath_gram.hpp` completes those entries on the host with `ExactAccumulator<2>` and mirrors the lower triangle. The count still reports how many entries needed completion.
- `rgsafemath::exact_gram_column` assigns one lower-triangular column and its reflection to one worker. For two rows of three coordinates the worker for column zero writes entries (0, 0), (1, 0) and (0, 1). The other worker writes (1, 1). A caller can change the number of workers without splitting a dot product.

The C and C++ headers install alongside `rgsafemath_exact.hpp`. Link the training product provider for the workspace and the C functions. The exact column kernel needs only the headers. Its two input strides count doubles. For a column-major matrix with leading dimension `ldx` pass `(1, ldx)`. For packed rows of three coordinates pass `(3, 1)`. Contiguous rows use `repro_dot`. It accepts a rounded dot product only when its error bound lies inside one rounding interval. The exact accumulator handles every other case, including subnormal inputs.

``` cpp
#include "rgsafemath_gram.hpp"

int main() {
  // Two rows and three columns. Their dot is 2^-118.
  const double x[] = {1, 1, 1, -1, 0x1p-59, 0x1p-59};
  double g[4]{};
  uint64_t undecided = 0;
  char error[256]{};
  void *w = gpr_training_product_create_v1(error, sizeof error);
  if (!w)
    return 1;
  int rc = rgsafemath::certified_gram(w, 2, 3, x, 2, true, g, 2,
                                     &undecided, error, sizeof error);
  gpr_training_product_destroy_v1(w);
  return rc || g[1] != 0x1p-118 || g[2] != g[1];
}
```

Save the example as `build/gram.cpp` and run the following from the source root.

``` bash
c++ -std=c++17 -O2 -ffp-contract=off -Iinclude -Iintegrations/gpridge \
  -DRGSM_WASM_CPU -DRGSM_GPRIDGE_STATIC build/gram.cpp \
  integrations/gpridge/rgsafemath_wasm_cuda.cpp \
  -x c++ integrations/gpridge/rgsafemath_gpr_training_product.cu \
  -o build/gram -lm
RGSAFEMATH_MODULI=16 build/gram
```

For CUDA use the training product command above with `-Iinclude` and `-Iintegrations/gpridge`, replacing the test filename with `build/gram.cpp`. `tests/gpr_gram.cpp` checks cancellation, ties, subnormals, overflow, exact completion and the largest single block. `tests/gpr_shapes.cpp` covers odd dimensions, transposes and long updates.

The integer bounds on the row norms use a separate power of two for each row so that the squares fit in 128 bits. Scaling must be reversible, the scaled magnitudes must stay below $`2^{92}`$ and the squared bound on each integer row norm must be below half the product of the moduli. When a row fails one of these checks the filter leaves its entries undecided. Host preparation and exact completion both have a cost. The number of accepted entries alone cannot predict the elapsed time.

#### Adding a modulus can change a correct word

For two rows with norms between $`K=2^{59}`$ and $`2K`$, the 16-modulus configuration rounds the inputs to integers and the 17-modulus configuration rounds to multiples of $`1/16`$. The residual test and the extra modulus each spend one more byte product. Neither test covers the other.

- For $`(K,2^{-8})`$ and $`(0,K)`$, both input grids give zero. The residual byte records the missing coordinate exactly. The correction certifies $`2^{51}`$.
- For $`(K,1/16)`$ and $`(0,K+128)`$, the finer input grid is exact. The leading byte of the second row loses the 128. The correction leaves the product undecided.
- For $`(K+256,3/64)`$ and $`(3\cdot2^{48},K)`$, let $`Z`$ be the first product. Its binary64 spacing is $`u=2^{56}`$ and $`Z/u`$ is odd. The exact answer before rounding is $`Z+3u/8`$. The 16-modulus filter certifies $`Z`$ without correction. The finer grid replaces $`3/64`$ by $`1/16`$, giving $`Z+u/2`$. This tie rounds to $`Z+u`$. The plain filter leaves it undecided.

`tests/gpr_gram.cpp` checks these three cases at every pair of consecutive widths from 15 through 24 moduli by changing the scale and the small entries. The test checks both triangles and the exact completion. For an application requiring correct rounding, use the filter and complete the undecided entries even when increasing the modulus count.

### Comparing covariance solves

`integrations/gpridge/rgsafemath_covariance.hpp` supplies the matrix, panel factorization and solve for the training benchmark. The header also works with a host compiler and no device libraries. The functions below belong to `rgsm::covariance`.

- `build_sexpat_invdist_gp` takes image and atom counts, signal variance, length scale, two diagonal noise terms and output references for the matrix, right hand side and mean scaling gain. Supply an optional pointer to a vector of coordinates in image, atom and Cartesian component order, then a callable for the exponential. Changing this function can change the matrix before the first reduction.
- `factor_and_solve(K, y, n, update, &weights)` copies the column-major matrix and factors panels of width 256. The callback `update(m, k, x, c, ld)` subtracts $`XX^\top`$ from the lower triangle of $`C`$. Both arrays have leading dimension `ld`, with $`m`$ rows and $`k`$ columns in $`X`$. Return `false` on failure and check `result.ok` before using the weights. A failed factorization leaves the supplied weights unchanged.

For a distributed update, choose the scales from the complete rows. Partition the columns, sum the integer products across ranks for each modulus, and convert once per entry. Check that every partial sum fits in its signed accumulator. For a panel of width 256 and centered byte residues the absolute sum in each channel is at most $`256\cdot128^2=2^{22}`$. The same bound applies to every reduction tree. This argument requires all ranks to start with identical panels.

The host test constructs a known triangular factor with dyadic entries. It checks both trailing updates, the recovered weights and failure returns.

``` bash
c++ -std=c++17 -O3 -ffp-contract=off tests/gpr_covariance.cpp -o build/cov
build/cov
```

### Enclosing a covariance kernel

Equal coordinates can give different covariance matrices when two libraries round an exponential differently. For example, the calculation on the oxirane path evaluates `-0x1.47cdd54c90f44p-5` for images 12 and 13, counting from one. The two observed exponentials end in `cc24` and `cc25`. Only `0x1.ebeaafc69cc25p-1` rounds the exact exponential to nearest. The difference changes 12,336 entries of the symmetric matrix.

The host header `integrations/gpridge/rgsafemath_kernel_exp.hpp` supplies a checked callable for the matrix builder. For a finite nonpositive binary64 argument it either returns the nearest binary64 exponential with ties to even or leaves the output unchanged and returns `false`. The default covariance calculation keeps the system exponential. Use gradual underflow and compile the covariance calculation without fast math.

For binary input use `rgsm::covariance::enclosed_kernel_exp_bits(input, out)` with two unsigned 64-bit words. Both signs of zero give the encoding of one. A positive subnormal, either infinity and every NaN leave `out` unchanged and return `false`. The wrapper below copies the input and output words. Neither range reduction nor reconstruction needs floating-point arithmetic. This protects the supplied word. It cannot recover low bits lost while constructing the argument.

``` cpp
#include "integrations/gpridge/rgsafemath_kernel_exp.hpp"

double kernel(double x) {
  double y;
  if (!rgsm::covariance::enclosed_kernel_exp(x, y))
    throw std::domain_error("kernel argument or rounding undecided");
  return y;
}
```

For $`x\ge-2^{-54}`$, $`1+x\le\exp(x)\le1`$ suffices. For $`x\le-747`$, $`\exp(x)<2^{-1075}`$. Otherwise halve $`-x`$ until the result $`z`$ is at most $`1/2`$. The value $`2^{112}z`$ is an integer since $`z>2^{-54}`$. On this interval the alternating series for $`\exp(-z)`$ has decreasing terms. The partial sums through degrees 31 and 32 bound it from below and above. Round each magnitude down and up on the same grid and reverse the bounds when subtracting a term. Square the resulting positive interval once per halving, rounding outwards and keeping a separate power of two. Accept only if both endpoints round to the same binary64 word. This check concerns the argument passed to the function. It cannot account for different arguments obtained while forming distances.

``` bash
c++ -std=c++17 -O3 -ffp-contract=off tests/gpr_kernel_exp.cpp -o build/kernel
build/kernel

# Check the input words independently of the floating-point literal tests.
for compiler in g++ clang++; do
    for mode in -ffinite-math-only -ffast-math; do
        "$compiler" -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off \
            "$mode" tests/gpr_input_words.cpp -o build/input-words
        build/input-words
    done
done

# Directed exponential bounds and exact dyadic row norms require MPFR and GMP.
for name in gpr_kernel_reference gram_row_reference; do
    c++ -std=c++17 -O3 -ffp-contract=off "tests/$name.cpp" -lmpfr -lgmp -o "build/$name"
    "build/$name"
done
```

### Certifying the solution and its predictions

Even if every weight rounds correctly, a dot with those rounded weights can change a prediction. For $`3w=1`$ the nearest word to $`5w`$ and the rounded product of 5 with the nearest word to $`w`$ differ by one step.

``` cpp
#include "integrations/gpridge/rgsafemath_solve_certificate.hpp"
#include <cassert>

void solve_example() {
  using Vec = std::vector<double>;
  rgsm::covariance::VerifiedSystem system(1, {3}, {1}, 1);
  const auto solve = [](const Vec &r) { return Vec{r[0] / 3}; };
  const auto result = system.refine({1}, {5}, 4, solve);
  assert(result.certified());
  assert(result.weights[0] == 1.0 / 3.0);
  assert(result.predictions[0] == 5.0 / 3.0);
  assert(result.predictions[0] != 5.0 * result.weights[0]);
}
```

Pass `VerifiedSystem(n, A, T, shift)` a symmetric binary64 matrix and a lower triangular approximation $`T`$ to a Cholesky factor of $`A-2^{\mathrm{shift}}I`$. Both arrays contain $`n^2`$ column-major values. The upper triangle of the witness is ignored. In the example $`T=1`$ and $`A-2I=1`$. The constructor checks the defect by exact accumulation and certifies $`\lambda_{\min}(A)\ge 2^{\mathrm{shift}-1}`$. An inadequate witness raises an exception. The shift is used only for this certificate.

Use `refine(rhs, rows, limit, solve)` for the unshifted system. Concatenate the query rows, each of length $`n`$. The callback receives the right hand side, then rounded residuals. It returns one finite vector of length $`n`$ per call. For example, reuse a factorization of $`A`$. The check retains each correction separately and recomputes the residual of their exact sum. It bounds the error of that sum using the verified eigenvalue bound, then tests the rounding of both endpoints for every component of $`A^{-1}b`$ and each query $`q^\top A^{-1}b`$.

Inspect `certified()` first. When the iteration limit leaves a rounding undecided, `steps` gives the residual bounds, radii and remaining counts. The weight and prediction vectors are empty in that case. These guarantees refer to the supplied matrix, observations and query rows. A different kernel evaluation can change all three.

When only query predictions are needed, `refine_queries(rhs, rows, limit, solve)` uses the same verified eigenvalue lower bound with the adaptive compensated-to-exact residual ledger and $`L_2`$ query norm bounds, returning a `CertifiedQueries` trace with `exact_first` and `escalated_exact` indicators.

### What a matching result establishes

`rgsm::q112::rounded_bits` rounds the recovered integer times the specified power of two, including subnormals. If the input quantization has a nonzero error, this can differ from rounding the original dot product. An enclosure of the input error can settle the question when both endpoints round to the same word. Otherwise use exact products. The guarantee for the integer alone says nothing about the width of an interval returned by a different algorithm.

For the standalone GPU driver, `CrtMethod::Split` uses the prefix calculation. `CrtMethod::Direct` uses full integer weights and shifted subtractions. `CrtMethod::Guarded` uses the same exact weights and a 24-bit quotient estimate, with direct reduction near half-integers. The device table is shared. Finish a batch before changing the number of moduli on that device.

## Complete hardware instruction matrix (beyond MMA)

The matrix drivers use the following instructions. The fraction width describes reconstruction. It is independent of the storage format for a matrix element.

| Kernel / Stage | Hardware instructions used | Bypasses 1:64 FP64? | Implementation |
|----|----|----|----|
| GPU INT8 GEMM | NVIDIA `IMMA` (`cublasGemmStridedBatchedEx`, `8I->32I`); AMD CDNA2 `MFMA` (`hipblasGemmStridedBatchedEx`) | **Yes** for the integer product | `integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu` |
| CPU INT8 / integer GEMM | Intel AMX `_tile_dpbssd`; AMD Zen 5 AVX-512 VNNI `_mm512_dpbusd_epi32` (+128 bias); Rust AVX-512F/AVX2 `vpmuludq` + `vpaddq` (6x21-bit primes) | CPU | `rgsafemath_amx_ozaki2.cc`, `rgsafemath_vnni_ozaki2.cc`, `crates/rgsafemath-core/src/ozaki.rs` |
| Prefix CRT and conversion | 39-bit Barrett reduction, integer multiply and add, shifts, leading-zero count | **Yes** for the integer reconstruction | `q112_recovery.hpp` and `rgsafemath_ozaki2_v2_gpu.cu` |
| Cauchy-Schwarz $`L_2`$ scaling | `uint64` exponent bit-ops + full-rate FP32 `__fmaf_rn` (FP64 fallback only within `5e-4` of pow2 `frexp` boundary or subnormals) | **Yes** (common path) | `integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu` |
| `ReproAcc` reductions (`repro_sum`, `repro_dot`, PCG, MPI/UCX) | 67-limb radix-$`2^{32}`$ `int64` superaccumulator + GPU shared-mem `atomicAdd`; CPU AVX-512F/AVX2 `vpsllvq`, `vpsrlvq`, `vpaddq` | **Yes** for `repro_sum` (0 FP64). Ordinary `repro_dot` pairs use one `two_prod_fma`; subnormal products and binary64 underflow or overflow, including cancellation, use the exact base-2^-2148 fallback, then one rounding. That fallback is not the 552-byte `repro_sum` object | `rgsafemath_ozaki2_gpu.cu`, `crates/rgsafemath-core/src/repro.rs` |
| GPU-resident blocked Cholesky (`gpridge` `1/r` GP) | Trailing SYRK & panel TRSM on INT8 MMA + fused lower-triangle `Q16.112` CRT; 64x64 diagonal panels on explicit `__dadd_rn`, `__ddiv_rn`, `__dsqrt_rn` + `__shfl_down_sync` warp trees | **Yes** on $`O(N^3)`$ bulk (v0.7.0 full-pipeline: Q16.112 `s = 14` 167.360 ms, speedup 2.76 vs cuSOLVER FP64 461.251 ms at `N = 8192`, RTX 5070) | `integrations/gpridge/rgsafemath_gpr_e2e_bench.cu` |
| Special & elementary functions, `sum2` / `dot2`, `siam.rs` | FP64 without contraction (`-ffp-contract=off`): AVX-512F, AVX2+FMA, NEON, Google Highway (SSE2 to AVX-512, NEON, SVE); on CUDA `erfcx`, `erfcx_deriv`, `sum2`, `dot2` (`--fmad=false`, `__dadd_rn`, `__dmul_rn`, `__fma_rn`) | **No** (goal: the same bits on CPU and GPU, not FP32/INT emulation) | `rgsafemath_cuda_ops.cu`, `integrations/highway/rgsafemath_highway.cc`, `crates/rgsafemath-core/src/{special,elem,siam}.rs` |

**Could vector special functions also bypass 1:64 FP64 on L40S?** In principle, yes. Reduced-domain polynomials can use FP32-pair (Dekker float-float) arithmetic. 64-bit fixed-point integer Horner chains also avoid the 1:64 FP64 pipe. The trade-off is precision. FP32-pair yields about 48 mantissa bits. It misses a 53-bit bound of 0.5 ULP or better. Special-function workloads include tunneling rates and GP marginal likelihoods. Exponential integrators share the same profile: memory- or GEMM-dominated. They are also sensitive to derivative smoothness and tail ULP accuracy. `rgsafemath` therefore keeps special functions on non-contracted FP64 today. Integer emulation targets `O(N^3)` matrix algebra and `ReproAcc` reductions.

## Reading the v0.5.1 hardware measurements

These are the v0.5.1 rates for the inputs and methods of that release. The archive includes eight processors and 17 configurations in total. Only four configurations have records on all eight processors. Equal 64-bit digests summarize particular arrays. They cannot establish entrywise equality, accuracy on other inputs, or the performance of the prefix decoders. GPU rates below correspond to matrix order 8192. The AMX and VNNI rows report speedups at order 2048 instead of rates.

| Architecture | Engine / Backend | `s=14` (TFLOP/s, ratio) | `s=10` (TFLOP/s, ratio) | Peak GFLOP/J (ratio) | DD (`s=24`) / FP64-DD |
|----|----|----|----|----|----|
| NVIDIA H100 94 GB (Hopper) | INT8 IMMA (CUDA) | 50.26 (1.37) | 67.26 (1.83) | 210.7 | 1.78 |
| NVIDIA L40S (Ada, 1:64 FP64) | INT8 IMMA (CUDA) | 27.51 (22.0) | 34.61 (27.7) | 141.2 (12.5) | 35.0 |
| NVIDIA A100 40 GB (Ampere) | INT8 IMMA (CUDA) | 20.63 (1.09) | 27.30 (1.44) | 128.9 (1.17) | 2.69 |
| NVIDIA RTX 5070 (Blackwell, 1:64) | INT8 IMMA (CUDA) | 14.65 (30.6) | 19.80 (41.3) | 121.2 (16.9) | 54.2 |
| NVIDIA TITAN RTX (Turing, 1:32) | INT8 IMMA (CUDA) | 8.86 (15.7) | 11.68 (20.7) | 51.0 (13.7) | 44.8 |
| AMD Instinct MI210 (CDNA2) | INT8 MFMA (HIP) | 8.88 sustained (7.64 single-shot) | 10.35 | 53.3 | 1.64 |
| Intel Xeon Emerald Rapids | AMX `TDPBSSD` | 1.59 (`N=2048`, 9.99 TOPS) | 1.73 (`N=2048`, 8.62 TOPS) | – | – |
| AMD Ryzen 9 9950X (Zen 5) | AVX-512 `VPDPBUSD` | 0.89 (`N=2048`, 6.30 TOPS) | 1.41 (`N=2048`, 6.37 TOPS) | – | – |

## v0.7.0 full-pipeline GP Cholesky, Cauchy-Schwarz `s = 12`, and NVRTC

`benchmarks/results/gpridge_e2e_rtx5070.json` logs `N = 1040`, `2048`, `4096`. `benchmarks/results/gpridge_e2e_n8192_rtx5070.json` logs `N = 8192`. Both are DD-verified RTX 5070 (`sm_120`, CUDA 13.4, 14 RHS) full-pipeline runs. Baselines are cuSOLVER FP64 and RIKEN GEMMul8. All 52 method rows return `info` 0 and `mean_err_within_half` true, including `goal_cert_s8` at every size. Certified Cauchy-Schwarz scaling tightened Q16.112 `s = 12` `max_mean_err` to `5.864e-13`, `2.022e-13`, `7.371e-12`, and `1.157e-12`. Against the previous `N = 1040`, `2048`, and `4096` receipt (`2.865e-11`, `1.322e-11`, `6.325e-10`) that is 49x-86x. At `N = 8192`, Q16.112 `s = 14` is 167.360 ms with `max_mean_err` `1.575e-15`, against GEMMul8 `s = 14` fast 189.884 ms (`1.131e-14`) and accurate 197.231 ms (`1.270e-14`), and 2.76 times faster than cuSOLVER FP64 at 461.251 ms. Q16.112 `s = 12` full-pipeline time is 152.045 ms (`max_mean_err` `1.157e-12`). That beats every GEMMul8 setting and cuSOLVER FP64. At `N = 8192`, `goal_cert_crt_pcg` takes 161.415 ms. It beats Q16.112 `s = 14` and every GEMMul8 setting. The fastest GEMMul8 row is `s = 12` fast at 175.232 ms. At `N = 4096` those four full-pipeline times are 38.501 ms (Q16.112 `s = 14`), 71.357 ms (cuSOLVER FP64), 40.739 ms (GEMMul8 `s = 14` fast), and 42.353 ms (goal-certified CRT PCG).

`integrations/gpu_ozaki/rgsafemath_nvrtc_jit.hpp` (`rgsm::nvrtc_jit`) JIT-specializes the Q16.112 panel quantize, the Q16.112 CRT epilogue, and the 67-limb `ReproAcc` row sum. `NvrtcJit` caches PTX in a process map and on disk under `$XDG_CACHE_HOME/rgsafemath/nvrtc_ptx` (or `/tmp/rgsafemath_nvrtc_cache`). `benchmarks/results/gpu_nvrtc_cub_rtx5070.json` logs the RTX 5070 NVRTC runs. Warm quantize is 1.83x-1.89x faster than AOT at `s = 8, 10, 12, 14`. The CRT epilogue is 1.09x-1.16x faster than AOT, with 0 mismatches. Bandit `speedup_vs_default` is 1.87161725, 2.67281104, and 3.49229811 on `(1, 1000000)`, `(256, 4096)`, and `(4096, 256)`. CUB `cub::DeviceReduce::Sum` was tested with `gpu_to_gpu` determinism. Specifically, `cuda::execution::determinism::gpu_to_gpu` fails cancellation. It fails adversarial cancellation at `n = 100000`, `1000000`, and `10000000`. CUB returns `0x0000000000000000` with `cub_max_abs_err` `1e+16`. GPU `ReproAcc` stays at 0 ULP and order-invariant on every input.

`benchmarks/results/autotune_gpu_rtx5070.json` is the RTX 5070 autotune sweep. On `sm_120`, the lossy negative control is rejected. The `ozaki2_crt` GPU kernel (`s = 14`, `128x128x256`) verifies 81 profiles. Its winner is `(BLOCK_M = 32, BLOCK_N = 32, K_CHUNK = 128, CRT_UNROLL = 4)`. That tile runs in `0.724 ms`. The 67-limb GPU `ReproAcc` kernel (`N = 65536`) verifies 24 profiles. Its winner is `(BLOCK_SIZE = 512, ITEMS_PER_THREAD = 4, STAGE_STRATEGY = 0)`. It runs in `0.0487 ms` and matches CPU `repro_sum` bit-for-bit. Both winners are stored in `RTX5070_SM120_PROFILE` in `tuned_profiles.rs`.

## Factor-only Cholesky timing in v0.5.1

For the inverse-distance covariance of order 8192, the RTX 5070 factorization took 146.31 ms at 14 moduli and 131.60 ms at 12. The 464.28 ms reference in that experiment uses the blocked driver with the same diagonal panel kernel and cuBLAS `cublasDtrsm` and `cublasDsyrk` updates. See `run_cholesky_gpu` with `mode_s` zero in `integrations/gpridge/rgsafemath_gpr_cholesky_bench.cu` at v0.5.1. The cuSOLVER comparison above refers to the separate v0.7.0 full-pipeline experiment.

## Kahan and SIAM scalar numerical safety (`siam.rs`)

`rgsafemath_core::siam` adds zero-dependency `no_std` scalar safety kernels. They are exposed through Rust and the C11 ABI alongside matrix reductions. Every defense against classical FP traps is audited against 256-bit GNU MPFR:

| Primitive (Rust / C11) | Adversarial input | Naive `binary64` error | `rgsafemath` verified error |
|----|----|----|----|
| `solve_quadratic_real` | Nearly-equal roots (EFT discriminant) | `2.55e-1` | `7.91e-17` |
| `kahan_triangle_area` | Needle triangle ($`a \approx b + c`$) | `8.27e-8` | `1.25e-21` |
| `angle_rad` / `acute_angle_rad` | Small angle $`\theta = 10^{-10}`$ (vs `acos`) | `1.00` (100% loss) | `3.33e-21` |
| `welford_stats` / `chan_merge` | Large-offset variance ($`10^9 + \delta`$) | `0.0` (true: `1.25`) | `1.25` (exact) |
| `comp_horner` | Clustered root $`(x - 1)^n`$ | `1.00` (100% loss) | `0.0` (exact) |
| `log1mexp` | Near $`-\ln 2`$ crossover | `2.48e-5` | `1.04e-16` |
| `mgs2_reorthogonalize` | Lauchli matrix orthogonality | `1.15e-8` | `5.24e-17` |
