Dtype and tensor-kind policy
============================


``rgsafemath.torch_ops.DTYPE_POLICY`` records the rule for each op.
Every finite float16, bfloat16, and float32 value is exact in float64.
The kernels compute in float64.
What comes back depends on the op.

Wide results stay float64
-------------------------


``sum2``, ``repro_sum``, ``dot2``, and ``repro_dot`` return float64.
``log_sum_exp`` returns float64.
``ozaki2_matmul`` and ``gemm_exact_residual`` return float64.
A float16 or bfloat16 input is not cast back.
``1000 * float16(65504)`` is ``65504000`` in float64.
The same value is infinite in float16.
Casting the sum back would hide the certified total.

Special functions round once
----------------------------


``erfcx``, ``erfcx_deriv``, and ``lambert_w0`` compute in float64.
They then round once to the input dtype.
``erfcx(-3.25)`` is finite in float64 and infinite in float16.
The float16 result is that one rounding.

``erfcx_deriv(x, erfcx(x))`` on float16 can cancel.
Below 10 the forward is ``2*x*y - 2/sqrt(pi)``.
The composed float16 derivative can differ from another rounding.
That other rounding is the true float64 derivative in float16.
The kernel against the ``y`` it received is still one rounding.
Those two float16 values match.
The true float64 derivative, rounded to float16, can differ.

Complex values are bilinear
---------------------------


``sum2``, ``repro_sum``, ``dot2``, and ``repro_dot`` accept complex.
Each half uses the real kernel.
The product does not conjugate an operand.
The result stays complex128.
The backward is ``grad * conj(other)``.
``erfcx``, ``erfcx_deriv``, ``lambert_w0``, and ``log_sum_exp`` reject complex.
Both matrix products reject complex.
The error is ``TypeError``.

CUDA kernels and CPU-only ops
-----------------------------


``sum2``, ``repro_sum``, ``dot2``, and ``repro_dot`` have CUDA kernels.
``erfcx`` and ``erfcx_deriv`` have CUDA kernels too.
A non-float64 CUDA tensor on those six raises ``TypeError``.
That happens before library lookup.
The message says the CUDA kernel requires float64.
``lambert_w0`` and ``log_sum_exp`` are CPU-only.
``ozaki2_matmul`` and ``gemm_exact_residual`` are CPU-only too.
Any CUDA tensor on those four raises ``DeviceContractError``.
That error is raised before the dtype check, including for float64.
``DTYPE_POLICY`` records ``float64_only`` or ``cpu_only`` for that split.
There is no host copy on either path.
This revision checked both paths with a fake CUDA tensor.
CUDA kernels have only been checked this way, on CPU.

Integers, bools, and mixed dtypes
---------------------------------


Integers, bools, and float8 dtypes raise ``TypeError``.
The message names the dtype the op does not accept.
Two operands of different dtypes raise ``TypeError``.
The message says the op requires matching dtypes.

Stored sparse coefficients
--------------------------


``sum2`` and ``repro_sum`` add the stored coefficients.
An uncoalesced COO tensor keeps duplicate values.
``coalesce`` adds those duplicates with PyTorch's sum.
Float64 ``[1e16, 1, -1e16, 2]`` coalesces to 0.
The certified sum of the stored coefficients is 3.
Other ops reject a sparse layout.
They do not densify it.

Replicated batches and rejected nests
-------------------------------------


A DTensor reduction, dot, ``log_sum_exp``, or GEMM is replicated.
Every rank holds the full certified value.
Elementwise ops may stay sharded.
A two-rank gloo process checked that placement.
A nested tensor raises ``TypeError``.
The message says the layout is jagged and the op will not flatten it.
A ``__torch_dispatch__`` subclass that unwraps is unwrapped.
One that reaches the kernel still wrapped raises ``TypeError``.

Zeros, meta, and view bits
--------------------------


A ``ZeroTensor`` reduction returns 0 and does not read the null pointer.
``log_sum_exp`` of structural zeros matches dense zeros.
Dots and elementwise ops materialize dense zeros.
``0 * NaN`` is NaN, and ``erfcx(0)`` is 1.
Meta and fake tensors use the abstract kernels.
Conjugate and negative-bit views are resolved before DLPack.
