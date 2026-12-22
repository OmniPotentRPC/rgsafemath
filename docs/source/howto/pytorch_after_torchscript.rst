=======================================
Choose a PyTorch path after TorchScript
=======================================


PyTorch 2.16.0 removed the TorchScript frontend.
The release notes for that tag, change 203621, list the names.
``torch.jit.script``, ``trace``, ``load``, ``save``, and ``freeze`` are gone.
The related frontend names in that change are gone too.
Calling one raises ``AttributeError``.
``torch.load`` of a TorchScript archive raises ``RuntimeError``.
A tensor or ``state_dict`` checkpoint still loads.
``ScriptModule`` and ``CompilationUnit`` remain.
``ignore``, ``unused``, ``is_scripting``, and ``is_tracing`` remain.
C++ ``torch::jit::load`` remains.
Those notes name three replacements.
Use ``torch.compile`` to speed a model up inside Python.
Use ``torch.export`` to capture a model and save it.
Use ExecuTorch for mobile and edge devices.
ExecuTorch delegates live outside this repository.

The statements below were checked against the PyTorch 2.16 docs.
They were also checked against tag ``v2.16.0`` where noted.
The compiler stack is the ``torch.compiler`` page.
``fullgraph`` is the ``torch.compile`` page and its programming note.
Export defaults are the ``torch.export`` API reference.
Server packages are the AOTInductor tutorial.
The determinism flag is ``torch.use_deterministic_algorithms``.
Per-sample transforms are the ``torch.func`` page.
ONNX is the ``torch.onnx`` page.
``TORCHINDUCTOR_BATCH_INVARIANT`` is an environment variable.
Tag ``v2.16.0`` reads it in ``torch/_inductor/config.py``.
The runs below used the CPU wheel ``2.16.0+cpu``.
Every run here was on CPU.

Stay in one Python process
--------------------------

Eager mode calls each op directly.
``torch.compile`` captures regions with TorchDynamo.
AOT Autograd then captures the backward.
TorchInductor lowers the graph.
That is the stack on the 2.16 ``torch.compiler`` page.
``fullgraph=False`` is the default.
It may graph-break and keep running Python.
``fullgraph=True`` requires one FX graph.
It raises when a break remains.
The ``torch.compile`` page says that setting turns on two captures.
One is ``capture_scalar_outputs``.
The other is ``capture_dynamic_output_shape_ops``.
The default backend is Inductor.
``backend="aot_eager"`` runs AOT Autograd and then the eager kernels.
This revision compiled ``repro_sum`` and ``repro_dot`` on both backends.
``fullgraph=True`` held, and the bits matched eager.

Capture a graph for another process
-----------------------------------

``torch.export.export`` traces tensor work ahead of time.
In the 2.16 API reference, ``strict`` defaults to ``False``.
``strict=False`` traces through the Python runtime.
It still checks shape safety.
``strict=True`` traces through TorchDynamo.
Static shapes are checked from the example inputs.
A dynamic dimension needs ``torch.export.Dim``.
Pass that symbol through ``dynamic_shapes``.
``run_decompositions()`` lowers to the Core ATen opset.
That is the default when its table is omitted.
An empty decomposition table decomposes nothing.
A custom op stays in the graph unless a decomposition replaces it.
This revision exported every ``rgsafemath`` op at the default ``strict``.
After ``run_decompositions`` the graph still named that op.

Ship a server-side package
--------------------------

AOTInductor takes an exported program.
``torch._inductor.aoti_compile_and_package`` writes one PT2 archive.
The 2.16 tutorial stores that archive as ``model.pt2``.
``aoti_load_package`` loads that archive back into Python.
This revision did that for all ten ops.
Each loaded package matched the eager bits.
The build warned that ``Python.h`` was missing.
The package still loaded.
The tutorial's separate C++ runner was not compiled.
The tutorial compiles for CUDA only when the tensors are CUDA.
That also needs a CUDA build of PyTorch.
This host has the CPU wheel, so the artifact ran on CPU.

The LibTorch stable ABI is a separate optional library.
``scripts/build_stable_torch.py`` writes ``librgsafemath_stable.so``.
``pip install`` skips it and needs no compiler.
Set ``RGSAFEMATH_STABLE_LIB`` to that file before import.
The C++ library then owns the ``rgsafemath::*`` schemas.
The Python functions still apply the dtype policy.
They then call those kernels.
Unset, the Python custom ops stay in charge.
This revision built the CPU library.
Eager, ``torch.func.jvp``, and the ten ``.pt2`` packages matched.
``torch.compile`` with ``fullgraph=True`` matched eager bits.
Inductor and ``aot_eager`` were the backends.
Public ``sum2``, ``erfcx``, and complex ``dot2`` kept a ``grad_fn``.
Those gradients matched the registered formulas.
A float64 ``ZeroTensor`` reduction kept that edge too.
``nvcc`` was absent, so the CUDA launchers were not compiled.
No CUDA kernel was launched.
With that library loaded, non-float64 ``torch.ops`` raise ``RuntimeError``.
bfloat16 ``sum2`` and ``repro_sum`` are the kernels that accept another dtype.
The public functions still return the dtype-policy result.

Replay a CUDA graph
-------------------

``mode="reduce-overhead"`` uses CUDA graphs.
The compile page limits that to CUDA-only graphs that do not mutate inputs.
It also says the overhead reduction is not guaranteed.
``backend="cudagraphs"`` is CUDA graphs with AOT Autograd.
An AOTInductor package can set ``aot_inductor.cudagraphs``.
Pass it inside ``inductor_configs``.
``run_with_lazy_cuda_graphs`` runs a new input layout eagerly.
The first call is not a capture.
The next call captures that layout.
Later calls replay the capture.
Compilation fails when the model cannot be captured.
The tutorial names CPU ops, host syncs, and side streams.
It also names ``torch.cond``, ``while_loop``, and mutated inputs.
Data-dependent shapes and random-number ops fail too.
ROCm is not supported for that capture.
This revision did not capture an ``rgsafemath`` op in a CUDA graph.
``ozaki2_matmul`` is CPU-only, so it is not a CUDA graph.

Transform one sample at a time
------------------------------

``torch.func`` is marked beta in the 2.16 docs.
That page documents ``grad``, ``vmap``, and ``vjp``.
It says those transforms compose.
The 2.16 release notes also mention ``torch.func.jvp``.
PyTorch 2.16 has no Python ``register_jvp``.
These ops install a single-level autograd kernel.
``setup_context`` is present, so ``grad`` and ``jacrev`` accept the raw op.
``jvp`` and ``jacfwd`` linearize the registered backward.
A scalar reduction contracts that backward with ``repro_dot``.
``torch.sum`` would drop a cancelled unit.
``jvp`` of ``repro_sum([1e16, 1, -1e16])`` along itself is 1.
``vmap`` is registered for all ten ops.
The batch dimension is not folded into a reduction.
``jvp(grad(op))`` raises ``RuntimeError``.
The message says the composition is refused.
It does not return a silent zero tangent.
``jvp(jvp(op))`` and ``jacfwd(jacfwd(op))`` are refused the same way.
``jacrev(jacrev(op))``, ``jacrev(grad(op))``, and ``grad(grad(op))`` are refused too.
The op output carries only the inner reverse level.
An outer derivative would hold that output fixed and drop the chain.
For a second derivative, call ``torch.autograd.grad`` with ``create_graph=True``.
``torch.func`` reverse mode is refused on a tensor that autograd records.
An outer ``backward`` would hold the op output fixed the same way.
For a first derivative, detach that input or use ``torch.no_grad()``.
``jvp`` when the input already requires grad keeps the reverse edge.

Write ONNX
----------

``torch.onnx.export`` defaults to ``dynamo=True``.
The 2.16 page records that default as a change in version 2.9.
The dynamo exporter builds an ``ExportedProgram``.
It tries ``torch.export`` with ``strict=False``.
It then tries ``strict=True``.
The traced graph can still contain a user custom op.
ONNX translation happens after that trace.
This revision did not write an ONNX file.
It does not register an ONNX translation for ``rgsafemath::*``.

Ask for deterministic kernels
-----------------------------

``torch.use_deterministic_algorithms(True)`` asks for a deterministic algorithm.
An op with only a nondeterministic algorithm raises.
The 2.16 page defines the guarantee.
The same input, software, and hardware produce the same output.
The page says this flag alone does not make an application reproducible.
Turning the flag on enables Inductor deterministic mode.
That mode skips matmul-padding benchmarks.
It also skips template autotune and reduction autotune.
``TORCHINDUCTOR_DETERMINISTIC=1`` sets ``config.deterministic``.
That assignment is in the ``v2.16.0`` config module.
``TORCHINDUCTOR_BATCH_INVARIANT=1`` sets ``config.batch_invariant``.
That assignment is in the same file.
Its comment says the mode keeps one per-sample kernel across batch sizes.
The same comment says the mode implies deterministic.
The assignment does not set ``config.deterministic``.
This revision measured a fresh process with only that variable set.
``config.deterministic`` stayed false.
``torch.are_deterministic_algorithms_enabled()`` stayed false.
The 2.16 release notes discuss both modes.
Deterministic and ``batch_invariant`` results ignore autotuned block sizes.
``repro_sum`` and ``repro_dot`` stay opaque custom ops.
That autotune does not rewrite their kernels.

Which rgsafemath op matches the job
-----------------------------------

``repro_sum`` rounds one exact sum to nearest even.
``repro_dot`` rounds one exact dot to nearest even.
``repro_sum`` is a bitwise function of the value multiset.
``repro_dot`` is a bitwise function of the paired multiset.
The same index permutation on both vectors keeps the bits.
Chunk reorderings of those pairs keep the bits.
Adding already-rounded chunks is a different operation.
``repro_sum([1e16, 1, -1e16])`` is 1.
The sum of the three one-element results is 0.
``repro_acc_rank_and_topology_invariance`` merges partial superaccumulators.
It checks rank counts 1, 2, 3, 4, 7, 8, 16, and 32.
Each count uses a linear fold and a binary tree.
``repro_nan_payload_is_canonical_and_order_independent`` checks order.
The PyTorch tests reverse inputs and reorder chunks.
They compare eager bits with thread counts 1, 2, and 4.
``torch.set_num_threads`` is the intra-op pool.
These ops do not reduce through that pool.
The same tests compare ``torch.compile(fullgraph=True)``.
The backends are Inductor and ``aot_eager``.
They compare ``torch.export`` at the default ``strict``.
They compare ``run_decompositions``.
They compare ``use_deterministic_algorithms(True)``.
A fresh process with ``TORCHINDUCTOR_BATCH_INVARIANT=1`` matches eager bits.
A quiet NaN payload canonicalizes to ``0x7ff8000000000000``.
Two ``-0.0`` values stay ``-0.0``.
An empty sum and an empty dot are ``+0``.
No CUDA device was present here.
Device parity was not remeasured.
Dtype rules are on the ``explanation/dtype_policy`` page.

``ozaki2_matmul`` is Scheme II, not that exact product.
The row ``[1e16, 1, -1e16]`` times a column of ones is exactly 1.
The matmul returns 0.
The row scale is ``2^54``, so the quantum is 2.
The unit is the tie 0.5.
Ties-to-even rounds that tie to 0.
``ozaki2_gemm`` with ``certified=True`` returns an absolute bound.
The bound is ``0x1.800000000000bp+3``.
That value is about 12.00000000000002.
The error 1 lies inside it.
Ozaki, Uchino, and Imamura, arXiv:2504.08009, is Scheme II.
Algorithm 1 converts scaled entries to integers.
The listed steps truncate.
The caption also names round-to-nearest-even.
This kernel uses ties-to-even.
The note after Figure 3 says accuracy depends on the scaling.
It also depends on how widely the magnitudes spread.
Uchino, Ozaki, and Imamura, arXiv:2602.02549, bound that wide range.
Theorem 2 assumes each modulus is at most 256.
This kernel keeps 53-bit integers and six 21-bit primes.
Theorem 2 is not this certificate.
The tests lock the bound implemented in ``ozaki2_dot``.
Use ``repro_dot`` when the correctly rounded dot is required.
Use ``gemm_exact_residual`` when the correctly rounded residual is required.
