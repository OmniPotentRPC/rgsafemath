"""Per-level autograd kernel for rgsafemath custom ops.

PyTorch 2.16's generated autograd.Function saves context inside forward and
does not define setup_context, so torch.func.grad and jacrev reject it.
The same release has no torch.library.register_jvp, and a tangent that reaches
the composite kernel is dropped. torch.func.jvp then reports a zero tangent.

This module replaces make_autograd_impl while the custom ops register.
functorch runs the autograd kernel once per active transform. Each run records
the op at that transform's level only, then redispatches to the next one. The
forward-mode rule is the transpose of the registered backward, written with
operations the outer levels record, so the transforms nest in any order.
"""

from __future__ import annotations

import contextlib
import sys

if sys.platform == "emscripten":
    from rgsafemath.wasm_torch import install as _install_torch_shim

    _install_torch_shim()

import torch
import torch.autograd.forward_ad as _fwAD
from torch._functorch.eager_transforms import enable_inplace_requires_grad
from torch._functorch.pyfunctorch import temporarily_pop_interpreter_stack
from torch._functorch.utils import enable_single_level_autograd_function

_ORIGINAL_MAKE_AUTOGRAD_IMPL = torch._library.autograd.make_autograd_impl

_BILINEAR_OPS = frozenset({"sum2", "repro_sum", "dot2", "repro_dot"})
_EXACT_ROW_OPS = frozenset({"repro_dot_rows", "dot2_dim"})


class _JvpContext:
    saved_tensors: tuple = ()

    def save_for_backward(self, *tensors: torch.Tensor) -> None:
        self.saved_tensors = tuple(tensors)


def _split_dual(tensor):
    """The primal and the tangent of ``tensor`` at the current level.

    ``forward_ad.unpack_dual`` reads a Python counter. A graph that Dynamo
    captured enters the dual level in C++ and leaves that counter alone, so
    the counter would hide the tangent. PyTorch has one dual level, and it is 0.
    A tensor without strides cannot be dual, and its primal view raises.
    The first look hides the primal view from dispatch modes, so an op count
    of a plain call holds the op alone.
    """
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
        return tensor, None
    with torch._C._DisableTorchDispatch():
        plain = torch._VF._unpack_dual(tensor, level=0)[1] is None
    return (tensor, None) if plain else torch._VF._unpack_dual(tensor, level=0)


@contextlib.contextmanager
def _outer_levels_record():
    """Let the transforms below this one record the op.

    ``Function.apply`` runs ``forward`` with both derivative modes off. An
    outer ``grad`` or ``jvp`` reads those modes, so its chain through the op
    would be dropped. functorch turns grad mode off again by itself where the
    caller of the transform had it off.
    """
    if not torch._C._are_functorch_transforms_active():
        yield
        return
    with torch.enable_grad(), _fwAD._set_fwd_grad_enabled(True):
        yield


_CALLER_EXCLUDES = torch._C._dispatch_tls_local_exclude_set()


@contextlib.contextmanager
def function_dispatch():
    """Let an ``autograd.Function`` run inside a dispatcher kernel or a vmap rule.

    functorch runs a Function through a higher-order op that enters at the top
    of the dispatcher. A kernel of a registered op runs lower down, with the
    entry key excluded, so the call would find no kernel. This block puts the
    entry keys back. The operands of a vmap rule are already unwrapped, so
    there the call goes to the next transform.
    """
    keys = torch._C.DispatchKey
    include = torch._C._dispatch_tls_local_include_set()
    exclude = torch._C._dispatch_tls_local_exclude_set()
    interpreter = torch._C._functorch.peek_interpreter_stack()
    if interpreter is None or not exclude.has(keys.FuncTorchDynamicLayerFrontMode):
        yield
        return
    restored = _CALLER_EXCLUDES
    for key in (keys.Python, keys.PythonDispatcher):
        if exclude.has(key):
            restored = restored.add(key)
    for key in (keys.FuncTorchDynamicLayerBackMode, keys.FuncTorchVmapMode):
        include = include.remove(key)
    transforms = torch._C._functorch.TransformType
    records_here = interpreter.key() in (transforms.Grad, transforms.Jvp)
    lower = contextlib.nullcontext if records_here else temporarily_pop_interpreter_stack
    with torch._C._ForceDispatchKeyGuard(include, restored), lower():
        yield


def _on_real_parts(op, *tensors: torch.Tensor) -> torch.Tensor:
    """Apply a real sum or dot to complex operands.

    The stable CPU kernels are real. A complex sum is one real sum per part.
    A complex dot is bilinear, so each part is one real dot of twice the
    length, and the product is not conjugated.
    """
    parts = []
    for tensor in tensors:
        plain = torch.resolve_neg(torch.resolve_conj(tensor))
        flat = plain.reshape(plain.numel()).to(dtype=torch.complex128)
        parts.append((flat.real.contiguous(), flat.imag.contiguous()))
    if len(parts) == 1:
        ((real, imag),) = parts
        return torch.complex(op(real), op(imag))
    (xr, xi), (yr, yi) = parts
    paired = torch.cat((xr, xi))
    return torch.complex(op(paired, torch.cat((yr, -yi))), op(paired, torch.cat((yi, yr))))


def _exact_inner(vjp: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
    """Exact contraction of a vector-Jacobian row with a tangent.

    ``(vjp * tangent).sum()`` uses torch's sum and drops a cancelled unit.
    ``repro_sum([1e16, 1, -1e16])`` must have directional derivative 1.
    The complex ops are bilinear, so a unit cotangent pulls back to
    ``conj(J)`` and the row is conjugated before the contraction.
    """
    wide = torch.complex128 if vjp.is_complex() or tangent.is_complex() else torch.float64
    # reshape(-1) is ambiguous for the zero rows an empty vmap leaves.
    left = vjp.conj().reshape(vjp.numel()).to(dtype=wide)
    right = tangent.reshape(tangent.numel()).to(dtype=wide)
    op = torch.ops.rgsafemath.repro_dot
    return _on_real_parts(op, left, right) if wide.is_complex else op(left, right)


def _jvp_from_backward(backward, ctx, output: torch.Tensor, tangents: tuple) -> torch.Tensor:
    """Directional derivative of a reverse-mode formula: d<y, v>/d(grad) at v = tangents."""

    def rows(grad_out: torch.Tensor) -> list:
        vjps = backward(ctx, grad_out)
        if not isinstance(vjps, tuple):
            vjps = (vjps,)
        return [
            (vjp, tangent)
            for vjp, tangent in zip(vjps, tangents, strict=False)
            if vjp is not None and tangent is not None
        ]

    if output.ndim == 0:
        # A scalar output's jvp is one contraction. Differentiating a torch
        # sum of the vjp loses the same cancelled terms the forward avoids.
        terms = [_exact_inner(vjp, tangent) for vjp, tangent in rows(torch.ones_like(output))]
        if not terms:
            return torch.zeros_like(output)
        return sum(terms[1:], terms[0]).to(dtype=output.dtype)

    # The backward is linear in its cotangent, so its own vjp is the jvp.
    # The probe requires grad at this level only. functorch reserves
    # requires_grad_ for its transforms and has to be asked for it.
    keep_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        with enable_inplace_requires_grad(True):
            probe = torch.zeros_like(output).requires_grad_(True)
        paired = rows(probe)
        if not paired:
            return torch.zeros_like(output)
        vjps = [vjp for vjp, _tangent in paired]
        weights = [tangent.to(dtype=vjp.dtype) for vjp, tangent in paired]
    (directional,) = torch.autograd.grad(vjps, probe, weights, create_graph=keep_graph)
    return directional


def _repro_rows_along(left: torch.Tensor, right: torch.Tensor, dim: int) -> torch.Tensor:
    """``repro_dot`` of every row along ``dim``. One batched rows call.

    ``movedim`` leaves a functorch wrapper in place. The rows op goes through
    the dispatcher, so an outer forward mode differentiates this tangent.
    ``movedim``, ``unsqueeze``, and ``flatten`` of a conj or neg dual abort, so
    those bits are resolved first. A repeated row is resolved once and keeps
    leading stride 0. A plain tensor stays on its view.
    """
    from rgsafemath.torch_ops import _repro_rows_call, _resolved_view

    axis = dim if isinstance(dim, int) else int(dim)
    if axis < 0:
        axis += left.dim()
    moved_left = _resolved_view(left).movedim(axis, -1)
    moved_right = _resolved_view(right).movedim(axis, -1)
    if moved_left.dim() == 1:
        reduced = _repro_rows_call(moved_left.unsqueeze(0), moved_right.unsqueeze(0))
        return reduced.reshape(())
    reduced = _repro_rows_call(moved_left.flatten(0, -2), moved_right.flatten(0, -2))
    return reduced.reshape(moved_left.shape[:-1])


def _exact_row_tangent(op, primals, tangents) -> torch.Tensor:
    """Bilinear row tangent, not a torch sum of the backward.

    ``torch.autograd.grad`` contracts a non-scalar output with torch's sum, one
    ulp off the scalar ``dot2`` and ``repro_dot``. ``repro_dot_rows`` is its own
    product. ``dot2_dim`` is not: another ``dot2_dim`` flushes a subnormal
    product and turns an overflow cancellation into NaN, while the scalar
    ``dot2`` tangent is ``repro_dot``. Nested complex ``vmap(dot2)``
    differentiates the packed ``dot2_dim`` halves, so that tangent has to be
    the rows kernel too. The call stays under the active forward mode.
    """
    if op._opname == "repro_dot_rows":
        from rgsafemath.torch_ops import _repro_dot_rows_tangent

        return _repro_dot_rows_tangent(primals[0], primals[1], tangents[0], tangents[1])

    dim = primals[2]
    terms = []
    if tangents[0] is not None:
        terms.append(_repro_rows_along(tangents[0], primals[1], dim))
    if tangents[1] is not None:
        terms.append(_repro_rows_along(primals[0], tangents[1], dim))
    if not terms:
        raise RuntimeError("rgsafemath::dot2_dim forward tangent has no direction")
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


# Each enclosing forward mode re-enters once. The innermost call has no
# tangent and returns the value. The cap stops a dual that never unpacks.
_EXACT_ROW_DEPTH = 0
_EXACT_ROW_LIMIT = 8


def _make_autograd_impl(op, info):
    """Autograd kernel with a functorch setup_context and a forward-mode rule."""
    schema = op._schema
    has_tensorlist = any(
        torch._library.utils.is_tensorlist_like_type(arg.type)
        for arg in (*schema.arguments, *schema.returns)
    )
    if has_tensorlist:
        return _ORIGINAL_MAKE_AUTOGRAD_IMPL(op, info)

    class _Metadata:
        def __init__(self, keyset, keyword_only_args):
            self.keyset = keyset
            self.keyword_only_args = keyword_only_args

    def forward(*args):
        metadata = args[-1]
        operands = args[:-1]
        with _outer_levels_record(), torch._C._AutoDispatchBelowAutograd():
            return op.redispatch(
                metadata.keyset & torch._C._after_autograd_keyset,
                *operands,
                **metadata.keyword_only_args,
            )

    def setup_context(ctx, inputs, output) -> None:
        operands = inputs[:-1]
        setup = info._setup_context_fn
        if setup is not None:
            setup(ctx=ctx, inputs=operands, output=output)

    def backward(ctx, *grads):
        result = info._backward_fn(ctx, *grads)
        if isinstance(result, tuple):
            return (*result, None)
        return result, None

    generated = type(
        f"RgsafemathBackward_{op._opname}",
        (torch.autograd.function._SingleLevelFunction,),
        {
            "forward": staticmethod(forward),
            "setup_context": staticmethod(setup_context),
            "backward": staticmethod(backward),
        },
    )

    def at_this_level(keyset, args, kwargs):
        if torch._C.is_grad_enabled() and torch._C._any_requires_grad(*args):
            with enable_single_level_autograd_function():
                return generated.apply(*args, _Metadata(keyset, kwargs))
        with torch._C._AutoDispatchBelowAutograd():
            return op.redispatch(keyset & torch._C._after_autograd_keyset, *args, **kwargs)

    def autograd_impl(keyset, *args, **kwargs):
        duals = [_split_dual(arg) for arg in args]
        tangents = tuple(tangent for _primal, tangent in duals)
        if all(tangent is None for tangent in tangents):
            return at_this_level(keyset, args, kwargs)
        primals = tuple(primal for primal, _tangent in duals)
        if op._opname in _BILINEAR_OPS and primals[0].is_complex():
            output = _on_real_parts(op, *primals)
        else:
            output = at_this_level(keyset, primals, kwargs)
        ctx = _JvpContext()
        if info._setup_context_fn is not None:
            info._setup_context_fn(ctx=ctx, inputs=primals, output=output)
        global _EXACT_ROW_DEPTH
        if op._opname in _EXACT_ROW_OPS and _EXACT_ROW_DEPTH < _EXACT_ROW_LIMIT:
            _EXACT_ROW_DEPTH += 1
            try:
                tangent = _exact_row_tangent(op, primals, tangents)
            finally:
                _EXACT_ROW_DEPTH -= 1
        else:
            tangent = _jvp_from_backward(info._backward_fn, ctx, output, tangents)
        return torch._VF._make_dual(output, tangent, level=0)

    return autograd_impl


def install() -> None:
    """Route custom-op autograd registration through the single-level kernel."""
    torch._library.autograd.make_autograd_impl = _make_autograd_impl


def restore() -> None:
    """Put PyTorch's generated autograd factory back for later libraries."""
    torch._library.autograd.make_autograd_impl = _ORIGINAL_MAKE_AUTOGRAD_IMPL
