"""Single-level autograd kernel for rgsafemath custom ops.

PyTorch 2.16's generated autograd.Function saves context inside forward and
does not define setup_context, so torch.func.grad and jacrev reject it.
The same release has no torch.library.register_jvp, and a tangent that reaches
the composite kernel is dropped. torch.func.jvp then reports a zero tangent.

This module replaces make_autograd_impl while the ten custom ops register.
The replacement subclasses _SingleLevelFunction, splits setup_context, and
linearizes the registered backward for forward mode.
"""

from __future__ import annotations

import sys

if sys.platform == "emscripten":
    from rgsafemath.wasm_torch import install as _install_torch_shim

    _install_torch_shim()

import torch
import torch.autograd.forward_ad as _fwAD
from torch._functorch.utils import enable_single_level_autograd_function

_ORIGINAL_MAKE_AUTOGRAD_IMPL = torch._library.autograd.make_autograd_impl


class _JvpContext:
    saved_tensors: tuple = ()

    def save_for_backward(self, *tensors: torch.Tensor) -> None:
        self.saved_tensors = tuple(tensors)


def _unwrap_functorch(tensor: torch.Tensor) -> torch.Tensor:
    current = tensor
    while torch._C._functorch.is_functorch_wrapped_tensor(current):
        current = torch._C._functorch.get_unwrapped(current)
    return current


def _physical_bdims(batches, ndim: int):
    """Rewrite unwrap-time bdims as indexes into the fully peeled tensor.

    A wrapper's ``bdim`` indexes the next tensor's public shape. That shape
    hides every inner batch dim, so the same integer is not a physical index
    once more than one vmap is active.
    """
    physical = {}
    hidden: set[int] = set()
    for level, bdim in reversed(batches):
        if bdim is None or bdim < 0:
            physical[level] = bdim
            continue
        visible = [dim for dim in range(ndim) if dim not in hidden]
        phys = visible[bdim] if bdim < len(visible) else bdim
        physical[level] = phys
        if isinstance(phys, int) and phys >= 0:
            hidden.add(phys)
    return [(level, physical[level]) for level, _bdim in batches]


def _peel_functorch(tensor: torch.Tensor):
    """Return the plain value and the vmap batch dims hidden by functorch wrappers.

    Batch entries are outer-to-inner ``(level, physical_bdim)`` pairs.
    ``physical_bdim`` indexes the fully peeled value.
    """
    ft = torch._C._functorch
    batches = []
    current = tensor
    while ft.is_functorch_wrapped_tensor(current):
        if ft.is_batchedtensor(current):
            level = ft.maybe_get_level(current)
            unwrapped, bdim = ft._unwrap_batched(current, level)
            if bdim is None:
                bdim = ft.maybe_get_bdim(current)
            batches.append((level, bdim))
            current = unwrapped
        else:
            current = ft.get_unwrapped(current)
    if not isinstance(current, torch.Tensor):
        return current, batches
    return current, _physical_bdims(batches, current.ndim)


def _leaf_requires_grad(tensor: torch.Tensor) -> bool:
    return bool(_unwrap_functorch(tensor).requires_grad)


def _select_batch(tensor: torch.Tensor, batches, level: int, index: int):
    chosen = None
    for batch_level, bdim in batches:
        if batch_level == level:
            chosen = bdim
            break
    if chosen is None or chosen < 0:
        kept = [(batch_level, bdim) for batch_level, bdim in batches if batch_level != level]
        return tensor, kept
    sliced = tensor.select(chosen, index)
    kept = []
    for batch_level, bdim in batches:
        if batch_level == level:
            continue
        if bdim is not None and bdim > chosen:
            bdim -= 1
        kept.append((batch_level, bdim))
    return sliced, kept


def _outer_batch_level(batch_lists) -> int | None:
    for batches in batch_lists:
        for level, bdim in batches:
            if bdim is not None and bdim >= 0:
                return level
    return None


def _batch_length(tensors, batch_lists, level: int) -> int | None:
    for tensor, batches in zip(tensors, batch_lists, strict=True):
        if not isinstance(tensor, torch.Tensor):
            continue
        for batch_level, bdim in batches:
            if batch_level == level and bdim is not None and bdim >= 0:
                return tensor.shape[bdim]
    return None


def _widen_empty_dim(tensor, batches, level: int):
    """Replace one empty batch axis with a single zero row.

    ``torch.stack`` cannot build a size-0 leading axis from an empty list.
    The zero row is discarded after it has supplied the output shape.
    """
    if not isinstance(tensor, torch.Tensor):
        return tensor
    for batch_level, bdim in batches:
        if batch_level == level and isinstance(bdim, int) and bdim >= 0 and tensor.shape[bdim] == 0:
            shape = list(tensor.shape)
            shape[bdim] = 1
            return tensor.new_zeros(shape)
    return tensor


def _directional_over_batches(one, primals, p_batches, tangents, t_batches):
    """Apply ``one`` per vmap row. Returns ``(output, tangent, levels)``.

    ``levels`` is outer-to-inner. Each level was stacked at dimension 0, so
    the physical result is ``(outer, ..., inner, *logical_shape)``.
    """
    level = _outer_batch_level((*p_batches, *t_batches))
    if level is None:
        output, directional = one(primals, tangents)
        return output, directional, []
    length = _batch_length(primals, p_batches, level)
    if length is None:
        length = _batch_length(tangents, t_batches, level)
    if length is None:
        output, directional = one(primals, tangents)
        return output, directional, []
    if length == 0:
        wide_primals = [
            _widen_empty_dim(primal, batches, level)
            for primal, batches in zip(primals, p_batches, strict=True)
        ]
        wide_tangents = [
            _widen_empty_dim(tangent, batches, level)
            for tangent, batches in zip(tangents, t_batches, strict=True)
        ]
        output, directional, levels = _directional_over_batches(
            one, wide_primals, p_batches, wide_tangents, t_batches
        )
        return output.narrow(0, 0, 0), directional.narrow(0, 0, 0), levels
    outputs = []
    directionals = []
    inner_levels: list[int] = []
    for index in range(length):
        sliced_primals = []
        sliced_p_batches = []
        for primal, batches in zip(primals, p_batches, strict=True):
            if isinstance(primal, torch.Tensor):
                sliced, kept = _select_batch(primal, batches, level, index)
                sliced_primals.append(sliced)
                sliced_p_batches.append(kept)
            else:
                sliced_primals.append(primal)
                sliced_p_batches.append(batches)
        sliced_tangents = []
        sliced_t_batches = []
        for tangent, batches in zip(tangents, t_batches, strict=True):
            if isinstance(tangent, torch.Tensor):
                sliced, kept = _select_batch(tangent, batches, level, index)
                sliced_tangents.append(sliced)
                sliced_t_batches.append(kept)
            else:
                sliced_tangents.append(tangent)
                sliced_t_batches.append(batches)
        output, directional, inner_levels = _directional_over_batches(
            one,
            sliced_primals,
            sliced_p_batches,
            sliced_tangents,
            sliced_t_batches,
        )
        outputs.append(output)
        directionals.append(directional)
    return torch.stack(outputs, 0), torch.stack(directionals, 0), [level, *inner_levels]


def _rebatch(tensor: torch.Tensor, levels) -> torch.Tensor:
    """Hide leading batch dims.

    ``levels[i]`` is the level of leading dimension ``i`` (outer peel first).
    ``_add_batch_dim`` requires each new level to be greater than the wrapper
    already on the tensor, so the lowest level is applied first. Its bdim is
    that leading dimension's index among the dims that are still visible.
    """
    wrapped = tensor
    hidden: list[int] = []
    for level in sorted(levels):
        index = levels.index(level)
        bdim = index - sum(1 for earlier in hidden if earlier < index)
        wrapped = torch._C._functorch._add_batch_dim(wrapped, bdim, level)
        hidden.append(index)
    return wrapped


def _interpreter_keys() -> list:
    stack = torch._C._functorch.get_interpreter_stack()
    if not stack:
        return []
    return [frame.key() for frame in stack]


def _jvp_over_grad_active() -> bool:
    """True when this op is the forward inside ``jvp(grad(op))``."""
    kind = torch._C._functorch.TransformType
    keys = set(_interpreter_keys())
    return kind.Jvp in keys and kind.Grad in keys


def _nested_jvp_active() -> bool:
    """True when this op runs inside ``jvp`` of a function that itself calls ``jvp``."""
    kind = torch._C._functorch.TransformType
    return _interpreter_keys().count(kind.Jvp) >= 2


def _nested_grad_active() -> bool:
    """True when this op runs inside two reverse transforms, as in ``jacrev(jacrev(op))``."""
    kind = torch._C._functorch.TransformType
    return _interpreter_keys().count(kind.Grad) >= 2


def _reverse_under_plain_autograd(args) -> bool:
    """True when ``torch.func`` reverse mode runs on a tensor plain autograd records.

    An outer ``backward`` or ``torch.autograd.grad`` would then hold this op's
    output fixed, as in ``torch.autograd.grad(grad(op)(x).sum(), x)``.
    """
    ft = torch._C._functorch
    stack = ft.get_interpreter_stack() or []
    grads = [frame for frame in stack if frame.key() == ft.TransformType.Grad]
    if not grads or not ft.CGradInterpreterPtr(grads[0]).prevGradMode():
        return False
    return any(isinstance(arg, torch.Tensor) and _leaf_requires_grad(arg) for arg in args)


def _suspend_functorch(fn):
    """Run fn outside functorch so autograd.grad is legal, then restore layers."""
    saved = []
    while torch._C._are_functorch_transforms_active():
        saved.append(torch._C._functorch.pop_dynamic_layer_stack())
    try:
        return fn()
    finally:
        for layer in reversed(saved):
            torch._C._functorch.push_dynamic_layer_stack(layer)


def _with_view_bits(fn):
    """Run fn with conjugate and negative view bits honored.

    The functorch layer that reached this kernel leaves ``Conjugate`` and
    ``Negative`` in the excluded dispatch keys. A registered backward's
    ``grad * other.conj()`` would then ignore the conjugate.
    """
    exclude = torch._C._dispatch_tls_local_exclude_set()
    for key in (torch._C.DispatchKey.Conjugate, torch._C.DispatchKey.Negative):
        exclude = exclude.remove(key)
    include = torch._C._dispatch_tls_local_include_set()
    with torch._C._ForceDispatchKeyGuard(include, exclude):
        return fn()


def _exact_inner(vjp: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
    """Exact contraction of a vector-Jacobian row with a tangent.

    ``(vjp * tangent).sum()`` uses torch's sum and drops a cancelled unit.
    ``repro_sum([1e16, 1, -1e16])`` must have directional derivative 1.
    The complex ops are bilinear, so a unit cotangent pulls back to
    ``conj(J)`` and the row is conjugated before the contraction.
    """
    wide = torch.complex128 if vjp.is_complex() or tangent.is_complex() else torch.float64
    left = vjp.detach().conj().reshape(-1).to(dtype=wide)
    right = tangent.detach().reshape(-1).to(dtype=wide)
    return torch.ops.rgsafemath.repro_dot(left, right)


def _jvp_from_backward(backward, ctx, output: torch.Tensor, tangents: tuple) -> torch.Tensor:
    """Directional derivative of a reverse-mode formula: d<y, v>/d(grad) at v = tangents."""

    def run() -> torch.Tensor:
        if output.ndim == 0:
            # A scalar output's jvp is one contraction. Differentiating a torch
            # sum of the vjp loses the same cancelled terms the forward avoids.
            with torch.no_grad():
                vjps = backward(ctx, torch.ones_like(output))
            if not isinstance(vjps, tuple):
                vjps = (vjps,)
            acc = None
            for vjp, tangent in zip(vjps, tangents, strict=False):
                if vjp is None or tangent is None:
                    continue
                term = _exact_inner(vjp, tangent)
                acc = term if acc is None else acc + term
            if acc is None:
                return torch.zeros_like(output)
            return acc.to(dtype=output.dtype)
        grad_out = torch.zeros_like(output).requires_grad_(True)
        with torch.enable_grad():
            vjps = backward(ctx, grad_out)
            if not isinstance(vjps, tuple):
                vjps = (vjps,)
            acc = None
            for vjp, tangent in zip(vjps, tangents, strict=False):
                if vjp is None or tangent is None:
                    continue
                term = (vjp * tangent).sum()
                acc = term if acc is None else acc + term
            if acc is None:
                return torch.zeros_like(output)
            (directional,) = torch.autograd.grad(acc, grad_out)
        return directional

    return _suspend_functorch(lambda: _with_view_bits(run))


def _make_autograd_impl(op, info):
    """Autograd kernel with a functorch setup_context and a forward-mode jvp."""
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
        with torch._C._AutoDispatchBelowAutograd():
            return op.redispatch(
                metadata.keyset & torch._C._after_autograd_keyset,
                *operands,
                **metadata.keyword_only_args,
            )

    def setup_context(ctx, inputs, output) -> None:
        metadata = inputs[-1]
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
    held_value: dict[str, torch.Tensor] = {}

    def connect_forward(*_args):
        # The numeric value was already computed. Redispatching the op here
        # with the functorch stack popped asserts the stack is non-empty.
        return held_value["value"]

    def connect_setup(ctx, inputs, output) -> None:
        setup = info._setup_context_fn
        if setup is not None:
            setup(ctx=ctx, inputs=inputs, output=output)

    def connect_backward(ctx, *grads):
        return info._backward_fn(ctx, *grads)

    connector = type(
        f"RgsafemathJvpConnect_{op._opname}",
        (torch.autograd.function._SingleLevelFunction,),
        {
            "forward": staticmethod(connect_forward),
            "setup_context": staticmethod(connect_setup),
            "backward": staticmethod(connect_backward),
        },
    )

    def connect_value(operands, value: torch.Tensor) -> torch.Tensor:
        held_value["value"] = value
        with enable_single_level_autograd_function():
            return connector.apply(*operands)

    def autograd_impl(keyset, *args, **kwargs):
        if _jvp_over_grad_active():
            raise RuntimeError(
                f"rgsafemath::{op._opname} refuses jvp(grad(op)). "
                "The reverse-mode formula is not differentiated in forward mode, "
                "so the gradient tangent would be a silent zero."
            )
        if _nested_jvp_active():
            raise RuntimeError(
                f"rgsafemath::{op._opname} refuses jvp(jvp(op)). "
                "The tangent is detached from forward mode, so a second jvp "
                "would be a silent zero."
            )
        if _nested_grad_active():
            raise RuntimeError(
                f"rgsafemath::{op._opname} refuses grad(grad(op)). "
                "The output carries only the inner reverse level, so the outer "
                "derivative would silently drop the chain through it. "
                "Use torch.autograd.grad with create_graph=True instead."
            )
        if _reverse_under_plain_autograd(args):
            raise RuntimeError(
                f"rgsafemath::{op._opname} refuses torch.func reverse mode on a tensor "
                "that plain autograd also records. An outer backward would silently "
                "drop the chain through this op. Detach the input, run the transform "
                "under torch.no_grad(), or use torch.autograd.grad with create_graph=True."
            )
        primals = []
        tangents = []
        saw_tangent = False
        for arg in args:
            if isinstance(arg, torch.Tensor):
                unpacked = _fwAD.unpack_dual(arg)
                primals.append(unpacked.primal)
                tangents.append(unpacked.tangent)
                saw_tangent = saw_tangent or unpacked.tangent is not None
            else:
                primals.append(arg)
                tangents.append(None)
        needs_grad = torch._C.is_grad_enabled() and any(
            isinstance(primal, torch.Tensor) and _leaf_requires_grad(primal) for primal in primals
        )
        if saw_tangent:
            physical_primals = []
            primal_batches = []
            physical_tangents = []
            tangent_batches = []
            for primal, tangent in zip(primals, tangents, strict=True):
                if isinstance(primal, torch.Tensor):
                    value, batches = _peel_functorch(primal)
                    physical_primals.append(value)
                    primal_batches.append(batches)
                else:
                    physical_primals.append(primal)
                    primal_batches.append([])
                if isinstance(tangent, torch.Tensor):
                    value, batches = _peel_functorch(tangent)
                    physical_tangents.append(value)
                    tangent_batches.append(batches)
                else:
                    physical_tangents.append(tangent)
                    tangent_batches.append([])

            def one_directional(operands, operand_tangents):
                # BackMode stays in the keyset after Autograd is stripped and
                # asserts the functorch stack is non-empty. The stack is
                # suspended here and the operands are plain clones.
                masked = (keyset & torch._C._after_autograd_keyset).remove(
                    torch._C.DispatchKey.FuncTorchDynamicLayerBackMode
                )
                with _fwAD._set_fwd_grad_enabled(False), torch._C._AutoDispatchBelowAutograd():
                    output = op.redispatch(masked, *operands, **kwargs)
                ctx = _JvpContext()
                setup = info._setup_context_fn
                if setup is not None:
                    setup(ctx=ctx, inputs=tuple(operands), output=output)
                directional = _jvp_from_backward(
                    info._backward_fn, ctx, output, tuple(operand_tangents)
                )
                return output, directional

            def primal_and_directional():
                cloned_primals = [
                    value.detach().clone() if isinstance(value, torch.Tensor) else value
                    for value in physical_primals
                ]
                cloned_tangents = [
                    value.detach().clone() if isinstance(value, torch.Tensor) else value
                    for value in physical_tangents
                ]
                return _directional_over_batches(
                    one_directional,
                    cloned_primals,
                    primal_batches,
                    cloned_tangents,
                    tangent_batches,
                )

            output, directional, levels = _suspend_functorch(primal_and_directional)
            tangent = directional
            if needs_grad:
                # Reverse mode alone drops the forward tangent. torch.func.jvp
                # then fills a zero when strict is false.
                if _jvp_over_grad_active():
                    raise RuntimeError(
                        f"rgsafemath::{op._opname} refuses jvp(grad(op)). "
                        "The reverse-mode formula is not run under forward AD, "
                        "so the gradient tangent would be a silent zero."
                    )
                if levels:
                    raise RuntimeError(
                        f"rgsafemath::{op._opname} refuses jvp of a tensor that "
                        "already requires grad while a vmap batch is active. "
                        "The reverse-mode result would drop the tangent."
                    )
                plain_args = []
                for arg in args:
                    if not isinstance(arg, torch.Tensor):
                        plain_args.append(arg)
                        continue
                    primal = _fwAD.unpack_dual(arg).primal
                    leaf = _unwrap_functorch(primal)
                    plain_args.append(leaf if leaf.requires_grad else primal)
                def connect():
                    # Apply outside the jvp interpreter. A Function result
                    # created while that interpreter is active is a level
                    # wrapper, and jvp's unwrap then drops its grad_fn.
                    return connect_value(plain_args, output.detach())

                connected = _suspend_functorch(connect)
                if tuple(tangent.shape) != tuple(connected.shape):
                    raise RuntimeError(
                        f"rgsafemath::{op._opname} jvp tangent shape "
                        f"{tuple(tangent.shape)} does not match the primal "
                        f"shape {tuple(connected.shape)}."
                    )
                try:
                    dual = _fwAD.make_dual(connected, tangent.detach())
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"rgsafemath::{op._opname} refuses a silent zero tangent "
                        "when an input already requires grad: "
                        f"{exc}"
                    ) from exc
                if _fwAD.unpack_dual(dual).tangent is None:
                    raise RuntimeError(
                        f"rgsafemath::{op._opname} lost the forward tangent on a "
                        "value that already requires grad."
                    )
                return dual
            if levels:
                output = _rebatch(output, levels)
                tangent = _rebatch(tangent, levels)
            return _fwAD.make_dual(output.detach(), tangent.detach())
        if torch._C.is_grad_enabled() and torch._C._any_requires_grad(*args):
            with enable_single_level_autograd_function():
                return generated.apply(*args, _Metadata(keyset, kwargs))
        with torch._C._AutoDispatchBelowAutograd():
            return op.redispatch(keyset & torch._C._after_autograd_keyset, *args, **kwargs)

    return autograd_impl



if sys.platform == "emscripten":
    from rgsafemath.wasm_kernels import dot2_grad, sum2_grad

    __all__ = ["dot2_grad", "install", "restore", "sum2_grad"]


def install() -> None:
    """Route custom-op autograd registration through the single-level kernel."""
    torch._library.autograd.make_autograd_impl = _make_autograd_impl


def restore() -> None:
    """Put PyTorch's generated autograd factory back for later libraries."""
    torch._library.autograd.make_autograd_impl = _ORIGINAL_MAKE_AUTOGRAD_IMPL
