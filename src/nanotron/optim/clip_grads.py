from typing import Iterable, Optional, Tuple

import torch
from torch.utils._foreach_utils import _group_tensors_by_device_and_dtype

import nanotron.distributed as dist
from nanotron.optim.gradient_accumulator import FP32GradientAccumulator, GradientAccumulator
from nanotron.parallel.parameters import NanotronParameter


@torch.no_grad()
@torch.profiler.record_function("clip_grad_norm")
def clip_grad_norm(
    mp_pg: dist.ProcessGroup,
    named_parameters: Iterable[Tuple[str, NanotronParameter]],
    max_norm: float,
    grad_accumulator: Optional[GradientAccumulator],
    norm_type: float = 2.0,
) -> torch.Tensor:
    """Clips gradients. Adapted from torch.nn.utils.clip_grad_norm_.
    Norms are computed in fp32 precision to retain most accuracy.

    Args:
        mp_pg (dist.ProcessGroup): Process group for model parallel, ie all the ranks part of the same model replica (TP x PP)
        named_parameters (Iterable[(str, Parameter)]): an iterable of named Parameters that will have gradients normalized.
        grad_accumulator (GradientAccumulator): grad accumulator. If not None, in case of Zero1, we need to clip all fp32 grads
        max_norm (float or int): max norm of the gradients
        norm_type (float or int): type of the used p-norm. Can be ``'inf'`` for infinity norm.

    .. note:: In case parameters contains tied weights, we keep only a single copy of the gradient, but modify the
        gradient of all tied weights.
    """
    named_parameters = list(named_parameters)
    world_rank = dist.get_rank()
    norm_type = float(norm_type)
    for _, p in named_parameters:
        assert p.requires_grad, "clip_grad_norm_ only supports Tensors that require grad"

    def _grads(params):
        return [p.grad if grad_accumulator is None else grad_accumulator.get_grad_buffer(n) for n, p in params]

    def _group(grads):
        return _group_tensors_by_device_and_dtype([grads]) if grads else {}

    use_flat = (
        bool(named_parameters)
        and isinstance(grad_accumulator, FP32GradientAccumulator)
        and len(named_parameters) == len(grad_accumulator.fp32_grad_buffers)
        and {name for name, _ in named_parameters} == grad_accumulator.fp32_grad_buffers.keys()
    )
    scale_grads = [grad_accumulator._contiguous_fp32_grad_buffer] if use_flat else _grads(named_parameters)
    all_owned = all(not p.is_tied or world_rank == p.get_tied_info().global_ranks[0] for _, p in named_parameters)
    norm_grads = (
        scale_grads
        if all_owned
        else _grads(
            (n, p) for n, p in named_parameters if not p.is_tied or world_rank == p.get_tied_info().global_ranks[0]
        )
    )

    scale_groups = _group(scale_grads)
    norm_groups = scale_groups if norm_grads is scale_grads else _group(norm_grads)
    if norm_groups:
        norms = [
            n for ([g], _) in norm_groups.values() for n in torch._foreach_norm(g, ord=norm_type, dtype=torch.float)
        ]
        total_norm = torch.linalg.vector_norm(torch.stack(norms), ord=norm_type, dtype=torch.float)
    else:
        total_norm = torch.zeros([], dtype=torch.float, device=torch.device("cuda"))

    if norm_type == torch.inf:
        dist.all_reduce(total_norm, group=mp_pg, op=dist.ReduceOp.MAX)
    else:
        total_norm.pow_(norm_type)
        dist.all_reduce(total_norm, group=mp_pg, op=dist.ReduceOp.SUM)
        total_norm.pow_(1.0 / norm_type)

    # Unconditional mul_ avoids a CPU-GPU sync from `if clip_coef < 1:`.
    clip_coef_clamped = torch.clamp(max_norm / (total_norm + 1.0e-6), max=1.0)
    for (device, dtype), ([group_grads], _) in scale_groups.items():
        # CUDA _foreach_mul_ requires matching scalar dtype for the fused kernel (bit-identical to CUDA mul_)
        coef = clip_coef_clamped.to(device=device, dtype=dtype if device.type == "cuda" else None)
        torch._foreach_mul_(group_grads, coef)

    return total_norm
