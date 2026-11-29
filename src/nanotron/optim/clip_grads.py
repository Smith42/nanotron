from typing import Iterable, Optional, Tuple

import torch
from torch.utils._foreach_utils import _group_tensors_by_device_and_dtype

import nanotron.distributed as dist
from nanotron import logging
from nanotron.optim.gradient_accumulator import FP32GradientAccumulator, GradientAccumulator
from nanotron.parallel.parameters import NanotronParameter

logger = logging.get_logger(__name__)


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

    # assert that all params require grad
    for _, p in named_parameters:
        assert p.requires_grad, "clip_grad_norm_ only supports Tensors that require grad"

    flat_fp32_buf = (
        grad_accumulator._contiguous_fp32_grad_buffer
        if isinstance(grad_accumulator, FP32GradientAccumulator)
        and len(named_parameters) == len(grad_accumulator.fp32_grad_buffers)
        and {name for name, _ in named_parameters} == grad_accumulator.fp32_grad_buffers.keys()
        else None
    )

    # Calculate gradient norm
    if (
        flat_fp32_buf is not None
        and flat_fp32_buf.numel() > 0
        and all(not p.is_tied or world_rank == p.get_tied_info().global_ranks[0] for _, p in named_parameters)
    ):
        total_norm = torch.linalg.vector_norm(flat_fp32_buf, ord=norm_type, dtype=torch.float)
    else:
        # In case of FP32 Grad Accum, we need to clip all fp32 grads
        grads = [
            p.grad if grad_accumulator is None else grad_accumulator.get_grad_buffer(name)
            for name, p in named_parameters
            if not p.is_tied or world_rank == p.get_tied_info().global_ranks[0]
        ]
        if grads:
            norms = []
            for ([group_grads], _) in _group_tensors_by_device_and_dtype([grads]).values():
                norms.extend(torch._foreach_norm(group_grads, ord=norm_type, dtype=torch.float))
            total_norm = torch.linalg.vector_norm(torch.stack(norms), ord=norm_type, dtype=torch.float)
        else:
            total_norm = torch.zeros([], dtype=torch.float, device=torch.device("cuda"))

    if norm_type == torch.inf:
        dist.all_reduce(total_norm, group=mp_pg, op=dist.ReduceOp.MAX)
    else:
        total_norm.pow_(norm_type)
        dist.all_reduce(total_norm, group=mp_pg, op=dist.ReduceOp.SUM)
        total_norm.pow_(1.0 / norm_type)

    # Scale gradients
    clip_coef = max_norm / (total_norm + 1.0e-6)
    # Note: multiplying by the clamped coef is redundant when the coef is clamped to 1, but doing so
    # avoids a `if clip_coef < 1:` conditional which can require a CPU <=> device synchronization
    # when the gradients do not reside in CPU memory.
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)

    if flat_fp32_buf is not None:
        flat_fp32_buf.mul_(clip_coef_clamped.to(flat_fp32_buf.device))
    elif named_parameters:
        scale_grads = [
            p.grad if grad_accumulator is None else grad_accumulator.get_grad_buffer(name)
            for name, p in named_parameters
        ]
        for (device, dtype), ([group_grads], _) in _group_tensors_by_device_and_dtype([scale_grads]).items():
            # CUDA _foreach_mul_ requires matching scalar dtype for the fused kernel (bit-identical to CUDA mul_)
            coef = clip_coef_clamped.to(device=device, dtype=dtype if device.type == "cuda" else None)
            torch._foreach_mul_(group_grads, coef)

    return total_norm
