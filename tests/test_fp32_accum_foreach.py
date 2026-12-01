"""Bit-exactness and fusion tests for vectorized FP32GradientAccumulator paths."""

from types import SimpleNamespace

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from nanotron.optim.gradient_accumulator import (
    FP32GradBucketManager,
    FP32GradientAccumulator,
    _foreach_add_fp32_,
    get_fp32_accum_hook,
)
from nanotron.optim.zero import SlicedFlatTensor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="FP32GradientAccumulator requires CUDA")


def _fake_bucket(params, grads):
    buf = torch.empty(0, device=params[0].device, dtype=params[0].dtype)
    return SimpleNamespace(parameters=lambda: params, gradients=lambda: grads, buffer=lambda: buf)


def test_step_foreach_copy_bit_exact_plain_and_mixed_dtypes():
    torch.manual_seed(0)
    p_bf16 = torch.nn.Parameter(torch.randn(8, 16, device="cuda", dtype=torch.bfloat16))
    p_fp16 = torch.nn.Parameter(torch.randn(6, 4, device="cuda", dtype=torch.float16))
    p_router = torch.nn.Parameter(torch.randn(4, 4, device="cuda", dtype=torch.float32))

    acc = FP32GradientAccumulator([("w", p_bf16), ("w16", p_fp16), ("moe.router.weight", p_router)])
    with torch.no_grad():
        acc.parameters["w"]["fp32"].add_(0.25)
        acc.parameters["w16"]["fp32"].sub_(0.5)
        acc.parameters["moe.router.weight"]["fp32"].mul_(2.0)

    expected = {
        "w": acc.parameters["w"]["fp32"].to(torch.bfloat16),
        "w16": acc.parameters["w16"]["fp32"].to(torch.float16),
        "r": acc.parameters["moe.router.weight"]["fp32"].clone(),
    }

    acc.step()
    assert torch.equal(p_bf16.data, expected["w"])
    assert torch.equal(p_fp16.data, expected["w16"])
    assert torch.equal(p_router.data, expected["r"])

    # Empty accumulator must be a safe no-op.
    FP32GradientAccumulator([]).step()


def test_step_foreach_copy_unwraps_sliced_flat_tensor():
    torch.manual_seed(1)
    p0 = torch.nn.Parameter(torch.randn(4, 4, device="cuda", dtype=torch.bfloat16))
    p1 = torch.nn.Parameter(torch.randn(6, device="cuda", dtype=torch.bfloat16))
    s0, s1 = SlicedFlatTensor(p0, 0, 8), SlicedFlatTensor(p1, 3, 6)

    acc = FP32GradientAccumulator(
        named_parameters=[("p0", s0), ("p1", s1)],
        grad_buckets_named_params=[("p0", p0), ("p1", p1)],
    )
    for half_group, _ in acc._step_copy_groups:
        assert all(not isinstance(t, SlicedFlatTensor) for t in half_group)

    orig_tail_p0 = p0.detach().view(-1)[8:].clone()
    orig_head_p1 = p1.detach().view(-1)[:3].clone()
    with torch.no_grad():
        acc.parameters["p0"]["fp32"].fill_(1.5)
        acc.parameters["p1"]["fp32"].fill_(-2.5)

    acc.step()
    assert torch.equal(p0.detach().view(-1)[:8], torch.full((8,), 1.5, device="cuda", dtype=torch.bfloat16))
    assert torch.equal(p0.detach().view(-1)[8:], orig_tail_p0)
    assert torch.equal(p1.detach().view(-1)[:3], orig_head_p1)
    assert torch.equal(p1.detach().view(-1)[3:], torch.full((3,), -2.5, device="cuda", dtype=torch.bfloat16))


def test_backward_sync_zero_offsets_and_ddp_hook_bit_exact():
    torch.manual_seed(2)
    p0 = torch.nn.Parameter(torch.randn(5, 7, device="cuda", dtype=torch.bfloat16))
    p1 = torch.nn.Parameter(torch.randn(7, device="cuda", dtype=torch.bfloat16))
    p_router = torch.nn.Parameter(torch.randn(4, device="cuda", dtype=torch.float32))
    x = torch.randn(3, 5, device="cuda", dtype=torch.bfloat16)

    # ZeRO-1 layout: rank owns a slice of p0, all of p_router, and none of p1.
    acc = FP32GradientAccumulator(
        named_parameters=[("p0", SlicedFlatTensor(p0, 0, 16)), ("moe.router.weight", p_router)],
        grad_buckets_named_params=[("p0", p0), ("p1", p1), ("moe.router.weight", p_router)],
    )
    acc.assign_param_offsets({"p0": {0: (0, 16)}, "p1": {1: (0, 7)}, "moe.router.weight": {0: (0, 4)}}, dp_rank=0)

    loss = (x @ p0 + p1).square().sum().float() + p_router.square().sum()
    ref_g0, ref_g1, ref_gr = torch.autograd.grad(loss, (p0, p1, p_router), retain_graph=True)

    # Non-sync backward accumulates into fp32 buffers and binds ZeRO-1 grad slices.
    acc.backward(loss)
    assert p0.grad is None and p1.grad is None and p_router.grad is None
    assert torch.equal(acc.get_grad_buffer("p0"), ref_g0.float())
    assert torch.equal(acc.get_grad_buffer("p1"), ref_g1.float())
    assert torch.equal(acc.get_grad_buffer("moe.router.weight"), ref_gr)
    assert torch.equal(acc.parameters["p0"]["fp32"].grad, ref_g0.float().view(-1)[:16])
    assert torch.equal(acc.parameters["moe.router.weight"]["fp32"].grad, ref_gr.view(-1))

    # DDP hook accumulates incoming bucket gradients, then sync-step backward skips re-adding.
    g0_2, g1_2 = torch.randn_like(p0), torch.randn_like(p1)
    expected_0 = acc.get_grad_buffer("p0").clone().add_(g0_2)
    expected_1 = acc.get_grad_buffer("p1").clone().add_(g1_2)

    state = FP32GradBucketManager(
        dp_cp_pg=SimpleNamespace(size=lambda: 1),
        accumulator=acc,
        param_id_to_name={id(p0): "p0", id(p1): "p1", id(p_router): "moe.router.weight"},
    )
    fut = get_fp32_accum_hook(reduce_scatter=False)(state, _fake_bucket([p0, p1], [g0_2.view(-1), g1_2.view(-1)]))
    assert fut.done()
    assert torch.equal(acc.get_grad_buffer("p0"), expected_0)
    assert torch.equal(acc.get_grad_buffer("p1"), expected_1)

    # _is_accumulation_sync_step is now True: backward must clear half grads without re-adding.
    loss2 = (x @ p0 + p1).square().sum().float() + p_router.square().sum()
    acc.backward(loss2)
    assert p0.grad is None and p1.grad is None and p_router.grad is None
    assert torch.equal(acc.get_grad_buffer("p0"), expected_0)
    assert torch.equal(acc.get_grad_buffer("p1"), expected_1)


def test_foreach_add_fp32_chunking_edge_cases_and_kernel_fusion():
    torch.manual_seed(3)
    # Multi-tensor chunks, single tensor > max_chunk_elems, empty tensor, non-contiguous 2D & strided 1D, and mixed fp32.
    dsts = [
        torch.randn(4, 4, device="cuda", dtype=torch.float32),
        torch.randn(5, 4, device="cuda", dtype=torch.float32),  # chunk 1: 16 + 20 = 36 <= 40
        torch.randn(8, 8, device="cuda", dtype=torch.float32),  # chunk 2: 64 > max_chunk_elems=40
        torch.empty(0, device="cuda", dtype=torch.float32),
        torch.randn(3, 5, device="cuda", dtype=torch.float32),
        torch.randn(10, device="cuda", dtype=torch.float32),  # chunk 3: 15 + 10 = 25 <= 40 (both non-contiguous)
        torch.randn(4, 4, device="cuda", dtype=torch.float32),
    ]
    srcs = [
        torch.randn(4, 4, device="cuda", dtype=torch.bfloat16),
        torch.randn(5, 4, device="cuda", dtype=torch.bfloat16),
        torch.randn(8, 8, device="cuda", dtype=torch.bfloat16),
        torch.empty(0, device="cuda", dtype=torch.bfloat16),
        torch.randn(5, 3, device="cuda", dtype=torch.bfloat16).t(),  # non-contiguous 2D
        torch.randn(20, device="cuda", dtype=torch.bfloat16)[::2],  # strided non-contiguous 1D
        torch.randn(4, 4, device="cuda", dtype=torch.float32),
    ]
    refs = [d.clone().add_(s) for d, s in zip(dsts, srcs)]
    _foreach_add_fp32_(dsts, srcs, max_chunk_elems=40)
    for d, r in zip(dsts, refs):
        assert torch.equal(d, r)

    # Verify multi-tensor CUDA fusion and exactness (including a strided 1D grad in the chunk).
    n = 16
    fp32s = [torch.randn(16, 16, device="cuda", dtype=torch.float32) for _ in range(n)]
    bf16s = [torch.randn(16, 16, device="cuda", dtype=torch.bfloat16) for _ in range(n)]
    fp32s.append(torch.randn(16, device="cuda", dtype=torch.float32))
    bf16s.append(torch.randn(32, device="cuda", dtype=torch.bfloat16)[::2])
    expected = [d.clone().add_(s).add_(s) for d, s in zip(fp32s, bf16s)]
    _foreach_add_fp32_(fp32s, bf16s)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _foreach_add_fp32_(fp32s, bf16s)
        torch.cuda.synchronize()
    for d, r in zip(fp32s, expected):
        assert torch.equal(d, r)
    cuda_kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert len(cuda_kernels) <= 5, f"Expected fused kernels, got {len(cuda_kernels)} launches"
