"""Bit-exactness tests for vectorized FP32GradientAccumulator copy/add paths."""

import pytest
import torch

from nanotron.optim.gradient_accumulator import (
    FP32GradBucketManager,
    FP32GradientAccumulator,
    get_fp32_accum_hook,
)
from nanotron.optim.zero import SlicedFlatTensor


class _FakePG:
    def size(self) -> int:
        return 1


class _FakeBucket:
    def __init__(self, params, grads):
        self._params = params
        self._grads = grads
        self._buf = torch.empty(0, device=params[0].device, dtype=params[0].dtype)

    def parameters(self):
        return self._params

    def gradients(self):
        return self._grads

    def buffer(self):
        return self._buf


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP32GradientAccumulator requires CUDA")
def test_step_foreach_copy_bit_exact_plain_and_mixed_dtypes():
    torch.manual_seed(0)
    p_bf16 = torch.nn.Parameter(torch.randn(8, 16, device="cuda", dtype=torch.bfloat16))
    p_router = torch.nn.Parameter(torch.randn(4, 4, device="cuda", dtype=torch.float32))
    named = [("w", p_bf16), ("moe.router.weight", p_router)]

    acc = FP32GradientAccumulator(named)
    with torch.no_grad():
        acc.parameters["w"]["fp32"].add_(0.25)
        acc.parameters["moe.router.weight"]["fp32"].mul_(2.0)

    expected_w = acc.parameters["w"]["fp32"].to(torch.bfloat16)
    expected_r = acc.parameters["moe.router.weight"]["fp32"].clone()

    acc.step()
    assert torch.equal(p_bf16.data, expected_w)
    assert torch.equal(p_router.data, expected_r)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP32GradientAccumulator requires CUDA")
def test_step_foreach_copy_unwraps_sliced_flat_tensor():
    torch.manual_seed(1)
    p0 = torch.nn.Parameter(torch.randn(4, 4, device="cuda", dtype=torch.bfloat16))
    p1 = torch.nn.Parameter(torch.randn(6, device="cuda", dtype=torch.bfloat16))
    s0 = SlicedFlatTensor(p0, 0, 8)
    s1 = SlicedFlatTensor(p1, 3, 6)

    acc = FP32GradientAccumulator(
        named_parameters=[("p0", s0), ("p1", s1)],
        grad_buckets_named_params=[("p0", p0), ("p1", p1)],
    )
    # Verify cached copy targets are unwrapped plain tensors, not SlicedFlatTensor wrappers.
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP32GradientAccumulator requires CUDA")
def test_backward_and_ddp_hook_foreach_add_bit_exact():
    torch.manual_seed(2)
    p0 = torch.nn.Parameter(torch.randn(5, 7, device="cuda", dtype=torch.bfloat16))
    p1 = torch.nn.Parameter(torch.randn(7, device="cuda", dtype=torch.bfloat16))
    x = torch.randn(3, 5, device="cuda", dtype=torch.bfloat16)

    acc = FP32GradientAccumulator([("p0", p0), ("p1", p1)])
    loss = (x @ p0 + p1).square().sum()
    # Reference grads via eager autograd
    ref_g0, ref_g1 = torch.autograd.grad(loss, (p0, p1), retain_graph=True)

    acc.backward(loss)
    assert p0.grad is None and p1.grad is None
    assert torch.equal(acc.get_grad_buffer("p0"), ref_g0.float())
    assert torch.equal(acc.get_grad_buffer("p1"), ref_g1.float())

    # Now exercise fp32_accum_hook adding a second incoming gradient bucket
    g0_2 = torch.randn_like(p0)
    g1_2 = torch.randn_like(p1)
    expected_0 = acc.get_grad_buffer("p0").clone().add_(g0_2)
    expected_1 = acc.get_grad_buffer("p1").clone().add_(g1_2)

    state = FP32GradBucketManager(
        dp_cp_pg=_FakePG(),
        accumulator=acc,
        param_id_to_name={id(p0): "p0", id(p1): "p1"},
    )
    hook = get_fp32_accum_hook(reduce_scatter=False)
    fut = hook(state, _FakeBucket([p0, p1], [g0_2.view(-1), g1_2.view(-1)]))
    assert fut.done()
    assert torch.equal(acc.get_grad_buffer("p0"), expected_0)
    assert torch.equal(acc.get_grad_buffer("p1"), expected_1)
