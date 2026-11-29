"""Parity and bit-exactness tests for vectorized clip_grad_norm."""

import math

import pytest
import torch

from nanotron import distributed as nt_dist
from nanotron.optim.clip_grads import clip_grad_norm
from nanotron.optim.gradient_accumulator import FP32GradientAccumulator
from nanotron.parallel.parameters import NanotronParameter


def _patch_single_rank(monkeypatch):
    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(nt_dist, "all_reduce", lambda tensor, group=None, op=None: None)


@pytest.mark.parametrize("norm_type", [1.0, 2.0, math.inf, 3.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_clip_grad_norm_matches_torch_reference_cpu(monkeypatch, norm_type, dtype):
    _patch_single_rank(monkeypatch)
    torch.manual_seed(0)
    params = [NanotronParameter(torch.randn(s, dtype=dtype)) for s in [(8, 16), (16,), (4, 4)]]
    ref_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    for p, rp in zip(params, ref_params):
        g = torch.randn_like(p) * 3.0
        p.grad = g.clone()
        rp.grad = g.clone()

    total_norm = clip_grad_norm(
        mp_pg=None,
        named_parameters=[(f"p{i}", p) for i, p in enumerate(params)],
        max_norm=1.0,
        grad_accumulator=None,
        norm_type=norm_type,
    )
    # Compare against fp32-promoted reference norm + exact scaling formula
    ref_norms = torch.stack([torch.linalg.vector_norm(rp.grad.detach(), ord=norm_type, dtype=torch.float) for rp in ref_params])
    ref_total = torch.max(ref_norms) if norm_type == math.inf else torch.linalg.vector_norm(ref_norms, ord=norm_type, dtype=torch.float)
    coef = torch.clamp(1.0 / (ref_total + 1e-6), max=1.0)
    for rp in ref_params:
        rp.grad.detach().mul_(coef)

    assert torch.equal(total_norm, ref_total)
    for p, rp in zip(params, ref_params):
        assert torch.equal(p.grad, rp.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("norm_type", [1.0, 2.0, math.inf])
def test_clip_grad_norm_fp32_accumulator_flat_and_subset_cuda(monkeypatch, norm_type):
    _patch_single_rank(monkeypatch)
    torch.manual_seed(1)
    p0 = NanotronParameter(torch.randn(16, 32, device="cuda", dtype=torch.bfloat16))
    p1 = NanotronParameter(torch.randn(32, device="cuda", dtype=torch.bfloat16))
    p2 = NanotronParameter(torch.randn(8, 8, device="cuda", dtype=torch.bfloat16))
    named = [("p0", p0), ("p1", p1), ("p2", p2)]

    acc = FP32GradientAccumulator(named)
    orig_grads = []
    for name, _ in named:
        buf = acc.get_grad_buffer(name)
        buf.copy_(torch.randn_like(buf) * 4.0)
        orig_grads.append(buf.clone())

    # Full parameter set exercises the single contiguous-buffer mul_ fast path.
    total_norm = clip_grad_norm(
        mp_pg=None,
        named_parameters=named,
        max_norm=1.0,
        grad_accumulator=acc,
        norm_type=norm_type,
    )
    ref_params = [torch.nn.Parameter(torch.empty_like(g)) for g in orig_grads]
    for rp, g in zip(ref_params, orig_grads):
        rp.grad = g.clone()
    ref_total = torch.nn.utils.clip_grad_norm_(ref_params, max_norm=1.0, norm_type=norm_type)

    torch.testing.assert_close(total_norm, ref_total, atol=1e-6, rtol=1e-6)
    expected_coef = torch.clamp(1.0 / (total_norm + 1e-6), max=1.0)
    for (name, _), orig in zip(named, orig_grads):
        assert torch.equal(acc.get_grad_buffer(name), orig * expected_coef)

    # Subset parameter list exercises the _foreach_mul_ fallback and leaves p2 untouched.
    p2_before = acc.get_grad_buffer("p2").clone()
    p0_before = acc.get_grad_buffer("p0").clone()
    p1_before = acc.get_grad_buffer("p1").clone()
    sub_norm = clip_grad_norm(
        mp_pg=None,
        named_parameters=named[:2],
        max_norm=0.25,
        grad_accumulator=acc,
        norm_type=norm_type,
    )
    sub_coef = torch.clamp(0.25 / (sub_norm + 1e-6), max=1.0)
    assert torch.equal(acc.get_grad_buffer("p0"), p0_before * sub_coef)
    assert torch.equal(acc.get_grad_buffer("p1"), p1_before * sub_coef)
    assert torch.equal(acc.get_grad_buffer("p2"), p2_before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_clip_grad_norm_mixed_dtypes_without_accumulator(monkeypatch):
    _patch_single_rank(monkeypatch)
    torch.manual_seed(2)
    p_bf16 = NanotronParameter(torch.randn(8, 8, device="cuda", dtype=torch.bfloat16))
    p_fp32 = NanotronParameter(torch.randn(4, 4, device="cuda", dtype=torch.float32))
    p_bf16.grad = torch.randn_like(p_bf16) * 5.0
    p_fp32.grad = torch.randn_like(p_fp32) * 5.0
    g_bf16_orig = p_bf16.grad.clone()
    g_fp32_orig = p_fp32.grad.clone()

    total_norm = clip_grad_norm(
        mp_pg=None,
        named_parameters=[("bf16", p_bf16), ("fp32", p_fp32)],
        max_norm=1.0,
        grad_accumulator=None,
        norm_type=2.0,
    )
    coef = torch.clamp(1.0 / (total_norm + 1e-6), max=1.0)
    assert torch.equal(p_bf16.grad, g_bf16_orig.mul(coef))
    assert torch.equal(p_fp32.grad, g_fp32_orig.mul(coef))
