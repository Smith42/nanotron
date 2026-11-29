"""Parity and bit-exactness tests for vectorized clip_grad_norm."""

import math
from unittest.mock import MagicMock

import pytest
import torch

from nanotron import distributed as nt_dist
from nanotron.optim.clip_grads import clip_grad_norm
from nanotron.optim.gradient_accumulator import FP32GradientAccumulator
from nanotron.parallel.parameters import NanotronParameter


def _patch_dist(monkeypatch, rank=0, all_reduce=lambda tensor, group=None, op=None: None):
    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(nt_dist, "all_reduce", all_reduce)


@pytest.mark.parametrize("norm_type", [1.0, 2.0, math.inf, 3.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_clip_grad_norm_matches_torch_reference_cpu(monkeypatch, norm_type, dtype):
    _patch_dist(monkeypatch)
    torch.manual_seed(0)
    params = [NanotronParameter(torch.randn(s, dtype=dtype)) for s in [(8, 16), (16,), (4, 4)]]
    orig_grads = []
    for p in params:
        p.grad = torch.randn_like(p) * 3.0
        orig_grads.append(p.grad.clone())

    total_norm = clip_grad_norm(
        mp_pg=None,
        named_parameters=[(f"p{i}", p) for i, p in enumerate(params)],
        max_norm=1.0,
        grad_accumulator=None,
        norm_type=norm_type,
    )
    ref_norms = torch.stack([torch.linalg.vector_norm(g, ord=norm_type, dtype=torch.float) for g in orig_grads])
    ref_total = torch.linalg.vector_norm(ref_norms, ord=norm_type, dtype=torch.float)
    coef = torch.clamp(1.0 / (ref_total + 1e-6), max=1.0)

    assert torch.equal(total_norm, ref_total)
    for p, orig in zip(params, orig_grads):
        assert torch.equal(p.grad, orig.mul(coef))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("norm_type", [1.0, 2.0, math.inf, 3.0])
def test_clip_grad_norm_fp32_accumulator_flat_and_subset_cuda(monkeypatch, norm_type):
    _patch_dist(monkeypatch)
    torch.manual_seed(1)
    named = [
        (f"p{i}", NanotronParameter(torch.randn(s, device="cuda", dtype=torch.bfloat16)))
        for i, s in enumerate([(16, 32), (32,), (8, 8)])
    ]
    acc = FP32GradientAccumulator(named)
    orig_grads = []
    for name, _ in named:
        buf = acc.get_grad_buffer(name)
        buf.copy_(torch.randn_like(buf) * 4.0)
        orig_grads.append(buf.clone())

    norm_spy = MagicMock(wraps=torch._foreach_norm)
    mul_spy = MagicMock(wraps=torch._foreach_mul_)
    monkeypatch.setattr(torch, "_foreach_norm", norm_spy)
    monkeypatch.setattr(torch, "_foreach_mul_", mul_spy)

    # Full owned set uses the flat contiguous buffer for both norm and scaling.
    total_norm = clip_grad_norm(
        mp_pg=None, named_parameters=named, max_norm=1.0, grad_accumulator=acc, norm_type=norm_type
    )
    assert norm_spy.call_count == 0
    assert mul_spy.call_count == 0
    ref_total = torch.nn.utils.get_total_norm(orig_grads, norm_type=norm_type)
    torch.testing.assert_close(total_norm, ref_total, atol=1e-6, rtol=1e-6)
    expected_coef = torch.clamp(1.0 / (total_norm + 1e-6), max=1.0)
    for (name, _), orig in zip(named, orig_grads):
        assert torch.equal(acc.get_grad_buffer(name), orig * expected_coef)

    # Subset falls back to foreach ops for both norm and scaling and leaves p2 untouched.
    norm_spy.reset_mock()
    mul_spy.reset_mock()
    before = {name: acc.get_grad_buffer(name).clone() for name, _ in named}
    sub_norm = clip_grad_norm(
        mp_pg=None, named_parameters=named[:2], max_norm=0.25, grad_accumulator=acc, norm_type=norm_type
    )
    assert norm_spy.call_count == 1
    assert mul_spy.call_count == 1
    ref_sub = torch.nn.utils.get_total_norm([before["p0"], before["p1"]], norm_type=norm_type)
    torch.testing.assert_close(sub_norm, ref_sub, atol=1e-6, rtol=1e-6)
    sub_coef = torch.clamp(0.25 / (sub_norm + 1e-6), max=1.0)
    for name in ("p0", "p1"):
        assert torch.equal(acc.get_grad_buffer(name), before[name] * sub_coef)
    assert torch.equal(acc.get_grad_buffer("p2"), before["p2"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_clip_grad_norm_mixed_dtypes_without_accumulator(monkeypatch):
    _patch_dist(monkeypatch)
    torch.manual_seed(2)
    named = [
        ("bf16_0", NanotronParameter(torch.randn(8, 8, device="cuda", dtype=torch.bfloat16))),
        ("bf16_1", NanotronParameter(torch.randn(4, 8, device="cuda", dtype=torch.bfloat16))),
        ("fp32", NanotronParameter(torch.randn(4, 4, device="cuda", dtype=torch.float32))),
    ]
    orig_grads = []
    for _, p in named:
        p.grad = torch.randn_like(p) * 5.0
        orig_grads.append(p.grad.clone())

    mul_spy = MagicMock(wraps=torch._foreach_mul_)
    monkeypatch.setattr(torch, "_foreach_mul_", mul_spy)
    total_norm = clip_grad_norm(mp_pg=None, named_parameters=named, max_norm=1.0, grad_accumulator=None, norm_type=2.0)

    # Scalar dtype must match each CUDA group's tensor dtype to hit the fused multi-tensor kernel.
    assert mul_spy.call_count == 2
    for call in mul_spy.call_args_list:
        group_grads, scalar = call.args
        assert scalar.dtype == group_grads[0].dtype

    ref_total = torch.nn.utils.get_total_norm([g.float() for g in orig_grads], norm_type=2.0)
    torch.testing.assert_close(total_norm, ref_total, atol=1e-6, rtol=1e-6)
    coef = torch.clamp(1.0 / (total_norm + 1e-6), max=1.0)
    for (_, p), orig in zip(named, orig_grads):
        assert torch.equal(p.grad, orig.mul(coef))


def test_clip_grad_norm_tied_non_owner_rank_cpu(monkeypatch):
    _patch_dist(monkeypatch, rank=1)
    p_local = NanotronParameter(torch.randn(4, 4))
    p_tied = NanotronParameter(torch.randn(4, 4))
    p_tied.mark_as_tied(name="p_tied", global_ranks=(0, 1), reduce_op=None, root_module=torch.nn.Module())
    p_local.grad = torch.full((4, 4), 3.0)
    p_tied.grad = torch.full((4, 4), 5.0)
    g_local_orig, g_tied_orig = p_local.grad.clone(), p_tied.grad.clone()

    total_norm = clip_grad_norm(
        mp_pg=None, named_parameters=[("p_local", p_local), ("p_tied", p_tied)], max_norm=1.0, grad_accumulator=None
    )
    expected_norm = torch.linalg.vector_norm(g_local_orig, ord=2.0, dtype=torch.float)
    coef = torch.clamp(1.0 / (expected_norm + 1e-6), max=1.0)
    assert torch.equal(total_norm, expected_norm)
    assert torch.equal(p_local.grad, g_local_orig * coef)
    assert torch.equal(p_tied.grad, g_tied_orig * coef)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("with_local", [False, True])
def test_clip_grad_norm_tied_non_owner_rank_fp32_accumulator_cuda(monkeypatch, with_local):
    _patch_dist(monkeypatch, rank=1, all_reduce=(lambda t, group=None, op=None: None if with_local else t.fill_(16.0)))
    p_tied = NanotronParameter(torch.randn(4, 4, device="cuda", dtype=torch.bfloat16))
    p_tied.mark_as_tied(name="p_tied", global_ranks=(0, 1), reduce_op=None, root_module=torch.nn.Module())
    named = [("p_tied", p_tied)]
    if with_local:
        named.insert(0, ("p_local", NanotronParameter(torch.randn(4, 4, device="cuda", dtype=torch.bfloat16))))

    acc = FP32GradientAccumulator(named)
    acc.get_grad_buffer("p_tied").fill_(5.0)
    if with_local:
        acc.get_grad_buffer("p_local").fill_(3.0)
    orig = {name: acc.get_grad_buffer(name).clone() for name, _ in named}

    norm_spy = MagicMock(wraps=torch._foreach_norm)
    mul_spy = MagicMock(wraps=torch._foreach_mul_)
    monkeypatch.setattr(torch, "_foreach_norm", norm_spy)
    monkeypatch.setattr(torch, "_foreach_mul_", mul_spy)
    total_norm = clip_grad_norm(mp_pg=None, named_parameters=named, max_norm=1.0, grad_accumulator=acc)

    # Non-owner tied params must not use flat-buffer norm, while scaling still hits the flat buffer.
    assert norm_spy.call_count == (1 if with_local else 0)
    assert mul_spy.call_count == 0
    expected_norm = (
        torch.linalg.vector_norm(orig["p_local"], ord=2.0, dtype=torch.float)
        if with_local
        else torch.tensor(4.0, device="cuda")
    )
    assert torch.equal(total_norm, expected_norm)
    expected_coef = torch.clamp(1.0 / (total_norm + 1e-6), max=1.0)
    for name, before in orig.items():
        assert torch.equal(acc.get_grad_buffer(name), before * expected_coef)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("use_accumulator", [False, True])
def test_clip_grad_norm_empty_parameters_inf_norm_cuda(monkeypatch, use_accumulator):
    _patch_dist(monkeypatch)
    acc = FP32GradientAccumulator([]) if use_accumulator else None
    total_norm = clip_grad_norm(
        mp_pg=None, named_parameters=[], max_norm=1.0, grad_accumulator=acc, norm_type=math.inf
    )
    assert torch.equal(total_norm, torch.tensor(0.0, device="cuda"))
