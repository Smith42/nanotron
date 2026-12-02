"""Parity and bit-exactness tests for vectorized clip_grad_norm."""

import math
from unittest.mock import MagicMock

import pytest
import torch

from nanotron import distributed as nt_dist
from nanotron.optim.clip_grads import clip_grad_norm
from nanotron.optim.gradient_accumulator import FP32GradientAccumulator
from nanotron.parallel.parameters import NanotronParameter

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _patch_dist(monkeypatch, rank=0, all_reduce=lambda t, group=None, op=None: None):
    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(nt_dist, "all_reduce", all_reduce)


def _spy_foreach(monkeypatch):
    norm_spy, mul_spy = MagicMock(wraps=torch._foreach_norm), MagicMock(wraps=torch._foreach_mul_)
    monkeypatch.setattr(torch, "_foreach_norm", norm_spy)
    monkeypatch.setattr(torch, "_foreach_mul_", mul_spy)
    return norm_spy, mul_spy


def _make_grads(specs, scale=3.0, use_acc=False, tied_names=()):
    named = [(name, NanotronParameter(torch.randn(shape, device=dev, dtype=dt))) for name, shape, dev, dt in specs]
    for name, p in named:
        if name in tied_names:
            p.mark_as_tied(name=name, global_ranks=(0, 1), reduce_op=None, root_module=torch.nn.Module())
    acc = FP32GradientAccumulator(named) if use_acc else None
    orig = []
    for name, p in named:
        grad = torch.randn_like(acc.get_grad_buffer(name) if acc else p) * scale
        if acc is None:
            p.grad = grad
        else:
            acc.get_grad_buffer(name).copy_(grad)
        orig.append(grad.clone())
    return named, acc, orig


def _ref_norm(grads, norm_type):
    ord_val = float(norm_type)
    norms = torch.stack([torch.linalg.vector_norm(g, ord=ord_val, dtype=torch.float) for g in grads])
    return torch.linalg.vector_norm(norms, ord=ord_val, dtype=torch.float)


def _assert_clipped(total_norm, ref_norm, named, acc, orig, max_norm=1.0, exact=False):
    if exact:
        assert torch.equal(total_norm, ref_norm)
    else:
        torch.testing.assert_close(total_norm, ref_norm, atol=1e-6, rtol=1e-6)
    coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    for (name, p), before in zip(named, orig):
        actual = p.grad if acc is None else acc.get_grad_buffer(name)
        assert torch.equal(actual, before.mul(coef))


@pytest.mark.parametrize("norm_type", [1.0, 2.0, math.inf, "inf", 3.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_clip_grad_norm_matches_torch_reference_cpu(monkeypatch, norm_type, dtype):
    _patch_dist(monkeypatch)
    torch.manual_seed(0)
    named, _, orig = _make_grads([(f"p{i}", s, "cpu", dtype) for i, s in enumerate([(8, 16), (16,), (4, 4)])])

    total_norm = clip_grad_norm(None, named, max_norm=1.0, grad_accumulator=None, norm_type=norm_type)
    _assert_clipped(total_norm, _ref_norm(orig, norm_type), named, None, orig, exact=True)


@cuda_only
@pytest.mark.parametrize("norm_type", [1.0, 2.0, math.inf, 3.0])
def test_clip_grad_norm_fp32_accumulator_flat_and_subset_cuda(monkeypatch, norm_type):
    _patch_dist(monkeypatch)
    torch.manual_seed(1)
    specs = [(f"p{i}", s, "cuda", torch.bfloat16) for i, s in enumerate([(16, 32), (32,), (8, 8)])]
    named, acc, orig = _make_grads(specs, scale=4.0, use_acc=True)
    norm_spy, mul_spy = _spy_foreach(monkeypatch)

    # Full owned set passes the single contiguous buffer to both foreach ops.
    total_norm = clip_grad_norm(None, named, max_norm=1.0, grad_accumulator=acc, norm_type=norm_type)
    for spy in (norm_spy, mul_spy):
        assert spy.call_count == 1
        assert len(spy.call_args.args[0]) == 1 and spy.call_args.args[0][0] is acc._contiguous_fp32_grad_buffer
    _assert_clipped(total_norm, _ref_norm(orig, norm_type), named, acc, orig)

    # Subset falls back to per-parameter grad views and leaves p2 untouched.
    norm_spy.reset_mock()
    mul_spy.reset_mock()
    before = [acc.get_grad_buffer(n).clone() for n, _ in named]
    sub_norm = clip_grad_norm(None, named[:2], max_norm=0.25, grad_accumulator=acc, norm_type=norm_type)
    for spy in (norm_spy, mul_spy):
        assert spy.call_count == 1 and len(spy.call_args.args[0]) == 2
    _assert_clipped(sub_norm, _ref_norm(before[:2], norm_type), named[:2], acc, before[:2], max_norm=0.25)
    assert torch.equal(acc.get_grad_buffer("p2"), before[2])


@cuda_only
def test_clip_grad_norm_mixed_dtypes_without_accumulator(monkeypatch):
    _patch_dist(monkeypatch)
    torch.manual_seed(2)
    specs = [
        ("bf16_0", (8, 8), "cuda", torch.bfloat16),
        ("bf16_1", (4, 8), "cuda", torch.bfloat16),
        ("fp32", (4, 4), "cuda", torch.float32),
    ]
    named, _, orig = _make_grads(specs, scale=5.0)
    _, mul_spy = _spy_foreach(monkeypatch)

    total_norm = clip_grad_norm(None, named, max_norm=1.0, grad_accumulator=None, norm_type=2.0)
    # Scalar dtype must match each CUDA group's tensor dtype to hit the fused multi-tensor kernel.
    assert mul_spy.call_count == 2
    assert all(scalar.dtype == group[0].dtype for call in mul_spy.call_args_list for group, scalar in [call.args])
    _assert_clipped(total_norm, _ref_norm(orig, 2.0), named, None, orig)


@pytest.mark.parametrize("use_acc,with_local", [(False, True), (True, False), (True, True)])
def test_clip_grad_norm_tied_non_owner_rank(monkeypatch, use_acc, with_local):
    if use_acc and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    _patch_dist(monkeypatch, rank=1, all_reduce=(lambda t, group=None, op=None: None if with_local else t.fill_(16.0)))
    torch.manual_seed(3)
    dev, dt = ("cuda", torch.bfloat16) if use_acc else ("cpu", torch.float32)
    specs = ([("p_local0", (4, 4), dev, dt), ("p_local1", (4, 4), dev, dt)] if with_local else []) + [
        ("p_tied", (4, 4), dev, dt)
    ]
    named, acc, orig = _make_grads(specs, scale=4.0, use_acc=use_acc, tied_names=("p_tied",))
    norm_spy, mul_spy = _spy_foreach(monkeypatch)

    total_norm = clip_grad_norm(None, named, max_norm=1.0, grad_accumulator=acc)
    if use_acc:
        # Non-owner tied params must not use flat-buffer norm, while scaling still hits the flat buffer.
        assert norm_spy.call_count == (1 if with_local else 0)
        if with_local:
            assert len(norm_spy.call_args.args[0]) == 2
        assert mul_spy.call_count == 1
        assert len(mul_spy.call_args.args[0]) == 1 and mul_spy.call_args.args[0][0] is acc._contiguous_fp32_grad_buffer
    expected = _ref_norm(orig[:-1], 2.0) if with_local else torch.tensor(4.0, device=dev)
    _assert_clipped(total_norm, expected, named, acc, orig, exact=not use_acc or not with_local)


@cuda_only
@pytest.mark.parametrize("use_accumulator", [False, True])
def test_clip_grad_norm_empty_parameters_inf_norm_cuda(monkeypatch, use_accumulator):
    _patch_dist(monkeypatch)
    acc = FP32GradientAccumulator([]) if use_accumulator else None
    total_norm = clip_grad_norm(None, [], max_norm=1.0, grad_accumulator=acc, norm_type=math.inf)
    assert torch.equal(total_norm, torch.tensor(0.0, device="cuda"))
