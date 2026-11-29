"""Tests for ZeroDistributedOptimizer._all_gather_params."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as torch_dist
import torch.multiprocessing as mp

from nanotron import distributed as nt_dist
from nanotron.optim import zero as zero_mod
from nanotron.optim.named_optimizer import NamedOptimizer
from nanotron.optim.zero import ZeroDistributedOptimizer
from nanotron.parallel.parameters import NanotronParameter


def _make_zero_opt(named_params, dp_pg, lr: float = 0.5):
    return ZeroDistributedOptimizer(
        named_params_or_groups=named_params,
        optimizer_builder=lambda groups: NamedOptimizer(
            named_params_or_groups=groups,
            optimizer_builder=lambda pg: torch.optim.SGD(pg, lr=lr),
        ),
        dp_pg=dp_pg,
    )


def _gloo_worker(rank: int, world_size: int, store_path: str):
    torch_dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=world_size)
    try:
        # dp=3, numels (2, 1): rank 0 owns 2 elems, rank 1 owns 1 (padded), rank 2 owns 0 (all-empty).
        w0 = NanotronParameter(torch.tensor([[2.0, 4.0]], dtype=torch.bfloat16))
        w1 = NanotronParameter(torch.tensor([[6.0]], dtype=torch.bfloat16))
        ref_w0, ref_w1 = w0.detach().clone().requires_grad_(), w1.detach().clone().requires_grad_()

        opt = _make_zero_opt([{"named_params": [("w0", w0)]}, {"named_params": [("w1", w1)]}], torch_dist.group.WORLD)
        ref_opt = torch.optim.SGD([ref_w0, ref_w1], lr=0.5)

        for scale in (1.0, -0.5):
            ((w0 * scale).sum() + (w1 * (scale + 2.0)).sum()).backward()
            ((ref_w0 * scale).sum() + (ref_w1 * (scale + 2.0)).sum()).backward()
            opt.step()
            opt.zero_grad()
            ref_opt.step()
            ref_opt.zero_grad()
            assert torch.equal(w0.data, ref_w0.data) and torch.equal(w1.data, ref_w1.data)
    finally:
        torch_dist.destroy_process_group()


def test_zero_all_gather_gloo_multirank(tmp_path):
    mp.spawn(_gloo_worker, args=(3, str(tmp_path / "store")), nprocs=3, join=True)


def test_zero_all_gather_local_skip_and_guards(monkeypatch):
    monkeypatch.setattr(zero_mod, "log_rank", lambda *a, **kw: None)
    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 0)
    fake_pg = lambda n: SimpleNamespace(size=lambda: n)  # noqa: E731

    # dp=3, sizes (2, 1) -> max_numel=2. Sentinels verify local rank, padded tail, and empty rank 2 are ignored.
    p0 = torch.nn.Parameter(torch.tensor([1.5, 0.0], dtype=torch.bfloat16))
    p1 = torch.nn.Parameter(torch.tensor([3.0], dtype=torch.bfloat16))

    def fake_all_gather(output_tensor, input_tensor, group=None):
        assert input_tensor.shape == (2,) and output_tensor.shape == (6,)
        assert input_tensor.data_ptr() == output_tensor.data_ptr()
        assert torch.equal(input_tensor, torch.tensor([1.5, 3.0], dtype=torch.bfloat16))
        output_tensor.copy_(torch.tensor([99.0, 99.0, 4.5, 77.0, 88.0, 88.0], dtype=torch.bfloat16))

    monkeypatch.setattr(nt_dist, "all_gather_into_tensor", fake_all_gather)
    _make_zero_opt([("p0", p0), ("p1", p1)], fake_pg(3))._all_gather_params()
    assert torch.equal(p0.data, torch.tensor([1.5, 4.5], dtype=torch.bfloat16))
    assert torch.equal(p1.data, torch.tensor([3.0], dtype=torch.bfloat16))

    # dp=2, numels (5, 2) on rank 1 -> non-zero in-place slot offset, padded tail, rank-1 skip, and mixed unpack [3, 1].
    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 1)
    q0 = torch.nn.Parameter(torch.tensor([0.0, 0.0, 0.0, 5.0, 6.0], dtype=torch.bfloat16))
    q1 = torch.nn.Parameter(torch.tensor([0.0, 7.0], dtype=torch.bfloat16))

    def fake_all_gather_multi(output_tensor, input_tensor, group=None):
        assert input_tensor.shape == (4,) and output_tensor.shape == (8,)
        assert input_tensor.data_ptr() == output_tensor.data_ptr() + 4 * output_tensor.element_size()
        assert torch.equal(input_tensor, torch.tensor([5.0, 6.0, 7.0, 0.0], dtype=torch.bfloat16))
        output_tensor.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0, 99.0, 99.0, 99.0, 88.0], dtype=torch.bfloat16))

    monkeypatch.setattr(nt_dist, "all_gather_into_tensor", fake_all_gather_multi)
    _make_zero_opt([("q0", q0), ("q1", q1)], fake_pg(2))._all_gather_params()
    assert torch.equal(q0.data, torch.tensor([1.0, 2.0, 3.0, 5.0, 6.0], dtype=torch.bfloat16))
    assert torch.equal(q1.data, torch.tensor([4.0, 7.0], dtype=torch.bfloat16))

    # Early-return guards: dp=1, frozen params, and 0-numel params never invoke the collective.
    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(nt_dist, "all_gather_into_tensor", lambda *a, **kw: pytest.fail("collective called"))
    _make_zero_opt([("p", torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16)))], fake_pg(1))._all_gather_params()
    _make_zero_opt(
        [("frozen", torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16), requires_grad=False))], fake_pg(2)
    )._all_gather_params()
    _make_zero_opt(
        [("empty", torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)))], fake_pg(2)
    )._all_gather_params()

    # Mismatched parameter dtypes fail eagerly in __init__ when dp > 1.
    with pytest.raises(AssertionError):
        _make_zero_opt(
            [
                ("bf16", torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))),
                ("fp32", torch.nn.Parameter(torch.ones(2, dtype=torch.float32))),
            ],
            fake_pg(2),
        )
