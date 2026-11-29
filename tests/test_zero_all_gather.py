"""End-to-end tests for ZeroDistributedOptimizer._all_gather_params."""

import pytest
import torch

from nanotron import distributed as nt_dist
from nanotron.optim import zero as zero_mod
from nanotron.optim.named_optimizer import NamedOptimizer
from nanotron.optim.zero import ZeroDistributedOptimizer


class _FakePG:
    def __init__(self, size: int):
        self._size = size

    def size(self) -> int:
        return self._size


def _make_zero_opt(named_params, dp_size: int, lr: float = 0.1):
    return ZeroDistributedOptimizer(
        named_params_or_groups=named_params,
        optimizer_builder=lambda groups: NamedOptimizer(
            named_params_or_groups=groups,
            optimizer_builder=lambda pg: torch.optim.SGD(pg, lr=lr),
        ),
        dp_pg=_FakePG(dp_size),
    )


def test_zero_all_gather_params_bit_exact_and_cached(monkeypatch):
    monkeypatch.setattr(zero_mod, "log_rank", lambda *args, **kwargs: None)

    # dp_size=3 with sizes (2, 1): rank 0 owns [p0[0], p1[0]], rank 1 owns [p0[1]], rank 2 owns [].
    p0 = torch.nn.Parameter(torch.tensor([1.5, 0.0], dtype=torch.bfloat16))
    p1 = torch.nn.Parameter(torch.tensor([3.0], dtype=torch.bfloat16))

    rank1_values = [torch.tensor([4.5], dtype=torch.bfloat16), torch.tensor([-6.0], dtype=torch.bfloat16)]
    sent_inputs = []

    def fake_all_gather(output_buffers, input_buffer, group=None):
        sent_inputs.append(input_buffer.clone())
        assert [b.shape for b in output_buffers] == [(2,), (1,), (0,)]
        assert all(b.dtype == torch.bfloat16 for b in output_buffers)
        # Put sentinels in rank 0's receive slot to prove local slices are not copied back over themselves.
        output_buffers[0].fill_(99.0)
        output_buffers[1].copy_(rank1_values[len(sent_inputs) - 1])

    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(nt_dist, "all_gather", fake_all_gather)

    opt = _make_zero_opt([("p0", p0), ("p1", p1)], dp_size=3)
    opt._all_gather_params()
    assert torch.equal(sent_inputs[0], torch.tensor([1.5, 3.0], dtype=torch.bfloat16))
    assert torch.equal(p0.data, torch.tensor([1.5, 4.5], dtype=torch.bfloat16))
    assert torch.equal(p1.data, torch.tensor([3.0], dtype=torch.bfloat16))

    # In-place updates to local slices are seen on the next step through the cached views.
    with torch.no_grad():
        p0[:1].fill_(-2.25)
        p1[:1].fill_(7.5)
    opt._all_gather_params()
    assert torch.equal(sent_inputs[1], torch.tensor([-2.25, 7.5], dtype=torch.bfloat16))
    assert torch.equal(p0.data, torch.tensor([-2.25, -6.0], dtype=torch.bfloat16))
    assert torch.equal(p1.data, torch.tensor([7.5], dtype=torch.bfloat16))

    # All-empty local rank (rank 2) sends a 0-numel buffer and receives both other ranks' shards.
    p0_r2 = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    p1_r2 = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))

    def fake_all_gather_r2(output_buffers, input_buffer, group=None):
        assert input_buffer.numel() == 0 and input_buffer.dtype == torch.bfloat16
        output_buffers[0].copy_(torch.tensor([1.5, 3.0], dtype=torch.bfloat16))
        output_buffers[1].copy_(torch.tensor([4.5], dtype=torch.bfloat16))

    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 2)
    monkeypatch.setattr(nt_dist, "all_gather", fake_all_gather_r2)

    opt_r2 = _make_zero_opt([("p0", p0_r2), ("p1", p1_r2)], dp_size=3)
    opt_r2._all_gather_params()
    assert torch.equal(p0_r2.data, torch.tensor([1.5, 4.5], dtype=torch.bfloat16))
    assert torch.equal(p1_r2.data, torch.tensor([3.0], dtype=torch.bfloat16))


def test_zero_all_gather_step_and_guards(monkeypatch):
    monkeypatch.setattr(zero_mod, "log_rank", lambda *args, **kwargs: None)
    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 0)

    # Full step() through SlicedFlatTensor on 2D multi-group parameters.
    w0 = torch.nn.Parameter(torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.bfloat16))
    w1 = torch.nn.Parameter(torch.tensor([[10.0, 12.0]], dtype=torch.bfloat16))
    w0.grad = torch.ones_like(w0)
    w1.grad = torch.ones_like(w1)

    sent = []

    def fake_all_gather(output_buffers, input_buffer, group=None):
        sent.append(input_buffer.clone())
        output_buffers[0].fill_(99.0)
        output_buffers[1].copy_(torch.tensor([5.5, 7.5, 11.5], dtype=torch.bfloat16))

    monkeypatch.setattr(nt_dist, "all_gather", fake_all_gather)
    opt = _make_zero_opt([{"named_params": [("w0", w0)]}, {"named_params": [("w1", w1)]}], dp_size=2, lr=0.5)
    opt.step()
    assert torch.equal(sent[0], torch.tensor([1.5, 3.5, 9.5], dtype=torch.bfloat16))
    assert torch.equal(w0.data, torch.tensor([[1.5, 3.5], [5.5, 7.5]], dtype=torch.bfloat16))
    assert torch.equal(w1.data, torch.tensor([[9.5, 11.5]], dtype=torch.bfloat16))

    # Early-return guards: dp=1, frozen params, and 0-numel params never invoke dist.all_gather.
    def fail_if_called(*args, **kwargs):
        raise AssertionError("dist.all_gather should not be called")

    monkeypatch.setattr(nt_dist, "all_gather", fail_if_called)
    _make_zero_opt([("p", torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16)))], dp_size=1)._all_gather_params()
    _make_zero_opt(
        [("frozen", torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16), requires_grad=False))], dp_size=2
    )._all_gather_params()
    _make_zero_opt(
        [("empty", torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)))], dp_size=2
    )._all_gather_params()

    # Mismatched parameter dtypes fail eagerly in __init__ when dp > 1.
    with pytest.raises(AssertionError):
        _make_zero_opt(
            [
                ("bf16", torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))),
                ("fp32", torch.nn.Parameter(torch.ones(2, dtype=torch.float32))),
            ],
            dp_size=2,
        )
