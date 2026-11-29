"""End-to-end tests for ZeroDistributedOptimizer._all_gather_params."""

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


def _make_zero_opt(named_params, dp_size: int):
    return ZeroDistributedOptimizer(
        named_params_or_groups=named_params,
        optimizer_builder=lambda groups: NamedOptimizer(
            named_params_or_groups=groups,
            optimizer_builder=lambda pg: torch.optim.SGD(pg, lr=0.1),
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
