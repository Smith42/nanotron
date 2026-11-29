"""Bit-exactness and view-caching tests for coalesced ZeRO collectives."""

import torch

from nanotron import distributed as nt_dist
from nanotron.optim import zero as zero_mod
from nanotron.optim.named_optimizer import NamedOptimizer
from nanotron.optim.zero import ZeroDistributedOptimizer


class _FakePG:
    def __init__(self, size: int, rank: int):
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size


def test_all_gather_coalesced_bit_exact_with_empty_slices(monkeypatch):
    group_size = 3
    # Include a 1-element tensor so ranks 1 and 2 receive empty slices, plus bf16 weights.
    per_rank_inputs = [
        [torch.tensor([1.5, -2.25], dtype=torch.bfloat16), torch.tensor([3.0], dtype=torch.bfloat16)],
        [torch.tensor([4.5, 5.25], dtype=torch.bfloat16), torch.empty(0, dtype=torch.bfloat16)],
        [torch.tensor([-6.0], dtype=torch.bfloat16), torch.empty(0, dtype=torch.bfloat16)],
    ]
    flat_per_rank = [torch._utils._flatten_dense_tensors(xs) for xs in per_rank_inputs]

    def fake_all_gather(out_buffers, in_buffer, group=None, async_op=False):
        assert torch.equal(in_buffer, flat_per_rank[0])
        for dst, src in zip(out_buffers, flat_per_rank):
            assert dst.shape == src.shape and dst.dtype == src.dtype
            dst.copy_(src)
        return None

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    # [param_idx][group_rank]
    out_lists = [
        [torch.zeros_like(per_rank_inputs[r][p]) for r in range(group_size)]
        for p in range(2)
    ]
    nt_dist.all_gather_coalesced(
        output_tensor_lists=out_lists,
        input_tensor_list=per_rank_inputs[0],
        group=_FakePG(group_size, 0),
    )
    for r in range(group_size):
        for p in range(2):
            assert torch.equal(out_lists[p][r], per_rank_inputs[r][p])


def test_all_gather_coalesced_handles_all_empty_rank_slice(monkeypatch):
    # A single 1-element parameter across 2 ranks gives rank 1 a 0-numel flat buffer.
    flat_per_rank = [torch.tensor([7.0], dtype=torch.float32), torch.empty(0, dtype=torch.float32)]

    def fake_all_gather(out_buffers, in_buffer, group=None, async_op=False):
        for dst, src in zip(out_buffers, flat_per_rank):
            assert dst.shape == src.shape
            dst.copy_(src)
        return None

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    out_lists = [[torch.zeros(1), torch.empty(0)]]
    nt_dist.all_gather_coalesced(
        output_tensor_lists=out_lists,
        input_tensor_list=[torch.tensor([7.0])],
        group=_FakePG(2, 0),
    )
    assert torch.equal(out_lists[0][0], torch.tensor([7.0]))
    assert out_lists[0][1].numel() == 0


def test_reduce_scatter_coalesced_bit_exact(monkeypatch):
    group_size = 2
    inputs_per_param = [
        [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])],
        [torch.tensor([5.0]), torch.empty(0)],
    ]
    expected_out = [torch.tensor([10.0, 20.0]), torch.tensor([50.0])]
    expected_flat = torch._utils._flatten_dense_tensors(expected_out)

    def fake_reduce_scatter(out_buf, in_bufs, op=None, group=None, async_op=False):
        assert len(in_bufs) == group_size
        assert out_buf.shape == expected_flat.shape
        out_buf.copy_(expected_flat)
        return None

    monkeypatch.setattr(torch.distributed, "reduce_scatter", fake_reduce_scatter)

    outputs = [torch.zeros(2), torch.zeros(1)]
    nt_dist.reduce_scatter_coalesced(
        output_tensor_list=outputs,
        input_tensor_lists=inputs_per_param,
        group=_FakePG(group_size, 0),
    )
    for got, want in zip(outputs, expected_out):
        assert torch.equal(got, want)


def test_zero_cached_all_gather_views_track_in_place_updates(monkeypatch):
    dp_pg = _FakePG(size=2, rank=0)
    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(zero_mod, "log_rank", lambda *args, **kwargs: None)

    p0 = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16))
    p1 = torch.nn.Parameter(torch.tensor([5.0], dtype=torch.bfloat16))

    captured = []

    def fake_all_gather_coalesced(output_tensor_lists, input_tensor_list, group=None):
        captured.append((output_tensor_lists, input_tensor_list))
        # Simulate rank 1 returning updated shard values into output_tensor_lists[0][1]
        output_tensor_lists[0][1].copy_(torch.tensor([30.0, 40.0], dtype=torch.bfloat16))

    monkeypatch.setattr(nt_dist, "all_gather_coalesced", fake_all_gather_coalesced)

    opt = ZeroDistributedOptimizer(
        named_params_or_groups=[("p0", p0), ("p1", p1)],
        optimizer_builder=lambda groups: NamedOptimizer(
            named_params_or_groups=groups,
            optimizer_builder=lambda pg: torch.optim.SGD(pg, lr=0.1),
        ),
        dp_pg=dp_pg,
    )

    # First call: mutate rank 0's local slice in place and gather
    with torch.no_grad():
        p0[:2].copy_(torch.tensor([10.0, 20.0], dtype=torch.bfloat16))
    opt._all_gather_params()
    assert torch.equal(p0.data, torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.bfloat16))
    assert torch.equal(captured[0][1][0], torch.tensor([10.0, 20.0], dtype=torch.bfloat16))

    # Second call: exact same cached list objects are reused and see new in-place values
    with torch.no_grad():
        p0[:2].copy_(torch.tensor([-1.0, -2.0], dtype=torch.bfloat16))
    opt._all_gather_params()
    assert captured[0][0] is captured[1][0]
    assert captured[0][1] is captured[1][1]
    assert torch.equal(captured[1][1][0], torch.tensor([-1.0, -2.0], dtype=torch.bfloat16))
