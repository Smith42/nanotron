"""CPU regression tests for ZeRO-1 cross-DP optimizer and LR-scheduler resume."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nanotron import distributed as dist
from nanotron.optim.named_optimizer import NamedOptimizer
from nanotron.optim.optimizer_from_gradient_accumulator import OptimizerFromGradientAccumulator
from nanotron.optim.zero import ZeroDistributedOptimizer, extract_parallel_ranks_from_shard_path
from nanotron.serialize.optimizer import load_lr_scheduler, load_optimizer, save_lr_scheduler, save_optimizer


class _FakePG:
    def __init__(self, rank: int, size: int):
        self.rank = rank
        self._size = size

    def size(self) -> int:
        return self._size


class _CpuGradAccum:
    def __init__(self, named_params):
        self.fp32 = {
            name: param.detach().float().clone().requires_grad_(True) for name, param in named_params
        }

    def get_parameter_for_optimizer(self, name: str) -> torch.Tensor:
        return self.fp32[name]

    def state_dict(self):
        return dict(self.fp32)

    def load_state_dict(self, state_dict):
        assert set(state_dict.keys()) == set(self.fp32.keys())
        with torch.no_grad():
            for name, buf in self.fp32.items():
                buf.copy_(state_dict[name])

    def step(self):
        pass

    def zero_grad(self):
        pass


def _fake_parallel_context(dp_rank: int, dp_size: int):
    one = _FakePG(0, 1)
    dp = _FakePG(dp_rank, dp_size)
    return SimpleNamespace(
        pp_pg=one,
        tp_pg=one,
        ep_pg=one,
        dp_pg=dp,
        dp_cp_pg=dp,
        world_pg=dp,
        expert_parallel_size=1,
    )


def _make_zero1_optimizer(params, dp_pg, with_grad_accum: bool):
    groups = [{"named_params": [(name, p)], "lr": 1e-3} for name, p in params.items()]
    if with_grad_accum:
        builder = lambda g: OptimizerFromGradientAccumulator(
            gradient_accumulator_builder=_CpuGradAccum,
            named_params_or_groups=g,
            optimizer_builder=lambda ng: NamedOptimizer(ng, torch.optim.AdamW),
        )
    else:
        builder = lambda g: NamedOptimizer(g, torch.optim.AdamW)
    return ZeroDistributedOptimizer(groups, builder, dp_pg=dp_pg)


def test_extract_parallel_ranks_accepts_optional_exp_suffix():
    assert extract_parallel_ranks_from_shard_path(
        Path("optimizer_pp-1-of-2_dp-3-of-4_tp-0-of-2_exp-0-of-1.pt"), is_zero1=True
    ) == (1, 3, 0)
    assert extract_parallel_ranks_from_shard_path(
        Path("optimizer_pp-0-of-1_dp-1-of-2_tp-0-of-1.pt"), is_zero1=True
    ) == (0, 1, 0)


@pytest.mark.parametrize("src_dp,dst_dp", [(2, 1), (1, 2), (2, 3)])
@pytest.mark.parametrize("with_grad_accum", [False, True])
def test_zero1_dp_reshard_roundtrip_cpu(tmp_path, monkeypatch, src_dp, dst_dp, with_grad_accum):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0 if group is None else group.rank)
    monkeypatch.setattr("nanotron.optim.zero.log_rank", lambda *args, **kwargs: None)

    torch.manual_seed(0)
    # Include scalar (numel=1), odd, and even shapes so higher DP ranks skip empty slices.
    shapes = {"scalar": (1,), "odd": (5,), "matrix": (3, 4)}
    ref_init = {name: torch.randn(shape) for name, shape in shapes.items()}
    ref_grad = {name: torch.randn(shape) for name, shape in shapes.items()}

    # Reference unsharded state after 2 AdamW steps.
    ref_params = {name: torch.nn.Parameter(t.clone()) for name, t in ref_init.items()}
    ref_opt = torch.optim.AdamW([{"params": [p], "lr": 1e-3} for p in ref_params.values()])
    for _ in range(2):
        for name, p in ref_params.items():
            p.grad = ref_grad[name].clone()
        ref_opt.step()
    ref_states = {name: ref_opt.state[p] for name, p in ref_params.items()}

    # Save ZeRO-1 checkpoint from src_dp ranks.
    for rank in range(src_dp):
        pc = _fake_parallel_context(rank, src_dp)
        params = {name: torch.nn.Parameter(t.clone()) for name, t in ref_init.items()}
        opt = _make_zero1_optimizer(params, pc.dp_pg, with_grad_accum)
        for _ in range(2):
            for name, p in params.items():
                if rank not in opt.param_name_to_dp_rank_offsets[name]:
                    continue
                s, e = opt.param_name_to_dp_rank_offsets[name][rank]
                if with_grad_accum:
                    opt.optimizer.gradient_accumulator.fp32[name].grad = ref_grad[name].view(-1)[s:e].clone()
                else:
                    p.grad = ref_grad[name].clone()
            # Step local inner optimizer without all-gather (unit testing CPU checkpoint state).
            opt.optimizer.step()
        save_optimizer(opt, pc, tmp_path)

    # Load into dst_dp ranks strictly on CPU and verify bit-exact recovery.
    for rank in range(dst_dp):
        pc = _fake_parallel_context(rank, dst_dp)
        params = {name: torch.nn.Parameter(torch.zeros_like(t)) for name, t in ref_init.items()}
        loaded = _make_zero1_optimizer(params, pc.dp_pg, with_grad_accum)
        load_optimizer(loaded, pc, tmp_path, map_location="cpu")

        sd = loaded.state_dict()
        name_to_idx = {name: idx for idx, name in sd["names"].items()}
        expected_names = {
            name for name in shapes if rank in loaded.param_name_to_dp_rank_offsets[name]
        }
        assert set(name_to_idx) == expected_names
        for name in expected_names:
            s, e = loaded.param_name_to_dp_rank_offsets[name][rank]
            st = sd["state"][name_to_idx[name]]
            assert st["exp_avg"].device.type == "cpu"
            torch.testing.assert_close(st["exp_avg"], ref_states[name]["exp_avg"].view(-1)[s:e])
            torch.testing.assert_close(st["exp_avg_sq"], ref_states[name]["exp_avg_sq"].view(-1)[s:e])
            torch.testing.assert_close(st["step"], ref_states[name]["step"])
            if with_grad_accum:
                torch.testing.assert_close(
                    sd["gradient_accumulator"][name], ref_params[name].detach().view(-1)[s:e]
                )


def test_zero1_dp_reshard_fails_on_missing_shard(tmp_path, monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0 if group is None else group.rank)
    monkeypatch.setattr("nanotron.optim.zero.log_rank", lambda *args, **kwargs: None)

    pc_src0 = _fake_parallel_context(0, 2)
    params = {"w": torch.nn.Parameter(torch.ones(4))}
    opt = _make_zero1_optimizer(params, pc_src0.dp_pg, False)
    params["w"].grad = torch.ones(4)
    opt.optimizer.step()
    save_optimizer(opt, pc_src0, tmp_path)  # deliberately omit dp rank 1

    pc_dst = _fake_parallel_context(0, 1)
    dst_opt = _make_zero1_optimizer({"w": torch.nn.Parameter(torch.zeros(4))}, pc_dst.dp_pg, False)
    with pytest.raises(AssertionError, match="Expected 2 DP shards"):
        load_optimizer(dst_opt, pc_dst, tmp_path, map_location="cpu")


def test_load_lr_scheduler_falls_back_across_dp_for_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0 if group is None else group.rank)

    opt_src = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    sched_src = torch.optim.lr_scheduler.LambdaLR(opt_src, lambda step: 0.5**step)
    for _ in range(3):
        opt_src.step()
        sched_src.step()
    save_lr_scheduler(sched_src, is_zero=True, parallel_context=_fake_parallel_context(0, 2), root_folder=tmp_path)

    opt_dst = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    sched_dst = torch.optim.lr_scheduler.LambdaLR(opt_dst, lambda step: 0.5**step)
    load_lr_scheduler(sched_dst, is_zero=True, parallel_context=_fake_parallel_context(0, 1), root_folder=tmp_path)
    assert sched_dst.last_epoch == 3
    assert opt_dst.param_groups[0]["lr"] == pytest.approx(1e-3 * 0.5**3)
