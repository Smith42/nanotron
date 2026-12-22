from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nanotron import distributed as dist
from nanotron import trainer as trainer_mod
from nanotron.config import ParallelismArgs, RandomInit, TensorParallelLinearMode
from nanotron.parallel import tied_parameters as tied_params_mod
from nanotron.parallel.parameters import NanotronParameter


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)

    def init_model_randomly(self, config):
        pass


@pytest.mark.parametrize(
    ("tp_size", "tp_mode", "expected_reduce_op"),
    [
        (1, TensorParallelLinearMode.ALL_REDUCE, None),
        (2, TensorParallelLinearMode.ALL_REDUCE, dist.ReduceOp.AVG),
        (2, TensorParallelLinearMode.REDUCE_SCATTER, dist.ReduceOp.SUM),
    ],
)
def test_mark_unsharded_params_reduce_op_across_tp(monkeypatch, tp_size, tp_mode, expected_reduce_op):
    model = _DummyModel()
    tp_ranks = list(range(tp_size))
    tp_pg = SimpleNamespace(size=lambda: tp_size)
    parallel_context = SimpleNamespace(
        tp_pg=tp_pg,
        world_pg="world",
        get_local_ranks=lambda world_rank: {"dp": 0},
    )
    monkeypatch.setattr(trainer_mod.dist, "get_process_group_ranks", lambda pg: tp_ranks)
    monkeypatch.setattr(trainer_mod.dist, "get_rank", lambda pg: 0)
    monkeypatch.setattr(
        "nanotron.parallel.tied_parameters.dist.get_rank",
        lambda pg: 0,
    )

    parallel_config = ParallelismArgs(dp=1, pp=1, tp=tp_size, tp_mode=tp_mode)
    trainer_mod.mark_unsharded_params_as_tied_across_tp(model, parallel_context, parallel_config)

    param = model.proj.weight
    assert isinstance(param, NanotronParameter)
    assert param.is_tied
    assert param.get_tied_info().reduce_op == expected_reduce_op


def test_random_init_broadcasts_tied_params_from_rank_zero(monkeypatch):
    model = _DummyModel()
    param = NanotronParameter(model.proj.weight)
    param.mark_as_tied(name="proj.weight", global_ranks=(2, 3), reduce_op=dist.ReduceOp.AVG, root_module=model)
    model.proj.weight = param

    calls = []
    monkeypatch.setattr(trainer_mod.dist, "all_reduce", lambda tensor, op, group: calls.append(("all_reduce", group, op)))
    monkeypatch.setattr(
        trainer_mod.dist, "broadcast", lambda tensor, src, group: calls.append(("broadcast", group, src))
    )
    monkeypatch.setattr(trainer_mod, "log_rank", lambda *args, **kwargs: None)

    stub = trainer_mod.DistributedTrainer.__new__(trainer_mod.DistributedTrainer)
    stub.init_checkpoint_path = None
    stub.config = SimpleNamespace(model=SimpleNamespace(init_method=RandomInit(std=0.02)))
    stub.parallel_context = SimpleNamespace(
        context_parallel_size=1,
        dp_pg="dp_pg",
        world_ranks_to_pg={(2, 3): "tp_pg_1"},
    )

    stub._load_model_checkpoint(model)

    assert ("all_reduce", "dp_pg", dist.ReduceOp.AVG) in calls
    assert ("broadcast", "tp_pg_1", 2) in calls
    assert not any(kind == "all_reduce" and grp == "tp_pg_1" for kind, grp, _ in calls)


def test_sync_tied_weights_gradients_splits_mixed_dtypes(monkeypatch):
    model = nn.Module()
    bf16_param = NanotronParameter(torch.zeros(4, dtype=torch.bfloat16))
    fp32_param = NanotronParameter(torch.zeros(4, dtype=torch.float32))
    bf16_param.mark_as_tied(name="norm", global_ranks=(0, 1), reduce_op=dist.ReduceOp.AVG, root_module=model)
    fp32_param.mark_as_tied(name="router", global_ranks=(0, 1), reduce_op=dist.ReduceOp.AVG, root_module=model)
    bf16_param.grad = torch.ones_like(bf16_param)
    fp32_param.grad = torch.ones_like(fp32_param)
    model.register_parameter("norm", bf16_param)
    model.register_parameter("router", fp32_param)

    calls = []
    monkeypatch.setattr(
        tied_params_mod.dist,
        "all_reduce_coalesced",
        lambda tensors, op, group: calls.append((group, op, [t.dtype for t in tensors])),
    )
    monkeypatch.setattr(tied_params_mod, "log_rank", lambda *args, **kwargs: None)

    parallel_context = SimpleNamespace(
        world_pg=SimpleNamespace(size=lambda: 2),
        world_ranks_to_pg={(0, 1): "tp_pg"},
    )
    tied_params_mod.sync_tied_weights_gradients(model, parallel_context, grad_accumulator=None)

    assert calls == [
        ("tp_pg", dist.ReduceOp.AVG, [torch.bfloat16]),
        ("tp_pg", dist.ReduceOp.AVG, [torch.float32]),
    ]
