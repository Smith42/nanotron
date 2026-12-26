"""Tests for skipping non-finite optimizer steps and failing fast on consecutive NaNs."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import nanotron.trainer as trainer_mod
from nanotron.optim.gradient_accumulator import FP32GradientAccumulator
from nanotron.optim.optimizer_from_gradient_accumulator import OptimizerFromGradientAccumulator
from nanotron.parallel.parameters import NanotronParameter
from nanotron.trainer import DistributedTrainer


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = NanotronParameter(torch.ones(4, 4, dtype=torch.bfloat16))

    def get_named_params_with_correct_tied(self):
        return [("w", self.w)]

    def get_tbi_logs(self, non_blocking=True):
        return None


def _make_stub_trainer(monkeypatch, *, clip_grad=1.0, use_fp32_acc=True, world_size=1):
    model = _TinyModel()
    named = [("w", model.w)]
    if use_fp32_acc:
        from nanotron.optim.named_optimizer import NamedOptimizer

        optimizer = OptimizerFromGradientAccumulator(
            gradient_accumulator_builder=lambda nps: FP32GradientAccumulator(nps),
            named_params_or_groups=named,
            optimizer_builder=lambda groups: NamedOptimizer(
                named_params_or_groups=groups,
                optimizer_builder=lambda params: torch.optim.SGD(params, lr=0.1),
            ),
        )
        grad_acc = optimizer.gradient_accumulator
    else:
        optimizer = torch.optim.SGD([model.w], lr=0.1)
        grad_acc = None

    lr_scheduler = MagicMock()
    world_pg = SimpleNamespace(size=lambda: world_size)
    dp_pg = SimpleNamespace(size=lambda: 1)
    parallel_context = SimpleNamespace(
        world_pg=world_pg, dp_pg=dp_pg, dp_cp_pg=dp_pg, mp_pg=dp_pg, pp_pg=dp_pg, context_parallel_size=1
    )

    stub = object.__new__(DistributedTrainer)
    stub.config = SimpleNamespace(
        general=SimpleNamespace(ignore_sanity_checks=True),
        optimizer=SimpleNamespace(clip_grad=clip_grad),
        checkpoints=SimpleNamespace(load_optimizer=False),
    )
    stub.parallel_context = parallel_context
    stub.model = model
    stub.unwrapped_model = model
    stub.optimizer = optimizer
    stub.grad_accumulator = grad_acc
    stub.lr_scheduler = lr_scheduler
    stub.init_checkpoint_path = None
    stub.initial_iter_step = 1
    stub.iteration_step = 10
    stub.n_micro_batches_per_batch = 1
    stub._consecutive_nonfinite_steps = 0
    stub.post_train_step = MagicMock()

    monkeypatch.setattr(trainer_mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(trainer_mod.dist, "all_reduce", lambda t, group=None, op=None, async_op=False: None)
    monkeypatch.setattr(trainer_mod, "sync_gradients_across_dp", lambda **kwargs: None)
    monkeypatch.setattr(trainer_mod, "sync_tied_weights_gradients", lambda **kwargs: None)
    monkeypatch.setattr(trainer_mod, "log_memory", lambda **kwargs: None)
    stub._logged = []
    monkeypatch.setattr(trainer_mod, "log_rank", lambda msg, **kwargs: stub._logged.append(msg))
    return stub


def _run_step(stub, *, grad_value: float, loss_value: float = 1.0):
    def fake_tbi(model, pg, batch, nb_microbatches, grad_accumulator):
        if grad_accumulator is not None:
            grad_accumulator.get_grad_buffer("w").fill_(grad_value)
            for fp32_param, grad_view in grad_accumulator._param_grad_bindings:
                fp32_param.grad = grad_view
            model.w.grad = torch.full_like(model.w, grad_value)
        else:
            model.w.grad = torch.full_like(model.w, grad_value)
        return [{"loss": torch.tensor(loss_value)}]

    stub.pipeline_engine = SimpleNamespace(train_batch_iter=fake_tbi)
    return stub.training_step(iter([{}]))


@pytest.mark.parametrize("bad_grad", [float("nan"), float("inf")])
def test_nonfinite_grad_skips_step_preserves_weights_and_recovers(monkeypatch, bad_grad):
    stub = _make_stub_trainer(monkeypatch, clip_grad=1.0, use_fp32_acc=True)
    w_before = stub.model.w.detach().clone()

    _run_step(stub, grad_value=bad_grad, loss_value=float("nan"))

    assert torch.equal(stub.model.w, w_before)
    assert stub.lr_scheduler.step.call_count == 0
    assert stub._consecutive_nonfinite_steps == 1
    assert stub.model.w.grad is None
    assert torch.equal(stub.grad_accumulator._contiguous_fp32_grad_buffer, torch.zeros_like(stub.grad_accumulator._contiguous_fp32_grad_buffer))

    # Next finite step updates weights cleanly and resets consecutive counter.
    stub.iteration_step += 1
    _run_step(stub, grad_value=0.5, loss_value=0.5)
    assert not torch.equal(stub.model.w, w_before)
    assert torch.isfinite(stub.model.w).all()
    assert stub.lr_scheduler.step.call_count == 1
    assert stub._consecutive_nonfinite_steps == 0


def test_consecutive_nonfinite_steps_abort_fast(monkeypatch):
    stub = _make_stub_trainer(monkeypatch, clip_grad=1.0, use_fp32_acc=True)
    w_before = stub.model.w.detach().clone()

    for step in range(1, DistributedTrainer._MAX_CONSECUTIVE_NONFINITE_STEPS):
        stub.iteration_step = step
        _run_step(stub, grad_value=float("nan"), loss_value=float("nan"))
        assert torch.equal(stub.model.w, w_before)

    stub.iteration_step = DistributedTrainer._MAX_CONSECUTIVE_NONFINITE_STEPS
    with pytest.raises(RuntimeError, match="consecutive non-finite"):
        _run_step(stub, grad_value=float("nan"), loss_value=float("nan"))
    assert torch.equal(stub.model.w, w_before)


def test_world_allreduce_syncs_nonfinite_decision_across_ranks(monkeypatch):
    stub = _make_stub_trainer(monkeypatch, clip_grad=1.0, use_fp32_acc=False, world_size=4)
    w_before = stub.model.w.detach().clone()

    # Simulate another rank reporting non-finite (all_reduce MIN sets local 1 -> 0).
    def fake_all_reduce(t, group=None, op=None, async_op=False):
        if group is stub.parallel_context.world_pg and t.dtype == torch.int32:
            t.zero_()
        return None

    monkeypatch.setattr(trainer_mod.dist, "all_reduce", fake_all_reduce)
    _run_step(stub, grad_value=0.5, loss_value=0.5)

    assert torch.equal(stub.model.w, w_before)
    assert stub.lr_scheduler.step.call_count == 0
    assert stub._consecutive_nonfinite_steps == 1


def test_nonfinite_loss_skips_when_clip_grad_is_none(monkeypatch):
    stub = _make_stub_trainer(monkeypatch, clip_grad=None, use_fp32_acc=False)
    w_before = stub.model.w.detach().clone()
    wait_mock = MagicMock()
    monkeypatch.setattr(trainer_mod.dist, "all_reduce", lambda t, group=None, op=None, async_op=False: SimpleNamespace(wait=wait_mock) if async_op else None)

    _run_step(stub, grad_value=0.5, loss_value=float("nan"))

    assert torch.equal(stub.model.w, w_before)
    assert stub.lr_scheduler.step.call_count == 0
    assert wait_mock.call_count == 1
    assert any("Skipping optimizer step" in msg for msg in stub._logged)


def test_non_last_pp_rank_participates_in_world_allreduce_when_clip_grad_is_none(monkeypatch):
    stub = _make_stub_trainer(monkeypatch, clip_grad=None, use_fp32_acc=False, world_size=4)
    w_before = stub.model.w.detach().clone()
    world_sync_calls = []

    def fake_all_reduce(t, group=None, op=None, async_op=False):
        if group is stub.parallel_context.world_pg and t.dtype == torch.int32:
            world_sync_calls.append(int(t.item()))
            t.zero_()
        return None

    monkeypatch.setattr(trainer_mod.dist, "all_reduce", fake_all_reduce)

    def fake_tbi(model, pg, batch, nb_microbatches, grad_accumulator):
        model.w.grad = torch.full_like(model.w, 0.5)
        return [{"loss": None}]

    stub.pipeline_engine = SimpleNamespace(train_batch_iter=fake_tbi)
    stub.training_step(iter([{}]))

    assert world_sync_calls == [1]
    assert torch.equal(stub.model.w, w_before)
    assert stub.lr_scheduler.step.call_count == 0
    assert stub._consecutive_nonfinite_steps == 1
