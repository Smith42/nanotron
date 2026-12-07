"""CPU regression coverage for checkpoint scheduler restoration."""

from copy import deepcopy

import pytest
import torch

from nanotron.config import LRSchedulerArgs
from nanotron.optim.named_optimizer import NamedOptimizer
from nanotron.serialize import optimizer as serialization


@pytest.mark.parametrize("saved_step", [2, 6])
@pytest.mark.parametrize("scheduler_kind", ["torch", "nanotron"])
def test_resume_preserves_scheduler_and_learning_rates(tmp_path, monkeypatch, saved_step, scheduler_kind):
    if scheduler_kind == "nanotron":
        if not torch.cuda.is_available():
            pytest.skip("Nanotron builder imports FlashAttention, which initializes CUDA")
        from nanotron.helpers import lr_scheduler_builder

        monkeypatch.setattr("nanotron.helpers.log_rank", lambda *args, **kwargs: None)
    else:
        def lr_scheduler_builder(optimizer, args, total_training_steps):
            return torch.optim.lr_scheduler.LambdaLR(
                optimizer.get_base_optimizer(), lambda step: min(step / 4, 1)
            )

    def make_optimizer():
        groups = []
        for name, lr in [("a", 0.001), ("b", 0.002)]:
            param = torch.nn.Parameter(torch.zeros(1))
            param.grad = torch.ones_like(param)
            groups.append({"named_params": [(name, param)], "lr": lr})
        return NamedOptimizer(groups, torch.optim.AdamW)

    args = LRSchedulerArgs(
        learning_rate=0.001,
        lr_warmup_steps=4,
        lr_warmup_style="linear",
        lr_decay_style="cosine",
        min_decay_lr=0.00001,
    )
    optimizer = make_optimizer()
    scheduler = lr_scheduler_builder(optimizer, args, total_training_steps=10)
    for _ in range(saved_step):
        optimizer.step()
        scheduler.step()

    checkpoint = tmp_path / "lr_scheduler"
    checkpoint.mkdir()
    torch.save(scheduler.state_dict(), checkpoint / "scheduler.pt")
    monkeypatch.setattr(serialization, "lr_scheduler_filename", lambda *args: "scheduler.pt")

    # Match the trainer: load the optimizer, construct the scheduler, then restore it.
    resumed_optimizer = make_optimizer()
    resumed_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    resumed = lr_scheduler_builder(resumed_optimizer, args, total_training_steps=10)
    serialization.load_lr_scheduler(resumed, False, None, tmp_path)

    assert resumed.state_dict() == scheduler.state_dict()
    for step in range(saved_step, 11):
        assert resumed.last_epoch == scheduler.last_epoch == step
        assert resumed.get_last_lr() == scheduler.get_last_lr()
        assert [group["lr"] for group in resumed_optimizer.param_groups] == scheduler.get_last_lr()
        if step < 10:
            optimizer.step()
            scheduler.step()
            resumed_optimizer.step()
            resumed.step()


@pytest.mark.parametrize("bad", [-1, True, 1.5, None])
def test_lr_decay_tail_steps_rejects_invalid(bad):
    with pytest.raises(ValueError, match="lr_decay_tail_steps"):
        LRSchedulerArgs(
            learning_rate=3e-4,
            lr_warmup_style="linear",
            lr_decay_style="cosine",
            min_decay_lr=3e-5,
            lr_decay_tail_steps=bad,
        )


def test_cosine_with_linear_tail_to_zero(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("Nanotron builder imports FlashAttention, which initializes CUDA")
    from nanotron.helpers import lr_scheduler_builder

    monkeypatch.setattr("nanotron.helpers.log_rank", lambda *args, **kwargs: None)

    args = LRSchedulerArgs(
        learning_rate=3e-4,
        lr_warmup_steps=2000,
        lr_warmup_style="linear",
        lr_decay_style="cosine",
        min_decay_lr=3e-5,
        lr_decay_tail_steps=2000,
    )
    opt = NamedOptimizer(
        [{"named_params": [("a", torch.nn.Parameter(torch.zeros(1)))], "lr": 3e-4}],
        torch.optim.AdamW,
    )
    sched = lr_scheduler_builder(opt, args, total_training_steps=19000)
    lr_fn = sched.lr_lambdas[0]
    assert lr_fn(0) == pytest.approx(0.0)
    assert lr_fn(2000) == pytest.approx(1.0)
    assert lr_fn(9500) == pytest.approx(0.55)
    assert lr_fn(17000) == pytest.approx(0.1)
    assert lr_fn(18000) == pytest.approx(0.05)
    assert lr_fn(19000) == pytest.approx(0.0)
    assert lr_fn(19500) == pytest.approx(0.0)

    # Resume across the cosine -> linear-tail boundary.
    sched.last_epoch = 16999
    state = sched.state_dict()
    opt2 = NamedOptimizer(
        [{"named_params": [("a", torch.nn.Parameter(torch.zeros(1)))], "lr": 3e-4}],
        torch.optim.AdamW,
    )
    sched2 = lr_scheduler_builder(opt2, args, total_training_steps=19000)
    sched2.load_state_dict(state)
    for _ in range(1001):
        sched2.step()
    assert opt2.param_groups[0]["lr"] == pytest.approx(1.5e-5, rel=1e-6)
    for _ in range(1000):
        sched2.step()
    assert opt2.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)
