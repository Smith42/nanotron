from types import SimpleNamespace

import pytest

from nanotron.parallel import context as parallel_context


@pytest.mark.parametrize(
    ("world_size", "env_local_world_size", "rank", "local_rank", "expected"),
    [
        (8, "4", 5, 1, 4),  # 2x 4-GPU nodes (Perlmutter / DeltaAI; world_size <= 8)
        (4, "2", 3, 1, 2),  # 2x 2-GPU nodes (world_size < 8)
        (16, "4", 10, 2, 4),  # 4x 4-GPU nodes (world_size > 8)
        (4, None, 2, 2, 4),  # unset fallback (world_size <= 8)
        (16, None, 9, 1, 8),  # unset fallback (world_size > 8)
    ],
)
def test_parallel_context_respects_local_world_size(
    monkeypatch, world_size, env_local_world_size, rank, local_rank, expected
):
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    if env_local_world_size is None:
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    else:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", env_local_world_size)

    monkeypatch.setattr(parallel_context.ParallelContext, "set_device", lambda self: None)
    monkeypatch.setattr(
        parallel_context,
        "dist",
        SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            get_backend=lambda: "nccl",
            barrier=lambda: None,
            get_rank=lambda group: group.index(rank),
            new_group=lambda ranks, backend=None: tuple(ranks),
        ),
    )

    ctx = parallel_context.ParallelContext(
        tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=world_size
    )

    node_start = rank - local_rank
    assert ctx.local_world_size == expected
    assert ctx.local_pg == tuple(range(node_start, node_start + expected))
