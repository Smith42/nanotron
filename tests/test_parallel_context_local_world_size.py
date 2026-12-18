import pytest

from nanotron.parallel import context as parallel_context


@pytest.mark.parametrize(
    ("world_size", "env_local_world_size", "rank", "local_rank", "expected_local_world_size", "expected_local_groups"),
    [
        # 2x 4-GPU nodes (Perlmutter / DeltaAI): previously forced local_world_size=8 and crashed on node 2
        (8, "4", 5, 1, 4, [[0, 1, 2, 3], [4, 5, 6, 7]]),
        # 2x 2-GPU nodes
        (4, "2", 3, 1, 2, [[0, 1], [2, 3]]),
        # 1x 8-GPU node
        (8, "8", 5, 5, 8, [[0, 1, 2, 3, 4, 5, 6, 7]]),
        # 4x 4-GPU nodes
        (16, "4", 10, 2, 4, [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]),
        # Fallback when LOCAL_WORLD_SIZE is unset
        (4, None, 2, 2, 4, [[0, 1, 2, 3]]),
        (16, None, 9, 1, 8, [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]]),
    ],
)
def test_parallel_context_respects_local_world_size(
    monkeypatch,
    world_size,
    env_local_world_size,
    rank,
    local_rank,
    expected_local_world_size,
    expected_local_groups,
):
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    if env_local_world_size is None:
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    else:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", env_local_world_size)

    created_groups = []

    monkeypatch.setattr(parallel_context.ParallelContext, "set_device", lambda self: None)
    monkeypatch.setattr(parallel_context.dist, "is_available", lambda: True)
    monkeypatch.setattr(parallel_context.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(parallel_context.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(parallel_context.dist, "barrier", lambda: None)
    monkeypatch.setattr(
        parallel_context.dist,
        "get_rank",
        lambda group=None: group.index(rank) if group is not None else rank,
    )

    def fake_new_group(ranks, backend=None):
        created_groups.append(list(ranks))
        return tuple(ranks)

    monkeypatch.setattr(parallel_context.dist, "new_group", fake_new_group)

    ctx = parallel_context.ParallelContext(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=world_size,
    )

    assert ctx.local_world_size == expected_local_world_size
    assert created_groups[1 : 1 + len(expected_local_groups)] == expected_local_groups
