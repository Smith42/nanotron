"""Tests for AstroPT3 flow recompute_layer wiring, empty-modality sync skip, and bf16 fp32 flow precision."""

import torch

from nanotron.config import ParallelismArgs
from nanotron.config.astropt3_config import AstroPT3Config
from nanotron.models.astropt3 import (
    AstroPT3Embedding,
    AstroPT3Loss,
    AstroPT3ModalityHead,
    modality_flops_per_token,
)


class _FakeTP:
    def size(self) -> int:
        return 1


def test_astropt3_embedding_wires_recompute_layer_and_preserves_fp32_flow_inputs(monkeypatch):
    from astropt3.modalities import BOX_DIM, photon_group
    import nanotron.distributed as nt_dist

    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(nt_dist, "get_global_rank", lambda group, group_rank: group_rank)
    monkeypatch.setattr(nt_dist, "get_global_ranks", lambda group: (0,))
    cfg = AstroPT3Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        jetformer_flow_steps=2,
        jetformer_flow_hidden=16,
        jetformer_flow_depth=1,
        jetformer_flow_heads=2,
    )

    emb_none = AstroPT3Embedding(tp_pg=_FakeTP(), config=cfg, parallel_config=None)
    assert all(not flow.checkpoint_couplings for flow in emb_none.flows.values())

    emb_off = AstroPT3Embedding(
        tp_pg=_FakeTP(), config=cfg, parallel_config=ParallelismArgs(dp=1, pp=1, tp=1, recompute_layer=False)
    )
    assert all(not flow.checkpoint_couplings for flow in emb_off.flows.values())

    emb_on = AstroPT3Embedding(
        tp_pg=_FakeTP(), config=cfg, parallel_config=ParallelismArgs(dp=1, pp=1, tp=1, recompute_layer=True)
    )
    assert all(flow.checkpoint_couplings for flow in emb_on.flows.values())

    seen_flows = []
    for group, flow in emb_off.flows.items():
        orig_forward = flow.forward

        def tracking_forward(values, positions, object_ids, reverse=False, _group=group, _orig=orig_forward):
            seen_flows.append((_group, len(values), len(object_ids), values.dtype))
            return _orig(values, positions, object_ids, reverse=reverse)

        monkeypatch.setattr(flow, "forward", tracking_forward)

    seq_len = 16
    input_ids = torch.zeros(1, seq_len, dtype=torch.long)
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    names = cfg.modality_names()
    modality_values = {n: torch.empty(0, cfg.modality(n)["input_size"]) for n in names}
    modality_positions = {
        n: torch.empty(0, BOX_DIM) if photon_group(cfg.modality(n)) is not None else torch.empty(0, dtype=torch.long)
        for n in names
    }
    modality_masks = {n: torch.zeros(1, seq_len, dtype=torch.bool) for n in names}
    modality_masks["spectra"][0, 1:5] = True
    modality_values["spectra"] = torch.full((4, 64), 1.003)  # rounds to 1.0 in bf16
    modality_positions["spectra"] = torch.zeros(4, BOX_DIM)

    out = emb_off.bfloat16().eval()(input_ids, position_ids, modality_values, modality_positions, modality_masks)
    assert out["input_embeds"].dtype == torch.bfloat16
    assert torch.equal(out["spectra_z"], modality_values["spectra"])
    assert out["legacy_north_g_z"].shape == (0, 64)
    assert out["legacy_north_g_z"].dtype == torch.float32
    assert seen_flows == [
        ("photon_2d", 0, 0, torch.float32),
        ("photon_1d", 4, 4, torch.float32),
    ]

    flops = modality_flops_per_token(cfg)
    assert set(flops) == set(names) and all(v > 0 for v in flops.values())

    train_emb = emb_on.bfloat16().train()
    head = AstroPT3ModalityHead(cfg).bfloat16().train()
    loss_fn = AstroPT3Loss(cfg).train()
    emb_out = train_emb(input_ids, position_ids, modality_values, modality_positions, modality_masks)
    preds = head(emb_out["input_embeds"], modality_masks)
    loss_out = loss_fn(
        modality_values,
        **preds,
        **{k: v for k, v in emb_out.items() if k.endswith(("_z", "_logdet"))},
    )
    assert torch.isfinite(loss_out["loss"])
    assert loss_out["loss_stats"].shape == (len(names) + 3, 2)
    assert loss_out["loss_stats"][names.index("spectra"), 1].item() == 4
    assert loss_out["loss_stats"][names.index("legacy_north_g"), 1].item() == 0
    loss_out["loss"].backward()
    for module in (train_emb, head):
        missing = [n for n, p in module.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"missing grads with absent photon_2d group: {missing}"
        assert all(torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None)


def test_astropt3_precomputed_indices_match_masks_and_avoid_nonzero(monkeypatch):
    from copy import deepcopy
    from torch.profiler import ProfilerActivity, profile

    from astropt3.modalities import BOX_DIM, photon_group
    import nanotron.distributed as nt_dist

    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(nt_dist, "get_global_rank", lambda group, group_rank: group_rank)
    monkeypatch.setattr(nt_dist, "get_global_ranks", lambda group: (0,))
    torch.manual_seed(7)
    cfg = AstroPT3Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        jetformer_flow_steps=2,
        jetformer_flow_hidden=16,
        jetformer_flow_depth=1,
        jetformer_flow_heads=2,
        jetformer_noise_max=0.0,
        jetformer_noise_min=0.0,
    )
    emb_idx = AstroPT3Embedding(
        tp_pg=_FakeTP(), config=cfg, parallel_config=ParallelismArgs(dp=1, pp=1, tp=1, recompute_layer=False)
    ).bfloat16().train()
    # Non-zero flow output projections exercise full affine + backward math (including ragged spectra).
    for flow in emb_idx.flows.values():
        for block in flow.blocks:
            torch.nn.init.normal_(block.out_proj.weight, std=0.05)
    head_idx = AstroPT3ModalityHead(cfg).bfloat16().train()
    loss_fn = AstroPT3Loss(cfg).train()
    emb_mask = deepcopy(emb_idx)
    head_mask = deepcopy(head_idx)

    # Two packed rows with two unequal-length spectra spans (exercises ragged flow unpad) + photon_2d + absent scalars.
    seq_len = 24
    input_ids = torch.zeros(2, seq_len, dtype=torch.long)
    position_ids = torch.zeros(2, seq_len, dtype=torch.long)
    position_ids[0, :12] = torch.arange(12)
    position_ids[0, 12:20] = torch.arange(8)
    position_ids[1, :10] = torch.arange(10)
    names = cfg.modality_names()
    modality_values = {n: torch.empty(0, cfg.modality(n)["input_size"]) for n in names}
    modality_positions = {
        n: torch.empty(0, BOX_DIM) if photon_group(cfg.modality(n)) is not None else torch.empty(0, dtype=torch.long)
        for n in names
    }
    modality_masks = {n: torch.zeros(2, seq_len, dtype=torch.bool) for n in names}
    modality_masks["legacy_north_g"][0, 2:5] = True
    modality_masks["legacy_north_r"][1, 2:5] = True
    modality_masks["spectra"][0, 6:10] = True   # obj 1: length 4
    modality_masks["spectra"][0, 14:16] = True  # obj 2: length 2 (ragged!)
    modality_masks["Z"][0, 18:19] = True
    for name in ("legacy_north_g", "legacy_north_r", "spectra", "Z"):
        count = int(modality_masks[name].sum())
        modality_values[name] = torch.randn(count, cfg.modality(name)["input_size"])
        modality_positions[name] = (
            torch.randn(count, BOX_DIM)
            if photon_group(cfg.modality(name)) is not None
            else torch.zeros(count, dtype=torch.long)
        )
    modality_indices = {n: m.reshape(-1).nonzero(as_tuple=True)[0] for n, m in modality_masks.items()}

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        emb_out = emb_idx(
            input_ids, position_ids, modality_values, modality_positions, modality_indices=modality_indices
        )
        preds = head_idx(emb_out["input_embeds"], modality_indices=modality_indices)
        loss_out = loss_fn(
            modality_values, **preds, **{k: v for k, v in emb_out.items() if k.endswith(("_z", "_logdet"))}
        )
        loss_out["loss"].backward()

    nonzero_calls = sum(e.count for e in prof.key_averages() if "nonzero" in e.key)
    assert nonzero_calls == 0, f"expected 0 aten::nonzero calls on indexed path, got {nonzero_calls}"

    ref_emb_out = emb_mask(input_ids, position_ids, modality_values, modality_positions, modality_masks=modality_masks)
    ref_preds = head_mask(ref_emb_out["input_embeds"], modality_masks=modality_masks)
    ref_loss_out = loss_fn(
        modality_values, **ref_preds, **{k: v for k, v in ref_emb_out.items() if k.endswith(("_z", "_logdet"))}
    )
    ref_loss_out["loss"].backward()

    assert torch.equal(emb_out["input_embeds"], ref_emb_out["input_embeds"])
    for key in ref_preds:
        assert torch.equal(preds[key], ref_preds[key]), key
    assert torch.equal(loss_out["loss"], ref_loss_out["loss"])
    assert torch.equal(loss_out["loss_stats"], ref_loss_out["loss_stats"])
    for (n1, p1), (n2, p2) in zip(
        [*emb_idx.named_parameters(), *head_idx.named_parameters()],
        [*emb_mask.named_parameters(), *head_mask.named_parameters()],
        strict=True,
    ):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        assert torch.equal(p1.grad, p2.grad), f"grad mismatch on {n1}"


def test_astropt3_for_training_and_model_forward_route_indices_and_cu_seqlens(monkeypatch):
    from types import SimpleNamespace

    from nanotron.models import astropt3 as astropt3_mod
    from nanotron.models.astropt3 import AstroPT3ForTraining, AstroPT3Model

    cfg = AstroPT3Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    names = cfg.modality_names()

    # Verify AstroPT3ForTraining routes {m}_indices + cu_seqlens without masks, and falls back to {m}_mask.
    captured = []
    trainer_model = AstroPT3ForTraining.__new__(AstroPT3ForTraining)
    trainer_model.config = cfg
    trainer_model.model = lambda **kw: captured.append(kw) or {"pred": torch.zeros(1)}
    trainer_model.loss = lambda **kw: kw

    ids = torch.zeros((1, 8), dtype=torch.long)
    pos = torch.arange(8, dtype=torch.long).unsqueeze(0)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    idx_batch = {
        "input_ids": ids,
        "position_ids": pos,
        "cu_seqlens": cu,
        **{f"{n}_values": torch.empty(0, cfg.modality(n)["input_size"]) for n in names},
        **{f"{n}_positions": torch.empty(0, dtype=torch.long) for n in names},
        **{f"{n}_indices": torch.empty(0, dtype=torch.long) for n in names},
    }
    AstroPT3ForTraining.forward(trainer_model, **idx_batch)
    assert captured[-1]["modality_masks"] is None
    assert set(captured[-1]["modality_indices"]) == set(names)
    assert captured[-1]["cu_seqlens"] is cu

    mask_batch = {
        "input_ids": ids,
        "position_ids": pos,
        **{f"{n}_values": torch.empty(0, cfg.modality(n)["input_size"]) for n in names},
        **{f"{n}_positions": torch.empty(0, dtype=torch.long) for n in names},
        **{f"{n}_mask": torch.zeros((1, 8), dtype=torch.bool) for n in names},
    }
    AstroPT3ForTraining.forward(trainer_model, **mask_batch)
    assert captured[-1]["modality_indices"] is None
    assert set(captured[-1]["modality_masks"]) == set(names)
    assert captured[-1]["cu_seqlens"] is None

    # Verify AstroPT3Model skips _packed_cu_seqlens when cu_seqlens is precomputed.
    monkeypatch.setattr(
        astropt3_mod, "_packed_cu_seqlens", lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected sync"))
    )
    seen_cu = []
    inner = AstroPT3Model.__new__(AstroPT3Model)
    inner.config = cfg
    inner.jet_keys = set()
    inner.token_position_embeddings = lambda **kw: {"input_embeds": torch.zeros(8, 32), "position_ids": kw["position_ids"]}
    inner.decoder = [lambda **kw: seen_cu.append(kw["cu_seqlens"]) or kw]
    inner.final_layer_norm = lambda input: {"hidden_states": input}
    inner.modality_head = lambda **kw: {"ok": kw["modality_indices"]}
    out = AstroPT3Model.forward(
        inner,
        input_ids=ids,
        position_ids=pos,
        modality_values={},
        modality_positions={},
        modality_indices=captured[0]["modality_indices"],
        cu_seqlens=cu,
    )
    assert seen_cu == [cu]
    assert out["ok"] is captured[0]["modality_indices"]


def test_selective_recompute_fused_rmsnorm_and_tied_sync_fast_path(monkeypatch):
    import pytest
    import nanotron.distributed as nt_dist
    from nanotron.config.models_config import MoEConfig, Qwen2Config
    from nanotron.models import qwen as qwen_mod
    from nanotron.models.qwen import Qwen2DecoderLayer, Qwen2MLP, _swiglu_impl
    from nanotron.nn import moe as moe_mod
    from nanotron.nn.layer_norm import LlamaRMSNorm, TritonRMSNorm
    from nanotron.parallel.parameters import NanotronParameter
    from nanotron.parallel import tied_parameters as tp_mod

    monkeypatch.setattr(nt_dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(nt_dist, "get_global_rank", lambda group, group_rank: group_rank)
    monkeypatch.setattr(nt_dist, "get_global_ranks", lambda group: (0,))

    for bad in (-1, True):
        with pytest.raises(ValueError, match="recompute_num_layers"):
            ParallelismArgs(dp=1, pp=1, tp=1, recompute_num_layers=bad)

    p_partial = ParallelismArgs(dp=1, pp=1, tp=1, recompute_layer=True, recompute_num_layers=2, recompute_flows=False)
    assert [p_partial.should_recompute_layer(i) for i in range(4)] == [True, True, False, False]
    assert p_partial.should_recompute_flows is False
    p_zero = ParallelismArgs(dp=1, pp=1, tp=1, recompute_layer=True, recompute_num_layers=0)
    assert [p_zero.should_recompute_layer(i) for i in range(2)] == [False, False]
    assert p_zero.should_recompute_flows is True

    cfg = AstroPT3Config(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        jetformer_flow_steps=1,
        jetformer_flow_hidden=16,
        jetformer_flow_depth=1,
        jetformer_flow_heads=2,
        _fused_rms_norm=True,
    )
    emb = AstroPT3Embedding(tp_pg=_FakeTP(), config=cfg, parallel_config=p_partial)
    assert all(not flow.checkpoint_couplings for flow in emb.flows.values())

    layers = [Qwen2DecoderLayer(cfg, p_partial, _FakeTP(), _FakeTP(), layer_idx=i) for i in range(4)]
    assert [layer.recompute_layer for layer in layers] == [True, True, False, False]
    assert isinstance(layers[0].input_layernorm, TritonRMSNorm)
    assert isinstance(layers[0].post_attention_layernorm, TritonRMSNorm)
    assert [name for name, _ in layers[0].named_children()] == [
        "input_layernorm",
        "post_attention_layernorm",
        "attn",
        "mlp",
    ]

    # Live MoE layer (nanotron.nn.moe.Qwen2MoELayer) respects recompute_num_layers too.
    monkeypatch.setattr(moe_mod, "_require_grouped_gemm", lambda: None)
    monkeypatch.setattr(moe_mod, "Router", lambda *a, **k: torch.nn.Identity())
    moe_cfg = Qwen2Config(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        moe_config=MoEConfig(num_experts=2, top_k=1, moe_intermediate_size=16, layers=[0, 1, 2, 3]),
    )
    moe_layers = [Qwen2DecoderLayer(moe_cfg, p_partial, _FakeTP(), _FakeTP(), layer_idx=i) for i in range(4)]
    assert [layer.mlp.recompute_layer for layer in moe_layers] == [True, True, False, False]

    # Plain TritonRMSNorm fast-path matches LlamaRMSNorm forward & backward on CPU.
    torch.manual_seed(0)
    x = torch.randn(4, 32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    ref_norm = LlamaRMSNorm(32, eps=1e-6)
    fast_norm = TritonRMSNorm(32, eps=1e-6)
    with torch.no_grad():
        fast_norm.weight.copy_(ref_norm.weight)
    y_fast = fast_norm(x)
    y_ref = ref_norm(x_ref)
    torch.testing.assert_close(y_fast, y_ref, atol=1e-6, rtol=1e-6)
    y_fast.square().mean().backward()
    y_ref.square().mean().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(fast_norm.weight.grad, ref_norm.weight.grad, atol=1e-6, rtol=1e-6)

    # SwiGLU helper and Qwen2MLP dispatch: fused only for silu/swish on CUDA, eager on CPU or non-silu.
    merged = torch.randn(4, 128)
    g, u = torch.split(merged, 64, dim=-1)
    assert torch.equal(_swiglu_impl(merged), torch.nn.functional.silu(g) * u)

    mlp_silu = Qwen2MLP(Qwen2Config(hidden_size=32, intermediate_size=64, hidden_act="silu"), p_partial, _FakeTP(), 64)
    mlp_swish = Qwen2MLP(Qwen2Config(hidden_size=32, intermediate_size=64, hidden_act="swish"), p_partial, _FakeTP(), 64)
    mlp_gelu = Qwen2MLP(Qwen2Config(hidden_size=32, intermediate_size=64, hidden_act="gelu"), p_partial, _FakeTP(), 64)
    assert mlp_silu._use_fused_swiglu is True
    assert mlp_swish._use_fused_swiglu is True
    assert mlp_gelu._use_fused_swiglu is False

    x_mlp = torch.randn(4, 32)
    orig_fused_swiglu = qwen_mod._fused_swiglu
    monkeypatch.setattr(
        qwen_mod,
        "_fused_swiglu",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not call _fused_swiglu on CPU or non-silu")),
    )
    with torch.no_grad():
        for mlp in (mlp_silu, mlp_gelu):
            actual = mlp(x_mlp)["hidden_states"]
            mg = mlp.gate_up_proj(x_mlp)
            mg_g, mg_u = torch.split(mg, mg.shape[-1] // 2, dim=-1)
            expected = mlp.down_proj(mlp.act(mg_g) * mg_u)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    if torch.cuda.is_available():
        fused_calls = []

        def spy_fused(t):
            fused_calls.append(t.shape)
            return orig_fused_swiglu(t)

        monkeypatch.setattr(qwen_mod, "_fused_swiglu", spy_fused)
        for mlp, expect_fused in ((mlp_silu.cuda(), True), (mlp_gelu.cuda(), False)):
            fused_calls.clear()
            x_cuda = x_mlp.cuda().detach().requires_grad_(True)
            mlp.zero_grad(set_to_none=True)
            actual = mlp(x_cuda)["hidden_states"]
            assert bool(fused_calls) is expect_fused
            actual.square().mean().backward()
            actual_grads = (x_cuda.grad.clone(), *(p.grad.clone() for p in mlp.parameters()))

            x_ref = x_mlp.cuda().detach().requires_grad_(True)
            mlp.zero_grad(set_to_none=True)
            mg = mlp.gate_up_proj(x_ref)
            mg_g, mg_u = torch.split(mg, mg.shape[-1] // 2, dim=-1)
            expected = mlp.down_proj(mlp.act(mg_g) * mg_u)
            expected.square().mean().backward()
            ref_grads = (x_ref.grad, *(p.grad for p in mlp.parameters()))

            torch.testing.assert_close(actual.detach(), expected.detach(), atol=1e-5, rtol=1e-5)
            for got, want in zip(actual_grads, ref_grads, strict=True):
                torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

        # Checkpointed Qwen2DecoderLayer recomputes compiled SwiGLU on the autograd thread and matches eager.
        rec_layer = Qwen2DecoderLayer(cfg, p_partial, _FakeTP(), _FakeTP(), layer_idx=0).cuda().bfloat16()
        eager_layer = Qwen2DecoderLayer(cfg, p_zero, _FakeTP(), _FakeTP(), layer_idx=0).cuda().bfloat16()
        eager_layer.load_state_dict(rec_layer.state_dict())
        pos_ids = torch.arange(4, device="cuda").unsqueeze(0)
        cu = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
        h_rec = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        h_eager = h_rec.detach().clone().requires_grad_(True)

        fused_calls.clear()
        y_rec = rec_layer(h_rec, pos_ids, cu)["hidden_states"]
        y_rec.square().mean().backward()
        assert len(fused_calls) == 2

        fused_calls.clear()
        y_eager = eager_layer(h_eager, pos_ids, cu)["hidden_states"]
        y_eager.square().mean().backward()
        assert len(fused_calls) == 1

        torch.testing.assert_close(y_rec.detach(), y_eager.detach(), atol=0, rtol=0)
        torch.testing.assert_close(h_rec.grad, h_eager.grad, atol=1e-5, rtol=1e-5)
        for p_rec, p_eager in zip(rec_layer.parameters(), eager_layer.parameters(), strict=True):
            assert p_rec.grad is not None and p_eager.grad is not None
            torch.testing.assert_close(p_rec.grad, p_eager.grad, atol=1e-5, rtol=1e-5)

    # sync_tied_weights_gradients fast-path skips module-tree traversal when reduce_op is None.
    mod = torch.nn.Linear(4, 4, bias=False)
    param = NanotronParameter(mod.weight)
    param.mark_as_tied(name="weight", global_ranks=(0,), reduce_op=None, root_module=mod)
    mod.weight = param
    monkeypatch.setattr(
        tp_mod,
        "get_tied_id_to_param",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should skip when no tied param has reduce_op")),
    )
    tp_mod.sync_tied_weights_gradients(mod, parallel_context=None, grad_accumulator=None)
