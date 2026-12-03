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
