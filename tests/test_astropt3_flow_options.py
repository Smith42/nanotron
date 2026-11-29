"""Tests for Nanotron AstroPT3Config flow checkpoint toggle and fixed-span wiring."""

import pytest
import torch

from nanotron.config.astropt3_config import AstroPT3Config
from nanotron.models.astropt3 import AstroPT3Embedding


class _FakeTP:
    def size(self) -> int:
        return 1


def test_astropt3_config_jetformer_flow_checkpoint_validation():
    cfg_default = AstroPT3Config()
    assert cfg_default.jetformer_flow_checkpoint is True

    cfg_off = AstroPT3Config(jetformer_flow_checkpoint=False)
    assert cfg_off.jetformer_flow_checkpoint is False

    with pytest.raises(ValueError, match="jetformer_flow_checkpoint"):
        AstroPT3Config(jetformer_flow_checkpoint=0)  # type: ignore[arg-type]


def test_astropt3_embedding_wires_fixed_span_and_checkpoint_toggle(monkeypatch):
    import astropt3.flows as flows_mod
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
        jetformer_flow_checkpoint=False,
    )
    emb = AstroPT3Embedding(tp_pg=_FakeTP(), config=cfg, parallel_config=None)
    assert emb.flows["legacy_north_g"].fixed_span_length == 144
    assert emb.flows["spectra"].fixed_span_length is None
    assert all(not flow.checkpoint_couplings for flow in emb.flows.values())

    # Verify forward skips flow_object_ids on fixed-span image modalities.
    orig_flow_object_ids = flows_mod.flow_object_ids
    seen_masks = []

    def tracking_flow_object_ids(pos_ids, mask):
        seen_masks.append(int(mask.sum().item()))
        return orig_flow_object_ids(pos_ids, mask)

    monkeypatch.setattr(flows_mod, "flow_object_ids", tracking_flow_object_ids)

    seq_len = 160
    input_ids = torch.zeros(1, seq_len, dtype=torch.long)
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    names = cfg.modality_names()
    modality_values = {n: torch.empty(0, cfg.modality(n)["input_size"]) for n in names}
    modality_positions = {
        n: torch.empty(0, dtype=torch.long)
        if cfg.modality(n).get("pos_type", "index") == "index"
        else torch.empty(0, cfg.modality(n).get("pos_input_size", 1))
        for n in names
    }
    modality_masks = {n: torch.zeros(1, seq_len, dtype=torch.bool) for n in names}
    # Populate 1 legacy_north_g span (144 tokens) and 1 spectra span (4 tokens).
    modality_masks["legacy_north_g"][0, 1:145] = True
    modality_values["legacy_north_g"] = torch.randn(144, 64)
    modality_positions["legacy_north_g"] = torch.arange(144, dtype=torch.long)
    modality_masks["spectra"][0, 146:150] = True
    modality_values["spectra"] = torch.randn(4, 64)
    modality_positions["spectra"] = torch.linspace(0, 1, 4).unsqueeze(-1)

    out = emb(input_ids, position_ids, modality_values, modality_positions, modality_masks)
    assert out["legacy_north_g_z"].shape == (144, 64)
    assert out["spectra_z"].shape == (4, 64)
    # flow_object_ids was called ONLY for spectra (count=4), never for legacy_north_g (count=144).
    assert seen_masks == [4]
