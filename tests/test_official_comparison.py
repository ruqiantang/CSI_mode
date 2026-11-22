import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from wifo_upa.config import ModelConfig
from wifo_upa import model as upa_module
from wifo_upa.model import UPAMAE
from wifo_upa.official_comparison import (
    InferenceAdapter, TASKS, add_fixed_awgn, extract_state_dict, file_sha256,
    forced_random_mask, load_official_state_dict, make_common_mask, pack_iq, physical_mask,
    sample_nmse, unpack_iq, upa_token_mask, verify_upa_checkpoint,
)


D4_SHAPE = (2, 2, 16, 32, 32)


@pytest.mark.parametrize("task", TASKS)
def test_common_mask_has_identical_physical_support_for_upa(task):
    mask = make_common_mask(D4_SHAPE, task, 17)
    upa_mask = upa_token_mask(mask, D4_SHAPE[0])
    recovered = upa_mask.reshape(2, 4, 8, 32).permute(0, 1, 3, 2)
    recovered = recovered.repeat_interleave(4, dim=1).repeat_interleave(4, dim=3)
    assert torch.equal(recovered[0], physical_mask(mask))
    assert torch.equal(recovered[0], recovered[1])


def test_random_mask_uses_official_floor_visible_count():
    mask = make_common_mask(D4_SHAPE, "random_block", 17)
    assert mask.numel() == 256
    assert mask.sum().item() == 218
    assert upa_token_mask(mask, 1).sum().item() == 872
    assert torch.equal(mask, make_common_mask(D4_SHAPE, "random_block", 17))
    assert not torch.equal(mask, make_common_mask(D4_SHAPE, "random_block", 18))


def test_spatial_mask_is_grouped_not_independent_antenna_masking():
    mask = physical_mask(make_common_mask(D4_SHAPE, "spatial_group", 17))
    antennas = mask[0, :, 0]
    assert antennas.sum().item() == 8
    assert torch.equal(mask, antennas[None, :, None].expand(16, 32, 32))
    grouped = antennas.reshape(8, 4)
    assert (grouped.all(1) | ~grouped.any(1)).all()


def test_temporal_and_frequency_masks_keep_the_first_half():
    temporal = physical_mask(make_common_mask(D4_SHAPE, "temporal", 17))
    frequency = physical_mask(make_common_mask(D4_SHAPE, "frequency", 17))
    assert not temporal[:8].any()
    assert temporal[8:].all()
    assert not frequency[:, :, :16].any()
    assert frequency[:, :, 16:].all()


@pytest.mark.parametrize("packing", ("interleaved", "channel_first"))
def test_iq_packing_round_trip_is_exact(packing):
    signal = torch.arange(2 * 2 * 8 * 8 * 8).reshape(2, 2, 8, 8, 8).float()
    assert torch.equal(unpack_iq(pack_iq(signal, packing), tuple(signal.shape), packing), signal)


def test_packing_layouts_are_not_silently_interchanged():
    signal = torch.arange(2 * 8 * 8 * 8).reshape(1, 2, 8, 8, 8).float()
    assert not torch.equal(pack_iq(signal, "interleaved"), pack_iq(signal, "channel_first"))


def test_nmse_is_mean_of_sample_ratios_not_ratio_of_batch_powers():
    target = torch.ones(2, 2, 4, 4, 4)
    target[1] *= 10
    prediction = target.clone()
    prediction[0] = 0
    ratios = sample_nmse(prediction, target, torch.ones(4, 4, 4, dtype=torch.bool))
    assert ratios.tolist() == [1.0, 0.0]
    assert ratios.mean().item() == 0.5


def test_nmse_ignores_observed_positions():
    target = torch.ones(1, 2, 4, 4, 4)
    prediction = target.clone()
    prediction[:, :, :2] = 100
    mask = torch.zeros(4, 4, 4, dtype=torch.bool)
    mask[2:] = True
    assert sample_nmse(prediction, target, mask).item() == 0


def test_nmse_rejects_zero_power_and_empty_masks():
    target = torch.zeros(1, 2, 4, 4, 4)
    with pytest.raises(ValueError, match="zero-power"):
        sample_nmse(target, target, torch.ones(4, 4, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="empty"):
        sample_nmse(target, target, torch.zeros(4, 4, 4, dtype=torch.bool))


def test_fixture_noise_is_independent_of_global_model_rng():
    signal = torch.ones(D4_SHAPE)
    expected = add_fixed_awgn(signal, 17)
    torch.manual_seed(12345)
    torch.randn(1000)
    actual = add_fixed_awgn(signal, 17)
    assert torch.equal(expected, actual)
    assert not torch.equal(actual, add_fixed_awgn(signal, 18))
    assert abs((actual - signal).square().mean().item() - 0.01) < 0.0005


def test_forced_mask_restores_every_visible_token():
    mask = make_common_mask(D4_SHAPE, "random_block", 17)
    tokens = torch.randn(2, 256, 3)
    visible, actual_mask, restored, kept = forced_random_mask(tokens, mask)
    shuffled = torch.cat((visible, torch.zeros(2, int(mask.sum()), 3)), dim=1)
    restored_tokens = torch.gather(shuffled, 1, restored[:, :, None].expand(-1, -1, 3))
    assert torch.equal(restored_tokens[:, ~mask.flatten()], tokens[:, ~mask.flatten()])
    assert torch.equal(actual_mask[0].bool(), mask.flatten())
    assert torch.equal(visible, tokens[:, kept[0]])


def test_state_dict_extracts_only_explicit_supported_wrappers():
    tensor = torch.ones(1)
    assert extract_state_dict({"state_dict": {"module.weight": tensor}}) == {"weight": tensor}
    with pytest.raises(ValueError, match="plain tensor"):
        extract_state_dict({"unexpected": SimpleNamespace()})


def test_release_auxiliary_head_is_explicitly_audited_without_relaxing_core_load():
    model = torch.nn.Linear(512, 128)
    state = dict(model.state_dict())
    state.update({
        "decoder_pred_dual.0.weight": torch.zeros(128, 512),
        "decoder_pred_dual.0.bias": torch.zeros(128),
        "decoder_pred_dual.2.weight": torch.zeros(128, 128),
        "decoder_pred_dual.2.bias": torch.zeros(128),
    })
    metadata = load_official_state_dict(model, state, "wifo")
    assert len(metadata["ignored_unused_checkpoint_tensors"]) == 4
    assert metadata["ignored_unused_checkpoint_elements"] == 82176
    with pytest.raises(ValueError, match="outside the audited"):
        load_official_state_dict(model, state, "wifo2")
    state.pop("weight")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_official_state_dict(model, state, "wifo")


def test_unknown_checkpoint_tensors_cannot_be_silently_skipped():
    model = torch.nn.Linear(2, 2)
    state = {**model.state_dict(), "extra.weight": torch.zeros(2, 2)}
    with pytest.raises(ValueError, match="outside the audited"):
        load_official_state_dict(model, state, "wifo")


def test_inference_backup_verifies_original_provenance_and_preserved_model(tmp_path):
    checkpoint = tmp_path / "best-inference.pt"
    checkpoint.write_bytes(b"compact inference checkpoint")
    original_hash = "a" * 64
    completion = {
        "status": "complete", "epoch": 200, "best_epoch": 195,
        "best_checkpoint_sha256": original_hash,
    }
    (tmp_path / "completion.json").write_text(json.dumps(completion))
    receipt = {
        "source_best_sha256": original_hash, "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size, "epoch": 195,
        "model_parameters_preserved": True, "omitted_keys": ["optimizer"],
        "can_resume_training": False,
    }
    (tmp_path / "inference-backup.json").write_text(json.dumps(receipt))
    assert verify_upa_checkpoint(checkpoint)["inference_only_backup"] is True
    receipt["source_best_sha256"] = "b" * 64
    (tmp_path / "inference-backup.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="provenance"):
        verify_upa_checkpoint(checkpoint)


def test_original_full_checkpoint_is_accepted_without_inference_receipt(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"original full checkpoint")
    completion = {
        "status": "complete", "epoch": 200, "best_epoch": 195,
        "best_checkpoint_sha256": file_sha256(checkpoint),
    }
    (tmp_path / "completion.json").write_text(json.dumps(completion))
    assert verify_upa_checkpoint(checkpoint)["inference_only_backup"] is False


@pytest.mark.parametrize("task,strategy", (("temporal", "temporal"), ("frequency", "fre")))
def test_official_prediction_preserves_native_structured_mask_position_convention(task, strategy):
    adapter = InferenceAdapter("wifo", None, {})
    signal = torch.zeros(D4_SHAPE)
    mask = make_common_mask(D4_SHAPE, task, 17)
    with patch.object(adapter, "predict_official", return_value=signal) as native:
        adapter.predict(signal, mask, task=task)
    native.assert_called_once_with(signal, mask, native_strategy=strategy)


def test_spatial_comparison_uses_supported_random_branch_not_unregistered_antenna_task():
    assert InferenceAdapter("wifo2", None, {}).official_strategy("spatial_group") == "random"
    assert InferenceAdapter("wifo", None, {}).official_strategy("spatial_group") == "random"


@pytest.mark.parametrize("task", TASKS)
def test_upa_adapter_preserves_native_forward_with_external_mask(task):
    model = UPAMAE(ModelConfig.from_dict({
        "embed_dim": 16, "decoder_embed_dim": 16, "depth": 1, "decoder_depth": 1,
        "num_heads": 2, "decoder_num_heads": 2, "mlp_ratio": 1,
        "spatial_types": ["antenna"], "noise_snr_db": None,
    })).eval()
    signal = torch.randn(1, 2, 16, 32, 32)
    mask = make_common_mask(tuple(signal.shape), task, 17)
    adapter = InferenceAdapter("upa", model, {})
    actual = adapter.predict(signal, mask)
    complex_signal = torch.complex(signal[:, 0], signal[:, 1])
    upa_signal = complex_signal.permute(0, 1, 3, 2).reshape(1, 16, 32, 4, 8)
    with torch.inference_mode(), patch.object(upa_module, "make_mask", return_value=upa_token_mask(mask, 1)):
        output = model(upa_signal, mask_type="random")
    expected = output["prediction"].reshape(1, 16, 32, 32).permute(0, 1, 3, 2)
    expected = torch.stack((expected.real, expected.imag), dim=1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
