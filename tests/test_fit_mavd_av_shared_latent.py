import importlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")
fit_module = importlib.import_module("scripts.pretrained_reuse.fit_mavd_av_shared_latent")


def test_shared_latent_model_returns_finite_decision_and_auxiliary_logits():
    model = fit_module.SharedLatentAVDecision()
    output = model(torch.randn(3, 10, 768), torch.randn(3, 10, 384), torch.tensor([0, 1, 2]))
    assert set(output) == {"decision", "audio", "video"}
    assert all(value.shape == (3,) for value in output.values())
    assert all(torch.isfinite(value).all() for value in output.values())


def test_binary_metrics_report_class_balance_and_calibration_metrics():
    result = fit_module.binary_metrics(
        target=fit_module.np.asarray([0, 1, 1, 0]),
        probability=fit_module.np.asarray([0.1, 0.8, 0.7, 0.4]),
    )
    assert result["count"] == 4
    assert result["positive_count"] == 2
    assert result["accuracy"] == 1.0
    assert result["balanced_accuracy"] == 1.0
    assert result["nll"] > 0
    assert result["brier"] >= 0
    assert result["ece_15"] >= 0


def test_task_rows_require_complete_candidates_and_correct_intersection_target():
    rows = [
        {
            "sample_id": f"clip:{candidate}",
            "clip_id": "clip",
            "group_id": "site-a",
            "candidate": candidate,
            "audio_target": int(candidate == "car"),
            "video_target": int(candidate == "car"),
            "target": int(candidate == "car"),
        }
        for candidate in fit_module.CLASSES
    ]
    fit_module.validate_task_rows(rows)
    rows[0]["target"] = 0
    with pytest.raises(ValueError, match="not the audio/video label conjunction"):
        fit_module.validate_task_rows(rows)


def test_task_rows_reject_clip_group_crossing():
    rows = [
        {
            "sample_id": f"clip:{candidate}",
            "clip_id": "clip",
            "group_id": "site-a" if index < 2 else "site-b",
            "candidate": candidate,
            "audio_target": 0,
            "video_target": 0,
            "target": 0,
        }
        for index, candidate in enumerate(fit_module.CLASSES)
    ]
    with pytest.raises(ValueError, match="crosses physical-site groups"):
        fit_module.validate_task_rows(rows)
