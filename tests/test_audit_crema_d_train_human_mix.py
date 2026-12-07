from __future__ import annotations

import pytest

from scripts.audit_crema_d_train_human_mix import summarize_fixed_mix


def _row(
    *, actor: str, clip: str, mode: str, rater: str, position: int, label: str
) -> dict[str, str]:
    return {
        "clipName": f"{actor}_{clip}",
        "queryType": mode,
        "localid": rater,
        "sessionNums": "7",
        "pos": str(position),
        "respEmo": label,
    }


def _rows(*, shared_rater: bool = False) -> list[dict[str, str]]:
    rows = []
    payload = {
        "1001": {"1": ("A", "A"), "2": ("H", "H"), "3": ("A", "H")},
        "1002": {"1": ("D", "D"), "2": ("S", "S"), "3": ("D", "S")},
    }
    position = 1
    for actor, modes in payload.items():
        for mode, labels in modes.items():
            for index, label in enumerate(labels):
                rater = f"rater-{mode}-{index}"
                if shared_rater and actor == "1001" and index == 0:
                    rater = "shared"
                rows.append(
                    _row(
                        actor=actor,
                        clip="clip",
                        mode=mode,
                        rater=rater,
                        position=position,
                        label=label,
                    )
                )
                position += 1
    return rows


def test_fixed_mixture_reports_paired_actor_bootstrap_without_ids() -> None:
    result = summarize_fixed_mix(
        _rows(), {"1001", "1002"}, bootstrap_repetitions=100, expected_clips=2
    )

    assert result["ensemble"]["weights"] == {"voice_only": 0.5, "face_only": 0.5}
    assert result["ensemble"]["weights_selected_using_data"] is False
    assert result["paired_bootstrap"]["shared_actor_draws_for_all_conditions"] is True
    assert result["cross_mode_same_clip_rater_overlap"] == {
        "voice_only__face_only": 0,
        "voice_only__audio_visual": 0,
        "face_only__audio_visual": 0,
    }
    assert result["scope"]["nontrain_labels_or_rater_ids_accessed"] is False
    assert result["scope"]["model_accuracy_or_branch_specialization_measured"] is False
    serialized = str(result)
    assert "1001_clip" not in serialized
    assert "rater-1-0" not in serialized


def test_mixture_is_not_clipped_when_unbiased_u_statistic_is_negative() -> None:
    result = summarize_fixed_mix(
        _rows(), {"1001", "1002"}, bootstrap_repetitions=20, expected_clips=2
    )
    # Voice is [A,A], face [H,H], and AV [A,H] (or the analogous second
    # actor). The equal mixture matches the AV proportion, while the unbiased
    # finite-vote U-statistic is negative; do not truncate it to zero.
    assert result["fixed_ensemble_to_audio_visual"]["actor_macro_mean"] < 0.0


def test_fixed_mixture_fails_closed_on_shared_cross_mode_rater() -> None:
    with pytest.raises(ValueError, match="same-clip cross-mode rater overlap"):
        summarize_fixed_mix(
            _rows(shared_rater=True),
            {"1001", "1002"},
            bootstrap_repetitions=20,
            expected_clips=2,
        )
