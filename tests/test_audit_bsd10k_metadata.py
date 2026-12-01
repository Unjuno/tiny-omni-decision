from __future__ import annotations

from scripts.pretrained_reuse.audit_bsd10k_metadata import (
    ALLOWED_AUDIO_LICENSES,
    _group_stratified_folds,
    normalize_license,
    summarize_metadata,
)


def _row(sound_id: str, uploader: str, label: str, license_url: str) -> dict[str, str]:
    return {
        "sound_id": sound_id,
        "class": label,
        "class_top": label.split("-")[0],
        "confidence": "4",
        "uploader": uploader,
        "license": license_url,
        "title": "ignored",
        "tags": "ignored",
        "description": "ignored",
    }


def test_license_allowlist_is_per_file_and_excludes_nc_and_sampling_plus() -> None:
    assert normalize_license("http://creativecommons.org/licenses/by/4.0/") == "CC-BY-4.0"
    assert normalize_license("http://creativecommons.org/publicdomain/zero/1.0/") == "CC0-1.0"
    assert normalize_license("https://creativecommons.org/licenses/by-nc/4.0/") == "CC-BY-NC-4.0"
    assert (
        normalize_license("http://creativecommons.org/licenses/sampling+/1.0/")
        == "CC-SAMPLING+-1.0"
    )
    assert ALLOWED_AUDIO_LICENSES == {"CC0-1.0", "CC-BY-4.0"}


def test_group_folds_are_repeatable_and_keep_uploader_groups_intact() -> None:
    rows = [
        _row(f"id-{group}-{item}", f"uploader-{group}", "fx-a" if item % 2 else "ss-u", "https://creativecommons.org/licenses/by/4.0/")
        for group in range(25)
        for item in range(2)
    ]
    first = _group_stratified_folds(rows, seed=17)
    second = _group_stratified_folds(rows, seed=17)
    assert first == second
    by_uploader: dict[str, set[int]] = {}
    for row in rows:
        by_uploader.setdefault(row["uploader"], set()).add(first[row["uploader"]])
    assert all(len(folds) == 1 for folds in by_uploader.values())
    assert set(first.values()) == {0, 1, 2, 3, 4}


def test_summary_excludes_noncommercial_audio_and_marks_public_validation() -> None:
    rows = [
        _row(
            f"id-{group}-{item}",
            f"uploader-{group}",
            "fx-a" if item % 2 else "ss-u",
            "https://creativecommons.org/licenses/by/4.0/",
        )
        for group in range(25)
        for item in range(2)
    ]
    rows.append(
        _row(
            "nc-id",
            "nc-uploader",
            "fx-a",
            "https://creativecommons.org/licenses/by-nc/4.0/",
        )
    )
    result = summarize_metadata(rows, seed=17)
    assert result["eligible_audio_examples"] == 50
    assert result["per_file_license_counts"]["CC-BY-NC-4.0"] == 1
    assert set(result["splits"]) == {"train", "validation"}
    assert result["splits"]["validation"]["examples"] > 0
    assert result["validation_status"] == "public development data; not a blind or sealed audit"
    assert result["split_group_overlap"] == 0
    assert result["split_asset_overlap"] == 0


def test_summary_rejects_duplicate_asset_ids() -> None:
    first = _row("same-id", "uploader-a", "fx-a", "https://creativecommons.org/licenses/by/4.0/")
    second = _row("same-id", "uploader-b", "ss-u", "https://creativecommons.org/licenses/by/4.0/")
    try:
        summarize_metadata([first, second])
    except ValueError as exc:
        assert "duplicate sound_id" in str(exc)
    else:
        raise AssertionError("duplicate sound IDs must fail closed")
