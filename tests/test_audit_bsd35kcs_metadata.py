from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
    audit_metadata,
    candidate_train_rows,
    media_identity_grouped_folds,
)


def _row(sound_id: str, uploader: str, label: str, license_url: str) -> dict[str, str]:
    return {
        "sound_id": sound_id,
        "class": label,
        "class_top": label.split("-")[0],
        "confidence": "",
        "uploader": uploader,
        "license": license_url,
        "title": "ignored",
        "tags": "ignored",
        "description": "ignored",
    }


def test_eligible_augmented_train_excludes_legacy_validation_identity() -> None:
    by4 = "https://creativecommons.org/licenses/by/4.0/"
    cc0 = "https://creativecommons.org/publicdomain/zero/1.0/"
    nc = "https://creativecommons.org/licenses/by-nc/4.0/"
    legacy = [
        _row(f"old-{group}-{idx}", f"user-{group}", "fx-a" if idx % 2 else "ss-u", by4)
        for group in range(25)
        for idx in range(2)
    ]
    legacy.append(_row("legacy-id", "old-only", "fx-a", by4))
    # Discover a user placed in the deterministic legacy validation fold.
    from scripts.pretrained_reuse.audit_bsd10k_metadata import _group_stratified_folds

    eligible_legacy = [row for row in legacy]
    assignment = _group_stratified_folds(eligible_legacy, seed=17)
    validation_user = next(row["uploader"] for row in legacy if assignment[row["uploader"]] == 4)
    fresh = [
        _row("fresh-1", "fresh-user", "fx-a", cc0),
        _row("fresh-2", "fresh-user", "ss-u", by4),
        _row("fresh-3", validation_user, "fx-a", cc0),
        _row("legacy-id", "other-user", "fx-a", cc0),
        _row("nc-id", "nc-user", "fx-a", nc),
        _row("other-id", "other-label-user", "fx-other", cc0),
    ]
    result = audit_metadata(fresh, legacy, seed=17)
    train = result["train_only_candidate_after_dev_identity_exclusion"]
    assert train["examples"] == 2
    assert train["class_counts"] == {"fx-a": 1, "ss-u": 1}
    assert train["sound_id_overlap_with_bsd10k"] == 0
    assert train["uploader_overlap_with_bsd10k_validation"] == 0
    assert result["per_file_license_counts"]["CC-BY-NC-4.0"] == 1
    assert result["confidence_available"] is False
    assert result["validation_status"].startswith("BSD10k public-development")


def test_candidate_hash_and_counts_are_deterministic() -> None:
    by4 = "https://creativecommons.org/licenses/by/4.0/"
    legacy = [
        _row(f"old-{group}-{idx}", f"legacy-{group}", "fx-a" if idx % 2 else "ss-u", by4)
        for group in range(25)
        for idx in range(2)
    ]
    fresh = [
        _row(f"new-{group}", f"fresh-{group}", "fx-a" if group % 2 else "ss-u", by4)
        for group in range(25)
    ]
    first = audit_metadata(fresh, legacy, seed=17)
    second = audit_metadata(fresh, legacy, seed=17)
    assert first == second


def test_uploader_presence_folds_are_stable_across_python_hash_seeds() -> None:
    rng = random.Random(6)
    labels = [f"c{index}" for index in range(11)]
    probabilities = [0.03 + 0.09 * ((index * 7 + 18) % 10) for index in range(11)]
    rows = [
        {"uploader": f"uploader-{group:03d}", "class": label}
        for group in range(80)
        for label, probability in zip(labels, probabilities, strict=True)
        if rng.random() < probability
    ]
    child = (
        "import hashlib, json, sys\n"
        "from scripts.pretrained_reuse.audit_bsd35kcs_metadata import "
        "uploader_presence_stratified_folds\n"
        "rows = json.load(sys.stdin)\n"
        "assignment = uploader_presence_stratified_folds(rows, seed=17)\n"
        "payload = '\\n'.join(f'{group}\\t{fold}' for group, fold in sorted(assignment.items()))\n"
        "print(hashlib.sha256(payload.encode()).hexdigest())\n"
    )
    repo_root = Path(__file__).parents[1]
    hashes = []
    for hash_seed in ("1", "17", "999"):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = hash_seed
        result = subprocess.run(
            [sys.executable, "-c", child],
            cwd=repo_root,
            env=environment,
            input=json.dumps(rows),
            capture_output=True,
            check=True,
            text=True,
        )
        hashes.append(result.stdout.strip())

    assert len(set(hashes)) == 1


def test_media_identity_folds_join_cross_uploader_duplicate_assets_deterministically() -> None:
    rows = [
        {"sound_id": f"id-{index}", "uploader": f"uploader-{index}", "class": "fx-a"}
        for index in range(6)
    ]
    hashes = {row["sound_id"]: f"{index + 1:064x}" for index, row in enumerate(rows)}
    hashes["id-1"] = hashes["id-0"]

    assignment = media_identity_grouped_folds(rows, hashes, seed=17, fold_count=5)
    shuffled = media_identity_grouped_folds(list(reversed(rows)), hashes, seed=17, fold_count=5)

    assert assignment == shuffled
    assert assignment["uploader-0"] == assignment["uploader-1"]
    assert set(assignment.values()) == set(range(5))

    child = (
        "import hashlib, json, sys\n"
        "from scripts.pretrained_reuse.audit_bsd35kcs_metadata import "
        "media_identity_grouped_folds\n"
        "payload = json.load(sys.stdin)\n"
        "assignment = media_identity_grouped_folds(\n"
        "    payload['rows'], payload['hashes'], seed=17, fold_count=5\n"
        ")\n"
        "encoded = '\\n'.join(f'{group}\\t{fold}' for group, fold in sorted(assignment.items()))\n"
        "print(hashlib.sha256(encoded.encode()).hexdigest())\n"
    )
    repo_root = Path(__file__).parents[1]
    hashes_by_seed = []
    for hash_seed in ("1", "17", "999"):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = hash_seed
        result = subprocess.run(
            [sys.executable, "-c", child],
            cwd=repo_root,
            env=environment,
            input=json.dumps({"rows": rows, "hashes": hashes}),
            capture_output=True,
            check=True,
            text=True,
        )
        hashes_by_seed.append(result.stdout.strip())
    assert len(set(hashes_by_seed)) == 1


def test_media_identity_folds_join_container_variant_pcm_duplicates() -> None:
    rows = [
        {"sound_id": f"id-{index}", "uploader": f"uploader-{index}", "class": "fx-a"}
        for index in range(6)
    ]
    encoded_hashes = {row["sound_id"]: f"{index + 1:064x}" for index, row in enumerate(rows)}
    decoded_hashes = dict(encoded_hashes)
    decoded_hashes["id-1"] = decoded_hashes["id-0"]

    assignment = media_identity_grouped_folds(
        rows,
        encoded_hashes,
        decoded_audio_identity_by_id=decoded_hashes,
        seed=17,
        fold_count=5,
    )

    assert assignment["uploader-0"] == assignment["uploader-1"]
    assert set(assignment.values()) == set(range(5))


def test_media_identity_folds_require_complete_decoded_audio_identity_coverage() -> None:
    rows = [
        {"sound_id": f"id-{index}", "uploader": f"uploader-{index}", "class": "fx-a"}
        for index in range(5)
    ]
    encoded_hashes = {row["sound_id"]: f"{index + 1:064x}" for index, row in enumerate(rows)}
    with pytest.raises(ValueError, match="decoded audio identity IDs must exactly match"):
        media_identity_grouped_folds(
            rows,
            encoded_hashes,
            decoded_audio_identity_by_id={"id-0": "0" * 64},
        )


def test_media_identity_folds_require_exact_valid_hash_coverage() -> None:
    rows = [
        {"sound_id": f"id-{index}", "uploader": f"uploader-{index}", "class": "fx-a"}
        for index in range(5)
    ]
    with pytest.raises(ValueError, match="exactly match"):
        media_identity_grouped_folds(rows, {"id-0": "0" * 64})
    hashes = {row["sound_id"]: f"{index + 1:064x}" for index, row in enumerate(rows)}
    hashes["id-0"] = "bad"
    with pytest.raises(ValueError, match="invalid media SHA-256"):
        media_identity_grouped_folds(rows, hashes)


def test_unknown_license_and_non_bst_labels_are_not_candidates() -> None:
    legacy = [
        _row(
            f"old-{group}-{idx}",
            f"legacy-{group}",
            "fx-a" if idx % 2 else "ss-u",
            "https://creativecommons.org/licenses/by/4.0/",
        )
        for group in range(25)
        for idx in range(2)
    ]
    fresh = [
        _row("by3", "uploader-by3", "fx-a", "https://creativecommons.org/licenses/by/3.0/"),
        _row(
            "other",
            "uploader-other",
            "m-other",
            "https://creativecommons.org/publicdomain/zero/1.0/",
        ),
    ]
    result = audit_metadata(fresh, legacy, seed=17)
    assert result["train_only_candidate_after_dev_identity_exclusion"]["examples"] == 0
    assert result["excluded_non_allowlisted_label_or_license"] == 2


def test_candidate_filter_casefolds_uploader_identity() -> None:
    by4 = "https://creativecommons.org/licenses/by/4.0/"
    legacy = [
        _row(f"old-{group}-{idx}", f"legacy-{group}", "fx-a" if idx % 2 else "ss-u", by4)
        for group in range(25)
        for idx in range(2)
    ]
    from scripts.pretrained_reuse.audit_bsd10k_metadata import _group_stratified_folds
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import _clean_rows

    normalized, _ = _clean_rows(legacy)
    assignment = _group_stratified_folds(normalized, seed=17)
    dev_uploader = next(row["uploader"] for row in normalized if assignment[row["uploader"]] == 4)
    fresh = [_row("new-case-variant", dev_uploader.upper(), "fx-a", by4)]
    assert candidate_train_rows(fresh, legacy, seed=17) == []


def test_candidate_audit_reports_uploader_concentration_and_grouped_fold_support() -> None:
    by4 = "https://creativecommons.org/licenses/by/4.0/"
    legacy = [
        _row(f"old-{group}-{idx}", f"legacy-{group}", "fx-a" if idx % 2 else "ss-u", by4)
        for group in range(25)
        for idx in range(2)
    ]
    fresh = [
        _row(f"new-{group}-{idx}", f"fresh-{group}", "fx-a", by4)
        for group in range(10)
        for idx in range(1 if group else 4)
    ]

    result = audit_metadata(fresh, legacy, seed=17)
    concentration = result["candidate_uploader_concentration"]["fx-a"]
    assert concentration == {
        "examples": 13,
        "unique_uploaders": 10,
        "largest_uploader_examples": 4,
        "largest_uploader_share": 4 / 13,
    }
    split = result["candidate_grouped_5fold_split_diagnostic"]
    assert split["status"] == "AUDITED"
    assert split["group_key"] == "casefolded uploader"
    assert sum(split["fold_sizes"].values()) == 13
    assert split["class_folds_missing_support"] == {"fx-a": 0}
    group_split = result["candidate_uploader_presence_5fold_split"]
    assert group_split["status"] == "AUDITED"
    assert group_split["objective"].startswith("balance unique uploader presence")
    assert set(group_split["fold_unique_uploaders"].values()) == {2}
    assert all(
        counts == {"fx-a": 2}
        for counts in group_split["fold_class_uploader_groups"].values()
    )
    assert sum(group_split["fold_example_counts_for_context"].values()) == 13
