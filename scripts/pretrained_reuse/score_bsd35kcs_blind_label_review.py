"""Score completed blinded BSD35k-CS label reviews against the restricted key."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

AMBIGUOUS = "AMBIGUOUS_OR_OTHER"
SAMPLE_COUNT = 457
SAMPLE_ID_ORDER_SHA256 = "068fff000e8495e41408baefe9fdb6a36d193b0a007204df15e355130c5c778e"
EXPECTED_RESTRICTED_KEY_SHA256 = "3f7f33283856b44a39dd4783b1d69308efd0c886783424a65e65f275ade5f701"
EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256 = (
    "5ac0dc61a430f750402eefd2ac034d411f064cc514f1130d2f53a07b4295bb41"
)
EXPECTED_REVIEW_INSTRUCTIONS_SHA256 = (
    "a6a3269af695175b0f3701823e8827940331992682a117054a65c22a6b9a17e8"
)
EXPECTED_SANITIZED_REVIEW_PACKAGE_MANIFEST_SHA256 = (
    "d9f83e9d463641f8627863c172fab9fc3c950e4088bc791528c11622b92e36fd"
)
EXPECTED_SANITIZED_REVIEW_AUDIO_SHA256_SET = (
    "3fe7e1f3d47ae7b82684b90d05a3d310655cd60e2273563580cfe204a2266ee9"
)
EXPECTED_SANITIZED_AUDIO_POLICY = "RIFF fmt and data chunks only; all other chunks removed"
REQUIRED_RESPONSE_FIELDS = {
    "blind_id",
    "audio_file",
    "judgment",
    "confidence_1_to_5",
    "ambiguous_reason",
    "notes",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_key(
    key: dict[str, Any],
) -> tuple[dict[str, dict[str, str]], str, list[dict[str, str]], set[str]]:
    if key.get("status") != "RESTRICTED_KEY_KEEP_SEPARATE_FROM_REVIEWERS":
        raise ValueError("restricted review key has an unexpected status")
    rows = key.get("rows")
    if not isinstance(rows, list) or len(rows) != SAMPLE_COUNT:
        raise ValueError("restricted key must contain the frozen 457 review rows")
    ordered_ids = [str(row.get("sound_id", "")) for row in rows]
    if any(not sound_id for sound_id in ordered_ids) or len(set(ordered_ids)) != SAMPLE_COUNT:
        raise ValueError("restricted key contains missing or duplicate source IDs")
    id_hash = _sha256(("\n".join(ordered_ids) + "\n").encode("utf-8"))
    if id_hash != SAMPLE_ID_ORDER_SHA256:
        raise ValueError("restricted key does not match the frozen sample ID order")
    by_blind_id: dict[str, dict[str, str]] = {}
    excluded: list[dict[str, str]] = []
    classes: set[str] = set()
    for row in rows:
        class_name = str(row.get("source_class", ""))
        if not class_name:
            raise ValueError("restricted key contains a missing source class")
        classes.add(class_name)
        review_status = row.get("review_status", "reviewable")
        if review_status == "reviewable":
            blind_id = str(row.get("blind_id", ""))
            if not blind_id or blind_id in by_blind_id:
                raise ValueError("restricted key contains missing or duplicate blind IDs")
            by_blind_id[blind_id] = row
        elif review_status == "excluded_duration":
            if row.get("exclusion_reason") != "duration_exceeds_30_seconds":
                raise ValueError("restricted key has an unsupported exclusion reason")
            excluded.append(row)
        else:
            raise ValueError("restricted key has an unsupported review status")
    if not by_blind_id:
        raise ValueError("restricted key has no reviewable audio")
    return by_blind_id, id_hash, excluded, classes


def _load_responses(
    path: Path,
    expected_ids: set[str],
    valid_labels: set[str],
    expected_order_sha256: str,
) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not REQUIRED_RESPONSE_FIELDS.issubset(reader.fieldnames):
            raise ValueError(f"{path.name} is missing required response columns")
        rows: dict[str, dict[str, str]] = {}
        response_order: list[str] = []
        for raw in reader:
            blind_id = str(raw.get("blind_id", "")).strip()
            judgment = str(raw.get("judgment", "")).strip().upper()
            if not blind_id or blind_id in rows:
                raise ValueError(f"{path.name} contains a missing or duplicate blind ID")
            if blind_id not in expected_ids:
                raise ValueError(f"{path.name} contains an unknown blind ID")
            if str(raw.get("audio_file", "")).strip() != f"audio/{blind_id}.wav":
                raise ValueError(f"{path.name} audio path differs from its blind ID")
            response_order.append(blind_id)
            if judgment != AMBIGUOUS:
                judgment = judgment.casefold()
                if judgment not in valid_labels:
                    raise ValueError(f"{path.name} contains an invalid taxonomy judgment")
            confidence_text = str(raw.get("confidence_1_to_5", "")).strip()
            try:
                confidence = int(confidence_text)
            except ValueError as exc:
                raise ValueError(f"{path.name} has a missing or invalid confidence") from exc
            if confidence < 1 or confidence > 5:
                raise ValueError(f"{path.name} confidence must be between 1 and 5")
            reason = str(raw.get("ambiguous_reason", "")).strip()
            if judgment == AMBIGUOUS and not reason:
                raise ValueError(f"{path.name} must explain an ambiguous-or-other judgment")
            rows[blind_id] = {
                "judgment": judgment,
                "confidence_1_to_5": str(confidence),
                "ambiguous_reason": reason,
                "notes": str(raw.get("notes", "")).strip(),
            }
    if set(rows) != expected_ids:
        missing = len(expected_ids - rows.keys())
        raise ValueError(f"{path.name} is incomplete: missing {missing} review rows")
    if _sha256("\n".join(response_order).encode("utf-8")) != expected_order_sha256:
        raise ValueError(f"{path.name} row order differs from the frozen reviewer package")
    return rows


def _preflight_completed_sheets(
    *,
    review_package_dir: Path,
    reviewer_one_path: Path,
    reviewer_two_path: Path,
) -> None:
    """Check public package and both complete response sheets before key access."""
    package_dir = review_package_dir.resolve()
    manifest_bytes = (package_dir / "package-manifest.json").read_bytes()
    manifest_sha256 = _sha256(manifest_bytes)
    if manifest_sha256 not in {
        EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256,
        EXPECTED_SANITIZED_REVIEW_PACKAGE_MANIFEST_SHA256,
    }:
        raise ValueError("review package manifest differs from pinned sample packages")
    if _sha256((package_dir / "instructions.txt").read_bytes()) != (
        EXPECTED_REVIEW_INSTRUCTIONS_SHA256
    ):
        raise ValueError("review instructions differ from the pinned sample package")
    manifest = json.loads(manifest_bytes)
    if (
        manifest.get("status") != "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED"
        or manifest.get("reviewed_examples_reserved_from_fitting") is not True
        or manifest.get("sealed_evaluation_accessed") is not False
        or manifest.get("source_labels_or_ids_included") is not False
    ):
        raise ValueError("review package is not the frozen blinded review package")
    audio_dir = package_dir / "audio"
    audio_paths = list(audio_dir.iterdir())
    expected_ids = {path.stem for path in audio_paths if path.suffix == ".wav" and path.is_file()}
    if len(expected_ids) != manifest.get("reviewable_count"):
        raise ValueError("review package audio count differs from its manifest")
    if len(audio_paths) != len(expected_ids):
        raise ValueError("review package audio directory has unexpected entries")
    if manifest.get("sample_count") != SAMPLE_COUNT:
        raise ValueError("review package sample count differs from the frozen sample")
    reviewer_orders = manifest.get("reviewer_order_sha256", {})
    if set(reviewer_orders) != {"1", "2"}:
        raise ValueError("review package lacks frozen reviewer orders")

    for reviewer, sheet_path in ((1, reviewer_one_path), (2, reviewer_two_path)):
        with sheet_path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or set(reader.fieldnames) != REQUIRED_RESPONSE_FIELDS:
                raise ValueError(f"{sheet_path.name} has an unexpected response schema")
            rows = list(reader)
        order: list[str] = []
        seen: set[str] = set()
        for row in rows:
            blind_id = str(row.get("blind_id", "")).strip()
            if blind_id in seen or blind_id not in expected_ids:
                raise ValueError(
                    f"{sheet_path.name} has an unknown blind ID, duplicate, or missing ID"
                )
            seen.add(blind_id)
            if str(row.get("audio_file", "")).strip() != f"audio/{blind_id}.wav":
                raise ValueError(f"{sheet_path.name} has an audio path/ID mismatch")
            judgment = str(row.get("judgment", "")).strip().casefold()
            if not judgment:
                raise ValueError(f"{sheet_path.name} is incomplete; restricted key was not opened")
            try:
                confidence = int(str(row.get("confidence_1_to_5", "")).strip())
            except ValueError as exc:
                raise ValueError(
                    f"{sheet_path.name} is incomplete; restricted key was not opened"
                ) from exc
            if confidence < 1 or confidence > 5:
                raise ValueError(f"{sheet_path.name} has an invalid confidence")
            if (
                judgment == AMBIGUOUS.casefold()
                and not str(row.get("ambiguous_reason", "")).strip()
            ):
                raise ValueError(f"{sheet_path.name} must explain every ambiguous response")
            order.append(blind_id)
        if seen != expected_ids:
            raise ValueError(f"{sheet_path.name} is incomplete; restricted key was not opened")
        if _sha256("\n".join(order).encode("utf-8")) != reviewer_orders[str(reviewer)]:
            raise ValueError(f"{sheet_path.name} row order differs from the frozen review package")


def _verify_review_package(
    package_dir: Path,
    key: dict[str, Any],
    key_by_id: dict[str, dict[str, str]],
    excluded: list[dict[str, str]],
    sample_id_order_sha256: str,
    reference_package_dir: Path | None = None,
) -> tuple[dict[str, str], str, str]:
    manifest_bytes = (package_dir / "package-manifest.json").read_bytes()
    manifest_sha256 = _sha256(manifest_bytes)
    is_sanitized = manifest_sha256 == EXPECTED_SANITIZED_REVIEW_PACKAGE_MANIFEST_SHA256
    if manifest_sha256 != EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256 and not is_sanitized:
        raise ValueError("review package manifest differs from pinned sample packages")
    if is_sanitized:
        if reference_package_dir is None:
            raise ValueError(
                "sanitized review scoring requires the pinned original reference package"
            )
    elif reference_package_dir is not None:
        raise ValueError("reference package is only valid for sanitized review audio")
    instructions_sha256 = _sha256((package_dir / "instructions.txt").read_bytes())
    if instructions_sha256 != EXPECTED_REVIEW_INSTRUCTIONS_SHA256:
        raise ValueError("review instructions differ from the pinned sample package")
    manifest = json.loads(manifest_bytes)
    if is_sanitized:
        if manifest.get("audio_metadata_policy") != EXPECTED_SANITIZED_AUDIO_POLICY:
            raise ValueError("sanitized review package WAV policy is missing or unexpected")
        if manifest.get("source_package_manifest_sha256") != (
            EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256
        ):
            raise ValueError("sanitized package does not bind the pinned original package")
    elif manifest.get("audio_metadata_policy") is not None:
        raise ValueError("original review package unexpectedly declares sanitized audio")
    if manifest.get("status") != "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED":
        raise ValueError("review package has an unexpected status")
    if manifest.get("reviewed_examples_reserved_from_fitting") is not True:
        raise ValueError("review package is not reserved from model fitting")
    if manifest.get("sealed_evaluation_accessed") is not False:
        raise ValueError("review package reports sealed evaluation access")
    if manifest.get("source_labels_or_ids_included") is not False:
        raise ValueError("review-facing package is not blinded")
    if manifest.get("source_media_manifest_sha256") != key.get("source_media_manifest_sha256"):
        raise ValueError("review package and restricted key bind different media manifests")
    if manifest.get("sample_id_order_sha256") != sample_id_order_sha256:
        raise ValueError("review package and restricted key bind different frozen sample orders")
    if (
        manifest.get("sample_count") != SAMPLE_COUNT
        or manifest.get("reviewable_count") != len(key_by_id)
        or manifest.get("duration_excluded_count") != len(excluded)
    ):
        raise ValueError("review package counts differ from the restricted key")

    audio_root = package_dir / "audio"
    expected_paths: set[str] = set()
    audio_hashes: list[str] = []
    reference_audio_root: Path | None = None
    if is_sanitized:
        assert reference_package_dir is not None
        reference_package_dir = reference_package_dir.resolve()
        reference_manifest = (reference_package_dir / "package-manifest.json").read_bytes()
        if _sha256(reference_manifest) != EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256:
            raise ValueError("original reference package differs from the pinned source package")
        reference_manifest_payload = json.loads(reference_manifest)
        if _sha256((reference_package_dir / "instructions.txt").read_bytes()) != (
            EXPECTED_REVIEW_INSTRUCTIONS_SHA256
        ):
            raise ValueError(
                "original reference package instructions differ from the pinned version"
            )
        if reference_manifest_payload.get("source_media_manifest_sha256") != key.get(
            "source_media_manifest_sha256"
        ):
            raise ValueError("reference package and restricted key bind different source media")
        reference_audio_root = reference_package_dir / "audio"

    def decoded_wav_identity(path: Path) -> tuple[tuple[int, int, int, int, str], str]:
        try:
            with wave.open(str(path), "rb") as source:
                params = source.getparams()
                frames = source.readframes(params.nframes)
                if len(frames) != params.nframes * params.nchannels * params.sampwidth:
                    raise ValueError(f"truncated WAV audio: {path.name}")
                return (
                    (
                        params.nchannels,
                        params.sampwidth,
                        params.framerate,
                        params.nframes,
                        params.comptype,
                    ),
                    _sha256(frames),
                )
        except (wave.Error, EOFError) as exc:
            raise ValueError(f"WAV integrity check failed: {path.name}") from exc

    for blind_id, row in key_by_id.items():
        relative = Path("audio") / f"{blind_id}.wav"
        media_path = (package_dir / relative).resolve()
        if not media_path.is_relative_to(package_dir.resolve()) or not media_path.is_file():
            raise ValueError("review package has a missing or out-of-root audio file")
        digest = _file_sha256(media_path)
        if is_sanitized:
            assert reference_audio_root is not None
            reference_media = reference_audio_root / f"{blind_id}.wav"
            if not reference_media.is_file():
                raise ValueError("pinned original reference audio is missing")
            if _file_sha256(reference_media) != row.get("file_sha256"):
                raise ValueError("original reference audio differs from the restricted key")
            if decoded_wav_identity(media_path) != decoded_wav_identity(reference_media):
                raise ValueError("sanitized review WAV differs from its pinned original PCM")
        elif digest != row.get("file_sha256"):
            raise ValueError("review package audio differs from the restricted key")
        expected_paths.add(relative.as_posix())
        audio_hashes.append(digest)
    if reference_audio_root is not None:
        reference_paths = {
            path.relative_to(reference_package_dir).as_posix()
            for path in reference_audio_root.iterdir()
        }
        if reference_paths != expected_paths:
            raise ValueError("original reference audio set differs from the restricted key")
    if any(not path.is_file() for path in audio_root.iterdir()):
        raise ValueError("review package audio directory contains a non-file entry")
    actual_paths = {path.relative_to(package_dir).as_posix() for path in audio_root.iterdir()}
    if actual_paths != expected_paths:
        raise ValueError("review package audio file set differs from the restricted key")
    audio_set_sha256 = _sha256("\n".join(sorted(audio_hashes)).encode("utf-8"))
    if is_sanitized and audio_set_sha256 != EXPECTED_SANITIZED_REVIEW_AUDIO_SHA256_SET:
        raise ValueError("sanitized review audio differs from the pinned audio set")
    if manifest.get("audio_sha256_set") != audio_set_sha256:
        raise ValueError("review package audio hash set differs from its manifest")
    reviewer_orders = manifest.get("reviewer_order_sha256", {})
    if not all(reviewer_orders.get(str(index)) for index in (1, 2)):
        raise ValueError("review package lacks frozen reviewer order hashes")
    return reviewer_orders, manifest_sha256, audio_set_sha256


def _reviewer_summary(
    key_by_id: dict[str, dict[str, str]], responses: dict[str, dict[str, str]], classes: list[str]
) -> dict[str, Any]:
    exact = 0
    nonambiguous = 0
    nonambiguous_exact = 0
    ambiguous = 0
    by_class: dict[str, dict[str, Any]] = {}
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for blind_id, key_row in key_by_id.items():
        source_label = str(key_row["source_class"])
        judgment = responses[blind_id]["judgment"]
        confusion[source_label][judgment] += 1
        class_summary = by_class.setdefault(
            source_label,
            {"n": 0, "publisher_label_agreement_n": 0, "ambiguous_n": 0},
        )
        class_summary["n"] += 1
        if judgment == AMBIGUOUS:
            ambiguous += 1
            class_summary["ambiguous_n"] += 1
        else:
            nonambiguous += 1
            if judgment == source_label:
                exact += 1
                nonambiguous_exact += 1
                class_summary["publisher_label_agreement_n"] += 1
    for _label, row in by_class.items():
        row["publisher_label_agreement_rate_all"] = row["publisher_label_agreement_n"] / row["n"]
        nonambiguous_n = row["n"] - row["ambiguous_n"]
        row["publisher_label_agreement_rate_nonambiguous"] = (
            row["publisher_label_agreement_n"] / nonambiguous_n if nonambiguous_n else None
        )
        row["ambiguous_rate"] = row["ambiguous_n"] / row["n"]
    return {
        "n": len(responses),
        "publisher_label_agreement_rate_all": exact / len(responses),
        "publisher_label_agreement_rate_nonambiguous": (
            nonambiguous_exact / nonambiguous if nonambiguous else None
        ),
        "nonambiguous_n": nonambiguous,
        "ambiguous_n": ambiguous,
        "ambiguous_rate": ambiguous / len(responses),
        "macro_publisher_label_agreement_rate_all": sum(
            row["publisher_label_agreement_rate_all"] for row in by_class.values()
        )
        / len(by_class),
        "per_source_class": dict(sorted(by_class.items())),
        "confusion_counts_by_source_class": {
            label: dict(sorted(confusion[label].items())) for label in sorted(confusion)
        },
    }


def _interrater_summary(
    first: dict[str, dict[str, str]], second: dict[str, dict[str, str]]
) -> dict[str, Any]:
    labels = sorted(
        {row["judgment"] for row in first.values()} | {row["judgment"] for row in second.values()}
    )
    n = len(first)
    agreement_n = sum(first[item]["judgment"] == second[item]["judgment"] for item in first)
    first_counts = Counter(row["judgment"] for row in first.values())
    second_counts = Counter(row["judgment"] for row in second.values())
    expected = sum(first_counts[label] * second_counts[label] for label in labels) / (n * n)
    observed = agreement_n / n
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return {
        "n": n,
        "raw_agreement_n": agreement_n,
        "raw_agreement_rate": observed,
        "cohen_kappa_nominal": kappa,
        "disagreement_n": n - agreement_n,
    }


def score_reviews(
    *,
    key_path: Path,
    review_package_dir: Path,
    reviewer_one_path: Path,
    reviewer_two_path: Path,
    reference_package_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate complete reviewer sheets and report source-label agreement and reliability."""
    _preflight_completed_sheets(
        review_package_dir=review_package_dir,
        reviewer_one_path=reviewer_one_path,
        reviewer_two_path=reviewer_two_path,
    )
    key_bytes = key_path.read_bytes()
    key_sha256 = _sha256(key_bytes)
    if key_sha256 != EXPECTED_RESTRICTED_KEY_SHA256:
        raise ValueError("restricted key differs from the pinned frozen review sample")
    key = json.loads(key_bytes)
    key_by_id, id_hash, excluded, class_set = _load_key(key)
    classes = sorted(class_set)
    if len(classes) != 23 or "" in classes:
        raise ValueError("restricted key must represent all 23 frozen source classes")
    reviewer_orders, package_manifest_sha256, audio_set_sha256 = _verify_review_package(
        review_package_dir, key, key_by_id, excluded, id_hash, reference_package_dir
    )
    expected_ids = set(key_by_id)
    valid_labels = set(classes)
    reviewer_one = _load_responses(
        reviewer_one_path, expected_ids, valid_labels, reviewer_orders["1"]
    )
    reviewer_two = _load_responses(
        reviewer_two_path, expected_ids, valid_labels, reviewer_orders["2"]
    )
    disagreements = sorted(
        blind_id
        for blind_id in expected_ids
        if reviewer_one[blind_id]["judgment"] != reviewer_two[blind_id]["judgment"]
    )
    return {
        "schema_version": 1,
        "status": (
            "BLIND_REVIEW_SCORED_ADJUDICATION_REQUIRED"
            if disagreements
            else "BLIND_REVIEW_SCORED_NO_DISAGREEMENTS"
        ),
        "interpretation": (
            "Agreement with publisher labels is descriptive label-audit evidence, not "
            "model accuracy "
            "or proof that the publisher labels are ground truth."
        ),
        "sample_count": SAMPLE_COUNT,
        "reviewable_sample_count": len(expected_ids),
        "duration_excluded_count": len(excluded),
        "duration_exclusion_reason_counts": {
            reason: sum(row.get("exclusion_reason") == reason for row in excluded)
            for reason in sorted({row.get("exclusion_reason", "") for row in excluded})
        },
        "sample_id_order_sha256": id_hash,
        "restricted_key_sha256": key_sha256,
        "review_package_manifest_sha256": package_manifest_sha256,
        "review_package_audio_sha256_set": audio_set_sha256,
        "sanitized_audio_pcm_match_verified": reference_package_dir is not None,
        "reviewer_one_sheet_sha256": _file_sha256(reviewer_one_path),
        "reviewer_two_sheet_sha256": _file_sha256(reviewer_two_path),
        "reviewer_one": _reviewer_summary(key_by_id, reviewer_one, classes),
        "reviewer_two": _reviewer_summary(key_by_id, reviewer_two, classes),
        "interrater": _interrater_summary(reviewer_one, reviewer_two),
        "items_requiring_adjudication": disagreements,
        "corpus_fit_admission": False,
        "sealed_evaluation_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restricted_key", type=Path)
    parser.add_argument("reviewer_one_csv", type=Path)
    parser.add_argument("reviewer_two_csv", type=Path)
    parser.add_argument("--review-package", required=True, type=Path)
    parser.add_argument("--reference-review-package", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("review scoring output must be new")
    report = score_reviews(
        key_path=args.restricted_key,
        review_package_dir=args.review_package,
        reviewer_one_path=args.reviewer_one_csv,
        reviewer_two_path=args.reviewer_two_csv,
        reference_package_dir=args.reference_review_package,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
