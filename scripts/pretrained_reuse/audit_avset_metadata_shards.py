"""Audit pinned AVSET-10M metadata shards without accessing source media."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

SOURCE_REVISION = "6de69fe95580d859ce467b7bccd04ea7345bb9e2"
FILES = {
    "avset700k-part00.json": {
        "bytes": 5_709_546,
        "git_blob_sha1": "8e40ff6944b0d435a6ec7b7457a66d71758d8ab5",
        "sha256": "a8b0d13a42f24d43a0ed4e3fe971268828a6778cac0b6b56c861160e361d41a2",
        "family": "manual_audio_labels_from_audioset",
    },
    "avset10m-split000.json": {
        "bytes": 12_579_080,
        "git_blob_sha1": None,
        "sha256": "c609e0d0b4e3a6ad8ef91d9c128f1c73b7fcd3e34fb402311ee7961c6e2baf52",
        "family": "panns_pseudo_audio_labels_from_panda70m",
    },
    "ontology.json": {
        "bytes": 342_780,
        "git_blob_sha1": "cee2c5055a4778833dd165cae4010086e6d4bdc5",
        "sha256": "9c685f4403eecc3ca9be37fd7285cf212feaaea6ff7229d3e7ca89e0d1f2d15d",
        "family": "ontology",
    },
}
REQUIRED_FIELDS = {
    "AVC",
    "End Time",
    "Flag (Sound Separation)",
    "Label",
    "Start Time",
    "Youtube ID",
}


def _git_blob_sha1(payload: bytes) -> str:
    header = b"blob " + str(len(payload)).encode("ascii") + b"\0"
    return hashlib.sha1(header + payload).hexdigest()


def _parse_labels(value: Any) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _parse_seconds(value: Any) -> float:
    text = str(value).strip()
    if ":" not in text:
        return float(text)
    parts = [float(part) for part in text.split(":")]
    if len(parts) != 3:
        raise ValueError("timestamp must be seconds or HH:MM:SS")
    hours, minutes, seconds = parts
    if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError("timestamp component out of range")
    return hours * 3600 + minutes * 60 + seconds


def _normalized_text(value: str) -> str:
    return " ".join(value.casefold().split())


def summarize_shard(records: list[dict[str, Any]], ontology_ids: set[str]) -> dict[str, Any]:
    if not isinstance(records, list):
        raise ValueError("metadata shard must be a JSON list")

    video_counts: Counter[str] = Counter()
    flags: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    caption_hashes: Counter[str] = Counter()
    label_format_counts: Counter[str] = Counter()
    pseudo_label_counts: Counter[str] = Counter()
    invalid: Counter[str] = Counter()
    avc_values: list[float] = []
    duration_values: list[float] = []
    confidence_values: list[float] = []
    text_video_confidences: list[float] = []
    row_hashes: Counter[str] = Counter()
    pseudo_label_rows = 0

    for row in records:
        if not isinstance(row, dict):
            invalid["row_not_object"] += 1
            continue
        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            invalid["missing_required_fields"] += 1
            continue

        video_id = row["Youtube ID"]
        if not isinstance(video_id, str) or len(video_id) != 11:
            invalid["invalid_youtube_id_shape"] += 1
        else:
            video_counts[video_id] += 1

        try:
            start = _parse_seconds(row["Start Time"])
            end = _parse_seconds(row["End Time"])
            avc = float(row["AVC"])
            if not all(math.isfinite(value) for value in (start, end, avc)):
                raise ValueError
            if start < 0 or end <= start:
                invalid["invalid_time_window"] += 1
            else:
                duration_values.append(end - start)
            if not 0 <= avc <= 1:
                invalid["avc_out_of_range"] += 1
            avc_values.append(avc)
        except (TypeError, ValueError):
            invalid["non_numeric_time_or_avc"] += 1

        flag = row["Flag (Sound Separation)"]
        if isinstance(flag, bool) or flag not in (0, 1):
            invalid["invalid_sound_separation_flag"] += 1
        else:
            flags[str(flag)] += 1

        label_value = row["Label"]
        label_ids = _parse_labels(label_value)
        is_ontology_label = bool(label_ids) and all(
            label_id.startswith("/m/") or label_id.startswith("/t/") for label_id in label_ids
        )
        if not label_ids:
            invalid["empty_label_list"] += 1
        elif is_ontology_label:
            label_format_counts["ontology_ids"] += 1
            labels.update(label_ids)
            invalid["unknown_ontology_label_ids"] += sum(
                label_id not in ontology_ids for label_id in label_ids
            )
        elif isinstance(label_value, str):
            label_format_counts["free_text_caption"] += 1
            caption_hashes[
                hashlib.sha256(_normalized_text(label_value).encode("utf-8")).hexdigest()
            ] += 1
        else:
            invalid["unrecognized_label_format"] += 1

        pseudo_labels = row.get("pseudo-label")
        if pseudo_labels is not None:
            pseudo_label_rows += 1
            if not isinstance(pseudo_labels, dict):
                invalid["pseudo_label_not_object"] += 1
            else:
                pseudo_label_counts.update(pseudo_labels.keys())
                for confidence in pseudo_labels.values():
                    if not isinstance(confidence, (int, float)) or not math.isfinite(confidence):
                        invalid["invalid_pseudo_label_confidence"] += 1
                    elif not 0 <= confidence <= 1:
                        invalid["pseudo_label_confidence_out_of_range"] += 1
                    else:
                        confidence_values.append(float(confidence))

        text_confidence = row.get("Text_Video Confidence")
        if text_confidence is not None:
            try:
                parsed_text_confidence = float(text_confidence)
                if (
                    not math.isfinite(parsed_text_confidence)
                    or not 0 <= parsed_text_confidence <= 1
                ):
                    invalid["invalid_text_video_confidence"] += 1
                else:
                    text_video_confidences.append(parsed_text_confidence)
            except (TypeError, ValueError):
                invalid["invalid_text_video_confidence"] += 1

        normalized = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        row_hashes[hashlib.sha256(normalized.encode("utf-8")).hexdigest()] += 1

    durations = sorted(duration_values)
    return {
        "rows": len(records),
        "unique_video_groups": len(video_counts),
        "rows_with_reused_video_id": sum(count > 1 for count in video_counts.values()),
        "max_rows_per_video_id": max(video_counts.values(), default=0),
        "duplicate_canonical_rows": sum(count - 1 for count in row_hashes.values()),
        "label_instances": sum(labels.values()),
        "label_format_row_counts": dict(sorted(label_format_counts.items())),
        "unique_label_ids": len(labels),
        "label_support_min": min(labels.values(), default=0),
        "label_support_median": statistics.median(labels.values()) if labels else None,
        "label_support_max": max(labels.values(), default=0),
        "caption_text": {
            "rows": sum(caption_hashes.values()),
            "unique_normalized_hashes": len(caption_hashes),
            "repeated_rows": sum(count - 1 for count in caption_hashes.values()),
        },
        "sound_separation_flag_counts": dict(sorted(flags.items())),
        "avc": {
            "count": len(avc_values),
            "min": min(avc_values, default=None),
            "median": statistics.median(avc_values) if avc_values else None,
            "max": max(avc_values, default=None),
        },
        "text_video_confidence": {
            "count": len(text_video_confidences),
            "min": min(text_video_confidences, default=None),
            "median": (
                statistics.median(text_video_confidences) if text_video_confidences else None
            ),
            "max": max(text_video_confidences, default=None),
        },
        "duration_seconds": {
            "count": len(durations),
            "min": min(durations, default=None),
            "median": statistics.median(durations) if durations else None,
            "max": max(durations, default=None),
        },
        "pseudo_label": {
            "rows_with_pseudo_labels": pseudo_label_rows,
            "unique_names": len(pseudo_label_counts),
            "prediction_count": sum(pseudo_label_counts.values()),
            "class_support_min": min(pseudo_label_counts.values(), default=0),
            "class_support_median": (
                statistics.median(pseudo_label_counts.values()) if pseudo_label_counts else None
            ),
            "class_support_max": max(pseudo_label_counts.values(), default=0),
            "confidence_min": min(confidence_values, default=None),
            "confidence_median": statistics.median(confidence_values)
            if confidence_values
            else None,
            "confidence_max": max(confidence_values, default=None),
        },
        "invalid_counts": dict(sorted((key, count) for key, count in invalid.items() if count)),
    }


def audit_metadata(directory: Path) -> dict[str, Any]:
    file_results: dict[str, dict[str, Any]] = {}
    decoded: dict[str, Any] = {}
    for filename, expected in FILES.items():
        path = directory / filename
        payload = path.read_bytes()
        actual = {
            "bytes": len(payload),
            "git_blob_sha1": _git_blob_sha1(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        if any(expected[key] is not None and actual[key] != expected[key] for key in actual):
            raise ValueError(f"pinned source hash mismatch: {filename}")
        decoded[filename] = json.loads(payload)
        file_results[filename] = {**actual, "family": expected["family"]}

    ontology = decoded["ontology.json"]
    if not isinstance(ontology, list):
        raise ValueError("ontology must be a JSON list")
    ontology_ids = {str(row.get("id")) for row in ontology if isinstance(row, dict)}
    if len(ontology_ids) != len(ontology):
        raise ValueError("ontology IDs must be present and unique")

    manual_name = "avset700k-part00.json"
    pseudo_name = "avset10m-split000.json"
    manual_rows = decoded[manual_name]
    pseudo_rows = decoded[pseudo_name]
    manual = summarize_shard(manual_rows, ontology_ids)
    pseudo = summarize_shard(pseudo_rows, ontology_ids)
    manual_ids = {row.get("Youtube ID") for row in manual_rows if isinstance(row, dict)}
    pseudo_ids = {row.get("Youtube ID") for row in pseudo_rows if isinstance(row, dict)}

    return {
        "schema_version": 1,
        "status": "PASS_PINNED_METADATA_INTEGRITY_AUDIT",
        "source": {
            "repository": "avset10m/avset10m",
            "revision": SOURCE_REVISION,
            "license_claim": (
                "CC BY 4.0 for dataset work/metadata; README requires separate compliance "
                "with underlying source video licenses"
            ),
            "files": file_results,
            "ontology_classes": len(ontology_ids),
        },
        "shards": {
            manual_name: manual,
            pseudo_name: pseudo,
        },
        "cross_shard": {
            "shared_video_ids": len(manual_ids & pseudo_ids),
            "manual_shard_video_ids": len(manual_ids),
            "pseudo_shard_video_ids": len(pseudo_ids),
        },
        "access": {
            "metadata_only": True,
            "underlying_audio_or_video_accessed": False,
            "evaluation_split_accessed": False,
            "model_or_gpu_used": False,
            "paid_compute": False,
        },
        "limitations": [
            "This audits two JSON files and an ontology in the pinned Hub tree, "
            "not the claimed full 10M-scale release.",
            "Rows have public YouTube IDs, but these shards include no independent "
            "publisher train/validation/test assignment.",
            "CC BY 4.0 for metadata does not clear third-party video rights; the "
            "README points to each source license.",
            "AV correspondence scores and pseudo-labels are generated targets, "
            "not verified Decision labels or proof both inputs are necessary.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; refusing to overwrite an audit receipt")
    result = audit_metadata(args.metadata_directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "shards": result["shards"],
                "cross_shard": result["cross_shard"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
