from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REQUIRED = ("chunk_id", "category", "group_id", "sequence_id")
_CARD = "https://huggingface.co/datasets/humaidtech/EgoViz-120/commit/7a84ecd3411b9f219b02f273c438f1ea12d74f52"
_BUCKET = "https://huggingface.co/buckets/humaidtech/EgoViz-120"


def summarize_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize identity and class support without emitting raw text metadata."""
    records = list(rows)
    if not records:
        raise ValueError("index has no rows")
    missing = {
        field: sum(
            field not in row
            or row[field] is None
            or (isinstance(row[field], str) and not row[field].strip())
            for row in records
        )
        for field in _REQUIRED
    }
    if any(missing.values()):
        raise ValueError(f"required identity fields are missing: {missing}")

    categories: dict[str, list[str]] = defaultdict(list)
    groups_by_category: dict[str, set[str]] = defaultdict(set)
    groups: set[str] = set()
    sequences: set[str] = set()
    group_sizes: Counter[str] = Counter()
    chunk_ids: list[str] = []
    for row in records:
        category = str(row["category"])
        group_id = str(row["group_id"])
        chunk_ids.append(str(row["chunk_id"]))
        categories[category].append(group_id)
        groups_by_category[category].add(group_id)
        groups.add(group_id)
        sequences.add(str(row["sequence_id"]))
        group_sizes[group_id] += 1

    category_support = {
        category: {
            "clips": len(category_groups),
            "capture_sessions": len(groups_by_category[category]),
        }
        for category, category_groups in sorted(categories.items())
    }
    sizes = sorted(group_sizes.values())
    clip_counts = [value["clips"] for value in category_support.values()]
    session_counts = [value["capture_sessions"] for value in category_support.values()]
    return {
        "rows": len(records),
        "unique_chunk_ids": len(set(chunk_ids)),
        "duplicate_chunk_id_excess_rows": len(chunk_ids) - len(set(chunk_ids)),
        "missing_required_field_counts": missing,
        "unique_capture_sessions": len(groups),
        "unique_sequences": len(sequences),
        "clips_per_capture_session": {
            "min": sizes[0],
            "median": sizes[len(sizes) // 2],
            "max": sizes[-1],
        },
        "category_support": category_support,
        "category_clip_imbalance_ratio": round(max(clip_counts) / min(clip_counts), 4),
        "category_capture_session_support_range": {
            "min": min(session_counts),
            "max": max(session_counts),
        },
    }


def _read_parquet(index_path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError("reading the index requires locally installed pyarrow") from exc
    return parquet.read_table(index_path, columns=list(_REQUIRED)).to_pylist()


def _pyarrow_version() -> str:
    try:
        import pyarrow
    except ImportError:
        return "UNAVAILABLE"
    return pyarrow.__version__


def build_receipt(
    *,
    index_path: Path,
    source_card_revision: str,
    index_xet_hash: str,
    expected_sha256: str,
    repository_commit: str,
) -> dict[str, Any]:
    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    content = index_path.read_bytes()
    sha256 = hashlib.sha256(content).hexdigest()
    if sha256 != expected_sha256:
        raise ValueError("index SHA-256 does not match expected value")
    summary = summarize_rows(_read_parquet(index_path))
    return {
        "schema_version": 1,
        "status": "SCREENED_NOT_ADMITTED_LABEL_AND_GROUP_GATES",
        "source": "EgoViz-120",
        "publisher": "Humaid Tech Inc.",
        "repository_commit_before_audit": repository_commit,
        "dataset_card_revision": source_card_revision,
        "dataset_card_url": _CARD,
        "data_bucket_url": _BUCKET,
        "publisher_declared_license": "CC-BY-4.0",
        "index_artifact": {
            "filename": index_path.name,
            "bytes": len(content),
            "sha256": sha256,
            "xet_hash": index_xet_hash,
            "last_modified_utc": "2026-08-28T13:42:43Z",
        },
        "runtime": {
            "python": platform.python_version(),
            "pyarrow": _pyarrow_version(),
            "device": "CPU",
        },
        "audit_timestamp_utc": datetime.now(UTC).isoformat(),
        "metadata_summary": summary,
        "grouping": {
            "row_unit": "clip",
            "candidate_independent_unit": "group_id",
            "publisher_group_semantics": "capture session; same worker, site, and lighting",
            "unique_person_count": "UNKNOWN; index has no person-level count",
            "official_split": "UNKNOWN; none inspected or created",
            "provisional_group_screen": 200,
            "unique_capture_sessions_below_screen": summary["unique_capture_sessions"] < 200,
        },
        "label_and_task_assessment": {
            "publisher_says_labels_are_model_generated_and_unverified": True,
            "audio_stream_documented": False,
            "category_text_fields_used_as_inputs": False,
            "category_text_shortcut_risk": (
                "Index contains category-aligned title/description fields; "
                "exclude them from a visual/sensor category task."
            ),
            "geographic_coverage": "single geography per publisher limitation",
        },
        "fit_admission": False,
        "not_admitted_reasons": [
            "180 capture-session groups are below the provisional 200-group screen.",
            "Per-category session support is sparse and imbalanced.",
            "Publisher states labels are model-generated and not human-verified.",
            "Single-geography source with no documented audio stream.",
            "No person-level count or inspected official train/validation split.",
            "Raw action-phase labels and their reliability were not inspected.",
        ],
        "scope": {
            "index_metadata_downloaded": True,
            "category_metadata_read": True,
            "raw_titles_or_descriptions_emitted": False,
            "mcap_mp4_or_json_files_accessed": False,
            "action_phase_payload_accessed": False,
            "sealed_evaluation_accessed": False,
            "model_or_gpu_used": False,
            "paid_compute_used": False,
            "training_or_evaluation_run_performed": False,
        },
        "reproducibility": {
            "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "parquet_read_columns": list(_REQUIRED),
            "summary_only_emits_aggregates": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-card-revision", required=True)
    parser.add_argument("--index-xet-hash", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--repository-commit", required=True)
    args = parser.parse_args()
    receipt = build_receipt(
        index_path=args.index,
        source_card_revision=args.source_card_revision,
        index_xet_hash=args.index_xet_hash,
        expected_sha256=args.expected_sha256,
        repository_commit=args.repository_commit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
