"""Audit the public AudioDecisionBench provenance for a CC0/CC-BY-only cohort.

This script reads provenance metadata only. It does not read audio, Parquet
payloads, answer targets, or model outputs. It preserves complete contrast
groups and writes only aggregate counts, not decision/asset IDs or creator data.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ALLOWED_DECISION_KEYS = {
    "audio_asset_id",
    "coverage",
    "decision_id",
    "group_id",
    "modality",
    "provenance",
    "record_sha256",
    "recorded_license_ref",
    "source_keys",
    "supervision_provenance",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl_gzip(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def classify_license_value(value: object) -> str:
    if not isinstance(value, str):
        return "nonstandard_or_unresolved"
    text = value.casefold()
    if any(
        term in text
        for term in (
            "noncommercial",
            "non-commercial",
            "-nc",
            "share alike",
            "share-alike",
            "-sa",
            "no derivatives",
            "-nd",
        )
    ):
        return "excluded_restrictive_or_sharealike"
    if "cc0" in text or "public domain dedication" in text:
        return "cc0"
    if re.search(r"\bcc[- ]?by[- ]?(?:3(?:\.0)?|4(?:\.0)?)\b", text):
        return "cc-by"
    return "nonstandard_or_unresolved"


def classify_license_ref(ref: str | None, license_records: dict[str, dict]) -> str:
    if not ref or ref not in license_records:
        return "missing_or_unknown"
    entry = license_records[ref]
    value = entry.get("value")
    if isinstance(value, str):
        return classify_license_value(value)
    component_refs = entry.get("component_license_refs")
    if isinstance(component_refs, dict) and component_refs:
        classes = {
            classify_license_ref(component_ref, license_records)
            for component_ref in component_refs.values()
        }
        if classes == {"cc0"}:
            return "cc0"
        if classes and classes <= {"cc0", "cc-by"}:
            return "cc-by"
        if "excluded_restrictive_or_sharealike" in classes:
            return "excluded_restrictive_or_sharealike"
        return "nonstandard_or_unresolved"
    return "nonstandard_or_unresolved"


def _asset_chain_license(
    asset_id: str | None,
    assets: dict[str, dict],
    license_records: dict[str, dict],
) -> tuple[bool, set[str], set[str]]:
    if not asset_id:
        return False, {"missing_or_unknown"}, set()
    pending = [asset_id]
    seen: set[str] = set()
    classes: set[str] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        asset = assets.get(current)
        if asset is None:
            classes.add("missing_or_unknown")
            continue
        classes.add(classify_license_ref(asset.get("recorded_license_ref"), license_records))
        parents = asset.get("parent_asset_ids", [])
        if not isinstance(parents, list):
            classes.add("missing_or_unknown")
            continue
        pending.extend(str(parent) for parent in parents if parent)
    return bool(classes) and classes <= {"cc0", "cc-by"}, classes, seen


def _source_identity_summary(group_rows: dict[str, list[dict]], assets: dict[str, dict]) -> dict:
    """Summarize cross-contrast-group media identity links without emitting IDs."""
    parent = {group_id: group_id for group_id in group_rows}

    def find(group_id: str) -> str:
        while parent[group_id] != group_id:
            parent[group_id] = parent[parent[group_id]]
            group_id = parent[group_id]
        return group_id

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    identity_groups: dict[str, dict[str, set[str]]] = {
        key: defaultdict(set)
        for key in (
            "asset_id",
            "original_recording_id",
            "recording_group_id",
            "sha256",
            "pcm_sha256",
        )
    }
    for group_id, rows in group_rows.items():
        for row in rows:
            for asset_id in row["asset_chain_ids"]:
                asset = assets.get(asset_id)
                if asset is None:
                    continue
                values = {
                    "asset_id": asset_id,
                    "original_recording_id": asset.get("original_recording_id"),
                    "recording_group_id": asset.get("recording_group_id"),
                    "sha256": asset.get("sha256"),
                    "pcm_sha256": asset.get("pcm_sha256"),
                }
                for identity_type, value in values.items():
                    if value:
                        identity_groups[identity_type][str(value)].add(group_id)

    shared_identity_counts: dict[str, dict[str, int]] = {}
    groups_touched_by_identity: dict[str, int] = {}
    for identity_type, identities in identity_groups.items():
        shared = [groups for groups in identities.values() if len(groups) > 1]
        touched = set().union(*shared) if shared else set()
        shared_identity_counts[identity_type] = {
            "distinct_identity_values": len(identities),
            "identity_values_shared_across_groups": len(shared),
        }
        groups_touched_by_identity[identity_type] = len(touched)
        for groups in shared:
            ordered = sorted(groups)
            for group_id in ordered[1:]:
                union(ordered[0], group_id)

    component_sizes: Counter[str] = Counter(find(group_id) for group_id in group_rows)
    return {
        "groups_touched_by_cross_group_identity": groups_touched_by_identity,
        "identity_overlap_counts": shared_identity_counts,
        "source_connected_components_after_identity_closure": len(component_sizes),
        "largest_source_connected_component_groups": max(component_sizes.values(), default=0),
        "independent_component_id_mapping_verified": False,
        "interpretation": (
            "Metadata identity components are a conservative resampling unit, "
            "not the benchmark's official component_id."
        ),
    }


def audit_public_cohort(
    decisions: list[dict],
    assets_rows: list[dict],
    license_records: dict[str, dict],
) -> dict:
    assets = {str(row["asset_id"]): row for row in assets_rows if row.get("asset_id")}
    if len(assets) != len(assets_rows):
        raise ValueError("audio asset metadata contains missing or duplicate asset IDs")
    if any(set(row) != ALLOWED_DECISION_KEYS for row in decisions):
        raise ValueError("decision trace schema changed; refusing to inspect unknown fields")
    if len({row.get("decision_id") for row in decisions}) != len(decisions):
        raise ValueError("decision trace contains duplicate decision IDs")

    group_rows: dict[str, list[dict]] = defaultdict(list)
    per_row_reason: Counter[str] = Counter()
    for row in decisions:
        group_id = row.get("group_id")
        if not group_id:
            raise ValueError("decision trace row lacks contrast group ID")
        annotation_class = classify_license_ref(row.get("recorded_license_ref"), license_records)
        audio_ok, audio_classes, asset_chain_ids = _asset_chain_license(
            row.get("audio_asset_id"), assets, license_records
        )
        row_ok = annotation_class in {"cc0", "cc-by"} and audio_ok
        reason = (
            "eligible"
            if row_ok
            else "+".join(
                sorted(
                    ({annotation_class} if annotation_class not in {"cc0", "cc-by"} else set())
                    | (audio_classes if not audio_ok else set())
                )
            )
        )
        per_row_reason["recorded_terms_match_allowlist" if reason == "eligible" else reason] += 1
        group_rows[str(group_id)].append(
            {
                "eligible": row_ok,
                "source": str(
                    row["provenance"].get("source_family")
                    or row["provenance"].get("source")
                    or "unknown"
                ),
                "task": str(
                    row["provenance"].get("task_family")
                    or row["provenance"].get("primary_task")
                    or "unknown"
                ),
                "independent_evidence_id": str(
                    row["provenance"].get("independent_evidence_id") or "unknown"
                ),
                "asset_chain_ids": asset_chain_ids,
            }
        )

    complete_groups = {
        group_id: rows
        for group_id, rows in group_rows.items()
        if all(row["eligible"] for row in rows)
    }
    retained_rows = [row for rows in complete_groups.values() for row in rows]
    retained_independent_evidence_ids = {
        row["independent_evidence_id"]
        for row in retained_rows
        if row["independent_evidence_id"] != "unknown"
    }
    source_counts = Counter(row["source"] for row in retained_rows)
    task_counts = Counter(row["task"] for row in retained_rows)
    retained_asset_ids = {asset_id for row in retained_rows for asset_id in row["asset_chain_ids"]}
    retained_assets = [assets[asset_id] for asset_id in retained_asset_ids if asset_id in assets]
    creator_metadata_count = sum(
        bool(
            asset.get("recorded_creators")
            or asset.get("original_track_records")
            or asset.get("original_freesound_records")
        )
        for asset in retained_assets
    )
    original_recording_id_count = sum(
        bool(asset.get("original_recording_id")) for asset in retained_assets
    )
    upstream_locator_count = sum(bool(asset.get("source_url")) for asset in retained_assets)
    return {
        "schema_version": 1,
        "audit_type": "metadata_only_recorded_license_term_complete_contrast_group_screen",
        "allowed_recorded_audio_and_annotation_terms": ["CC0", "CC BY 3.0", "CC BY 4.0"],
        "decision_answers_read": False,
        "audio_payload_read": False,
        "model_or_predictions_read": False,
        "public_decisions_total": len(decisions),
        "audio_assets_metadata_total": len(assets_rows),
        "contrast_groups_total": len(group_rows),
        "row_recorded_term_classes_before_group_closure": dict(sorted(per_row_reason.items())),
        "contrast_groups_whose_recorded_terms_all_match_allowlist": len(complete_groups),
        "decisions_after_complete_contrast_group_closure": len(retained_rows),
        "distinct_independent_evidence_ids_after_closure": len(retained_independent_evidence_ids),
        "mapping_of_independent_evidence_id_to_benchmark_component_id_verified": False,
        "audio_asset_chain_metadata_after_closure": {
            "unique_asset_and_parent_count": len(retained_assets),
            "with_creator_or_track_credit_metadata": creator_metadata_count,
            "with_original_recording_id": original_recording_id_count,
            "with_upstream_source_url": upstream_locator_count,
        },
        "source_identity_after_contrast_group_closure": {
            "public_release": _source_identity_summary(group_rows, assets),
            "recorded_term_allowlist_candidate": _source_identity_summary(complete_groups, assets),
        },
        "source_counts_after_group_closure": dict(sorted(source_counts.items())),
        "task_family_counts_after_group_closure": dict(sorted(task_counts.items())),
        "contrast_groups_with_any_nonwhitelisted_or_unknown_recorded_terms": len(group_rows)
        - len(complete_groups),
        "decision_ids_or_asset_ids_written": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--licenses", type=Path, required=True)
    parser.add_argument("--metadata-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    receipt = json.loads(args.metadata_receipt.read_text(encoding="utf-8"))
    revision = receipt.get("revision")
    if revision != "18925e0c3f3584ec6ce9dee33e42b7112bf2617e":
        raise ValueError("metadata receipt revision differs from the screened pin")
    decisions = load_jsonl_gzip(args.decisions)
    assets = load_jsonl_gzip(args.assets)
    license_doc = json.loads(args.licenses.read_text(encoding="utf-8"))
    result = audit_public_cohort(decisions, assets, license_doc.get("records", {}))
    result["dataset_revision"] = revision
    result["decision_trace_sha256"] = sha256_file(args.decisions)
    result["audio_asset_trace_sha256"] = sha256_file(args.assets)
    result["license_registry_sha256"] = sha256_file(args.licenses)
    result["metadata_receipt_sha256"] = sha256_file(args.metadata_receipt)
    result["auditor_source_sha256"] = sha256_file(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "public_decisions_total",
                    "contrast_groups_total",
                    "contrast_groups_whose_recorded_terms_all_match_allowlist",
                    "decisions_after_complete_contrast_group_closure",
                    "distinct_independent_evidence_ids_after_closure",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
