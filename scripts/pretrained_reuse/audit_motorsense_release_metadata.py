"""Audit pinned MotorSense Hub inventory metadata without reading data payloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

HUB_ID = "edessa/motorsense"
HUB_REVISION = "3fec7844694f692a11d2818735aec535a001b7f7"
GITHUB_REVISION = "536180c611834ae81a8dea14716896284057da77"
HUB_API_SHA256 = "be70dd6f2dd5524f389a162d4d62d63a96bf9994855d4ef0b56abe40cd2f3c16"
README_SHA256 = "c91d2cd304d6861576bb688f567c84820951857fd278fa3d8df005e099425f2e"
TREE_PAGE_SHA256 = (
    "69ce7fa9a512eb59d97298b32ac27d1de97ce35863fb8ef7733126a80042e63f",
    "aa38614d2b5c1049630f286802f4c321d8c2d5303ae9806e6af482da1bf185c9",
    "4f7afb209639c235fe5c605c2b8bc836c4e2be515aee40e3382999f70109d7b0",
)
TREE_URL = (
    f"https://huggingface.co/api/datasets/{HUB_ID}/tree/{HUB_REVISION}"
    "?recursive=true&expand=false&limit=1000"
)
LICENSE_DOCUMENT = re.compile(r"(^|/)(LICENSE(?:\.md)?|TERMS(?:\.md)?|DATA\.md)$", re.I)
NEXT_LINK = re.compile(r'<([^>]+)>\s*;\s*rel="next"')


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def parse_next_link(link_header: str | None) -> str | None:
    """Return the next pagination URL from an HTTP Link header, if present."""
    if not link_header:
        return None
    match = NEXT_LINK.search(link_header)
    return match.group(1) if match else None


def summarize_inventory(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize the pinned Hub file tree without storing paths or record IDs."""
    paths: set[str] = set()
    files: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("type") not in {"file", "directory"}:
            raise ValueError("tree entry has an invalid shape")
        path = entry.get("path")
        if not isinstance(path, str) or not path or path in paths:
            raise ValueError("tree paths must be non-empty and unique")
        paths.add(path)
        if entry["type"] == "file":
            size = entry.get("size")
            if not isinstance(size, int) or size < 0:
                raise ValueError("file size must be a non-negative integer")
            files.append(entry)

    recording_file_counts: dict[str, int] = defaultdict(int)
    recording_frame_archives: set[str] = set()
    annotation_bytes = 0
    checkpoint_bytes = 0
    metadata_bytes = 0
    for entry in files:
        path = entry["path"]
        size = entry["size"]
        if path.startswith("recordings/"):
            parts = path.split("/")
            if len(parts) < 3:
                raise ValueError("recording file path lacks a recording ID and filename")
            recording_file_counts[parts[1]] += 1
            if path.endswith("/frames.tar"):
                recording_frame_archives.add(parts[1])
        elif path.startswith("annotations/"):
            annotation_bytes += size
        elif path.startswith("checkpoints/"):
            checkpoint_bytes += size
        elif path.startswith("metadata/"):
            metadata_bytes += size

    return {
        "tree_entries": len(entries),
        "files": len(files),
        "total_bytes": sum(entry["size"] for entry in files),
        "recording_directories": len(recording_file_counts),
        "recording_frame_archives": len(recording_frame_archives),
        "recording_files": sum(recording_file_counts.values()),
        "annotation_bytes": annotation_bytes,
        "checkpoint_bytes": checkpoint_bytes,
        "metadata_bytes": metadata_bytes,
        "explicit_license_document_count": sum(
            bool(LICENSE_DOCUMENT.search(entry["path"])) for entry in files
        ),
    }


def _read_url(url: str) -> tuple[bytes, dict[str, str]]:
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-omni-decision-metadata-audit"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read(), dict(response.headers.items())


def audit_release() -> dict[str, Any]:
    """Fetch and verify only repository metadata, the dataset card, and file inventory."""
    api_bytes, _ = _read_url(f"https://huggingface.co/api/datasets/{HUB_ID}")
    if _sha256(api_bytes) != HUB_API_SHA256:
        raise ValueError("Hub API metadata hash mismatch")
    api = json.loads(api_bytes)
    if api.get("sha") != HUB_REVISION or api.get("cardData", {}).get("license") != "other":
        raise ValueError("Hub revision or license tag differs from the pinned source")

    readme_bytes, _ = _read_url(
        f"https://huggingface.co/datasets/{HUB_ID}/resolve/{HUB_REVISION}/README.md"
    )
    if _sha256(readme_bytes) != README_SHA256:
        raise ValueError("pinned dataset card hash mismatch")

    entries: list[dict[str, Any]] = []
    page_hashes: list[str] = []
    next_url: str | None = TREE_URL
    while next_url:
        page_bytes, headers = _read_url(next_url)
        page_hashes.append(_sha256(page_bytes))
        page = json.loads(page_bytes)
        if not isinstance(page, list):
            raise ValueError("Hub tree response must be a JSON list")
        entries.extend(page)
        next_url = parse_next_link(headers.get("Link"))
        if len(page_hashes) > len(TREE_PAGE_SHA256):
            raise ValueError("unexpected extra tree page")

    if tuple(page_hashes) != TREE_PAGE_SHA256:
        raise ValueError("pinned Hub tree page hash mismatch")
    inventory = summarize_inventory(entries)
    expected = {
        "tree_entries": 2240,
        "files": 1864,
        "total_bytes": 885_215_118_517,
        "recording_directories": 370,
        "recording_frame_archives": 370,
        "recording_files": 1850,
        "annotation_bytes": 29_136_132,
        "checkpoint_bytes": 328_998_282,
        "metadata_bytes": 18_012,
        "explicit_license_document_count": 0,
    }
    if inventory != expected:
        raise ValueError("pinned Hub tree inventory differs from the reviewed result")

    return {
        "schema_version": 1,
        "status": "REVIEW_NOT_ADMITTED",
        "source": {
            "name": "MotorSense",
            "hub_id": HUB_ID,
            "hub_revision": HUB_REVISION,
            "hub_card_license_tag": "other",
            "github_repository": "edess442/MotorSense",
            "github_revision": GITHUB_REVISION,
            "reported_recordings": 370,
            "reported_action_segments": 5209,
            "reported_contact_intervals": 4700,
            "action_annotated_recordings": 85,
            "contact_annotated_recordings": 57,
        },
        "pinned_metadata": {
            "hub_api_sha256": HUB_API_SHA256,
            "dataset_card_sha256": README_SHA256,
            "tree_page_sha256": list(TREE_PAGE_SHA256),
            **inventory,
        },
        "gates": {
            "dataset_terms_for_product_training": "unresolved; paper describes research-use terms",
            "participant_disjoint_downstream_validation": "not established",
            "smartphone_participant_identity": "not attributed in dataset card",
            "annotation_agreement_or_human_review": "not established in inspected public materials",
            "sampled_window_signal_quality": (
                "paper reports about 4% candidate training windows dropped for EMG gaps, "
                "saturation, or artifacts"
            ),
            "audio_payload": "not present in pinned Hub recording file inventory",
            "supplied_option_decision_contract": (
                "not supplied; action/contact tasks need a predeclared conversion"
            ),
            "product_relevant_claim": "narrow video plus EMG/IMU sensorimotor tasks only",
        },
        "access": {
            "public_repository_metadata_accessed": True,
            "dataset_card_accessed": True,
            "file_inventory_accessed": True,
            "annotation_file_contents_accessed": False,
            "media_or_sensor_payload_accessed": False,
            "model_or_gpu_used": False,
            "training_or_evaluation_performed": False,
            "paid_compute": False,
        },
        "reason_not_admitted": [
            (
                "The Hub marks the data license as 'other' and the inspected revision contains "
                "no explicit license/terms document; the paper says separate research-use "
                "terms apply, so product-training scope is unverified."
            ),
            (
                "The smartphone recordings are not attributed to participants, preventing a "
                "complete participant-held-out split from published identifiers."
            ),
            (
                "The exact human annotation review/agreement protocol was not established "
                "from inspected public materials."
            ),
            (
                "The source lacks the product's supplied-option probability contract and a "
                "documented audio payload in the pinned inventory."
            ),
        ],
        "report": "docs/pretrained_reuse/R2_MOTORSENSE_SOURCE_DATA_SCREEN_20261210.md",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    result = audit_release()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
