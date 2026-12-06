"""Prepare a bounded, label-blinded fit-only image review packet."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from scripts.pretrained_reuse.audit_snapshot_serengeti_fit_cohort_expert_overlap import (
    CONSENSUS_SHA256,
    GOLD_SHA256,
    _canonical_species,
    _read_selected_rows,
    sha256_file,
    summarize_fit_overlap,
)
from scripts.pretrained_reuse.audit_snapshot_serengeti_train_media_sample import (
    IMAGE_HOST,
    image_url,
    inspect_media,
)

AUDIT_SHA256 = "64adec7f824f6982cf1b40b0400f66409aa70a89a7fdfd8c85c369159cf2d762"
DEFAULT_SEED = 20261206
SPECIES_DISPLAY = {
    "buffalo": "African buffalo",
    "elephant": "African elephant",
    "gazellegrants": "Grant's gazelle",
    "gazellethomsons": "Thomson's gazelle",
    "giraffe": "giraffe",
    "impala": "impala",
    "wildebeest": "wildebeest",
    "zebra": "zebra",
}


def _rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def _build_label_maps(
    consensus_rows: list[dict[str, str]], expert_rows: list[dict[str, str]]
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], set[str]]:
    consensus: dict[str, dict[str, str]] = defaultdict(dict)
    expert: dict[str, dict[str, str]] = defaultdict(dict)
    for target, rows in ((consensus, consensus_rows), (expert, expert_rows)):
        for row in rows:
            event_id = row.get("CaptureEventID", "")
            species = _canonical_species(row.get("Species", ""))
            if not event_id or not species or species in target[event_id]:
                raise ValueError("duplicate or incomplete event/species label row")
            target[event_id][species] = row.get("Count", "").strip()
    impossible = {event for event, labels in expert.items() if "impossible" in labels}
    return consensus, expert, impossible


def _targets(
    query: dict[str, Any],
    consensus: dict[str, dict[str, str]],
    expert: dict[str, dict[str, str]],
    impossible: set[str],
) -> tuple[str, str] | None:
    event_id = query["event_id"]
    species = _canonical_species(query["species"])
    if event_id in impossible or event_id not in expert:
        return None
    if query["task"] == "presence":
        source = "yes" if species in consensus.get(event_id, {}) else "no"
        if str(query["target"]).strip().casefold() != source:
            raise ValueError(f"cohort presence target differs from consensus: {query['query_id']}")
        reference = "yes" if species in expert[event_id] else "no"
    elif query["task"] == "count":
        if species not in consensus.get(event_id, {}) or species not in expert[event_id]:
            return None
        source = str(query["target"]).strip()
        if source != consensus[event_id][species]:
            raise ValueError(f"cohort count target differs from consensus: {query['query_id']}")
        reference = expert[event_id][species]
    else:
        raise ValueError(f"unsupported query task: {query['task']}")
    return source, reference


def select_blind_cases(
    fit_queries: list[dict[str, Any]],
    consensus: dict[str, dict[str, str]],
    expert: dict[str, dict[str, str]],
    impossible: set[str],
    audit_mismatches: list[dict[str, str]],
    *,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Mix each audited fit mismatch with one same-task/species agreement control."""
    by_query_id = {query["query_id"]: query for query in fit_queries}
    if len(by_query_id) != len(fit_queries):
        raise ValueError("fit query IDs must be unique")

    mismatch_queries: list[dict[str, Any]] = []
    mismatch_events: set[str] = set()
    for mismatch in audit_mismatches:
        query = by_query_id.get(mismatch["query_id"])
        if query is None or query["event_id"] in mismatch_events:
            raise ValueError("audited mismatch is missing or repeats a fit event")
        pair = _targets(query, consensus, expert, impossible)
        if pair is None or pair[0] == pair[1]:
            raise ValueError(
                "audited mismatch no longer matches pinned labels: "
                f"{mismatch['query_id']}"
            )
        if (
            query["task"] != mismatch["task"]
            or _canonical_species(query["species"]) != mismatch["species"]
            or pair[0] != mismatch["cohort_target"]
            or pair[1] != mismatch["expert_target"]
        ):
            raise ValueError(f"audited mismatch fields disagree: {mismatch['query_id']}")
        mismatch_queries.append(query)
        mismatch_events.add(query["event_id"])

    used_events = set(mismatch_events)
    cases: list[dict[str, Any]] = [
        {"query": query, "case_type": "targeted_review"} for query in mismatch_queries
    ]
    for query in mismatch_queries:
        task = query["task"]
        species = _canonical_species(query["species"])
        candidate_controls = []
        for candidate in fit_queries:
            if (
                candidate["task"] != task
                or _canonical_species(candidate["species"]) != species
                or candidate["event_id"] in used_events
            ):
                continue
            pair = _targets(candidate, consensus, expert, impossible)
            if pair is not None and pair[0] == pair[1]:
                candidate_controls.append(candidate)
        candidate_controls.sort(key=lambda item: _rank(seed, item["query_id"]))
        if not candidate_controls:
            raise ValueError(f"no same-task/species control available for {query['query_id']}")
        control = candidate_controls[0]
        used_events.add(control["event_id"])
        cases.append({"query": control, "case_type": "matched_control"})

    if len(cases) != 2 * len(mismatch_queries):
        raise ValueError("review packet must contain one control per mismatch")
    if len({case["query"]["event_id"] for case in cases}) != len(cases):
        raise ValueError("review cases must use distinct capture events")
    cases.sort(key=lambda case: _rank(seed, f"order:{case['query']['query_id']}"))
    for index, case in enumerate(cases, start=1):
        case["review_id"] = f"R-{index:03d}"
    return cases


def _download_image(
    relative_path: str, *, timeout: float, max_bytes: int
) -> tuple[bytes, dict[str, Any]]:
    request = urllib.request.Request(
        image_url(relative_path), headers={"User-Agent": "tiny-omni-decision-review/1"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise ValueError("unexpected media HTTP status")
        final_url = urllib.parse.urlparse(response.geturl())
        if final_url.scheme != "https" or final_url.hostname != IMAGE_HOST:
            raise ValueError("media redirect left the pinned HTTPS host")
        content_type = response.headers.get("Content-Type", "")
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > max_bytes:
            raise ValueError("image exceeds per-image byte limit")
        payload = response.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError("image exceeds per-image byte limit")
    metadata = inspect_media(payload, content_type=content_type)
    if content_length and int(content_length) != len(payload):
        raise ValueError("image content length mismatch")
    metadata["content_length"] = int(content_length) if content_length else None
    metadata["http_status"] = 200
    metadata["content_type"] = content_type.split(";", 1)[0].strip().lower()
    return payload, metadata


def _task_prompt(query: dict[str, Any]) -> str:
    species = SPECIES_DISPLAY.get(_canonical_species(query["species"]), query["species"])
    if query["task"] == "presence":
        return f"Is {species} present in any frame? yes / no / uncertain"
    return (
        f"Count {species} across this event: none / 1 / 2 / 3 / 4 / 5 / 6 / 7 / "
        "8 / 9 / 10 / 11-50 / 51+ / uncertain"
    )


def _render_review_page(
    case: dict[str, Any],
    payloads: list[tuple[bytes, dict[str, Any]]],
    destination: Path,
) -> dict[str, Any]:
    query = case["query"]
    cell_width, cell_height, header_height = 480, 360, 88
    page = Image.new(
        "RGB", (cell_width * len(payloads), cell_height + header_height), "white"
    )
    draw = ImageDraw.Draw(page)
    task_label = _task_prompt(query)
    draw.text((12, 10), case["review_id"], fill="black")
    draw.text((12, 34), task_label, fill="black")
    draw.text((12, 60), "Frames shown in source order; bottom 12% masked.", fill="black")
    frame_receipts = []
    for index, (payload, metadata) in enumerate(payloads, start=1):
        with Image.open(BytesIO(payload)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        mask = max(1, round(image.height * 0.12))
        ImageDraw.Draw(image).rectangle(
            (0, image.height - mask, image.width, image.height), fill=(128, 128, 128)
        )
        image.thumbnail((cell_width - 12, cell_height - 32), Image.Resampling.LANCZOS)
        x0 = (index - 1) * cell_width
        x = x0 + (cell_width - image.width) // 2
        y = header_height + 8 + (cell_height - 16 - image.height) // 2
        page.paste(image, (x, y))
        draw.text((x0 + 8, header_height + 4), f"Frame {index}", fill="black")
        frame_receipts.append(metadata)
    page.save(destination, format="PNG", optimize=True)
    return {
        "review_id": case["review_id"],
        "task": query["task"],
        "species": _canonical_species(query["species"]),
        "image_count": len(payloads),
        "masked_bottom_fraction": 0.12,
        "source_images": [
            {
                key: item[key]
                for key in (
                    "sha256",
                    "bytes",
                    "width",
                    "height",
                    "content_length",
                    "http_status",
                    "content_type",
                )
            }
            for item in frame_receipts
        ],
        "page_sha256": sha256_file(destination),
        "page_bytes": destination.stat().st_size,
    }


def prepare_packet(
    *,
    cohort_path: Path,
    consensus_path: Path,
    expert_path: Path,
    audit_path: Path,
    packet_directory: Path,
    key_path: Path,
    expected_cohort_sha256: str,
    max_total_bytes: int = 134_217_728,
    max_image_bytes: int = 16_777_216,
    timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    if packet_directory.exists() or key_path.exists():
        raise FileExistsError("refusing to overwrite the blinded packet or answer key")
    expected = {
        cohort_path: expected_cohort_sha256,
        consensus_path: CONSENSUS_SHA256,
        expert_path: GOLD_SHA256,
        audit_path: AUDIT_SHA256,
    }
    input_hashes = {str(path): sha256_file(path) for path in expected}
    for path, digest in expected.items():
        if input_hashes[str(path)] != digest:
            raise ValueError(f"pinned input hash mismatch: {path}")

    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    fit_queries = cohort["folds"]["fit"]["queries"]
    fit_event_ids = {query["event_id"] for query in fit_queries}
    consensus_rows = _read_selected_rows(consensus_path, fit_event_ids)
    expert_rows = _read_selected_rows(expert_path, fit_event_ids)
    consensus, expert, impossible = _build_label_maps(consensus_rows, expert_rows)
    overlap = summarize_fit_overlap(cohort, consensus_rows, expert_rows)
    audit_result = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit_result["input_sha256"][str(cohort_path)] != input_hashes[str(cohort_path)]:
        raise ValueError("audited cohort hash differs from current cohort")
    if audit_result["task_target_agreement"] != overlap["task_target_agreement"]:
        raise ValueError("audit mismatch list no longer matches pinned fit/source labels")

    cases = select_blind_cases(
        fit_queries,
        consensus,
        expert,
        impossible,
        audit_result["task_target_agreement"]["mismatch_queries"],
    )
    all_paths = [
        path
        for case in cases
        for path in case["query"]["image_paths"]
    ]
    if len(all_paths) != len(set(all_paths)):
        raise ValueError("review cases share a media path")

    packet_directory.mkdir(parents=True)
    image_directory = packet_directory / "images"
    image_directory.mkdir()
    total_bytes = 0
    review_items = []
    key_items = []
    review_rows = []
    for case in cases:
        query = case["query"]
        payloads = []
        for relative_path in query["image_paths"]:
            payload, media_metadata = _download_image(
                relative_path,
                timeout=timeout_seconds,
                max_bytes=max_image_bytes,
            )
            total_bytes += len(payload)
            if total_bytes > max_total_bytes:
                raise ValueError("review packet media exceeds aggregate byte budget")
            payloads.append((payload, media_metadata))
        page_path = image_directory / f"{case['review_id']}.png"
        review_items.append(_render_review_page(case, payloads, page_path))
        source_target, expert_target = _targets(query, consensus, expert, impossible)  # type: ignore[misc]
        key_items.append(
            {
                "review_id": case["review_id"],
                "case_type": case["case_type"],
                "event_id": query["event_id"],
                "site_id": query["site_id"],
                "query_id": query["query_id"],
                "task": query["task"],
                "species": _canonical_species(query["species"]),
                "cohort_target": source_target,
                "expert_target": expert_target,
                "image_paths": query["image_paths"],
            }
        )
        review_rows.append(
            {
                "review_id": case["review_id"],
                "task": query["task"],
                "species": _canonical_species(query["species"]),
                "answer": "",
                "confidence": "",
                "visibility": "",
                "notes": "",
            }
        )

    (packet_directory / "review-form.csv").write_text(
        "review_id,task,species,answer,confidence,visibility,notes\n"
        + "\n".join(
            ",".join(row[column] for column in row)
            for row in review_rows
        )
        + "\n",
        encoding="utf-8",
    )
    readme = """# Blinded Snapshot Serengeti fit-label review

Review each event sequence independently, without consulting any original
consensus or expert labels. The packet mixes targeted discrepancies with
same-task/species agreement controls; item type is intentionally hidden.
Two independent reviewers are preferable. Do not change training labels from
one review alone; resolve disagreements with a separate adjudicator.

For presence items, answer yes/no/uncertain. For count items, report the best
supported count bin or uncertain. `review-form.csv` is blank and contains no
source targets, event IDs, site IDs, or media paths.

The displayed frames are in event order. Their bottom 12% was masked to hide
camera/date overlays, matching the mask used in the frozen-feature pipeline.
This can hide relevant visual evidence; mark such cases uncertain. Image EXIF
was not copied to the PNG pages. No raw media files are included.

Source: Snapshot Serengeti / LILA BC seasons 1–6. The project states that its
images are CC BY 4.0: https://www.zooniverse.org/projects/zooniverse/snapshot-serengeti/about/research
The LILA metadata page requests citation of Swanson et al. (2015) and
describes its metadata release as CDLA-Permissive:
https://lila.science/datasets/snapshot-serengeti

This small targeted review is not a representative dataset audit or model
evaluation. It contains only already-exposed training-fold examples; no
publisher validation or sealed-audit item is included.
"""
    (packet_directory / "README.md").write_text(readme, encoding="utf-8")
    (packet_directory / "packet-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "BLINDED_FIT_ONLY_REVIEW_PACKET",
                "inputs_sha256": input_hashes,
                "cases": review_items,
                "case_count": len(review_items),
                "raw_media_persisted": False,
                "source_labels_in_packet": False,
                "event_and_site_ids_in_packet": False,
                "validation_or_sealed_audit_used": False,
                "downloaded_media_bytes": total_bytes,
                "download_max_bytes": max_total_bytes,
                "mask_fraction": 0.12,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(
        json.dumps(
            {
                "status": "RESTRICTED_BLINDING_KEY_DO_NOT_SHOW_REVIEWERS",
                "inputs_sha256": input_hashes,
                "cases": key_items,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "case_count": len(review_items),
        "targeted_disagreements": sum(item["case_type"] == "targeted_review" for item in key_items),
        "matched_controls": sum(item["case_type"] == "matched_control" for item in key_items),
        "unique_events": len({item["event_id"] for item in key_items}),
        "unique_sites": len({item["site_id"] for item in key_items}),
        "unique_images": len(all_paths),
        "downloaded_media_bytes": total_bytes,
        "packet_directory": str(packet_directory),
        "key_path": str(key_path),
        "packet_manifest_sha256": sha256_file(packet_directory / "packet-manifest.json"),
        "key_sha256": sha256_file(key_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--packet-directory", type=Path, required=True)
    parser.add_argument("--key-path", type=Path, required=True)
    parser.add_argument("--expected-cohort-sha256", required=True)
    parser.add_argument("--max-total-bytes", type=int, default=134_217_728)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_packet(
                cohort_path=args.cohort,
                consensus_path=args.consensus,
                expert_path=args.expert,
                audit_path=args.audit,
                packet_directory=args.packet_directory,
                key_path=args.key_path,
                expected_cohort_sha256=args.expected_cohort_sha256,
                max_total_bytes=args.max_total_bytes,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
