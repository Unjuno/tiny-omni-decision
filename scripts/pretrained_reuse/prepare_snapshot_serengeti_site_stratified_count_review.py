"""Prepare a blinded, site-stratified count-label review from fit sites only."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
import urllib.error
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.analyze_snapshot_serengeti_train_support import (
    COUNT_BINS,
    _read_lila_train_metadata,
    _read_source_paths,
)
from scripts.pretrained_reuse.audit_snapshot_serengeti_fit_site_expert_coverage import (
    ALL_IMAGES_SHA256,
    EXPECTED_SPECIES,
    FIT_SITE_IDS_SHA256,
    LILA_MANIFEST_SHA256,
    _read_fit_events,
    _sha_ids,
    sha256_file,
)
from scripts.pretrained_reuse.prepare_snapshot_serengeti_fit_expert_blind_review import (
    _download_image,
    _render_review_page,
)

DEFAULT_SEED = 20261207
PRIMARY_BINS = ("5", "6", "7", "8", "9", "10")
CONTROL_BINS = ("1", "2", "3", "4", "11-50", "51+")
IMAGE_MAX_BYTES = 16_777_216
TOTAL_MEDIA_MAX_BYTES = 536_870_912
DOWNLOAD_WORKERS = 3
DOWNLOAD_RETRIES = 3


def _rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def _download_with_retry(
    image_path: str,
    *,
    timeout: float,
    max_bytes: int,
) -> tuple[bytes, dict[str, Any]]:
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        try:
            payload, metadata = _download_image(
                image_path, timeout=timeout, max_bytes=max_bytes
            )
            metadata["download_attempts"] = attempt
            return payload, metadata
        except urllib.error.HTTPError as exc:
            if exc.code not in {408, 425, 429, 500, 502, 503, 504}:
                raise
            failure: Exception = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            failure = exc
        if attempt == DOWNLOAD_RETRIES:
            raise failure
        time.sleep(attempt)
    raise AssertionError("unreachable retry state")


def select_review_queries(
    eligible: dict[str, dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    primary_per_stratum: int = 4,
    control_per_stratum: int = 1,
    max_cases_per_site: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Select fit examples evenly by species/count bin without reusing events.

    The primary strata are bins 5--10, where expert overlap is weakest. Other
    bins are represented as low-volume visual controls. Site caps and unique
    event IDs reduce within-camera dependence; this is still a purposive
    review packet, not a probability sample.
    """
    if min(primary_per_stratum, control_per_stratum, max_cases_per_site) < 1:
        raise ValueError("sample quotas and site cap must be positive")

    candidates: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    eligible_event_counts: Counter[tuple[str, str]] = Counter()
    for event_id, event in eligible.items():
        site = event["site"]
        for species in sorted(event["species"] & EXPECTED_SPECIES):
            count_bin = event["counts"].get(species)
            if count_bin not in COUNT_BINS:
                continue
            key = (species, count_bin)
            eligible_event_counts[key] += 1
            current = candidates[key].get(site)
            if current is None or _rank(seed, event_id) < _rank(seed, current["event_id"]):
                candidates[key][site] = {
                    "event_id": event_id,
                    "site_id": site,
                    "species": species,
                    "count_bin": count_bin,
                    "image_paths": event["image_paths"],
                }

    quotas = {
        (species, count_bin): (
            primary_per_stratum if count_bin in PRIMARY_BINS else control_per_stratum
        )
        for species in EXPECTED_SPECIES
        for count_bin in (*PRIMARY_BINS, *CONTROL_BINS)
    }
    order = sorted(quotas, key=lambda key: _rank(seed, f"stratum:{key[0]}:{key[1]}"))
    ranked = {
        key: sorted(
            candidates.get(key, {}).values(),
            key=lambda item: _rank(seed, f"case:{key[0]}:{key[1]}:{item['event_id']}"),
        )
        for key in quotas
    }
    selected: list[dict[str, Any]] = []
    selected_events: set[str] = set()
    site_counts: Counter[str] = Counter()
    stratum_counts: Counter[tuple[str, str]] = Counter()

    # Round-robin quotas prevent abundant bins from consuming the site budget.
    while True:
        changed = False
        for key in order:
            if stratum_counts[key] >= quotas[key]:
                continue
            choice = next(
                (
                    item
                    for item in ranked[key]
                    if item["event_id"] not in selected_events
                    and site_counts[item["site_id"]] < max_cases_per_site
                ),
                None,
            )
            if choice is None:
                continue
            selected.append(choice)
            selected_events.add(choice["event_id"])
            site_counts[choice["site_id"]] += 1
            stratum_counts[key] += 1
            changed = True
        if not changed:
            break

    support: dict[str, dict[str, int]] = {}
    for species, count_bin in sorted(quotas):
        key = (species, count_bin)
        cell = candidates.get(key, {})
        sample = [item for item in selected if (item["species"], item["count_bin"]) == key]
        support[f"{species}|{count_bin}"] = {
            "eligible_site_count": len(cell),
            "eligible_event_count": eligible_event_counts[key],
            "requested": quotas[key],
            "selected_events": len(sample),
            "selected_sites": len({item["site_id"] for item in sample}),
        }

    selected.sort(key=lambda item: _rank(seed, f"order:{item['event_id']}:{item['species']}"))
    return selected, support


def _eligible_fit_events(
    *,
    consensus_path: Path,
    all_images_path: Path,
    site_split_path: Path,
    metadata_directory: Path,
    download_manifest_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    events, train_sites, fit_sites, _ = _read_fit_events(consensus_path, site_split_path)
    fit_event_ids = set(events)
    if _sha_ids(fit_sites) != FIT_SITE_IDS_SHA256:
        raise ValueError("frozen fit-site identity hash mismatch")
    source_paths = _read_source_paths(all_images_path, fit_event_ids)
    (
        lila_species,
        lila_counts,
        lila_paths,
        _,
        _,
    ) = _read_lila_train_metadata(
        metadata_directory, download_manifest_path, train_sites, fit_event_ids
    )

    eligible: dict[str, dict[str, Any]] = {}
    for event_id, event in events.items():
        if event["site"] not in fit_sites or "human" in event["species"]:
            continue
        source_set = {path.casefold() for path in source_paths.get(event_id, set())}
        lila_set = {path.casefold() for path in lila_paths.get(event_id, set())}
        if not source_set or source_set != lila_set:
            continue
        if lila_species.get(event_id, set()) != event["species"]:
            continue
        # Keep only count labels independently transcribed identically by LILA.
        counts = {
            species: count
            for species, count in event["counts"].items()
            if species in EXPECTED_SPECIES and lila_counts.get(event_id, {}).get(species) == count
        }
        if not counts:
            continue
        eligible[event_id] = {
            "site": event["site"],
            "species": set(counts),
            "counts": counts,
            "image_paths": sorted(lila_paths[event_id]),
        }

    hashes = {
        "consensus_md5": hashlib.md5(consensus_path.read_bytes()).hexdigest(),
        "all_images_sha256": sha256_file(all_images_path),
        "site_split_sha256": sha256_file(site_split_path),
        "lila_download_manifest_sha256": sha256_file(download_manifest_path),
        "fit_site_ids_sha256": FIT_SITE_IDS_SHA256,
    }
    if hashes["all_images_sha256"] != ALL_IMAGES_SHA256:
        raise ValueError("pinned all_images hash mismatch")
    if hashes["lila_download_manifest_sha256"] != LILA_MANIFEST_SHA256:
        raise ValueError("pinned LILA manifest hash mismatch")
    return eligible, hashes


def prepare_packet(
    *,
    consensus_path: Path,
    all_images_path: Path,
    site_split_path: Path,
    metadata_directory: Path,
    download_manifest_path: Path,
    packet_directory: Path,
    key_path: Path,
    seed: int = DEFAULT_SEED,
    max_total_bytes: int = TOTAL_MEDIA_MAX_BYTES,
) -> dict[str, Any]:
    if packet_directory.exists() or key_path.exists():
        raise FileExistsError("refusing to overwrite review packet or restricted key")
    eligible, input_hashes = _eligible_fit_events(
        consensus_path=consensus_path,
        all_images_path=all_images_path,
        site_split_path=site_split_path,
        metadata_directory=metadata_directory,
        download_manifest_path=download_manifest_path,
    )
    selected, support = select_review_queries(eligible, seed=seed)
    if not selected:
        raise ValueError("fit-only selection produced no review queries")
    all_paths = [path for case in selected for path in case["image_paths"]]
    if len(all_paths) != len(set(all_paths)):
        raise ValueError("review cases share an image path")

    packet_directory.mkdir(parents=True)
    image_directory = packet_directory / "images"
    image_directory.mkdir()
    review_items = []
    key_items = []
    total_bytes = 0
    byte_lock = threading.Lock()

    def download_case(case: dict[str, Any]) -> list[tuple[bytes, dict[str, Any]]]:
        nonlocal total_bytes
        payloads = []
        for image_path in case["image_paths"]:
            payload, metadata = _download_with_retry(
                image_path, timeout=30.0, max_bytes=IMAGE_MAX_BYTES
            )
            with byte_lock:
                if total_bytes + len(payload) > max_total_bytes:
                    raise ValueError(
                        "review media exceeds the configured aggregate byte cap"
                    )
                total_bytes += len(payload)
            payloads.append((payload, metadata))
        return payloads

    with concurrent.futures.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        pending: dict[int, concurrent.futures.Future[list[tuple[bytes, dict[str, Any]]]]] = {}
        next_to_submit = 0

        def submit_until_bounded() -> None:
            nonlocal next_to_submit
            while (
                next_to_submit < len(selected)
                and len(pending) < DOWNLOAD_WORKERS * 2
            ):
                pending[next_to_submit] = pool.submit(
                    download_case, selected[next_to_submit]
                )
                next_to_submit += 1

        submit_until_bounded()
        for index, case in enumerate(selected, start=1):
            future = pending.pop(index - 1)
            payloads = future.result()
            review_id = f"C-{index:03d}"
            query = {"task": "count", "species": case["species"]}
            rendered_case = {"review_id": review_id, "query": query}
            page_path = image_directory / f"{review_id}.png"
            review_items.append(_render_review_page(rendered_case, payloads, page_path))
            key_items.append(
                {
                    "review_id": review_id,
                    "event_id": case["event_id"],
                    "site_id": case["site_id"],
                    "species": case["species"],
                    "consensus_count_bin": case["count_bin"],
                    "image_paths": case["image_paths"],
                }
            )
            if index % 20 == 0:
                print(
                    f"prepared {index}/{len(selected)} review pages",
                    file=sys.stderr,
                    flush=True,
                )
            submit_until_bounded()

    form = [
        "review_id,task,species,answer,confidence,visibility,notes",
        *[
            f"C-{index:03d},count,{case['species']},,,," 
            for index, case in enumerate(selected, start=1)
        ],
    ]
    (packet_directory / "review-form.csv").write_text("\n".join(form) + "\n", encoding="utf-8")
    (packet_directory / "README.md").write_text(
        """# Blinded Snapshot Serengeti count review

Review each event sequence without consulting source consensus or expert labels.
The packet samples the eight preselected species by count bin from the frozen
seed-17 fit sites. Bins 5–10 are oversampled; other bins are controls. The
selection uses no expert labels. It is a purposive, fit-only data-quality
review, not a representative population estimate or model evaluation.

For each page, estimate the total animals of the named species across the
event's frames using 1–10, 11-50, 51+, or uncertain. Mark confidence 1–5 and
visibility clear/partial/obscured. The bottom 12% is masked; this may hide
evidence. Keep reviewer sheets independent and do not open the separate key.

Only fit-site events without human labels are included. Raw JPEGs are not
persisted; PNG review sheets omit EXIF and mask camera/date overlays.
""",
        encoding="utf-8",
    )
    (packet_directory / "packet-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "BLINDED_FIT_ONLY_SITE_STRATIFIED_COUNT_REVIEW",
                "seed": seed,
                "inputs_sha256": input_hashes,
                "primary_count_bins": list(PRIMARY_BINS),
                "control_count_bins": list(CONTROL_BINS),
                "selection_policy": {
                    "primary_per_species_bin": 4,
                    "control_per_species_bin": 1,
                    "max_cases_per_camera_site": 3,
                    "requires_exact_consensus_lila_count_match": True,
                    "expert_labels_used_for_selection": False,
                },
                "eligible_fit_event_count": len(eligible),
                "case_count": len(review_items),
                "download_workers": DOWNLOAD_WORKERS,
                "download_retries": DOWNLOAD_RETRIES,
                "unique_sites": len({item["site_id"] for item in selected}),
                "support_by_species_bin": support,
                "cases": review_items,
                "downloaded_media_bytes": total_bytes,
                "download_max_bytes": max_total_bytes,
                "raw_media_persisted": False,
                "source_labels_in_packet": False,
                "event_and_site_ids_in_packet": False,
                "validation_or_sealed_audit_used": False,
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
        "unique_events": len({item["event_id"] for item in key_items}),
        "unique_sites": len({item["site_id"] for item in key_items}),
        "downloaded_media_bytes": total_bytes,
        "packet_directory": str(packet_directory),
        "key_path": str(key_path),
        "packet_manifest_sha256": sha256_file(packet_directory / "packet-manifest.json"),
        "key_sha256": sha256_file(key_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--all-images", type=Path, required=True)
    parser.add_argument("--site-split", type=Path, required=True)
    parser.add_argument("--metadata-directory", type=Path, required=True)
    parser.add_argument("--download-manifest", type=Path, required=True)
    parser.add_argument("--packet-directory", type=Path, required=True)
    parser.add_argument("--key-path", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-total-bytes", type=int, default=TOTAL_MEDIA_MAX_BYTES)
    args = parser.parse_args()
    result = prepare_packet(
        consensus_path=args.consensus,
        all_images_path=args.all_images,
        site_split_path=args.site_split,
        metadata_directory=args.metadata_directory,
        download_manifest_path=args.download_manifest,
        packet_directory=args.packet_directory,
        key_path=args.key_path,
        seed=args.seed,
        max_total_bytes=args.max_total_bytes,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
