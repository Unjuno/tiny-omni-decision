from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://api.inaturalist.org/v1/observations"
USER_AGENT = "tiny-omni-decision-research-preflight/1.0"
FILTERS = {
    "taxon_id": 3,
    "rank": "species",
    "quality_grade": "research",
    "photos": "true",
    "sounds": "true",
    "license": "cc0",
    "photo_license": "cc0",
    "sound_license": "cc0",
    "per_page": 200,
    "order_by": "id",
    "order": "asc",
}
KNOWN_KEYS = ("observation_id", "photo_id", "sound_id", "observer_group_sha256")


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def observer_group_hash(user_id: str | int) -> str:
    return digest(f"inaturalist-user-id:{user_id}")


def split_for_observer(group_hash: str, seed: int = 17) -> str:
    value = int(digest(f"seed{seed}|inat-av-allbirds|observer|{group_hash}")[:16], 16)
    return "validation" if value < int(0.2 * (1 << 64)) else "train"


def candidate_from_observation(obs: dict, known: dict[str, set[str]]) -> dict | None:
    taxon = obs.get("taxon") or {}
    user = obs.get("user") or {}
    user_id = user.get("id")
    if (
        obs.get("quality_grade") != "research"
        or obs.get("license_code") != "cc0"
        or taxon.get("rank") != "species"
        or not taxon.get("id")
        or not taxon.get("name")
        or user_id is None
    ):
        return None
    photos = sorted(
        (
            item
            for item in obs.get("photos", [])
            if item.get("license_code") == "cc0" and item.get("id") is not None and item.get("url")
        ),
        key=lambda item: int(item["id"]),
    )
    sounds = sorted(
        (
            item
            for item in obs.get("sounds", [])
            if item.get("license_code") == "cc0"
            and item.get("id") is not None
            and item.get("file_url")
        ),
        key=lambda item: int(item["id"]),
    )
    if not photos or not sounds:
        return None
    group_hash = observer_group_hash(user_id)
    row = {
        "observation_id": str(obs["id"]),
        "taxon_id": int(taxon["id"]),
        "taxon_name": taxon["name"],
        "photo_id": str(photos[0]["id"]),
        "sound_id": str(sounds[0]["id"]),
        "observer_group_sha256": group_hash,
    }
    if any(row[key] in known[key] for key in KNOWN_KEYS):
        return None
    return row


def select_unique_candidates(rows: list[dict], seed: int = 17) -> tuple[list[dict], dict[str, int]]:
    best: dict[tuple[int, str], tuple[str, dict]] = {}
    for row in rows:
        key = (row["taxon_id"], row["observer_group_sha256"])
        score = digest(f"seed{seed}|inat-av-allbirds|{row['observation_id']}")
        if key not in best or score < best[key][0]:
            best[key] = (score, row)
    selected = [item[1] for item in best.values()]
    selected.sort(key=lambda row: (row["taxon_id"], row["observation_id"]))
    used = {key: set() for key in ("observation_id", "photo_id", "sound_id")}
    unique = []
    media_duplicates = 0
    for row in selected:
        if any(row[key] in used[key] for key in used):
            media_duplicates += 1
            continue
        for key in used:
            used[key].add(row[key])
        row["split"] = split_for_observer(row["observer_group_sha256"], seed)
        unique.append(row)
    return unique, {
        "observer_species_deduplicated": len(selected),
        "rejected_reused_assets": media_duplicates,
    }


def scan_known_identities(roots: list[Path]) -> tuple[dict[str, set[str]], int]:
    known = {key: set() for key in KNOWN_KEYS}
    scanned = 0

    def walk(value) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in known and isinstance(item, (str, int)):
                    known[key].add(str(item))
                if key == "photos" and isinstance(item, list):
                    for photo in item:
                        if isinstance(photo, dict) and "id" in photo:
                            known["photo_id"].add(str(photo["id"]))
                if key == "sounds" and isinstance(item, list):
                    for sound in item:
                        if isinstance(sound, dict) and "id" in sound:
                            known["sound_id"].add(str(sound["id"]))
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for root in roots:
        if not root.is_dir():
            continue
        for path in root.glob("inat*"):
            if not path.is_dir():
                continue
            for jsonl in path.rglob("*.jsonl"):
                scanned += 1
                try:
                    with jsonl.open("r", encoding="utf-8-sig") as handle:
                        for line in handle:
                            try:
                                walk(json.loads(line))
                            except (json.JSONDecodeError, RecursionError):
                                continue
                except (OSError, UnicodeError):
                    continue
    return known, scanned


def fetch_page(page: int) -> tuple[bytes, dict]:
    params = FILTERS | {"page": page}
    url = f"{API}?{urlencode(params)}"
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                raw = response.read()
            return raw, json.loads(raw)
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            time.sleep(min(30, int(error.headers.get("Retry-After", 2**attempt))))
        except URLError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable retry state")


def run(output_dir: Path, roots: list[Path], seed: int = 17) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    known, scanned_files = scan_known_identities(roots)
    api_hashes = []
    candidates = []
    result_totals = []
    page = 1
    while True:
        raw, payload = fetch_page(page)
        observations = payload.get("results", [])
        api_hashes.append(
            {"page": page, "sha256": hashlib.sha256(raw).hexdigest(), "returned": len(observations)}
        )
        result_totals.append(payload.get("total_results"))
        for observation in observations:
            row = candidate_from_observation(observation, known)
            if row is not None:
                candidates.append(row)
        if not observations or len(observations) < FILTERS["per_page"]:
            break
        page += 1
        time.sleep(1.0)
    selected, selection_counts = select_unique_candidates(candidates, seed)
    splits = {
        name: [row for row in selected if row["split"] == name] for name in ("train", "validation")
    }
    overlaps = {}
    for key in ("observation_id", "photo_id", "sound_id", "observer_group_sha256"):
        overlaps[key] = len(
            {row[key] for row in splits["train"]} & {row[key] for row in splits["validation"]}
        )
    class_counts = []
    by_taxon: dict[int, list[dict]] = defaultdict(list)
    for row in selected:
        by_taxon[row["taxon_id"]].append(row)
    for taxon_id, rows in sorted(by_taxon.items()):
        class_counts.append(
            {
                "taxon_id": taxon_id,
                "name": rows[0]["taxon_name"],
                "train": sum(row["split"] == "train" for row in rows),
                "validation": sum(row["split"] == "validation" for row in rows),
                "independent_observers": len({row["observer_group_sha256"] for row in rows}),
            }
        )
    for split_name, rows in splits.items():
        path = output_dir / f"{split_name}.jsonl"
        path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
        )
    manifest_hashes = {
        split_name: hashlib.sha256((output_dir / f"{split_name}.jsonl").read_bytes()).hexdigest()
        for split_name in splits
    }
    summary = {
        "format": "inat_all_birds_cc0_paired_metadata_screen_v1",
        "status": "SCREEN_ONLY_NOT_ADMITTED",
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "api": API,
        "filters": FILTERS,
        "result_total_values_by_page": result_totals,
        "api_page_receipts": api_hashes,
        "metadata_snapshot_consistent": len(set(result_totals)) == 1
        and sum(item["returned"] for item in api_hashes) == (result_totals[0] or 0),
        "known_exposure_scan": {
            "jsonl_files_scanned": scanned_files,
            "known_identity_counts": {key: len(value) for key, value in known.items()},
            "limitation": "Local inventory is incomplete and cannot establish global non-exposure.",
        },
        "seed": seed,
        "selection_rule": (
            "Research-grade species observations with CC0 observation, photo, and sound licenses; "
            "one deterministic observation per observer/species; "
            "globally observer-grouped 80/20 split; "
            "existing local observation, photo, sound, and observer identities excluded."
        ),
        "counts": {
            "api_results_reported": result_totals[0] if result_totals else 0,
            "api_rows_retrieved": sum(item["returned"] for item in api_hashes),
            "eligible_rows_after_local_exposure_filter": len(candidates),
            **selection_counts,
            "unique_rows": len(selected),
            "train": len(splits["train"]),
            "validation": len(splits["validation"]),
            "taxa": len(class_counts),
            "classes_with_validation_support_at_least": {
                str(minimum): sum(row["validation"] >= minimum for row in class_counts)
                for minimum in (2, 5, 10, 20)
            },
        },
        "class_counts": class_counts,
        "cross_split_overlap": overlaps,
        "manifest_sha256": manifest_hashes,
        "media_payload_downloaded_or_opened": False,
        "model_fit_or_evaluation": False,
        "fit_admitted": False,
        "open_gates": [
            "per-class independent train/validation support",
            "complete historical exposure audit",
            "verified photo/audio correspondence and label observability",
            "both-input necessity is not established by species labels",
            "media hashes and rights review after any approved acquisition",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Metadata-only screen of CC0 paired iNaturalist bird observations."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scan-root", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    roots = args.scan_root or [Path(r"C:\CodexArtifacts"), Path(r"D:\CodexArtifacts")]
    summary = run(args.output_dir, roots, args.seed)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "counts": summary["counts"],
                "cross_split_overlap": summary["cross_split_overlap"],
                "metadata_snapshot_consistent": summary["metadata_snapshot_consistent"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
