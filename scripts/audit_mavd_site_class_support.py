"""Read-only audit of MAVD conjunction-label support by independent site."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit_rows(rows: list[dict]) -> dict:
    seen_ids: set[str] = set()
    clips_by_site: dict[str, set[str]] = defaultdict(set)
    positives: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    all_candidates: set[str] = set()
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in seen_ids:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        seen_ids.add(sample_id)
        site, clip, candidate = row["group_id"], row["clip_id"], row["candidate"]
        if row["target"] not in (0, 1):
            raise ValueError(f"invalid target for {sample_id}")
        if row["target"] != int(bool(row["audio_target"]) and bool(row["video_target"])):
            raise ValueError(f"conjunction target mismatch for {sample_id}")
        clips_by_site[site].add(clip)
        all_candidates.add(candidate)
        if row["target"] == 1:
            positives[candidate][site].add(clip)

    if not rows or not all_candidates:
        raise ValueError("empty decision corpus")
    sites = sorted(clips_by_site)
    result = {}
    for candidate in sorted(all_candidates):
        by_site = {site: len(positives[candidate].get(site, set())) for site in sites}
        total = sum(by_site.values())
        result[candidate] = {
            "unique_positive_clips": total,
            "sites_with_positive_support": sum(count > 0 for count in by_site.values()),
            "positive_clips_by_site": by_site,
            "largest_site_fraction_of_positives": max(by_site.values()) / total if total else None,
        }
    return {
        "decision_rows": len(rows),
        "unique_decisions": len(seen_ids),
        "unique_clips": sum(map(len, clips_by_site.values())),
        "sites": {site: len(clips_by_site[site]) for site in sites},
        "candidate_support": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    actual_hash = sha256(args.examples)
    if actual_hash.lower() != args.expected_sha256.lower():
        raise SystemExit(f"input hash mismatch: expected {args.expected_sha256}, got {actual_hash}")
    with args.examples.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    result = {
        "status": "PASS_READ_ONLY_SITE_SUPPORT_AUDIT",
        "input_sha256": actual_hash,
        "label_definition": "candidate class present in both audio and video within the clip",
        **audit_rows(rows),
        "media_opened": False,
        "model_loaded": False,
        "training_or_validation_run": False,
        "gpu_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
