"""Audit CREMA-D perceived-vote codes on a pinned actor-disjoint TRAIN split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

PINNED_REVISION = "1658cd342dff90010aa843eaeebd53610a08b1dc"
PINNED_TREE_SHA = "7b9c2b0c33f2fd9f8077d0d32b8616ec81422965"
PINNED_RESPONSE_BLOB_SHA1 = "aa3f2d9cd65eeccd65c3ea643bed42e0d41c3d29"
SPLIT_PREFIX = "crema-d-av-actor-split-v1|seed17|"
USER_AGENT = "tiny-omni-decision-data-audit/1.0"
ACTOR_RE = re.compile(r"^(\d{4})")


def _sha256_lines(values: Iterable[str]) -> str:
    payload = "\n".join(sorted(values)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def actor_from_clip_name(clip_name: str) -> str | None:
    match = ACTOR_RE.match(clip_name.strip())
    return match.group(1) if match else None


def split_actor_ids(actor_ids: Iterable[str]) -> dict[str, set[str]]:
    """Apply the predeclared 64/9/18 split by actor, independent of labels."""
    ranked = sorted(
        set(actor_ids),
        key=lambda actor: hashlib.sha256(f"{SPLIT_PREFIX}{actor}".encode()).hexdigest(),
    )
    if len(ranked) != 91:
        raise ValueError(f"expected 91 actor groups, found {len(ranked)}")
    return {
        "train": set(ranked[:64]),
        "validation": set(ranked[64:73]),
        "evaluation": set(ranked[73:]),
    }


def summarize_train_rows(
    rows: Iterable[dict[str, Any]], train_actor_ids: set[str]
) -> dict[str, Any]:
    """Read label fields only after filtering rows by their actor group."""
    total_rows = 0
    train_rows = 0
    rows_without_actor = 0
    nontrain_rows = 0
    by_modality: dict[str, Counter[str]] = defaultdict(Counter)
    clip_votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    train_actors: set[str] = set()

    for row in rows:
        total_rows += 1
        actor_id = actor_from_clip_name(str(row.get("clipName", "")))
        if actor_id is None:
            rows_without_actor += 1
            continue
        if actor_id not in train_actor_ids:
            nontrain_rows += 1
            continue

        # These label-bearing fields are intentionally not read above this gate.
        label = str(row.get("respEmo", "")).strip()
        modality = str(row.get("queryType", "")).strip()
        if not label or modality not in {"1", "2", "3"}:
            raise ValueError("invalid TRAIN response label or queryType")
        train_rows += 1
        train_actors.add(actor_id)
        by_modality[modality][label] += 1
        clip_votes[(str(row["clipName"]).strip(), modality)][label] += 1

    if not train_rows:
        raise ValueError("no TRAIN responses found")

    quality_by_modality: dict[str, dict[str, Any]] = {}
    for modality in ("1", "2", "3"):
        per_clip = [votes for (clip_name, query_type), votes in clip_votes.items()
                    if query_type == modality]
        supports = [sum(votes.values()) for votes in per_clip]
        if not supports:
            quality_by_modality[modality] = {"clips_with_votes": 0}
            continue
        agreements: list[float] = []
        entropies: list[float] = []
        for votes, support in zip(per_clip, supports, strict=True):
            probabilities = [count / support for count in votes.values()]
            agreements.append(max(probabilities))
            entropies.append(
                -sum(p * math.log2(p) for p in probabilities if p > 0)
            )
        sorted_supports = sorted(supports)
        median_support = sorted_supports[len(sorted_supports) // 2]
        quality_by_modality[modality] = {
            "clips_with_votes": len(per_clip),
            "ratings_per_clip_min": min(supports),
            "ratings_per_clip_median_upper": median_support,
            "ratings_per_clip_max": max(supports),
            "clips_with_at_least_8_ratings": sum(value >= 8 for value in supports),
            "mean_majority_vote_share": sum(agreements) / len(agreements),
            "mean_vote_entropy_bits": sum(entropies) / len(entropies),
        }

    return {
        "scope": {
            "train_actor_groups_only": True,
            "nontrain_label_values_used_by_aggregation": False,
            "raw_response_text_or_clip_ids_emitted": False,
        },
        "rows_seen_for_group_filter": total_rows,
        "rows_without_actor_id_skipped": rows_without_actor,
        "nontrain_rows_skipped_before_label_access": nontrain_rows,
        "train_response_rows": train_rows,
        "train_actor_groups_with_responses": len(train_actors),
        "query_type_meaning": {"1": "voice_only", "2": "face_only", "3": "audio_visual"},
        "per_clip_rater_support_and_disagreement": quality_by_modality,
        "label_code_counts_by_query_type": {
            modality: dict(sorted(counts.items()))
            for modality, counts in sorted(by_modality.items())
        },
    }


def _request_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


def load_pinned_metadata() -> tuple[str, list[dict[str, Any]]]:
    api_root = "https://api.github.com/repos/CheyneyComputerScience/CREMA-D/git"
    commit = json.loads(_request_bytes(f"{api_root}/commits/{PINNED_REVISION}"))
    tree_sha = commit.get("tree", {}).get("sha")
    if tree_sha != PINNED_TREE_SHA:
        raise ValueError("pinned commit root tree SHA mismatch")
    url = f"{api_root}/trees/{tree_sha}?recursive=1"
    data = json.loads(_request_bytes(url))
    if data.get("truncated"):
        raise ValueError("pinned Git tree inventory is truncated")
    if not isinstance(data.get("tree"), list):
        raise ValueError("pinned Git tree response has no inventory")
    return tree_sha, data["tree"]


def build_preflight() -> tuple[dict[str, Any], set[str], list[dict[str, Any]]]:
    tree_sha, tree = load_pinned_metadata()
    video = {
        path.rsplit("/", 1)[-1].removesuffix(".flv")
        for item in tree
        if (path := str(item.get("path", ""))).startswith("VideoFlash/")
        and path.endswith(".flv")
    }
    audio = {
        path.rsplit("/", 1)[-1].removesuffix(".wav")
        for item in tree
        if (path := str(item.get("path", ""))).startswith("AudioWAV/")
        and path.endswith(".wav")
    }
    paired = video & audio
    if len(video) != 7442 or len(audio) != 7442 or video != audio:
        raise ValueError("pinned AudioWAV/VideoFlash inventory is not a 7,442 exact pair")
    actor_ids = {stem[:4] for stem in paired}
    splits = split_actor_ids(actor_ids)
    clip_stems = {
        "train": {stem for stem in paired if stem[:4] in splits["train"]},
        "validation": {stem for stem in paired if stem[:4] in splits["validation"]},
        "evaluation": {stem for stem in paired if stem[:4] in splits["evaluation"]},
    }
    result = {
        "source_revision": PINNED_REVISION,
        "git_tree_sha": tree_sha,
        "paired_media_inventory": {
            "audio_wav": len(audio),
            "video_flash": len(video),
            "matched_stems": len(paired),
            "unmatched_stems": 0,
            "actor_groups": len(actor_ids),
        },
        "actor_split": {
            "algorithm": f"SHA256('{SPLIT_PREFIX}' + actor_id), 64/9/18 actors",
            "evaluation_is_sealed": False,
            "splits": {
                name: {
                    "actors": len(splits[name]),
                    "clips": len(clip_stems[name]),
                    "actor_id_sha256": _sha256_lines(splits[name]),
                    "clip_stem_sha256": _sha256_lines(clip_stems[name]),
                }
                for name in ("train", "validation", "evaluation")
            },
        },
    }
    return result, splits["train"], tree


def audit() -> dict[str, Any]:
    preflight, train_actor_ids, tree = build_preflight()
    response_entry = next(
        item for item in tree if item.get("path") == "finishedResponses.csv"
    )
    if response_entry.get("sha") != PINNED_RESPONSE_BLOB_SHA1:
        raise ValueError("pinned response CSV Git blob SHA mismatch")
    response_bytes = _request_bytes(
        "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/"
        f"{PINNED_REVISION}/finishedResponses.csv"
    )
    blob_sha1 = hashlib.sha1(
        f"blob {len(response_bytes)}\0".encode() + response_bytes
    ).hexdigest()
    if blob_sha1 != PINNED_RESPONSE_BLOB_SHA1:
        raise ValueError("downloaded response CSV does not match pinned Git blob")
    reader = csv.DictReader(io.StringIO(response_bytes.decode("utf-8-sig", errors="strict")))
    required = {"clipName", "respEmo", "queryType"}
    if not reader.fieldnames or not required.issubset(reader.fieldnames):
        raise ValueError("pinned response CSV schema is missing required columns")
    summary = summarize_train_rows(reader, train_actor_ids)
    return {
        "preflight": preflight,
        "response_source": {
            "path": "finishedResponses.csv",
            "git_blob_sha1": blob_sha1,
            "size_bytes": len(response_bytes),
            "persisted_locally": False,
        },
        "train_only_label_audit": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Optional JSON output path; defaults to stdout")
    args = parser.parse_args()
    result = audit()
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as output:
            output.write(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
