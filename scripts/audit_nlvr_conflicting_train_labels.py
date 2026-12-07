"""Verify exact-image label conflicts in a pinned NLVR TRAIN-only excerpt."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

PINNED_REVISION = "18924841aa96d519cfb8584f0945350f07a6d860"
EXPECTED_TRAIN_SHA256 = "4232e234aa1a9765206c578e60b370230d9ec07517a2b0d8973acc0176c399e2"
EXPECTED_TREE_SHA256 = "5fa9a75f59d80d592ded36dc5c7208674f0ca9c6e18740cbd8c81d4c3a61ef2e"
CONFLICT_PAIRS = (("2274-1", "2274-2"), ("2938-1", "2938-2"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _semantic_truth(sentence: str, representation: list[list[dict[str, Any]]]) -> bool:
    normalized = " ".join(sentence.lower().split())
    if normalized == "there is 1 yellow block":
        return sum(
            item.get("color", "").lower() == "yellow"
            for box in representation
            for item in box
        ) == 1
    if normalized == "the bases of the three towers are all the same.":
        if len(representation) != 3 or any(not box for box in representation):
            raise ValueError("expected three non-empty tower boxes")
        bases = [max(box, key=lambda item: item["y_loc"]) for box in representation]
        return len(
            {
                (item["color"], item["type"], item["size"])
                for item in bases
            }
        ) == 1
    raise ValueError("unrecognized fixed audit sentence")


def verify_pair(
    rows: dict[str, dict[str, Any]],
    tree_by_path: dict[str, dict[str, Any]],
    image_root: Path,
    pair: tuple[str, str],
) -> dict[str, Any]:
    left, right = (rows[item] for item in pair)
    if left["sentence"] != right["sentence"]:
        raise ValueError("conflicting pair sentences differ")
    if left["structured_rep"] != right["structured_rep"]:
        raise ValueError("conflicting pair structured representations differ")
    if left["label"] == right["label"]:
        raise ValueError("conflicting pair labels are not contradictory")

    image_blob_shas: list[list[str]] = []
    image_file_sha256: list[str] = []
    for row in (left, right):
        identifier = row["identifier"]
        directory = str(row["directory"])
        hashes: list[str] = []
        for permutation in range(6):
            rel_path = f"images/{directory}/train-{identifier}-{permutation}.png"
            entry = tree_by_path.get(rel_path)
            if entry is None or entry.get("type") != "blob":
                raise ValueError("pinned train tree lacks an expected image")
            hashes.append(str(entry["sha"]))
        image_blob_shas.append(hashes)
        k0_path = image_root / f"train-{identifier}-0.png"
        if not k0_path.is_file():
            raise ValueError("local pinned image is missing")
        image_file_sha256.append(sha256_file(k0_path))

    if image_blob_shas[0] != image_blob_shas[1]:
        raise ValueError("six pinned image permutations differ across pair")
    if image_file_sha256[0] != image_file_sha256[1]:
        raise ValueError("fetched pinned image bytes differ across pair")
    semantic_truth = _semantic_truth(left["sentence"], left["structured_rep"])
    return {
        "source_ids": list(pair),
        "parent_group": pair[0].split("-")[0],
        "labels": [left["label"], right["label"]],
        "same_normalized_sentence_and_structured_rep": True,
        "all_six_image_git_blob_sequences_identical": True,
        "same_representative_image_sha256": image_file_sha256[0],
        "structured_rep_semantic_truth": str(semantic_truth).lower(),
        "validator_counts": [len(left.get("evals", {})), len(right.get("evals", {}))],
    }


def audit(train_path: Path, tree_path: Path, image_root: Path) -> dict[str, Any]:
    train_sha256 = sha256_file(train_path)
    tree_sha256 = sha256_file(tree_path)
    if train_sha256 != EXPECTED_TRAIN_SHA256 or tree_sha256 != EXPECTED_TREE_SHA256:
        raise ValueError("pinned train metadata or tree SHA-256 mismatch")

    rows: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    with train_path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                all_rows.append(row)
                if row.get("identifier") in {item for pair in CONFLICT_PAIRS for item in pair}:
                    rows[row["identifier"]] = row
    expected_ids = {item for pair in CONFLICT_PAIRS for item in pair}
    if set(rows) != expected_ids:
        raise ValueError("one or more pinned conflict examples are missing")

    parent_groups = {pair[0].split("-")[0] for pair in CONFLICT_PAIRS}
    group_rows = Counter(
        row["identifier"].split("-")[0]
        for row in all_rows
        if row.get("identifier", "").split("-")[0] in parent_groups
    )
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    tree_by_path = {item.get("path"): item for item in tree.get("tree", [])}
    pair_results = [verify_pair(rows, tree_by_path, image_root, pair) for pair in CONFLICT_PAIRS]
    return {
        "status": "EXACT_TRAIN_IMAGE_LABEL_CONFLICTS_CONFIRMED",
        "source_revision": PINNED_REVISION,
        "publisher_split": "train",
        "train_metadata_sha256": train_sha256,
        "train_tree_metadata_sha256": tree_sha256,
        "conflicts": pair_results,
        "whole_parent_groups_to_quarantine": {
            "count": len(parent_groups),
            "row_count": sum(group_rows.values()),
            "parent_ids": sorted(parent_groups),
        },
        "validation_or_test_data_accessed": False,
        "rows_relabeled_or_removed": False,
        "model_or_gpu_used": False,
        "interpretation": (
            "Exact same text and image inputs have opposite published labels. "
            "Do not choose one label; quarantine each entire parent group."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--train-tree-json", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.train_jsonl, args.train_tree_json, args.image_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
