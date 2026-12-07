"""Audit only NLVR publisher train/dev metadata for shortcut and leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PINNED_REVISION = "18924841aa96d519cfb8584f0945350f07a6d860"
TRAIN_SHA256 = "4232e234aa1a9765206c578e60b370230d9ec07517a2b0d8973acc0176c399e2"
DEV_GIT_BLOB_SHA1 = "e9dd8318fa537aff7e22a57ea968f96f38756564"
TRAIN_TREE_SHA = "59c841ba74f0182b85c428e97f6f4b69c8846ffd"
DEV_IMAGES_TREE_SHA = "813aaa079d180ec7e7dd102e13fd9db30346e2a1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def canonical_representation(value: list[list[dict[str, Any]]]) -> str:
    boxes = [
        sorted(tuple(sorted(item.items())) for item in box)
        for box in value
    ]
    return json.dumps(sorted(boxes), sort_keys=True, separators=(",", ":"))


def normalized_sentence(value: str) -> str:
    return " ".join(value.lower().split())


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = Counter()
    by_position: dict[str, Counter[str]] = defaultdict(Counter)
    parent_ids: set[str] = set()
    sentences: set[str] = set()
    representations: set[str] = set()
    exact_keys: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        parts = str(row.get("identifier", "")).split("-")
        if len(parts) != 2 or parts[1] not in {"0", "1", "2", "3"}:
            raise ValueError("invalid pinned NLVR identifier")
        label = str(row["label"]).lower()
        if label not in {"true", "false"}:
            raise ValueError("invalid NLVR binary label")
        sentence_key = normalized_sentence(str(row["sentence"]))
        rep_key = canonical_representation(row["structured_rep"])
        parent_ids.add(parts[0])
        labels[label] += 1
        by_position[parts[1]][label] += 1
        sentences.add(sentence_key)
        representations.add(rep_key)
        exact_keys[(sentence_key, rep_key)][label] += 1
    return {
        "rows": len(rows),
        "parent_groups": len(parent_ids),
        "label_counts": dict(sorted(labels.items())),
        "by_presentation_position": {
            position: dict(sorted(counts.items()))
            for position, counts in sorted(by_position.items())
        },
        "exact_sentence_structure_keys": len(exact_keys),
        "opposite_label_exact_keys": sum(len(counts) > 1 for counts in exact_keys.values()),
        "_parent_ids": parent_ids,
        "_sentences": sentences,
        "_representations": representations,
    }


def _png_blob_ids(tree: dict[str, Any]) -> set[str]:
    if tree.get("truncated"):
        raise ValueError("pinned image tree is truncated")
    return {
        str(entry["sha"])
        for entry in tree.get("tree", [])
        if entry.get("type") == "blob" and str(entry.get("path", "")).endswith(".png")
    }


def train_fitted_position_accuracy(
    train_rows: list[dict[str, Any]], dev_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in train_rows:
        position = row["identifier"].split("-")[1]
        counts[position][row["label"].lower()] += 1
    rule = {
        position: min(class_counts, key=lambda label: (-class_counts[label], label))
        for position, class_counts in counts.items()
    }
    correct = sum(
        row["label"].lower() == rule[row["identifier"].split("-")[1]]
        for row in dev_rows
    )
    return {
        "position_to_label": rule,
        "correct_dev_rows": correct,
        "dev_rows": len(dev_rows),
        "accuracy": correct / len(dev_rows),
    }


def post_quarantine_component_support(
    rows: list[dict[str, Any]], tree: dict[str, Any], excluded_parents: set[str]
) -> dict[str, Any]:
    """Count independent train components after linking every known leakage key."""
    blob_by_path = {
        str(entry.get("path")): str(entry.get("sha"))
        for entry in tree.get("tree", [])
        if entry.get("type") == "blob"
    }
    keep = [
        row
        for row in rows
        if row["identifier"].split("-")[0] not in excluded_parents
    ]
    parent = list(range(len(keep)))
    rank = [0] * len(keep)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if rank[left_root] < rank[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        if rank[left_root] == rank[right_root]:
            rank[left_root] += 1

    first_for_key: dict[tuple[str, str], int] = {}
    for index, row in enumerate(keep):
        source_id = str(row["identifier"])
        parent_id, _ = source_id.split("-")
        keys = [
            ("parent", parent_id),
            ("sentence", normalized_sentence(str(row["sentence"]))),
            ("representation", canonical_representation(row["structured_rep"])),
        ]
        for permutation in range(6):
            image_path = f"images/{row['directory']}/train-{source_id}-{permutation}.png"
            blob_id = blob_by_path.get(image_path)
            if blob_id is None:
                raise ValueError("pinned train tree lacks a PNG permutation")
            keys.append(("image_blob", blob_id))
        for key in keys:
            if key in first_for_key:
                union(index, first_for_key[key])
            else:
                first_for_key[key] = index

    roots_by_cell: dict[str, dict[str, set[int]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for index, row in enumerate(keep):
        position = row["identifier"].split("-")[1]
        label = str(row["label"]).lower()
        roots_by_cell[position][label].add(find(index))
    support = {
        position: {
            label: len(roots_by_cell[position][label])
            for label in ("false", "true")
        }
        for position in map(str, range(4))
    }
    roots = {find(index) for index in range(len(keep))}
    return {
        "rows_after_quarantine": len(keep),
        "independent_components": len(roots),
        "presentation_position_label_component_support": support,
        "minimum_support_across_position_label_cells": min(
            value for by_label in support.values() for value in by_label.values()
        ),
        "quarantined_parent_groups": sorted(excluded_parents),
    }


def audit(
    train_path: Path,
    dev_path: Path,
    train_tree_path: Path,
    dev_tree_path: Path,
) -> dict[str, Any]:
    train_bytes = train_path.read_bytes()
    dev_bytes = dev_path.read_bytes()
    if hashlib.sha256(train_bytes).hexdigest() != TRAIN_SHA256:
        raise ValueError("pinned train JSON SHA-256 mismatch")
    if git_blob_sha1(dev_bytes) != DEV_GIT_BLOB_SHA1:
        raise ValueError("pinned publisher dev JSON Git blob mismatch")

    train_tree = json.loads(train_tree_path.read_text(encoding="utf-8"))
    dev_tree = json.loads(dev_tree_path.read_text(encoding="utf-8"))
    if (
        train_tree.get("sha") != TRAIN_TREE_SHA
        or dev_tree.get("sha") != DEV_IMAGES_TREE_SHA
    ):
        raise ValueError("pinned image-tree SHA mismatch")
    if train_tree.get("truncated") or dev_tree.get("truncated"):
        raise ValueError("pinned image tree is truncated")

    train_rows = load_jsonl(train_path)
    dev_rows = load_jsonl(dev_path)
    train = summarize(train_rows)
    dev = summarize(dev_rows)
    parent_overlap = train.pop("_parent_ids") & dev.pop("_parent_ids")
    sentence_overlap = train.pop("_sentences") & dev.pop("_sentences")
    representation_overlap = train.pop("_representations") & dev.pop("_representations")
    train_image_ids = _png_blob_ids(train_tree)
    dev_image_ids = _png_blob_ids(dev_tree)

    return {
        "status": "PUBLISHER_DEV_NOT_VALID_AS_INDEPENDENT_VISUAL_QUALITY_EVIDENCE",
        "source_revision": PINNED_REVISION,
        "train": train,
        "publisher_dev": {
            **dev,
            "size_bytes": len(dev_bytes),
            "sha256": hashlib.sha256(dev_bytes).hexdigest(),
            "git_blob_sha1": git_blob_sha1(dev_bytes),
        },
        "train_dev_overlap": {
            "parent_ids": len(parent_overlap),
            "normalized_sentences": len(sentence_overlap),
            "canonical_structured_representations": len(representation_overlap),
            "exact_image_git_blob_ids": len(train_image_ids & dev_image_ids),
        },
        "train_fitted_position_only_rule": train_fitted_position_accuracy(
            train_rows, dev_rows
        ),
        "train_support_after_conflict_quarantine": post_quarantine_component_support(
            train_rows, train_tree, {"2274", "2938"}
        ),
        "public_test_data_accessed": False,
        "image_payloads_downloaded": False,
        "model_or_gpu_used": False,
        "training_performed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--dev-jsonl", type=Path, required=True)
    parser.add_argument("--train-tree-json", type=Path, required=True)
    parser.add_argument("--dev-images-tree-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        args.train_jsonl,
        args.dev_jsonl,
        args.train_tree_json,
        args.dev_images_tree_json,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
