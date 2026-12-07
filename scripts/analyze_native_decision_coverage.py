"""Reconcile distinct native decisions and input observations in saved fits."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import unicodedata
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

DEFAULT_ROOT = Path("C:/CodexArtifacts/pretrained-reuse-r2")
CORPUS_TRAIN_SHA256 = "d279ca44c6ff8e619529805be21675a8b4088fdcc476c7bb04649abdb5e60ebb"
CORPUS_RESULT_SHA256 = "47a6d2f3495810bac58f57dec1a962f8b490fa409c75671b46bb2999fde87d49"
RUNS = {
    "center_repeat": (
        "native-long-budget-fit-01",
        "645bedbe73ed508fad68c4f636a41df6c8630cd996641c44ce2a87d31550250b",
        "19e4a1f005856684950fb229a12d757768eb7369787ad08b40b3f85de2ba3e45",
    ),
    "center_fresh": (
        "native-coverage-long-fresh-fit-01",
        "c93da50addd7e92760cfe1878b126c2fcf8953612d8afd2d106d86d9cec779bf",
        "7a6a026d82a121187ef3f252846c7c1b4101f141ca2790e880147b78445a2cae",
    ),
    "full_repeat": (
        "native-full-extent-fit-01",
        "f87f4194992a22d6b3bd2095d725725c6debfa35188c1c9b585ee6b0fbaf0a83",
        "d59429a49b63a4c835fb44630cb84d769935844ceeb19be6dc4fa81fd653cee2",
    ),
    "full_fresh": (
        "native-full-extent-fresh-long-fit-04",
        "dcc2190da3167d5fdaa2f30bb166a999d3ae0104d5a08e55cc1181f855c0df54",
        "7758008edcfcedee819a6ed15b1f546f865568b2bfb56cc57a42ac2202138cb5",
    ),
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def decision_identity(row):
    """Input-specific task identity, invariant to option permutation."""
    return (
        row["modality"],
        row["observation"],
        normalize(row["question"]),
        tuple(sorted(normalize(option) for option in row["options"])),
    )


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def analyze(root=DEFAULT_ROOT):
    started = datetime.now(UTC).isoformat()
    tick = perf_counter()
    root = Path(root)
    corpus = root / "native-common-corpus-02"
    corpus_receipt_path = corpus / "result.json"
    if sha256(corpus_receipt_path) != CORPUS_RESULT_SHA256:
        raise ValueError("native common corpus receipt hash mismatch")
    train_path = corpus / "train.jsonl"
    if sha256(train_path) != CORPUS_TRAIN_SHA256:
        raise ValueError("native common training corpus hash mismatch")
    train_rows = _read_jsonl(train_path)
    if len(train_rows) != 100_580:
        raise ValueError("unexpected native training corpus row count")

    cells = {}
    for cell, (dirname, expected_result, expected_config) in RUNS.items():
        fit = root / dirname
        result_path = fit / "result.json"
        sampling_path = fit / "sampling.json"
        result_hash = sha256(result_path)
        if result_hash != expected_result:
            raise ValueError(f"{cell} result hash mismatch")
        result = _read_json(result_path)
        sampling_hash = sha256(sampling_path)
        if result.get("artifacts", {}).get("sampling.json") != sampling_hash:
            raise ValueError(f"{cell} sampling receipt mismatch")
        if result.get("config_sha256") != expected_config:
            raise ValueError(f"{cell} config hash mismatch")
        sampling = _read_json(sampling_path)
        order = sampling.get("order")
        if (not isinstance(order, list) or len(order) != result.get("step")
                or any(not isinstance(batch, list) or len(batch) != 8 for batch in order)):
            raise ValueError(f"{cell} sampler does not match 8 examples per optimizer update")

        best_step = result["best_step"]
        cells[cell] = {
            "run_directory": dirname,
            "source_commit": result["source_commit"],
            "config_sha256": expected_config,
            "result_sha256": result_hash,
            "sampling_sha256": sampling_hash,
            "best_step": best_step,
            "selected": _account(train_rows, order, best_step, result["selected_accounting"]),
            "endpoint": _account(train_rows, order, len(order), result["actual_accounting"]),
        }

    return {
        "id": "native-decision-coverage-audit-20261207",
        "status": "PASS_PINNED_SAMPLER_AND_INPUT_SPECIFIC_DECISION_ACCOUNTING",
        "audit_type": (
            "read-only CPU reconciliation of saved sampler prefixes "
            "against frozen training rows"
        ),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
        ).strip(),
        "script_sha256": sha256(__file__),
        "started_utc": started,
        "runtime_seconds": perf_counter() - tick,
        "python_version": sys.version,
        "platform": platform.platform(),
        "corpus_train_sha256": CORPUS_TRAIN_SHA256,
        "corpus_rows": len(train_rows),
        "normalization": "Unicode NFKC, casefold, collapse whitespace; option order ignored",
        "decision_identity": [
            "modality",
            "observation",
            "normalized question",
            "sorted normalized option set",
        ],
        "cells": cells,
        "limits": [
            "Distinct decision records do not guarantee label correctness or source independence.",
            "Observation IDs are corpus identities, not proof of independent people or scenes.",
            "Development validation is exposed; this audit does not establish generalization.",
            "No model, feature payload, validation prediction, or sealed audit was loaded.",
        ],
        "optimizer_updates": 0,
        "gpu_used": False,
        "sealed_audit_loaded": False,
    }


def _account(rows, order, steps, expected):
    indices = [index for batch in order[:steps] for index in batch]
    if any(index < 0 or index >= len(rows) for index in indices):
        raise ValueError("sampler references an out-of-range training row")
    distinct_indices = sorted(set(indices))
    selected_rows = [rows[index] for index in distinct_indices]
    identities = [decision_identity(row) for row in selected_rows]
    labels_by_identity = defaultdict(set)
    for identity, row in zip(identities, selected_rows, strict=True):
        labels_by_identity[identity].add(row["target_index"])
    conflicts = sum(len(targets) > 1 for targets in labels_by_identity.values())
    if conflicts:
        raise ValueError("identical normalized decision input has conflicting targets")

    per_source = defaultdict(list)
    for row in selected_rows:
        per_source[row["source"]].append(row)
    source_counts = {
        source: {
            "decision_ids": len(source_rows),
            "unique_decision_inputs": len({decision_identity(row) for row in source_rows}),
            "unique_observations": len({row["observation"] for row in source_rows}),
        }
        for source, source_rows in sorted(per_source.items())
    }
    accounted = {
        "presentations": len(indices),
        "distinct_ids": len(distinct_indices),
        "repeated_presentations": len(indices) - len(distinct_indices),
        "unique_decision_inputs": len(set(identities)),
        "unique_observations": len({row["observation"] for row in selected_rows}),
        "source_counts": source_counts,
    }
    if (accounted["presentations"] != expected["consumed"]
            or accounted["distinct_ids"] != expected["unique_questions"]
            or accounted["repeated_presentations"] != expected["repeated_questions"]
            or accounted["unique_observations"] != expected["unique_observations"]):
        raise ValueError("recomputed data accounting differs from saved fit receipt")
    return accounted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {args.output}")
    result = analyze(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
