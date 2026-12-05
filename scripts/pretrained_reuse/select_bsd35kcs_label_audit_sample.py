"""Freeze an uploader-balanced, audio-only BSD35k-CS label-review sample."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_MD5 as BSD10K_MD5,
    )
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD10K_SHA256,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_MD5 as BSD35K_MD5,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD35K_SHA256,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        METADATA_MEMBER as BSD35K_MEMBER,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        _read_pinned_csv,
        candidate_train_rows,
    )
except ModuleNotFoundError:  # pragma: no cover - standalone script invocation
    from audit_bsd10k_metadata import (  # type: ignore[no-redef]
        EXPECTED_ARCHIVE_MD5 as BSD10K_MD5,
    )
    from audit_bsd10k_metadata import (  # type: ignore[no-redef]
        EXPECTED_ARCHIVE_SHA256 as BSD10K_SHA256,
    )
    from audit_bsd35kcs_metadata import (  # type: ignore[no-redef]
        EXPECTED_ARCHIVE_MD5 as BSD35K_MD5,
    )
    from audit_bsd35kcs_metadata import (  # type: ignore[no-redef]
        EXPECTED_ARCHIVE_SHA256 as BSD35K_SHA256,
    )
    from audit_bsd35kcs_metadata import (  # type: ignore[no-redef]
        METADATA_MEMBER as BSD35K_MEMBER,
    )
    from audit_bsd35kcs_metadata import (  # type: ignore[no-redef]
        _read_pinned_csv,
        candidate_train_rows,
    )

SEED = 17
MAX_PER_CLASS = 20
BSD10K_MEMBER = "metadata/BSD10k_metadata.csv"


def _rank(*parts: str) -> str:
    payload = "\0".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_sample(
    rows: list[dict[str, str]], *, seed: int = SEED, per_class: int = MAX_PER_CLASS
) -> list[dict[str, str]]:
    """Select at most one randomly ranked clip per uploader within each class."""
    if seed < 0 or per_class < 1:
        raise ValueError("seed must be nonnegative and per_class must be positive")
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for source in rows:
        row = dict(source)
        sound_id = str(row.get("sound_id", "")).strip()
        label = str(row.get("class", "")).strip()
        uploader = str(row.get("uploader", "")).strip().casefold()
        if not sound_id or not label or not uploader:
            raise ValueError("sample rows require sound_id, class, and uploader")
        row.update(sound_id=sound_id, **{"class": label, "uploader": uploader})
        groups[(label, uploader)].append(row)

    by_class: dict[str, list[tuple[str, str, dict[str, str]]]] = defaultdict(list)
    for (label, uploader), group_rows in groups.items():
        chosen = min(
            group_rows,
            key=lambda row: (
                _rank(str(seed), "clip", label, uploader, row["sound_id"]),
                row["sound_id"],
            ),
        )
        by_class[label].append(
            (_rank(str(seed), "uploader", label, uploader), uploader, chosen)
        )

    selected: list[dict[str, str]] = []
    for label in sorted(by_class):
        ranked = sorted(by_class[label], key=lambda item: (item[0], item[1]))
        selected.extend(item[2] for item in ranked[:per_class])
    return sorted(selected, key=lambda row: (row["class"], row["sound_id"]))


def build_receipt(
    bsd35k_zip: Path, bsd10k_zip: Path, *, seed: int = SEED, per_class: int = MAX_PER_CLASS
) -> dict[str, Any]:
    bsd35k_rows, bsd35k_pin = _read_pinned_csv(
        bsd35k_zip, BSD35K_MEMBER, BSD35K_SHA256, BSD35K_MD5, 33_829
    )
    bsd10k_rows, bsd10k_pin = _read_pinned_csv(
        bsd10k_zip, BSD10K_MEMBER, BSD10K_SHA256, BSD10K_MD5, 10_956
    )
    candidates = candidate_train_rows(bsd35k_rows, bsd10k_rows, seed=seed)
    selected = select_sample(candidates, seed=seed, per_class=per_class)
    id_payload = "\n".join(row["sound_id"] for row in selected).encode("utf-8") + b"\n"
    return {
        "schema_version": 1,
        "status": "PREREGISTERED_REVIEW_SAMPLE_NOT_YET_AUDITED",
        "seed": seed,
        "per_class_cap": per_class,
        "selection_policy": (
            "candidate rows pass pinned license/class/source-ID and BSD10k-development-"
            "uploader exclusion; rank uploaders within class by SHA256(seed,NUL,policy,"
            "class,NUL,uploader); choose one clip per selected uploader by independent "
            "SHA256 rank; select up to the cap per class"
        ),
        "sample_id_order_sha256": hashlib.sha256(id_payload).hexdigest(),
        "selected_count": len(selected),
        "selected_by_class": {
            label: sum(row["class"] == label for row in selected)
            for label in sorted({row["class"] for row in selected})
        },
        "selected": [
            {"sound_id": row["sound_id"], "class": row["class"], "uploader": row["uploader"]}
            for row in selected
        ],
        "inputs": {"bsd35kcs_metadata": bsd35k_pin, "bsd10k_reference_metadata": bsd10k_pin},
        "review_requirements": [
            (
                "Hide source label and metadata, including uploader, title, tags, "
                "description, and file ID."
            ),
            "Show the 23-class taxonomy descriptions and an ambiguous-or-other response option.",
            "Obtain two independent audio-only judgments, then adjudicate disagreements.",
            "Keep reviewed examples out of fitting absent a separately approved policy.",
            "This capped screen can find gross label problems but cannot certify high accuracy.",
        ],
        "audio_or_model_accessed": False,
        "fitting_or_evaluation_performed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bsd35k_metadata_zip", type=Path)
    parser.add_argument("bsd10k_metadata_zip", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--per-class", type=int, default=MAX_PER_CLASS)
    args = parser.parse_args()
    receipt = build_receipt(
        args.bsd35k_metadata_zip,
        args.bsd10k_metadata_zip,
        seed=args.seed,
        per_class=args.per_class,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
