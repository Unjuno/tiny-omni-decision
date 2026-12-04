"""Build paired random-vs-phonetic LibriSpeech dev-other choice sets.

Only examples with three qualifying cross-speaker/chapter hard negatives are
retained, so model comparisons use identical audio, target, order, and target
option position in both conditions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from tiny_omni_decision.audio_hard_negatives import (
    TranscriptRecord,
    find_hard_distractors,
    make_transcript_record,
    parse_cmudict,
)
from tiny_omni_decision.dataset import sha256_file

CMUDICT_SHA256 = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
CMUDICT_LICENSE_SHA256 = "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a"
CMUDICT_REVISION = "cmusphinx/cmudict@74790861f652b15e4ac49015a90074ad62a27690"


def build_pair(
    *,
    corpus: Path,
    artifact_root: Path,
    cmudict: Path,
    cmudict_license: Path,
    output_dir: Path,
    seed: int = 17,
) -> dict[str, Any]:
    if sha256_file(cmudict) != CMUDICT_SHA256:
        raise ValueError("CMUdict does not match the pinned revision hash")
    if sha256_file(cmudict_license) != CMUDICT_LICENSE_SHA256:
        raise ValueError("CMUdict license does not match the pinned revision hash")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output_dir}")

    rows = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines()]
    pronunciations = parse_cmudict(cmudict.read_text(encoding="latin-1"))
    records: list[TranscriptRecord] = []
    records_by_id: dict[str, TranscriptRecord] = {}
    excluded_oov: list[str] = []
    for row in rows:
        source_id = str(row["source_record_id"])
        speaker_id, chapter_id, _ = source_id.split("-")
        record = make_transcript_record(
            source_id, speaker_id, chapter_id, str(row["target"]), pronunciations
        )
        if record is None:
            excluded_oov.append(source_id)
            continue
        records.append(record)
        records_by_id[source_id] = record

    media_root = artifact_root.resolve(strict=True)
    paired_random: list[dict[str, Any]] = []
    hard_examples: list[dict[str, Any]] = []
    excluded_incomplete: list[str] = []
    hard_count_histogram: Counter[int] = Counter()
    for row in rows:
        source_id = str(row["source_record_id"])
        record = records_by_id.get(source_id)
        if record is None:
            continue
        hard = find_hard_distractors(record, records, count=3)
        hard_count_histogram[len(hard)] += 1
        if len(hard) != 3:
            excluded_incomplete.append(source_id)
            continue
        media = row["media"][0]
        media_path = (artifact_root / media["path"]).resolve(strict=True)
        if media_root not in media_path.parents:
            raise ValueError(f"media escapes artifact root for {source_id}")
        if sha256_file(media_path) != media["sha256"]:
            raise ValueError(f"media SHA-256 mismatch for {source_id}")

        random_row = dict(row)
        hard_row = dict(row)
        target_index = row["options"].index(row["target"])
        distractors = [item.text for item in hard]
        random.Random(_stable_seed(seed, source_id)).shuffle(distractors)
        options = list(row["options"])
        distractor_indices = [index for index in range(4) if index != target_index]
        for index, text in zip(distractor_indices, distractors, strict=True):
            options[index] = text
        if len(set(options)) != 4 or options[target_index] != row["target"]:
            raise AssertionError(f"invalid hard-negative options for {source_id}")
        hard_row["options"] = options
        paired_random.append(random_row)
        hard_examples.append(hard_row)

    if not paired_random:
        raise ValueError("no complete paired hard-negative examples were found")
    output_dir.mkdir(parents=True, exist_ok=False)
    random_path = output_dir / "random-paired.jsonl"
    hard_path = output_dir / "hard-negative.jsonl"
    for path, examples in ((random_path, paired_random), (hard_path, hard_examples)):
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            for example in examples:
                handle.write(json.dumps(example, ensure_ascii=False, separators=(",", ":")) + "\n")

    result: dict[str, Any] = {
        "source_corpus_sha256": sha256_file(corpus),
        "cmudict_revision": CMUDICT_REVISION,
        "cmudict_sha256": sha256_file(cmudict),
        "cmudict_license_sha256": sha256_file(cmudict_license),
        "seed": seed,
        "source_rows": len(rows),
        "phonemized_rows": len(records),
        "excluded_oov_rows": len(excluded_oov),
        "hard_negative_yield": {
            "complete_three": len(hard_examples),
            "incomplete": len(excluded_incomplete),
            "counts_per_phonemized_target": {
                str(key): hard_count_histogram[key] for key in sorted(hard_count_histogram)
            },
        },
        "paired_examples": len(paired_random),
        "unique_speakers": len({record.speaker_id for record in records}),
        "unique_chapters": len({record.chapter_id for record in records}),
        "random_paired_sha256": sha256_file(random_path),
        "hard_negative_sha256": sha256_file(hard_path),
        "random_paired_path": str(random_path),
        "hard_negative_path": str(hard_path),
        "same_ids_targets_order_and_target_positions": True,
        "sealed_audit_loaded": False,
        "test_archives_loaded": False,
        "model_evaluation_performed": False,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _stable_seed(seed: int, source_id: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{source_id}".encode()).digest()[:8], "big"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--cmudict", type=Path, required=True)
    parser.add_argument("--cmudict-license", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    print(json.dumps(build_pair(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
