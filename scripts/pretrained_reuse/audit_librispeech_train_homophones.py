"""Find exact CMUdict homophones in the pinned LibriSpeech TRAIN choices only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

TRAIN_SHA256 = "a4d171d36237b44972361ccb0985889a98ddab47731173ddf2aca7ee3559e78c"
CMUDICT_SHA256 = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
CMUDICT_LICENSE_SHA256 = "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a"
CMUDICT_REVISION = "cmusphinx/cmudict@74790861f652b15e4ac49015a90074ad62a27690"
WORD_RE = re.compile(r"[A-Z]+(?:'[A-Z]+)?")
ALT_RE = re.compile(r"\(\d+\)$")
NFA = tuple[list[set[int]], list[dict[str, set[int]]], int, int]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_pronunciations(text: str) -> dict[str, set[tuple[str, ...]]]:
    """Keep every CMUdict pronunciation, including numbered alternates."""
    pronunciations: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for line in text.splitlines():
        if not line or line.startswith(";;;"):
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            continue
        word = ALT_RE.sub("", fields[0]).upper()
        pronunciations[word].add(
            tuple(re.sub(r"\d", "", phone) for phone in fields[1].split())
        )
    return dict(pronunciations)


def _build_nfa(text: str, pronunciations: dict[str, set[tuple[str, ...]]]) -> NFA | None:
    words = WORD_RE.findall(text.upper())
    if not words or any(word not in pronunciations for word in words):
        return None
    epsilon: list[set[int]] = []
    labeled: list[dict[str, set[int]]] = []

    def new_state() -> int:
        epsilon.append(set())
        labeled.append(defaultdict(set))
        return len(epsilon) - 1

    boundaries = [new_state() for _ in range(len(words) + 1)]
    for index, word in enumerate(words):
        for phones in pronunciations[word]:
            previous = boundaries[index]
            if not phones:
                epsilon[previous].add(boundaries[index + 1])
                continue
            for phone_index, phone in enumerate(phones):
                following = (
                    boundaries[index + 1]
                    if phone_index == len(phones) - 1
                    else new_state()
                )
                labeled[previous][phone].add(following)
                previous = following
    return epsilon, labeled, boundaries[0], boundaries[-1]


def _epsilon_closure(nfa: NFA, starts: set[int]) -> set[int]:
    epsilon = nfa[0]
    result = set(starts)
    queue = list(starts)
    while queue:
        state = queue.pop()
        for following in epsilon[state]:
            if following not in result:
                result.add(following)
                queue.append(following)
    return result


def languages_intersect(left: NFA, right: NFA) -> bool:
    """Check if any full phone sequence is shared, allowing all word variants."""
    left_eps, left_labels, left_start, left_end = left
    right_eps, right_labels, right_start, right_end = right
    starts = {
        (a, b)
        for a in _epsilon_closure(left, {left_start})
        for b in _epsilon_closure(right, {right_start})
    }
    seen = set(starts)
    queue = deque(starts)
    while queue:
        a, b = queue.popleft()
        if a == left_end and b == right_end:
            return True
        successors = [(following, b) for following in left_eps[a]]
        successors.extend((a, following) for following in right_eps[b])
        for phone in left_labels[a].keys() & right_labels[b].keys():
            successors.extend(
                (left_next, right_next)
                for left_next in left_labels[a][phone]
                for right_next in right_labels[b][phone]
            )
        for successor in successors:
            if successor not in seen:
                seen.add(successor)
                queue.append(successor)
    return False


def audit_rows(
    rows: list[dict[str, Any]], pronunciations: dict[str, set[tuple[str, ...]]]
) -> dict[str, Any]:
    results: dict[str, dict[str, Any]] = {
        condition: {
            "rows": 0,
            "rows_with_homophone_distractor": 0,
            "homophone_distractor_pairs": 0,
            "target_oov_rows": 0,
            "distractor_oov_options": 0,
            "speakers": set(),
            "speakers_with_homophone_distractor": set(),
        }
        for condition in ("random_distractors", "hard_distractors")
    }
    seen_ids: set[str] = set()
    for row in rows:
        sample_id = row.get("sample_id")
        speaker_id = row.get("speaker_id")
        target_index = row.get("target_index")
        options_by_condition = row.get("options_by_condition")
        if (
            not isinstance(sample_id, str)
            or sample_id in seen_ids
            or not isinstance(speaker_id, str)
            or not isinstance(target_index, int)
            or not isinstance(options_by_condition, dict)
        ):
            raise ValueError("malformed or duplicate frozen TRAIN example")
        seen_ids.add(sample_id)
        target = _build_nfa(str(row.get("target_text", "")), pronunciations)
        for condition, result in results.items():
            options = options_by_condition.get(condition)
            if not isinstance(options, list) or len(options) != 4:
                raise ValueError("expected four options for each fixed condition")
            if not 0 <= target_index < len(options):
                raise ValueError("target_index is outside the fixed choice list")
            if str(options[target_index]).strip().upper() != str(
                row.get("target_text", "")
            ).strip().upper():
                raise ValueError("target option does not match the transcript")
            result["rows"] += 1
            result["speakers"].add(speaker_id)
            if target is None:
                result["target_oov_rows"] += 1
                continue
            hit = False
            for index, option in enumerate(options):
                if index == target_index:
                    continue
                candidate = _build_nfa(str(option), pronunciations)
                if candidate is None:
                    result["distractor_oov_options"] += 1
                elif languages_intersect(target, candidate):
                    result["homophone_distractor_pairs"] += 1
                    hit = True
            if hit:
                result["rows_with_homophone_distractor"] += 1
                result["speakers_with_homophone_distractor"].add(speaker_id)
    for result in results.values():
        result["speakers"] = len(result["speakers"])
        result["speakers_with_homophone_distractor"] = len(
            result["speakers_with_homophone_distractor"]
        )
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--cmudict", type=Path, required=True)
    parser.add_argument("--cmudict-license", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_hash = sha256_file(args.train_jsonl)
    dictionary_hash = sha256_file(args.cmudict)
    license_hash = sha256_file(args.cmudict_license)
    if train_hash != TRAIN_SHA256:
        raise ValueError("TRAIN JSONL does not match the frozen train-only pin")
    if dictionary_hash != CMUDICT_SHA256:
        raise ValueError("CMUdict does not match the pinned revision")
    if license_hash != CMUDICT_LICENSE_SHA256:
        raise ValueError("CMUdict license does not match the pinned copy")
    rows = [
        json.loads(line)
        for line in args.train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 13_902:
        raise ValueError("frozen TRAIN JSONL row count changed")
    pronunciations = parse_pronunciations(args.cmudict.read_text(encoding="latin-1"))
    report = {
        "scope": "pinned LibriSpeech train-clean-100 task TRAIN JSONL only",
        "rows": len(rows),
        "train_sha256": train_hash,
        "cmudict_revision": CMUDICT_REVISION,
        "cmudict_sha256": dictionary_hash,
        "cmudict_license_sha256": license_hash,
        "metric": (
            "exact sentence phone-sequence overlap with non-target options, "
            "over all CMUdict pronunciations"
        ),
        "conditions": audit_rows(rows, pronunciations),
        "limitations": [
            "CMUdict pronunciation overlap does not establish how a speaker realized an utterance.",
            "This is a train-only dataset diagnostic, not a model evaluation "
            "or a quality estimate.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
