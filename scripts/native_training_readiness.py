"""Read-only source/cache admission evidence for the common native readout fit."""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.native_video_cache import sha

ROOT = Path("C:/CodexArtifacts/pretrained-reuse-r2")
REPO = Path(__file__).resolve().parents[1]
TEXT = {
    "train": ["binding_train", "numeric_train", "legacy_train"],
    "validation": ["validation", "old_validation", "legacy_validation"],
}
FIELDS = ("color", "texture", "count", "shape")
EXPECTED_AUDIO_COUNTS = {
    "train": {
        "lombard": {"examples": 4080, "assets": 4080, "groups": 36,
                    "speech_tokens": 510484, "physical_seconds": 10189.439999999995},
        "starss": {"examples": 1955, "assets": 49, "groups": 6,
                   "speech_tokens": 488750, "physical_seconds": 9775.0},
    },
    "validation": {
        "lombard": {"examples": 889, "assets": 889, "groups": 9,
                    "speech_tokens": 114630, "physical_seconds": 2288.1800000000003},
        "starss": {"examples": 486, "assets": 21, "groups": 2,
                   "speech_tokens": 121500, "physical_seconds": 2430.0},
    },
}


def state_key(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = " ".join(unicodedata.normalize("NFKC", value).split())
    if isinstance(value, dict) and set(value) == set(FIELDS):
        value = {k: str(v) for k, v in value.items()}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def overlaps(states):
    common = set(states["train"]) & set(states["validation"])
    pairs = Counter(",".join(sorted(states["train"][key])) + " -> "
                    + ",".join(sorted(states["validation"][key])) for key in common)
    return dict(shared_attribute_or_state_signatures=len(common),
                source_pairs=dict(sorted(pairs.items())),
                does_not_by_itself_establish_media_leakage=True)


def token_lengths(tokenizer, texts, pairs=None):
    if not texts:
        raise ValueError("nonempty inventory required")
    sizes = []
    for offset in range(0, len(texts), 512):
        kwargs = dict(add_special_tokens=True, truncation=False)
        if pairs is not None:
            kwargs["text_pair"] = pairs[offset:offset + 512]
        encoded = tokenizer(texts[offset:offset + 512], **kwargs)["input_ids"]
        sizes.extend(len(ids) for ids in encoded)
    return dict(count=len(sizes), max_tokens=max(sizes), over_512=sum(n > 512 for n in sizes),
                over_8192=sum(n > 8192 for n in sizes))


def validate_language_receipt(receipt, expected_status, expected_phase):
    if (receipt["status"] != expected_status or receipt["phase"] != expected_phase
            or receipt["optimizer_updates"] != 0 or receipt["sealed_audit_loaded"]
            or receipt["quality_evaluated"]):
        raise ValueError("native language receipt is not a read-only feature artifact")
    if (receipt["completed_states"] != 4382 or receipt["unique_states"] != 4382
            or receipt["completed_queries"] != 22328
            or receipt["unique_queries"] != 22328 or receipt["long_states"] != 38
            or receipt["max_replay_abs"] != 0.0):
        raise ValueError("native language receipt coverage or replay check changed")


def validate_native_audio_receipts(corpus, cache, replay):
    if (corpus["status"] != "PASS_NATIVE_AUDIO_CORPUS" or corpus["completed"] != 7410
            or corpus["cross_split_decoded_pcm_overlap"] != 0):
        raise ValueError("native audio corpus identity/split audit changed")
    if (cache["status"] != "PASS_NATIVE_AUDIO_CACHE" or cache["phase"] != "cache"
            or cache["completed_examples"] != 7410 or cache["expected_examples"] != 7410
            or cache["max_replay_abs"] != 0.0 or cache["profile_matches"] != 2
            or cache["counts"] != EXPECTED_AUDIO_COUNTS):
        raise ValueError("native audio cache is incomplete or differs from its fixed coverage")
    if (replay["status"] != "PASS_NATIVE_AUDIO_REPLAY" or replay["phase"] != "replay"
            or replay["completed_examples"] != 7410 or replay["expected_examples"] != 7410
            or replay["max_replay_abs"] != 0.0 or replay["profile_matches"] != 0
            or replay["counts"] != EXPECTED_AUDIO_COUNTS
            or replay["example_order_sha256"] != cache["example_order_sha256"]
            or replay["reference"]["sha256"] !=
            "02029f2935587f36b8a8deab1aa82e974b0e9d1582d074d2fede15f25ba87ae4"):
        raise ValueError("native audio full replay does not match its immutable cache")
    for receipt in (cache, replay):
        if (receipt["optimizer_updates"] != 0 or receipt["quality_evaluation"]
                or receipt["sealed_audit_loaded"] or receipt["cloud_cost"] != 0
                or receipt["frozen_before"] != receipt["frozen_after"]
                or receipt["dtype"] != "float32" or receipt["attention"] != "eager"
                or receipt["batch_size"] != 1):
            raise ValueError("native audio feature receipt changed runtime or scope")
    if cache["versions"] != replay["versions"]:
        raise ValueError("native audio cache/replay runtime versions differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO):
        raise ValueError("clean committed source required")
    args.output.mkdir(exist_ok=False)
    started = time.perf_counter()
    pins = {}

    def pin(path):
        pins[str(path)] = sha(path)
        return path

    def read(path):
        return json.loads(pin(path).read_text(encoding="utf-8"))

    def lines(path):
        return [json.loads(line) for line in pin(path).read_text(encoding="utf-8").splitlines()]

    def language_receipt(path, expected_sha256, expected_status, expected_phase):
        receipt = read(path)
        receipt_sha256 = pins[str(path)]
        if receipt_sha256 != expected_sha256:
            raise ValueError("native language receipt hash mismatch")
        validate_language_receipt(receipt, expected_status, expected_phase)
        for relative_path, expected in receipt["artifact_hashes"].items():
            artifact = path.parent / relative_path
            if sha(pin(artifact)) != expected:
                raise ValueError("native language artifact hash mismatch")
        return dict(status=receipt["status"], phase=receipt["phase"],
                    receipt_sha256=receipt_sha256, completed_states=receipt["completed_states"],
                    completed_queries=receipt["completed_queries"],
                    long_states=receipt["long_states"], max_replay_abs=receipt["max_replay_abs"],
                    artifact_hashes=receipt["artifact_hashes"])

    pin(Path(__file__))
    pin(REPO / "scripts/native_video_cache.py")
    model = Path("C:/CodexArtifacts/pretrained-reuse-r1/deberta-xsmall-zeroshot-audit-01/model")
    for name in ("config.json", "added_tokens.json", "special_tokens_map.json", "spm.model",
                 "tokenizer.json", "tokenizer_config.json"):
        pin(model / name)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    states = {split: defaultdict(set) for split in TEXT}
    text_states = {split: set() for split in TEXT}
    pairs, counts = set(), {}
    for split, names in TEXT.items():
        for name in names:
            rows = lines(ROOT / "condition-relevance-corpus-01" / (name + ".jsonl"))
            unique = sorted({r["state"] for r in rows})
            counts[name] = dict(questions=len(rows), states=len(unique),
                                token_lengths=token_lengths(tokenizer, unique))
            for row in rows:
                key = state_key(row["state"])
                text_states[split].add(key)
                states[split][key].add("text")
                pairs.update((row["question"], option) for option in row["options"])
    pair_order = sorted(pairs)
    pair_lengths = token_lengths(tokenizer, [x[0] for x in pair_order],
                                 [x[1] for x in pair_order])
    language_cache = language_receipt(
        ROOT / "native-language-cache-02/result.json",
        "21d427849547541ff3824843b3c2e5e855a6a958fbc88e21ae9e037ffe405278",
        "PASS_NATIVE_LANGUAGE_CACHE", "cache")
    language_replay = language_receipt(
        ROOT / "native-language-replay-01/result.json",
        "6ff0d20d0776e53a17730509c49e3bf7b187245ec97e4361fcf19833e8b590da",
        "PASS_NATIVE_LANGUAGE_REPLAY", "replay")
    audio_corpus_path = ROOT / "native-audio-corpus-audit-01/result.json"
    audio_cache_path = ROOT / "native-audio-cache-01/result.json"
    audio_replay_path = ROOT / "native-audio-cache-replay-01/result.json"
    audio_corpus = read(audio_corpus_path)
    audio_cache = read(audio_cache_path)
    audio_replay = read(audio_replay_path)
    for path, expected in (
        (audio_corpus_path, "5a289f858b0db764b03b93fe1a6dd6f9ac95ff1ba4df07b8715fccfc9af48784"),
        (audio_cache_path, "02029f2935587f36b8a8deab1aa82e974b0e9d1582d074d2fede15f25ba87ae4"),
        (audio_replay_path, "dca50582dbc52f3ef32bbfd834da047c69f089297c5d8fad549048214a776b08"),
    ):
        if pins[str(path)] != expected:
            raise ValueError("native audio receipt hash mismatch")
    validate_native_audio_receipts(audio_corpus, audio_cache, audio_replay)
    native_audio_artifacts = {}
    for directory, receipt in ((audio_corpus_path.parent, audio_corpus),
                               (audio_cache_path.parent, audio_cache),
                               (audio_replay_path.parent, audio_replay)):
        for relative_path, expected in receipt["artifact_hashes"].items():
            artifact = directory / relative_path
            if sha(pin(artifact)) != expected:
                raise ValueError("native audio receipt artifact hash mismatch")
            native_audio_artifacts[str(artifact)] = expected
    image_records = read(ROOT / "videoprism-spatial-image-cache-01/records.json")
    for split, file in [("train", "clevr4-full-coverage-seed17/train-labels.jsonl"),
                        ("validation", "clevr4-sample-seed17-1024-512/val-labels.jsonl")]:
        rows = lines(ROOT / file)
        cache_split = "val" if split == "validation" else "train"
        if [r["id"] for r in rows] != [r["id"] for r in image_records[cache_split]]:
            raise ValueError("image labels/cache identity order differs")
        for row in rows:
            states[split][state_key({k: row[k] for k in FIELDS})].add("image")
        counts["image_" + split] = dict(assets=len(rows),
            attribute_signatures=len({state_key({k: r[k] for k in FIELDS}) for r in rows}))
    physical = {s: {r["sha256"] for r in rows} for s, rows in image_records.items()}
    image_overlap = len(physical["train"] & physical["val"])
    image_cache = ROOT / "videoprism-spatial-image-cache-01"
    image_report = read(image_cache / "result.json")
    for split in ("train", "val"):
        if sha(pin(image_cache / (split + "-cells.npy"))) != image_report["feature_hashes"][split]:
            raise ValueError("image cache hash mismatch")
    native = ROOT / "native-conditional-candidate-smoke-02"
    pin(native / "image-tokens.npy")
    image_delta = float(np.max(np.abs(np.load(image_cache / "train-cells.npy", mmap_mode="r")[0]
                                     - np.load(native / "image-tokens.npy"))))
    speech = ROOT / "lombard-grid-whisper-features-01"
    speech_report = read(speech / "result.json")
    bank = pin(speech / "tokens.npy")
    if pins[str(bank)] != speech_report["feature_hashes"]["tokens.npy"]:
        raise ValueError("speech cache hash mismatch")
    legacy_speech_row = next(
        r for r in speech_report["rows"] if r["source_id"] == "s11_l_bbab2n")
    native_report = read(native / "result.json")
    if (native_report["status"] != "PASS_NATIVE_CANDIDATE_INTEGRATION"
            or native_report["model_updates"] != 0
            or native_report["sealed_audit_loaded"]
            or native_report["quality_evaluation"]):
        raise ValueError("native smoke is not an immutable feature-only comparison")
    pin(native / "speech-tokens.npy")
    for name in ("image-tokens.npy", "speech-tokens.npy"):
        if pins[str(native / name)] != native_report["artifact_hashes"][name]:
            raise ValueError("native smoke feature hash mismatch")
    native_audio = native_report["input_config"]["native_inputs"]
    if (native_audio["source_id"] != legacy_speech_row["source_id"]
            or native_audio["audio_sha256"] != legacy_speech_row["input_sha256"]):
        raise ValueError("legacy/native speech feature comparison is not the same audio asset")
    speech_delta = float(np.max(np.abs(np.load(bank, mmap_mode="r")
        [legacy_speech_row["offset"]:
         legacy_speech_row["offset"] + legacy_speech_row["tokens"]]
        - np.load(native / "speech-tokens.npy"))))
    for split in ("train", "validation"):
        rows = read(ROOT / "lombard-grid-layout-02-media-gated" / (split + ".json"))
        counts["speech_" + split] = dict(utterances=len(rows),
            speaker_groups=len({r["speaker_group"] for r in rows}),
            phrases=len({r["actual_code"] for r in rows}))
        windows = lines(ROOT / "starss23-all-windows-v1" / (split + ".jsonl"))
        events = sorted({q["event"] for r in windows for q in r["queries"]})
        positive = Counter(q["event"] for r in windows for q in r["queries"] if q["target"] == 1)
        counts["events_" + split] = dict(windows=len(windows),
            recordings=len({r["recording"] for r in windows}),
            rooms=len({r["room"] for r in windows}),
            positive_events={name: positive[name] for name in events})
    video = read(ROOT / "native-training-video-cache-01/result.json")
    if (video["status"] != "PASS_COMPLETE_NATIVE_VIDEO_TOKEN_CACHE"
            or video["counts"] != {"train": 256, "validation": 200} or video["completed"] != 456):
        raise ValueError("complete456-scene cache required")
    for row in video["rows"]:
        path = ROOT / "native-training-video-cache-01" / row["file"]
        if sha(pin(path)) != row["file_sha256"]:
            raise ValueError("persisted video cache changed")
    result = dict(status="PASS_READINESS_AUDIT_TRAINING_NOT_ADMITTED", source_commit=
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        counts=counts, query_candidate_lengths=pair_lengths, signature_overlap=overlaps(states),
        text_normalized_state_overlap=len(text_states["train"] & text_states["validation"]),
        image_media_hash_overlap=image_overlap, image_native_max_abs=image_delta,
        speech_native_max_abs=speech_delta, fresh_parity_scope="one existing TRAIN input per kind",
        language_feature_bank=dict(cache=language_cache, replay=language_replay),
        native_audio_features=dict(corpus_receipt_sha256=pins[str(audio_corpus_path)],
            cache_receipt_sha256=pins[str(audio_cache_path)],
            replay_receipt_sha256=pins[str(audio_replay_path)],
            verified_output_hashes=native_audio_artifacts,
            examples=audio_cache["completed_examples"],
            cross_split_decoded_pcm_overlap=audio_corpus["cross_split_decoded_pcm_overlap"],
            exact_replay_max_abs=audio_replay["max_replay_abs"],
            profile_matches=audio_cache["profile_matches"], counts=audio_cache["counts"],
            versions=audio_cache["versions"]),
        legacy_speech_comparison=dict(source_id=legacy_speech_row["source_id"],
            input_sha256=legacy_speech_row["input_sha256"], max_abs=speech_delta,
            historical_tolerance=1e-4,
            within_historical_tolerance=speech_delta <= 1e-4,
            scope="one same-asset comparison; legacy encoder runtime version unavailable"),
        video_cache=dict(counts=video["counts"], completed=456,
                         total_token_file_bytes=video["total_token_file_bytes"]),
        missing_before_fit=["bind the verified text-only language query/candidate bank to the"
                            " multimodal question sets",
            "joint task contract and eight-frame native paired-video coverage",
            "common sampler/budget/selector/retention and source-held-out evaluation contract"],
        calibration_labels_or_feature_slices_loaded=False,
        shared_speech_cache_including_reserved_bytes_hashed_only=True,
        sealed_audit_loaded=False, model_loaded=False, tokenizer_loaded=True, optimizer_updates=0,
        native_quality_evaluated=False, corpus_modified=False,
        seconds=time.perf_counter() - started,
        pins=pins, environment=dict(python=sys.version, numpy=np.__version__,
            transformers=importlib.metadata.version("transformers"),
            tokenizer=type(tokenizer).__name__, command=sys.argv))
    for path, expected in pins.items():
        if sha(Path(path)) != expected:
            raise ValueError("input changed during read-only audit")
    with (args.output / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ["status", "seconds", "signature_overlap",
                                           "speech_native_max_abs"]}), flush=True)


if __name__ == "__main__":
    main()
