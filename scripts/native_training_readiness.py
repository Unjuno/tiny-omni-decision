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

EXPECTED_NATIVE_PATH_A_RECEIPTS = {
    "corpus": "47a6d2f3495810bac58f57dec1a962f8b490fa409c75671b46bb2999fde87d49",
    "query_cache": "7f5ffd7362e84770b864a189d50bc29f43be3738f54a07f6dbdc21f1ef7d909e",
    "query_replay": "2a943cbbb5966ecee8c76b9d1cf6cd3fab108af4acfc95677beae51d3f7a0686",
    "attention_fit": "aaa1fe96a4be85a71ce146981c6b2e8b58e1308d91fc110e1ece6804b4d8048c",
    "lstm_fit": "47dde479c91ed82cdbf260686f0184ebdf95b53981b28248e0ad1ebf2c6b10c6",
    "long_budget_fit": "645bedbe73ed508fad68c4f636a41df6c8630cd996641c44ce2a87d31550250b",
    "positive_support_fit": "b9594e4f6a7df9b78817f43db0d67561c2f473cdf82693124264abfbf9105342",
    "full_extent_fit": "f87f4194992a22d6b3bd2095d725725c6debfa35188c1c9b585ee6b0fbaf0a83",
}
EXPECTED_NATIVE_DATA_REPORTS = {
    "positive_support": "ec3be1a0d249a53dbf846b2ab4688d22960395d0df8d0c616b618c299ded1994",
    "full_extent": "96a7c665eb56b4070b6742a567ee5a01813a55b0045a31cdb209c8ebbbf14f1c",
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


def validate_existing_native_path_a(corpus, query_cache, query_replay, attention_fit,
                                    lstm_fit, long_budget_fit):
    """Validate the already completed common-corpus and Path A fit receipts."""
    train_modalities = {"text": 18432, "image": 33696, "audio": 47940, "video": 512}
    validation_modalities = {"text": 10732, "image": 2048, "audio": 11166, "video": 400}
    counts = corpus.get("counts", {})
    if (corpus.get("status") != "PASS_COMPLETE_NATIVE_COMMON_CORPUS"
            or corpus.get("optimizer_updates") != 0
            or corpus.get("quality_evaluation") is not False
            or corpus.get("calibration_loaded") is not False
            or corpus.get("sealed_audit_loaded") is not False
            or corpus.get("pairs") != 24950
            or corpus.get("reused_pairs") != 22328
            or corpus.get("new_pairs") != 2622
            or counts.get("train", {}).get("questions") != 100580
            or counts.get("validation", {}).get("questions") != 24346
            or counts.get("train", {}).get("modality") != train_modalities
            or counts.get("validation", {}).get("modality") != validation_modalities):
        raise ValueError("completed common Path A corpus evidence is missing or changed")

    if (query_cache.get("status") != "PASS_NATIVE_COMMON_QUERIES_CACHE"
            or query_cache.get("phase") != "cache"
            or query_replay.get("status") != "PASS_NATIVE_COMMON_QUERIES_REPLAY"
            or query_replay.get("phase") != "replay"
            or query_cache.get("completed") != 2622
            or query_cache.get("expected") != 2622
            or query_replay.get("completed") != 2622
            or query_replay.get("expected") != 2622
            or query_replay.get("replay_max_abs") != 0.0
            or query_replay.get("reference_sha256") != EXPECTED_NATIVE_PATH_A_RECEIPTS[
                "query_cache"
            ]
            or query_cache.get("config_sha256") != query_replay.get("config_sha256")):
        raise ValueError("common question/candidate feature cache or replay is incomplete")
    for receipt in (query_cache, query_replay):
        if (receipt.get("optimizer_updates") != 0
                or receipt.get("quality_evaluation") is not False
                or receipt.get("calibration_loaded") is not False
                or receipt.get("sealed_audit_loaded") is not False
                or receipt.get("cloud_cost") != 0):
            raise ValueError("common query extraction receipt is not read-only")

    for receipt, variant, best_step in (
        (attention_fit, "baseline", 1792), (lstm_fit, "lstm", 1536)
    ):
        if (receipt.get("status") != "PASS_NATIVE_FIT_TRAIN"
                or receipt.get("phase") != "train"
                or receipt.get("variant") != variant
                or receipt.get("step") != 2048
                or receipt.get("best_step") != best_step
                or receipt.get("validation_count") != 24346
                or receipt.get("encoder_updates") != 0
                or receipt.get("calibration_loaded") is not False
                or receipt.get("sealed_audit_loaded") is not False
                or receipt.get("cloud_cost") != 0
                or receipt.get("initialization") != "original native seed17 readout"
                or receipt.get("trainable_parameters", 0) <= 0
                or receipt.get("total_parameters", 200_000_001) > 200_000_000):
            raise ValueError("completed common Path A fit receipt is missing or changed")
    if attention_fit.get("config_sha256") != lstm_fit.get("config_sha256"):
        raise ValueError("attention and LSTM Path A fits do not share the frozen config")

    if (long_budget_fit.get("status") != "PASS_NATIVE_LONG_BUDGET_TRAIN"
            or long_budget_fit.get("phase") != "train"
            or long_budget_fit.get("step") != 32768
            or long_budget_fit.get("best_step") != 8192
            or long_budget_fit.get("validation_count") != 24346
            or long_budget_fit.get("encoder_updates") != 0
            or long_budget_fit.get("calibration_loaded") is not False
            or long_budget_fit.get("sealed_audit_loaded") is not False
            or long_budget_fit.get("initialization") != "original native seed17 readout"):
        raise ValueError("completed long-budget Path A fit receipt is missing or changed")
    accounting = long_budget_fit.get("actual_accounting", {})
    if (accounting.get("consumed") != 262144
            or accounting.get("unique_questions") != 6656
            or accounting.get("repeated_questions") != 255488
            or accounting.get("unique_media_assets") != 3114):
        raise ValueError("long-budget unique-data accounting is missing or changed")

    return {
        "corpus": {"train_questions": 100580, "validation_questions": 24346,
                   "question_candidate_pairs": 24950, "reused_pairs": 22328,
                   "independently_replayed_pairs": 2622},
        "attention": {"updates": attention_fit["step"], "best_step": attention_fit["best_step"],
                      "selected_macro_accuracy": attention_fit["selected_metrics"]["macro"][
                          "accuracy"],
                      "selected_macro_nll": attention_fit["selected_metrics"]["macro"]["nll"],
                      "total_parameters": attention_fit["total_parameters"]},
        "lstm": {"updates": lstm_fit["step"], "best_step": lstm_fit["best_step"],
                 "selected_macro_accuracy": lstm_fit["selected_metrics"]["macro"]["accuracy"],
                 "selected_macro_nll": lstm_fit["selected_metrics"]["macro"]["nll"],
                 "total_parameters": lstm_fit["total_parameters"]},
        "long_budget_attention": {
            "updates": long_budget_fit["step"], "best_step": long_budget_fit["best_step"],
            "presentations": accounting["consumed"],
            "unique_questions": accounting["unique_questions"],
            "repeated_questions": accounting["repeated_questions"],
            "unique_media_assets": accounting["unique_media_assets"],
            "unique_question_fraction_of_train": accounting["unique_questions"] / 100580,
            "selected_macro_accuracy": long_budget_fit["selected_metrics"]["macro"]["accuracy"],
            "selected_macro_nll": long_budget_fit["selected_metrics"]["macro"]["nll"],
            "selected_minimum_modality_accuracy": long_budget_fit["selected_metrics"][
                "minimum_modality_accuracy"],
            "total_parameters": long_budget_fit["total_parameters"]},
        "development_validation_was_exposed": True,
        "quality_result_is_not_blind_evidence": True,
    }


def validate_existing_native_data_interventions(positive_support_fit, full_extent_fit,
                                                positive_support_report, full_extent_report):
    """Reconcile recorded data interventions with their immutable run receipts."""
    for receipt, status, best_step in (
        (positive_support_fit, "PASS_NATIVE_SUPPORT_TRAIN", 4096),
        (full_extent_fit, "PASS_NATIVE_FULL_EXTENT_TRAIN", 12288),
    ):
        if (receipt.get("status") != status or receipt.get("phase") != "train"
                or receipt.get("step") != 32768 or receipt.get("best_step") != best_step
                or receipt.get("validation_count") != 24346
                or receipt.get("encoder_updates") != 0
                or receipt.get("sealed_audit_loaded") is not False
                or receipt.get("cloud_cost") != 0
                or receipt.get("initialization") != "original native seed17 readout"):
            raise ValueError("completed native data intervention receipt is missing or changed")
    for report, status in (
        (positive_support_report, "PASS_SUPPORT_EXECUTION_AND_REPLAY_AUDIT"),
        (full_extent_report, "PASS_FULL_EXTENT_EXECUTION_AND_REPLAY_AUDIT"),
    ):
        if (report.get("status") != status or report.get("goal_complete") is not False
                or report.get("product_promoted") is not False
                or report.get("blind_evaluation") is not False):
            raise ValueError("native data intervention report is missing or misclassified")

    support_accounting = positive_support_fit.get("actual_accounting", {})
    support_comparison = positive_support_report["comparisons"]["selected"]
    if (support_accounting.get("consumed") != 262144
            or support_accounting.get("unique_questions") != 6656
            or support_accounting.get("repeated_questions") != 255488
            or sum(event["replaced_unique"] for event in
                   positive_support_report["support_events"].values()) != 292
            or support_comparison.get("control_step") != 8192
            or support_comparison.get("candidate_step") != positive_support_fit["best_step"]
            or support_comparison["candidate"]["macro"] !=
            positive_support_fit["selected_metrics"]["macro"]):
        raise ValueError("positive-support data intervention accounting is inconsistent")

    full_comparison = full_extent_report["comparisons"]["selected"]
    if (full_extent_fit.get("actual_accounting", {}).get("consumed") != 262144
            or full_comparison.get("control_step") != 8192
            or full_comparison.get("candidate_step") != full_extent_fit["best_step"]
            or full_comparison["candidate"]["macro"] !=
            full_extent_fit["selected_metrics"]["macro"]
            or full_extent_report["retention"]["retain_for_research"] is not False):
        raise ValueError("full-field-of-view intervention accounting is inconsistent")

    return {
        "positive_support": {
            "updates": positive_support_fit["step"],
            "best_step": positive_support_fit["best_step"],
            "consumed_examples": support_accounting["consumed"],
            "unique_questions": support_accounting["unique_questions"],
            "unique_positive_question_replacements": 292,
            "macro_accuracy": positive_support_fit["selected_metrics"]["macro"]["accuracy"],
            "macro_nll": positive_support_fit["selected_metrics"]["macro"]["nll"],
            "control_macro_accuracy": support_comparison["control"]["macro"]["accuracy"],
            "control_macro_nll": support_comparison["control"]["macro"]["nll"],
            "research_retained": positive_support_report["research_retention"][
                "retain_for_further_research"],
            "exposed_validation": True,
        },
        "full_field_of_view": {
            "updates": full_extent_fit["step"],
            "best_step": full_extent_fit["best_step"],
            "macro_accuracy": full_extent_fit["selected_metrics"]["macro"]["accuracy"],
            "macro_nll": full_extent_fit["selected_metrics"]["macro"]["nll"],
            "audio_accuracy_delta": full_extent_report["retention"][
                "modality_accuracy_deltas"]["audio"],
            "visual_accuracy_improves": full_extent_report["retention"]["checks"][
                "mean_visual_accuracy_improves"],
            "research_retained": full_extent_report["retention"]["retain_for_research"],
            "exposed_validation": True,
        },
    }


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
    path_a_dirs = {
        "corpus": "native-common-corpus-02",
        "query_cache": "native-common-queries-cache-01",
        "query_replay": "native-common-queries-replay-01",
        "attention_fit": "native-common-baseline-fit-01",
        "lstm_fit": "native-common-lstm-fit-01",
        "long_budget_fit": "native-long-budget-fit-01",
        "positive_support_fit": "native-support-fit-01",
        "full_extent_fit": "native-full-extent-fit-01",
    }
    path_a_receipts = {}
    for name, directory in path_a_dirs.items():
        receipt_path = ROOT / directory / "result.json"
        receipt = json.loads(pin(receipt_path).read_text(encoding="utf-8"))
        if pins[str(receipt_path)] != EXPECTED_NATIVE_PATH_A_RECEIPTS[name]:
            raise ValueError("existing native Path A receipt hash mismatch: " + name)
        path_a_receipts[name] = receipt
        if name in ("corpus", "query_cache", "query_replay"):
            for relative_path, expected in receipt["artifacts"].items():
                artifact = ROOT / directory / relative_path
                if sha(pin(artifact)) != expected:
                    raise ValueError("native Path A immutable artifact hash mismatch")
    common_config_path = REPO / "configs/pretrained_reuse/native_common_corpus_v1.json"
    common_config = read(common_config_path)
    if (sha(common_config_path) != path_a_receipts["corpus"]["config_sha256"]
            or common_config["input_pins"].get(str(audio_cache_path))
            != pins[str(audio_cache_path)]):
        raise ValueError("existing common corpus config/audio feature binding changed")
    path_a_summary = validate_existing_native_path_a(
        path_a_receipts["corpus"], path_a_receipts["query_cache"],
        path_a_receipts["query_replay"], path_a_receipts["attention_fit"],
        path_a_receipts["lstm_fit"], path_a_receipts["long_budget_fit"])
    support_report_path = REPO / "docs/pretrained_reuse/R2_NATIVE_SUPPORT_RESULTS_20261016.json"
    full_extent_report_path = REPO / (
        "docs/pretrained_reuse/R2_NATIVE_FULL_EXTENT_RESULTS_20261016.json")
    support_report = read(support_report_path)
    full_extent_report = read(full_extent_report_path)
    if (sha(support_report_path) != EXPECTED_NATIVE_DATA_REPORTS["positive_support"]
            or sha(full_extent_report_path) != EXPECTED_NATIVE_DATA_REPORTS["full_extent"]):
        raise ValueError("historical native data intervention report changed")
    for path in (support_report_path, full_extent_report_path):
        pins[str(path)] = sha(path)
    path_a_summary["data_interventions"] = validate_existing_native_data_interventions(
        path_a_receipts["positive_support_fit"], path_a_receipts["full_extent_fit"],
        support_report, full_extent_report)
    historical_pipeline_audit_path = ROOT / "native-pipeline-audit-02/result.json"
    historical_pipeline_audit = json.loads(pin(historical_pipeline_audit_path).read_text(
        encoding="utf-8"))
    if (pins[str(historical_pipeline_audit_path)] !=
            "616a13abcf9cd0541b1323cd611e17750e0a11b961f85898ac874a21cd3defc2"
            or historical_pipeline_audit.get("status") !=
            "PASS_AUDIT_EXECUTION_WITH_DATA_LIMITATIONS"
            or historical_pipeline_audit.get("optimizer_updates") != 0
            or historical_pipeline_audit.get("gpu_used")
            or historical_pipeline_audit.get("calibration_payloads_loaded")
            or historical_pipeline_audit.get("sealed_audit_loaded")
            or historical_pipeline_audit.get("changed_inputs")):
        raise ValueError("previous full native training pipeline audit is missing or changed")
    path_a_summary["full_pipeline_audit"] = {
        "status": historical_pipeline_audit["status"],
        "result_sha256": pins[str(historical_pipeline_audit_path)],
        "optimizer_updates": historical_pipeline_audit["optimizer_updates"],
        "gpu_used": historical_pipeline_audit["gpu_used"],
        "sealed_audit_loaded": historical_pipeline_audit["sealed_audit_loaded"],
    }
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
        existing_path_a=path_a_summary,
        remaining_admission_gates=[
            "a fresh source-held-out task where audio and video are paired on the same decision",
            "independent validation groups and verified positive support for every selected label",
            "increase unique source/question coverage before any additional repeated-corpus fit",
            "resolve encoder-pretraining overlap and retain an untouched final audit"],
        readiness_note=("Text-query binding, frozen common-corpus policy, and attention/LSTM "
                        "Path A fits are already present and verified; this audit does not "
                        "authorize another fit on exposed development data."),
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
                                           "speech_native_max_abs", "existing_path_a"]}),
          flush=True)


if __name__ == "__main__":
    main()
