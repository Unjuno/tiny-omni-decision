"""Create a blinded, video-group-disjoint validation label-inspection sample."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.audit_perception_mcqa_data_quality import normalized_text
from scripts.extract_perception_mcqa_text_features import sha256_file

SAMPLE_PER_REASONING_TYPE = 10
SAMPLE_SEED = 17_017
FRAME_WIDTH = 144
BACKGROUND = (248, 248, 248)


def select_blinded_rows(
    rows: list[dict[str, Any]],
    *,
    media_by_video: dict[str, dict[str, Any]],
    per_reasoning_type: int = SAMPLE_PER_REASONING_TYPE,
    seed: int = SAMPLE_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if per_reasoning_type < 1:
        raise ValueError("per_reasoning_type must be positive")
    rng = np.random.default_rng(seed)
    types = sorted({str(row["reasoning_type"]) for row in rows})
    selected_video_ids: set[str] = set()
    blinded: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    for reasoning_type in types:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if str(row["reasoning_type"]) == reasoning_type:
                groups.setdefault(str(row["video_id"]), []).append(row)
        candidates = sorted(set(groups) - selected_video_ids)
        if len(candidates) < per_reasoning_type:
            raise ValueError(
                f"{reasoning_type} has only {len(candidates)} unselected video groups; "
                f"need {per_reasoning_type}"
            )
        chosen_videos = rng.permutation(candidates)[:per_reasoning_type].tolist()
        for video_id in chosen_videos:
            row = groups[video_id][int(rng.integers(0, len(groups[video_id])))]
            if video_id not in media_by_video:
                raise ValueError(f"selected validation video has no media record: {video_id}")
            options = [str(option) for option in row["options"]]
            target = row.get("target")
            if len(options) != 3 or not isinstance(target, int) or target not in (0, 1, 2):
                raise ValueError(f"invalid three-choice label: {row.get('sample_id')}")
            permutation = rng.permutation(3).tolist()
            sample_id = str(row["sample_id"])
            media = media_by_video[video_id]
            blinded.append(
                {
                    "sample_id": sample_id,
                    "video_id": video_id,
                    "reasoning_type": reasoning_type,
                    "audit_strata": ["reasoning_type_stratified_random"],
                    "question": str(row["question"]),
                    "options_shuffled": [options[index] for index in permutation],
                    "media_path": str(media["media_path"]),
                    "media_sha256": str(media["media_sha256"]),
                }
            )
            key.append(
                {
                    "sample_id": sample_id,
                    "source_target": target,
                    "blinded_target": permutation.index(target),
                }
            )
            selected_video_ids.add(video_id)

    blinded_by_id = {str(row["sample_id"]): row for row in blinded}
    for row in sorted(rows, key=lambda item: str(item["sample_id"])):
        options = [normalized_text(str(option)) for option in row["options"]]
        if len(set(options)) == len(options):
            continue
        sample_id = str(row["sample_id"])
        existing = blinded_by_id.get(sample_id)
        if existing is not None:
            existing["audit_strata"].append("duplicate_normalized_option")
            continue
        video_id = str(row["video_id"])
        if video_id not in media_by_video:
            raise ValueError(f"duplicate-option validation video has no media record: {video_id}")
        choices = [str(option) for option in row["options"]]
        target = row.get("target")
        if len(choices) != 3 or not isinstance(target, int) or target not in (0, 1, 2):
            raise ValueError(f"invalid three-choice label: {sample_id}")
        permutation = rng.permutation(3).tolist()
        media = media_by_video[video_id]
        blinded_row = {
            "sample_id": sample_id,
            "video_id": video_id,
            "reasoning_type": str(row["reasoning_type"]),
            "audit_strata": ["duplicate_normalized_option"],
            "question": str(row["question"]),
            "options_shuffled": [choices[index] for index in permutation],
            "media_path": str(media["media_path"]),
            "media_sha256": str(media["media_sha256"]),
        }
        blinded.append(blinded_row)
        blinded_by_id[sample_id] = blinded_row
        key.append(
            {
                "sample_id": sample_id,
                "source_target": target,
                "blinded_target": permutation.index(target),
            }
        )
    return blinded, key


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        proposed = f"{current} {word}".strip()
        if current and draw.textbbox((0, 0), proposed, font=font)[2] > max_width:
            lines.append(current)
            current = word
        else:
            current = proposed
    if current:
        lines.append(current)
    return lines


def render_blinded_sheet(
    sample: dict[str, Any], *, media_root: Path, output_path: Path
) -> dict[str, Any]:
    from scripts.extract_frozen_videoprism_features import _decode_video

    media_path = Path(sample["media_path"]).resolve(strict=True)
    if not media_path.is_relative_to(media_root.resolve(strict=True)):
        raise ValueError("sample media path points outside the acquired media root")
    if sha256_file(media_path) != sample["media_sha256"]:
        raise ValueError(f"media hash changed for {sample['video_id']}")
    frames = _decode_video(media_path)
    if len(frames) != 8:
        raise ValueError(f"expected 8 decoded frames for {sample['video_id']}")
    rgb_frames = []
    for frame in frames:
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB")
        height = max(1, round(image.height * FRAME_WIDTH / image.width))
        rgb_frames.append(image.resize((FRAME_WIDTH, height)))
    frame_height = max(image.height for image in rgb_frames)
    width = FRAME_WIDTH * 8
    font = ImageFont.load_default()
    probe = Image.new("RGB", (width, 64), BACKGROUND)
    probe_draw = ImageDraw.Draw(probe)
    text_lines = [f"{sample['sample_id']} | {sample['reasoning_type']}"]
    text_lines += _wrap(probe_draw, sample["question"], font, width - 12)
    for index, option in enumerate(sample["options_shuffled"]):
        prefix = f"{chr(65 + index)}) "
        text_lines += _wrap(probe_draw, prefix + option, font, width - 12)
    text_height = sum(probe_draw.textbbox((0, 0), line, font=font)[3] + 3 for line in text_lines)
    height = frame_height + text_height + 18
    sheet = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for index, image in enumerate(rgb_frames):
        sheet.paste(image, (index * FRAME_WIDTH, 0))
    cursor_y = frame_height + 6
    for line in text_lines:
        draw.text((6, cursor_y), line, fill=(10, 10, 10), font=font)
        cursor_y += draw.textbbox((0, 0), line, font=font)[3] + 3
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="PNG", optimize=True)
    return {
        "sample_id": sample["sample_id"],
        "video_id": sample["video_id"],
        "reasoning_type": sample["reasoning_type"],
        "sheet_path": str(output_path.resolve()),
        "sheet_sha256": sha256_file(output_path),
    }


def build_audit(
    *,
    corpus_root: Path,
    video_manifest_path: Path,
    media_root: Path,
    output: Path,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"fresh audit output required: {output}")
    corpus_manifest = json.loads((corpus_root / "manifest.json").read_text(encoding="utf-8"))
    validation_path = corpus_root / "validation.jsonl"
    if sha256_file(validation_path) != corpus_manifest["records"]["validation"]["sha256"]:
        raise ValueError("frozen validation corpus hash mismatch")
    rows = [json.loads(line) for line in validation_path.read_text(encoding="utf-8").splitlines()]
    video_manifest = json.loads(video_manifest_path.read_text(encoding="utf-8"))
    records = video_manifest.get("records", [])
    media_by_video = {
        str(record["video_id"]): record for record in records if record.get("split") == "validation"
    }
    if len(media_by_video) != sum(record.get("split") == "validation" for record in records):
        raise ValueError("duplicate validation media identity in video manifest")
    blinded, answer_key = select_blinded_rows(rows, media_by_video=media_by_video)
    output.mkdir(parents=True)
    review_dir = output / "blinded_review"
    sheets = []
    for sample in blinded:
        file_id = hashlib.sha256(sample["sample_id"].encode("utf-8")).hexdigest()[:16]
        path = review_dir / f"{file_id}.png"
        sheets.append(render_blinded_sheet(sample, media_root=media_root, output_path=path))
    review_path = output / "blinded-review.jsonl"
    review_path.write_text(
        "".join(
            json.dumps({**row, "sheet": sheet}, sort_keys=True) + "\n"
            for row, sheet in zip(blinded, sheets, strict=True)
        ),
        encoding="utf-8",
    )
    key_path = output / "answer-key.jsonl"
    key_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in answer_key), encoding="utf-8"
    )
    outcomes_path = output / "review-outcomes-template.jsonl"
    outcomes_path.write_text(
        "".join(
            json.dumps(
                {
                    "sample_id": row["sample_id"],
                    "reviewed_choice": None,
                    "grounding": "unreviewed",
                    "notes": "",
                    "audit_strata": row["audit_strata"],
                },
                sort_keys=True,
            )
            + "\n"
            for row in blinded
        ),
        encoding="utf-8",
    )
    result = {
        "status": "PASS_BLINDED_VIDEO_LABEL_SAMPLE_CREATED",
        "seed": SAMPLE_SEED,
        "per_reasoning_type": SAMPLE_PER_REASONING_TYPE,
        "validation_sha256": corpus_manifest["records"]["validation"]["sha256"],
        "video_manifest_sha256": sha256_file(video_manifest_path),
        "sample_count": len(blinded),
        "unique_video_groups": len({row["video_id"] for row in blinded}),
        "reasoning_type_stratified_random_count": sum(
            "reasoning_type_stratified_random" in row["audit_strata"] for row in blinded
        ),
        "duplicate_normalized_option_case_count": sum(
            "duplicate_normalized_option" in row["audit_strata"] for row in blinded
        ),
        "answer_key_separate_file": key_path.name,
        "answer_key_sha256": sha256_file(key_path),
        "blinded_review_file": review_path.name,
        "blinded_review_sha256": sha256_file(review_path),
        "review_outcomes_template": outcomes_path.name,
        "review_outcomes_template_sha256": sha256_file(outcomes_path),
        "media_modified": False,
        "corpus_modified": False,
    }
    (output / "audit-manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--video-manifest", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build_audit(
                corpus_root=args.corpus_root,
                video_manifest_path=args.video_manifest,
                media_root=args.media_root,
                output=args.output,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
