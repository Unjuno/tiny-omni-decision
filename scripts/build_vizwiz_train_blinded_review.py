"""Build an offline, label-blinded visual-observability review from train only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from scripts.audit_vizwiz_train_annotations import normalize_text

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ANNOTATION_SHA256 = "f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351"
EXPECTED_ARCHIVE_BYTES = 11_298_421_598
EXPECTED_ARCHIVE_ETAG = '"2a1703b5e-59afdc1e58080"'
EXPECTED_ARCHIVE_SHA256 = "f31d712fe0bd6b136b100b7d5677b0006dcda64704f0b5f7af2f5f1373215d74"
CONFIDENCE_VALUES = {"yes", "maybe", "no"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid train JSONL at line {line_number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"train JSONL line {line_number} is not an object")
            rows.append(row)
    if not rows:
        raise ValueError("frozen train split is empty")
    return rows


def _unanswerable_votes(row: dict[str, Any]) -> int:
    answers = row.get("answers")
    if not isinstance(answers, list) or len(answers) != 10:
        raise ValueError("every train row must contain exactly ten crowd answers")
    votes = 0
    for answer in answers:
        if not isinstance(answer, dict):
            raise ValueError("malformed crowd answer")
        text = answer.get("answer")
        if not isinstance(text, str) or answer.get("answer_confidence") not in CONFIDENCE_VALUES:
            raise ValueError("malformed crowd answer fields")
        votes += normalize_text(text) == "unanswerable"
    return votes


def _label_stratum(label: int, votes: int) -> str:
    if votes == 5:
        return f"label_{label}_tie"
    agrees = (label == 0 and votes > 5) or (label == 1 and votes < 5)
    return f"label_{label}_agree" if agrees else f"label_{label}_conflict"


def _select_items(
    rows: list[dict[str, Any]],
    image_id_to_sha256: dict[str, str],
    *,
    seed: int,
    per_stratum: int,
    mixed_question_pairs: int,
) -> list[dict[str, Any]]:
    """Select distinct-image items, reserving question groups for paired contrasts."""
    rng = random.Random(seed)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        label = row.get("answerable")
        question = row.get("question")
        image_id = row.get("image")
        if type(label) is not int or label not in (0, 1):
            raise ValueError("train rows must contain binary answerability labels")
        if not isinstance(question, str) or not normalize_text(question):
            raise ValueError("train rows must contain non-empty questions")
        if not isinstance(image_id, str) or image_id not in image_id_to_sha256:
            raise ValueError("every train image must have a pinned media identity")
        grouped[normalize_text(question)].append(row)

    group_labels = {
        group: {row["answerable"] for row in group_rows} for group, group_rows in grouped.items()
    }
    mixed_groups = [group for group, labels in group_labels.items() if labels == {0, 1}]
    rng.shuffle(mixed_groups)
    selected: list[dict[str, Any]] = []
    selected_groups: set[str] = set()
    selected_image_hashes: set[str] = set()

    for group in mixed_groups:
        paired_count = sum(bool(item.get("contrast_group")) for item in selected)
        if paired_count >= 2 * mixed_question_pairs:
            break
        rows_by_label = {
            label: [row for row in grouped[group] if row["answerable"] == label]
            for label in (0, 1)
        }
        for label in (0, 1):
            rng.shuffle(rows_by_label[label])
        pair: list[dict[str, Any]] = []
        for label in (0, 1):
            candidates = sorted(
                rows_by_label[label],
                key=lambda row: -_unanswerable_votes(row)
                if label == 0
                else _unanswerable_votes(row),
            )
            candidate = next(
                (
                    row
                    for row in candidates
                    if image_id_to_sha256[row["image"]] not in selected_image_hashes
                    and all(
                        image_id_to_sha256[row["image"]] != image_id_to_sha256[other["image"]]
                        for other in pair
                    )
                ),
                None,
            )
            if candidate is None:
                pair = []
                break
            pair.append(candidate)
        if len(pair) != 2:
            continue
        group_token = hashlib.sha256(group.encode("utf-8")).hexdigest()
        for row in pair:
            image_hash = image_id_to_sha256[row["image"]]
            selected_image_hashes.add(image_hash)
            item = dict(row)
            item["contrast_group"] = group_token
            item["stratum"] = f"label_{row['answerable']}_mixed_question_pair"
            selected.append(item)
        selected_groups.add(group)
        if sum(bool(item.get("contrast_group")) for item in selected) == 2 * mixed_question_pairs:
            break
    if len([item for item in selected if item.get("contrast_group")]) != 2 * mixed_question_pairs:
        raise ValueError("insufficient mixed-question groups with distinct media for review")

    strata = (
        "label_0_agree",
        "label_0_tie",
        "label_0_conflict",
        "label_1_agree",
        "label_1_tie",
    )
    for stratum in strata:
        candidates_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for group, group_rows in grouped.items():
            if group in selected_groups or len(group_labels[group]) != 1:
                continue
            for row in group_rows:
                if _label_stratum(row["answerable"], _unanswerable_votes(row)) == stratum:
                    candidates_by_group[group].append(row)
        group_order = list(candidates_by_group)
        rng.shuffle(group_order)
        picked = 0
        for group in group_order:
            rng.shuffle(candidates_by_group[group])
            row = next(
                (
                    candidate
                    for candidate in candidates_by_group[group]
                    if image_id_to_sha256[candidate["image"]] not in selected_image_hashes
                ),
                None,
            )
            if row is None:
                continue
            item = dict(row)
            item["contrast_group"] = None
            item["stratum"] = stratum
            selected.append(item)
            selected_groups.add(group)
            selected_image_hashes.add(image_id_to_sha256[row["image"]])
            picked += 1
            if picked == per_stratum:
                break
        if picked != per_stratum:
            raise ValueError(f"insufficient distinct question groups in stratum {stratum}")

    rng.shuffle(selected)
    used_ids: set[str] = set()
    for index, item in enumerate(selected, start=1):
        token = hashlib.sha256(
            f"{seed}:{index}:{item['image']}:{normalize_text(item['question'])}".encode()
        ).hexdigest()[:12]
        review_id = f"review-{token}"
        if review_id in used_ids:
            raise ValueError("review ID collision")
        used_ids.add(review_id)
        item["review_id"] = review_id
    return selected


def _assert_output_paths(packet_dir: Path, key_dir: Path) -> None:
    packet = packet_dir.resolve()
    key = key_dir.resolve()
    if packet == key or packet in key.parents or key in packet.parents:
        raise ValueError("public packet and private key must use separate directories")
    for path in (packet, key):
        if path == REPOSITORY_ROOT or REPOSITORY_ROOT in path.parents:
            raise ValueError("review artifacts must stay outside the Git repository")
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path}")


def build_review_packet(
    train_jsonl: Path,
    split_manifest_path: Path,
    identity_manifest_path: Path,
    download_receipt_path: Path,
    image_archive_path: Path,
    packet_dir: Path,
    private_key_dir: Path,
    *,
    seed: int = 17,
    per_stratum: int = 8,
    mixed_question_pairs: int = 10,
) -> dict[str, Any]:
    """Build 60 label-blinded train-only review cards and a separate private key."""
    _assert_output_paths(packet_dir, private_key_dir)
    split_sha = sha256_file(split_manifest_path)
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    identity_sha = sha256_file(identity_manifest_path)
    identity_manifest = json.loads(identity_manifest_path.read_text(encoding="utf-8"))
    receipt = json.loads(download_receipt_path.read_text(encoding="utf-8"))
    train_sha = sha256_file(train_jsonl)
    if train_jsonl.name.casefold() != "train.jsonl":
        raise ValueError("input must be the frozen train.jsonl file")
    if train_sha != split_manifest.get("files", {}).get("train.jsonl", {}).get("sha256"):
        raise ValueError("train JSONL does not match the frozen split manifest")
    if split_manifest.get("publisher_validation_or_test_annotations_loaded") is not False:
        raise ValueError("split receipt does not certify validation/test isolation")
    if split_manifest.get("publisher_test_annotations_used") is not False:
        raise ValueError("publisher test annotations must remain unused")
    if split_manifest.get("source_train_json_sha256") != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("split source annotations do not match the pinned train source")
    if identity_manifest.get("annotation_train_json_sha256") != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("image identity map is not for the pinned train annotations")
    if identity_manifest.get("archive_sha256") != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("image identity map is not for the pinned archive")
    if split_manifest.get("image_identity_manifest_sha256") != identity_sha:
        raise ValueError("image identity map SHA-256 does not match the frozen split")
    if receipt.get("sha256") != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("download receipt does not match the pinned archive")
    if (
        receipt.get("bytes") != EXPECTED_ARCHIVE_BYTES
        or receipt.get("etag") != EXPECTED_ARCHIVE_ETAG
    ):
        raise ValueError("download receipt length or ETag does not match the pinned archive")
    if image_archive_path.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        raise ValueError("local archive length does not match the pinned archive")

    rows = _read_jsonl(train_jsonl)
    train_ids = [row.get("image") for row in rows]
    ordered_id_sha = hashlib.sha256("\n".join(train_ids).encode("utf-8")).hexdigest()
    if ordered_id_sha != split_manifest.get("splits", {}).get("train", {}).get(
        "ordered_image_ids_sha256"
    ):
        raise ValueError("train JSONL order does not match the frozen train identity receipt")
    image_id_to_sha256 = identity_manifest.get("image_id_to_sha256")
    if not isinstance(image_id_to_sha256, dict):
        raise ValueError("identity manifest has no annotated-image hash map")
    if not set(train_ids) <= set(image_id_to_sha256):
        raise ValueError("pinned identity map does not cover all train image IDs")
    selected = _select_items(
        rows,
        image_id_to_sha256,
        seed=seed,
        per_stratum=per_stratum,
        mixed_question_pairs=mixed_question_pairs,
    )

    # Materialize only selected annotated train images; never iterate over extra ZIP members.
    packet_dir.mkdir(parents=True)
    private_key_dir.mkdir(parents=True)
    images_dir = packet_dir / "images"
    images_dir.mkdir()
    response_path = packet_dir / "responses.csv"
    public_cards: list[dict[str, str]] = []
    private_cards: list[dict[str, Any]] = []
    with zipfile.ZipFile(image_archive_path) as archive:
        names = set(archive.namelist())
        for item in selected:
            image_name = item["image"]
            member = f"train/{image_name}"
            if member not in names:
                raise ValueError(f"selected annotated image is missing from archive: {image_name}")
            image_bytes = archive.read(member)
            media_sha = hashlib.sha256(image_bytes).hexdigest()
            if media_sha != image_id_to_sha256[image_name]:
                raise ValueError("selected image bytes do not match the pinned identity map")
            with Image.open(io.BytesIO(image_bytes)) as source:
                if source.format != "JPEG":
                    raise ValueError("selected annotated image is not JPEG")
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((768, 768), Image.Resampling.LANCZOS)
                image_path = images_dir / f"{item['review_id']}.jpg"
                image.save(image_path, format="JPEG", quality=86, optimize=True)
            public_cards.append(
                {
                    "review_id": item["review_id"],
                    "image": f"images/{image_path.name}",
                    "question": item["question"],
                    "image_sha256": sha256_file(image_path),
                }
            )
            private_cards.append(
                {
                    "review_id": item["review_id"],
                    "source_image_id": image_name,
                    "source_image_sha256": media_sha,
                    "publisher_answerable_label": item["answerable"],
                    "unanswerable_crowd_votes": _unanswerable_votes(item),
                    "crowd_stratum": item["stratum"],
                    "normalized_question_sha256": hashlib.sha256(
                        normalize_text(item["question"]).encode("utf-8")
                    ).hexdigest(),
                    "contrast_group_sha256": item["contrast_group"],
                }
            )

    with response_path.open("x", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=[
                "review_id",
                "visual_answerability",
                "question_image_relevance",
                "image_quality",
                "confidence_1_to_5",
                "notes_no_personal_details",
            ],
        )
        writer.writeheader()
        for card in public_cards:
            writer.writerow({"review_id": card["review_id"]})

    cards_html = []
    for card in public_cards:
        cards_html.append(
            '<article class="card"><h2>'
            + html.escape(card["review_id"])
            + "</h2><img loading=\"lazy\" src=\""
            + html.escape(card["image"], quote=True)
            + "\" alt=\"Submitted image for review\"><p><b>Question:</b> "
            + html.escape(card["question"])
            + "</p></article>"
        )
    instructions = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Blinded train-only VizWiz review</title>
<style>body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}
.card{border:1px solid #bbb;border-radius:8px;padding:1rem;margin:1rem 0;break-inside:avoid}
.card img{display:block;max-width:min(100%,768px);max-height:768px;object-fit:contain}
.instructions{background:#f3f5f7;padding:1rem;border-radius:8px}</style>
<h1>Blinded VizWiz train review</h1>
<section class="instructions"><p>For every item, judge only what is visible with the question.
Do not look up the publisher label, crowd answers, or private answer key until the
response CSV is complete and frozen. Choose: visual answerability = answerable,
unanswerable, or unclear; question-image relevance = relevant, not relevant, or
unclear; image quality = clear, blurred, occluded, misframed, privacy-redacted,
or other; confidence = 1 (low) to 5 (high). Notes are optional; do not write
personal details visible in an image. Items were sampled from train only and are
stratified, so do not treat this packet as a random prevalence estimate.</p>
<p>Enter responses in <code>responses.csv</code>. The key is stored separately;
freeze the CSV before unblinding.</p></section>
""" + "\n".join(cards_html) + "\n</html>\n"
    html_path = packet_dir / "review.html"
    html_path.write_text(instructions, encoding="utf-8")
    public_manifest = {
        "schema_version": 1,
        "status": "label_blinded_train_only_visual_observability_packet",
        "items": len(public_cards),
        "train_split_sha256": train_sha,
        "split_manifest_sha256": split_sha,
        "image_identity_manifest_sha256": identity_sha,
        "archive_sha256_from_verified_receipt": EXPECTED_ARCHIVE_SHA256,
        "review_html_sha256": sha256_file(html_path),
        "responses_csv_sha256": sha256_file(response_path),
        "item_manifest": [
            {"review_id": card["review_id"], "image_sha256": card["image_sha256"]}
            for card in public_cards
        ],
        "publisher_validation_or_test_annotations_loaded": False,
        "sealed_audit_loaded": False,
        "raw_labels_or_crowd_answers_in_public_packet": False,
    }
    (packet_dir / "packet-manifest.json").write_text(
        json.dumps(public_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    private_key = {
        "schema_version": 1,
        "status": "PRIVATE_DO_NOT_OPEN_UNTIL_RESPONSES_FROZEN",
        "seed": seed,
        "per_stratum": per_stratum,
        "mixed_question_pairs": mixed_question_pairs,
        "train_split_sha256": train_sha,
        "split_manifest_sha256": split_sha,
        "image_identity_manifest_sha256": identity_sha,
        "cards": private_cards,
    }
    (private_key_dir / "answer-key.json").write_text(
        json.dumps(private_key, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return public_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--identity-manifest", type=Path, required=True)
    parser.add_argument("--download-receipt", type=Path, required=True)
    parser.add_argument("--image-archive", type=Path, required=True)
    parser.add_argument("--packet-dir", type=Path, required=True)
    parser.add_argument("--private-key-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build_review_packet(
        args.train_jsonl.resolve(strict=True),
        args.split_manifest.resolve(strict=True),
        args.identity_manifest.resolve(strict=True),
        args.download_receipt.resolve(strict=True),
        args.image_archive.resolve(strict=True),
        args.packet_dir.resolve(),
        args.private_key_dir.resolve(),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
