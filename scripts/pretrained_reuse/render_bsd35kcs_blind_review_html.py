"""Render local, sequential audio-only pages for a pinned BSD35K-CS review pack.

This tool validates only the blinded public package. It never accepts or reads
the restricted label key and does not modify the frozen package or responses.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import wave
from pathlib import Path
from typing import Any

if __package__:
    from .score_bsd35kcs_blind_label_review import (
        EXPECTED_REVIEW_INSTRUCTIONS_SHA256,
        EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256,
        REQUIRED_RESPONSE_FIELDS,
        SAMPLE_ID_ORDER_SHA256,
    )
else:
    from score_bsd35kcs_blind_label_review import (
        EXPECTED_REVIEW_INSTRUCTIONS_SHA256,
        EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256,
        REQUIRED_RESPONSE_FIELDS,
        SAMPLE_ID_ORDER_SHA256,
    )

AMBIGUOUS = "AMBIGUOUS_OR_OTHER"
REVIEWER_FIELDS = (
    "blind_id",
    "audio_file",
    "judgment",
    "confidence_1_to_5",
    "ambiguous_reason",
    "notes",
)
BLIND_ID_RE = re.compile(r"clip-[0-9a-f]{16}\Z")
EXPECTED_SANITIZED_REVIEW_PACKAGE_MANIFEST_SHA256 = (
    "d9f83e9d463641f8627863c172fab9fc3c950e4088bc791528c11622b92e36fd"
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_blind_wav_chunks(path: Path) -> None:
    """Reject RIFF metadata chunks that may reveal source labels or identity."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError(f"invalid RIFF/WAVE header: {path.name}")
        declared_size = int.from_bytes(header[4:8], "little") + 8
        if declared_size != size:
            raise ValueError(f"RIFF size mismatch: {path.name}")
        position = 12
        chunks: list[bytes] = []
        while position < size:
            chunk_header = stream.read(8)
            if len(chunk_header) != 8:
                raise ValueError(f"truncated RIFF chunk header: {path.name}")
            tag = chunk_header[:4]
            chunk_size = int.from_bytes(chunk_header[4:], "little")
            if tag not in {b"fmt ", b"data"}:
                raise ValueError(f"WAV contains a metadata-capable RIFF chunk: {path.name}")
            chunks.append(tag)
            position += 8 + chunk_size + (chunk_size % 2)
            if position > size:
                raise ValueError(f"truncated RIFF chunk payload: {path.name}")
            stream.seek(position)
        if chunks.count(b"fmt ") != 1 or chunks.count(b"data") != 1:
            raise ValueError(f"WAV must contain exactly fmt and data chunks: {path.name}")


def _script_json(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _valid_labels(instructions: str) -> list[str]:
    marker = "Valid judgments:"
    if instructions.count(marker) != 1:
        raise ValueError("review instructions have no unique taxonomy label list")
    label_line = instructions.split(marker, 1)[1].strip().splitlines()[0]
    labels = [label.strip() for label in label_line.split(",")]
    if len(labels) != 24 or labels[-1] != AMBIGUOUS or len(set(labels)) != len(labels):
        raise ValueError("review instructions do not contain the pinned 23-class taxonomy")
    if any(not re.fullmatch(r"(?:m|is|sp|fx|ss)-[a-z]+", label) for label in labels[:-1]):
        raise ValueError("review instructions contain an invalid taxonomy code")
    return labels


def validate_public_package(package_dir: Path) -> dict[str, Any]:
    """Verify pinned public metadata, blank review sheets, WAVs, and group hashes."""
    package_dir = package_dir.resolve()
    manifest_path = package_dir / "package-manifest.json"
    instructions_path = package_dir / "instructions.txt"
    manifest_bytes = manifest_path.read_bytes()
    instructions_bytes = instructions_path.read_bytes()
    manifest_hash = _sha256_bytes(manifest_bytes)
    instructions_hash = _sha256_bytes(instructions_bytes)
    if manifest_hash not in {
        EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256,
        EXPECTED_SANITIZED_REVIEW_PACKAGE_MANIFEST_SHA256,
    }:
        raise ValueError("review package manifest differs from pinned public packages")
    if instructions_hash != EXPECTED_REVIEW_INSTRUCTIONS_SHA256:
        raise ValueError("review instructions differ from the pinned scorer package")

    manifest = json.loads(manifest_bytes)
    if manifest_hash == EXPECTED_SANITIZED_REVIEW_PACKAGE_MANIFEST_SHA256:
        if manifest.get("audio_metadata_policy") != (
            "RIFF fmt and data chunks only; all other chunks removed"
        ):
            raise ValueError("sanitized review package does not declare its WAV policy")
    elif manifest.get("audio_metadata_policy") is not None:
        raise ValueError("original review package unexpectedly declares sanitized audio")
    if manifest.get("status") != "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED":
        raise ValueError("review package status is not the frozen unreviewed state")
    if manifest.get("reviewed_examples_reserved_from_fitting") is not True:
        raise ValueError("review sample is not marked reserved from fitting")
    if manifest.get("sealed_evaluation_accessed") is not False:
        raise ValueError("review package reports sealed evaluation access")
    if manifest.get("source_labels_or_ids_included") is not False:
        raise ValueError("review package is not marked source-label-blinded")
    if manifest.get("sample_id_order_sha256") != SAMPLE_ID_ORDER_SHA256:
        raise ValueError("review package does not bind the frozen 457-ID sample")
    if (
        manifest.get("sample_count") != 457
        or manifest.get("reviewable_count") != 453
        or manifest.get("duration_excluded_count") != 4
    ):
        raise ValueError("review package counts differ from the frozen sample receipt")

    labels = _valid_labels(instructions_bytes.decode("utf-8"))
    expected_by_reviewer: dict[str, list[dict[str, str]]] = {}
    reviewer_hashes = manifest.get("reviewer_order_sha256", {})
    if set(reviewer_hashes) != {"1", "2"}:
        raise ValueError("review package is missing pinned reviewer order hashes")
    expected_ids: set[str] | None = None
    for reviewer in (1, 2):
        sheet_path = package_dir / f"reviewer-{reviewer}.csv"
        with sheet_path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or set(reader.fieldnames) != REQUIRED_RESPONSE_FIELDS:
                raise ValueError(f"reviewer {reviewer} sheet has an unexpected schema")
            rows = list(reader)
        order: list[str] = []
        reviewed_rows: list[dict[str, str]] = []
        for row in rows:
            blind_id = str(row.get("blind_id", "")).strip()
            audio_file = str(row.get("audio_file", "")).strip()
            if not BLIND_ID_RE.fullmatch(blind_id):
                raise ValueError("review sheet contains a malformed opaque ID")
            if audio_file != f"audio/{blind_id}.wav":
                raise ValueError("review sheet audio path does not match its opaque ID")
            if any(str(row.get(field, "")).strip() for field in REVIEWER_FIELDS[2:]):
                raise ValueError("review responses are no longer blank; refusing to rerender")
            order.append(blind_id)
            reviewed_rows.append({"blind_id": blind_id, "audio_file": audio_file})
        if len(order) != 453 or len(set(order)) != 453:
            raise ValueError(f"reviewer {reviewer} order is incomplete or duplicated")
        if _sha256_bytes("\n".join(order).encode("utf-8")) != reviewer_hashes[str(reviewer)]:
            raise ValueError(f"reviewer {reviewer} order differs from the frozen package")
        if expected_ids is None:
            expected_ids = set(order)
        elif set(order) != expected_ids:
            raise ValueError("reviewer sheets contain different blind-ID sets")
        expected_by_reviewer[str(reviewer)] = reviewed_rows

    audio_dir = package_dir / "audio"
    audio_paths = sorted(audio_dir.glob("*.wav"))
    if len(audio_paths) != 453:
        raise ValueError("review package must contain exactly 453 WAV clips")
    expected_names = {f"{blind_id}.wav" for blind_id in expected_ids or set()}
    if {path.name for path in audio_paths} != expected_names:
        raise ValueError("audio directory differs from the frozen reviewer sheets")
    audio_hashes = []
    total_audio_bytes = 0
    for path in audio_paths:
        _validate_blind_wav_chunks(path)
        audio_hashes.append(_sha256_file(path))
        total_audio_bytes += path.stat().st_size
        try:
            with wave.open(str(path), "rb") as source:
                frame_count = source.getnframes()
                frame_size = source.getnchannels() * source.getsampwidth()
                decoded_bytes = len(source.readframes(frame_count))
                if frame_count <= 0 or decoded_bytes != frame_count * frame_size:
                    raise ValueError(f"truncated or invalid WAV audio: {path.name}")
        except (wave.Error, EOFError) as exc:
            raise ValueError(f"WAV integrity check failed: {path.name}") from exc
    actual_audio_set = _sha256_bytes("\n".join(sorted(audio_hashes)).encode("utf-8"))
    if actual_audio_set != manifest.get("audio_sha256_set"):
        raise ValueError("review audio hashes differ from the pinned public manifest")

    expected_files = {
        "package-manifest.json",
        "instructions.txt",
        "reviewer-1.csv",
        "reviewer-2.csv",
        "audio",
    }
    if {path.name for path in package_dir.iterdir()} != expected_files:
        raise ValueError("review package contains unexpected or missing root files")
    if {path.name for path in audio_dir.iterdir()} != expected_names:
        raise ValueError("audio directory contains unexpected or missing files")

    return {
        "status": "PASS",
        "package_manifest_sha256": manifest_hash,
        "instructions_sha256": instructions_hash,
        "audio_sha256_set": actual_audio_set,
        "reviewer_order_sha256": reviewer_hashes,
        "reviewable_count": 453,
        "duration_excluded_count": 4,
        "audio_file_count": len(audio_paths),
        "audio_bytes": total_audio_bytes,
        "labels": labels,
        "instructions": instructions_bytes.decode("utf-8"),
        "reviewer_rows": expected_by_reviewer,
    }


def _review_html(
    *,
    reviewer: int,
    package_manifest_sha256: str,
    labels: list[str],
    instructions: str,
    records: list[dict[str, str]],
) -> str:
    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="referrer" content="no-referrer">
  <meta name="robots" content="noindex,nofollow">
  <title>BSD35K-CS Blind Audio Review — Reviewer {reviewer}</title>
  <style>
    :root {{ color-scheme: light; font: 16px/1.55 system-ui, sans-serif; }}
    body {{ max-width: 760px; margin: 0 auto; padding: 1rem; color: #17202a; }}
    header, main {{ border: 1px solid #ccd4dc; border-radius: .7rem;
      padding: 1rem; margin: 1rem 0; }}
    audio {{ display: block; width: 100%; margin: 1rem 0; }}
    label {{ display: grid; gap: .25rem; margin: .65rem 0; }}
    select, textarea, button {{ font: inherit; padding: .45rem; }}
    textarea {{ min-height: 3rem; }}
    button {{ cursor: pointer; margin: .4rem .4rem .4rem 0; }}
    .muted {{ color: #536273; }}
    .error {{ color: #9b1c1c; font-weight: 700; }}
    #taxonomy {{ white-space: pre-wrap; max-height: 28rem; overflow: auto; }}
    [hidden] {{ display: none !important; }}
  </style>
</head>
<body>
<header>
  <h1>BSD35K-CS blinded audio review</h1>
  <p>Reviewer {reviewer} — audio only. Do not consult the other reviewer
  or look up clip origins.</p>
  <p>Review all clips in the displayed order. Choose one taxonomy code, or
  <code>AMBIGUOUS_OR_OTHER</code> when unclear or outside the taxonomy. Explain
  every ambiguous response. Confidence is 1 (low) through 5 (high). This sample
  is reserved from model fitting.</p>
  <details><summary>Show taxonomy and examples</summary><pre id="taxonomy"></pre></details>
  <p id="progress" aria-live="polite"></p>
  <p id="storage-warning" class="muted" hidden>Browser autosave is unavailable.
  Keep this page open and download the CSV before closing.</p>
  <p id="error" class="error" role="alert"></p>
  <button id="previous" type="button">Previous</button>
  <button id="next" type="button">Save and continue</button>
  <button id="export" type="button" hidden>Download completed CSV</button>
  <button id="reset" type="button">Reset this reviewer draft</button>
</header>
<main>
  <h2 id="clip-id"></h2>
  <audio id="audio" controls preload="none"></audio>
  <label>Taxonomy judgment
    <select id="judgment" required></select>
  </label>
  <label>Confidence (1–5)
    <select id="confidence" required></select>
  </label>
  <label id="ambiguous-wrap" hidden>
    Why is this ambiguous or outside the listed classes? (required for ambiguous)
    <textarea id="ambiguous-reason"></textarea>
  </label>
  <label>Other notes (optional)
    <textarea id="notes"></textarea>
  </label>
</main>
<script>
"use strict";
const reviewer = {reviewer};
const packageHash = "{package_manifest_sha256}";
const labels = {_script_json(labels)};
const instructions = {_script_json(instructions)};
const records = {_script_json(records)};
const storageKey = `bsd35kcs-blind-review-${{reviewer}}-${{packageHash}}`;
function freshState() {{
  return {{index: 0, answers: Object.fromEntries(records.map(r => [r.blind_id, {{}}]))}};
}}
let state;
try {{ state = JSON.parse(localStorage.getItem(storageKey) || "null") || freshState(); }}
catch (_) {{ state = freshState(); }}
if (
  !Number.isInteger(state.index) || state.index < 0 || state.index >= records.length ||
  !state.answers || records.some(r => !state.answers[r.blind_id])
) state = freshState();

const audio = document.getElementById("audio");
const judgment = document.getElementById("judgment");
const confidence = document.getElementById("confidence");
const ambiguousWrap = document.getElementById("ambiguous-wrap");
const ambiguousReason = document.getElementById("ambiguous-reason");
const notes = document.getElementById("notes");
const error = document.getElementById("error");
function save() {{
  try {{ localStorage.setItem(storageKey, JSON.stringify(state)); }}
  catch (_) {{ document.getElementById("storage-warning").hidden = false; }}
}}
function option(select, value, label) {{
  const item = document.createElement("option");
  item.value = value; item.textContent = label; select.append(item);
}}
option(judgment, "", "Choose a label");
for (const label of labels) option(judgment, label, label);
option(confidence, "", "Choose confidence");
for (const value of ["1", "2", "3", "4", "5"]) option(confidence, value, value);
document.getElementById("taxonomy").textContent = instructions;

function collect() {{
  const record = records[state.index];
  state.answers[record.blind_id] = {{
    judgment: judgment.value,
    confidence_1_to_5: confidence.value,
    ambiguous_reason: ambiguousReason.value,
    notes: notes.value
  }};
  save();
}}
function render() {{
  const record = records[state.index];
  const answer = state.answers[record.blind_id] || {{}};
  document.getElementById("clip-id").textContent = record.blind_id;
  document.getElementById("progress").textContent =
    `Clip ${{state.index + 1}} of ${{records.length}}`;
  audio.pause(); audio.src = record.audio_src; audio.load();
  judgment.value = answer.judgment || "";
  confidence.value = answer.confidence_1_to_5 || "";
  ambiguousReason.value = answer.ambiguous_reason || "";
  notes.value = answer.notes || "";
  ambiguousWrap.hidden = judgment.value !== "AMBIGUOUS_OR_OTHER";
  document.getElementById("previous").disabled = state.index === 0;
  document.getElementById("next").hidden = state.index === records.length - 1;
  document.getElementById("export").hidden = state.index !== records.length - 1;
  error.textContent = "";
}}
judgment.addEventListener("change", () => {{
  ambiguousWrap.hidden = judgment.value !== "AMBIGUOUS_OR_OTHER";
  collect();
}});
for (const field of [confidence, ambiguousReason, notes]) {{
  field.addEventListener("change", collect);
  field.addEventListener("input", collect);
}}
function validateCurrent() {{
  collect();
  const answer = state.answers[records[state.index].blind_id];
  if (!labels.includes(answer.judgment)) {{
    error.textContent = "Choose a valid taxonomy judgment.";
    return false;
  }}
  if (!/^[1-5]$/.test(answer.confidence_1_to_5)) {{
    error.textContent = "Choose confidence from 1 to 5.";
    return false;
  }}
  if (answer.judgment === "AMBIGUOUS_OR_OTHER" && !answer.ambiguous_reason.trim()) {{
    error.textContent = "Explain each ambiguous-or-other judgment."; return false;
  }}
  return true;
}}
document.getElementById("next").addEventListener("click", () => {{
  if (!validateCurrent()) return;
  state.index += 1; save(); render(); window.scrollTo(0, 0);
}});
document.getElementById("previous").addEventListener("click", () => {{
  collect(); state.index = Math.max(0, state.index - 1); save(); render(); window.scrollTo(0, 0);
}});
document.getElementById("export").addEventListener("click", () => {{
  if (!validateCurrent()) return;
  const missing = records.findIndex(r => {{
    const a = state.answers[r.blind_id] || {{}};
    return !labels.includes(a.judgment) || !/^[1-5]$/.test(a.confidence_1_to_5) ||
      (a.judgment === "AMBIGUOUS_OR_OTHER" && !a.ambiguous_reason.trim());
  }});
  if (missing >= 0) {{
    state.index = missing; save(); render();
    error.textContent = "Complete every clip before downloading.";
    return;
  }}
  const fields = [
    "blind_id", "audio_file", "judgment", "confidence_1_to_5",
    "ambiguous_reason", "notes"
  ];
  const quote = value => `"${{String(value ?? "").replaceAll('"', '""')}}"`;
  const rows = [fields, ...records.map(r => {{
    const answer = state.answers[r.blind_id];
    return [r.blind_id, r.audio_file, answer.judgment, answer.confidence_1_to_5,
      answer.ambiguous_reason, answer.notes];
  }})];
  const csv = "\\ufeff" + rows.map(row => row.map(quote).join(",")).join("\\r\\n");
  const url = URL.createObjectURL(new Blob([csv], {{type: "text/csv;charset=utf-8"}}));
  const link = document.createElement("a");
  link.href = url; link.download = `reviewer-${{reviewer}}-completed.csv`;
  link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}});
document.getElementById("reset").addEventListener("click", () => {{
  if (!confirm("Clear only this reviewer draft and restart?")) return;
  try {{ localStorage.removeItem(storageKey); }}
  catch (_) {{ document.getElementById("storage-warning").hidden = false; }}
  state = freshState(); render(); window.scrollTo(0, 0);
}});
render();
</script>
</body>
</html>
'''


def render_review_pages(package_dir: Path, output_dir: Path) -> dict[str, Any]:
    package_dir = package_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing existing output directory: {output_dir}")
    if output_dir.is_relative_to(package_dir) or package_dir.is_relative_to(output_dir):
        raise ValueError("rendered pages and frozen public package must be separate sibling trees")
    verified = validate_public_package(package_dir)

    pages = []
    for reviewer in (1, 2):
        records = []
        for row in verified["reviewer_rows"][str(reviewer)]:
            media = (package_dir / row["audio_file"]).resolve()
            if not media.is_relative_to(package_dir) or not media.is_file():
                raise ValueError("review audio path escapes the frozen package")
            records.append(
                {
                    "blind_id": row["blind_id"],
                    "audio_file": row["audio_file"],
                    "audio_src": Path(os.path.relpath(media, output_dir)).as_posix(),
                }
            )
        page = _review_html(
            reviewer=reviewer,
            package_manifest_sha256=verified["package_manifest_sha256"],
            labels=verified["labels"],
            instructions=verified["instructions"],
            records=records,
        )
        pages.append((f"reviewer-{reviewer}.html", page))

    output_dir.mkdir(parents=True)
    page_records = []
    try:
        for filename, content in pages:
            path = output_dir / filename
            path.write_text(content, encoding="utf-8", newline="\n")
            page_records.append(
                {
                    "path": filename,
                    "sha256": _sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )
    except Exception:
        raise
    receipt = {
        "status": "PASS",
        "review_status": "PREPARED_NOT_REVIEWED",
        "fit_admission_status": "NOT_ADMITTED",
        "package_directory": str(package_dir),
        "output_directory": str(output_dir),
        "package_manifest_sha256": verified["package_manifest_sha256"],
        "instructions_sha256": verified["instructions_sha256"],
        "audio_sha256_set": verified["audio_sha256_set"],
        "reviewable_count": verified["reviewable_count"],
        "duration_excluded_count": verified["duration_excluded_count"],
        "audio_file_count": verified["audio_file_count"],
        "audio_bytes": verified["audio_bytes"],
        "reviewer_order_sha256": verified["reviewer_order_sha256"],
        "review_pages": page_records,
        "restricted_key_accessed": False,
        "source_labels_or_ids_included": False,
        "sealed_evaluation_accessed": False,
        "external_requests": 0,
        "original_package_modified": False,
    }
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt = render_review_pages(args.package_dir, args.output_dir)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
