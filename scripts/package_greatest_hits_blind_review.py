"""Package fixed Greatest Hits TRAIN events for independent label-observability review.

Only the previously frozen 21-event TRAIN source-review cohort is accepted.
The public reviewer packages contain opaque media IDs and no released answers,
source filenames, dates, event rows, or row-to-source mapping.  A separate
restricted directory holds that mapping and the source labels.
"""

# noqa is restricted to long HTML/CSS/JS template literals below.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import secrets
import struct
import zipfile
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

MATERIAL_OPTIONS = (
    "carpet", "ceramic", "cloth", "dirt", "drywall", "glass", "grass",
    "gravel", "leaf", "metal", "paper", "plastic", "plastic-bag", "rock",
    "tile", "water", "wood",
)
ACTION_OPTIONS = ("hit", "scratch")
REACTION_OPTIONS = ("deform", "rigid-motion", "scatter", "splash", "static")
FIELDS = (("material", MATERIAL_OPTIONS), ("action", ACTION_OPTIONS),
          ("reaction", REACTION_OPTIONS))
MODALITIES = ("audio", "video", "audio_video")
REVIEWERS = ("reviewer-a", "reviewer-b")
SAMPLE_RATE = 96_000
SAMPLE_COUNT = 48_000
EXPECTED_SOURCE_COMMIT = "2fdba7adba6777d08137102a72abc8a76b35578d"
EXPECTED_SOURCE_RESULT_SHA256 = "7f68821211c364cb84eaa24d82e41ca3a5a25d9cafb6a30e9e365dcbdfcee2be"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def public_and_restricted_rows(
    source_rows: list[dict[str, Any]], *, id_factory=secrets.token_hex,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Create response rows with no answer data and a separate source-key table."""
    public: dict[str, list[dict[str, Any]]] = {}
    restricted: list[dict[str, Any]] = []
    for reviewer_index, reviewer in enumerate(REVIEWERS):
        entries = [
            (sample_index, modality)
            for sample_index in range(len(source_rows))
            for modality in MODALITIES
        ]
        random.Random(17_031 + reviewer_index).shuffle(entries)
        form_rows = []
        for sample_index, modality in entries:
            token = id_factory(8)
            suffix = "wav" if modality == "audio" else "mkv"
            filename = f"media/{modality}/{token}.{suffix}"
            source = source_rows[sample_index]
            form_rows.append({
                "review_id": token,
                "modality": modality,
                "media_file": filename,
            })
            restricted.append({
                "reviewer": reviewer,
                "review_id": token,
                "source_index": sample_index,
                "source_parent": source["parent"],
                "event_row": source["event_row"],
                "released_labels": dict(zip((field for field, _ in FIELDS),
                                             source["released_labels"], strict=True)),
                "modality": modality,
            })
        public[reviewer] = form_rows
    return public, restricted


def validate_source(source_root: Path, source_manifest: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    result_path = source_root / "result.json"
    plan_path = source_root / "plan.json"
    if sha256_file(result_path) != EXPECTED_SOURCE_RESULT_SHA256:
        raise ValueError("source extraction receipt hash differs from the fixed TRAIN review")
    if sha256_file(plan_path) != source_manifest["plan_sha256"]:
        raise ValueError("fixed source plan hash mismatch")
    result = read_json(result_path)
    plan = read_json(plan_path)
    if result.get("status") != "PASS_FIXED_TRAIN_SOURCE_EXTRACTION":
        raise ValueError("fixed source extraction did not pass")
    if result.get("source_commit") != EXPECTED_SOURCE_COMMIT:
        raise ValueError("unexpected fixed source code revision")
    if len(plan) != 21 or len(result.get("rows", [])) != 21:
        raise ValueError("exactly 21 frozen source-review TRAIN events are required")
    if source_manifest.get("sampled_events") != 21 or source_manifest.get("sampled_parents") != 21:
        raise ValueError("tracked source manifest does not describe the fixed cohort")
    expected_artifacts = source_manifest.get("output_sha256", {})
    if not isinstance(expected_artifacts, dict):
        raise ValueError("tracked source manifest lacks the artifact hash map")

    source_rows = []
    for index, (planned, recorded) in enumerate(zip(plan, result["rows"], strict=True)):
        source_manifest_row = source_manifest["rows"][index]
        if (planned["parent"] != recorded["parent"]
                or planned["parent"] != source_manifest_row["parent"]
                or planned["event_row"] != recorded["event_row"]
                or planned["event_row"] != source_manifest_row["event_row"]
                or planned["fields"] != source_manifest_row["released_labels"]):
            raise ValueError("plan, extraction receipt and tracked source manifest disagree")
        if len(planned["fields"]) != 3 or any(
                planned["fields"][i] not in values for i, (_, values) in enumerate(FIELDS)):
            raise ValueError("source event has a missing or out-of-taxonomy target")
        prefix = f"{index:02d}-{planned['parent']}"
        arrays = {}
        for kind in ("pcm96.npy", "rgb.npy", "pts.npy"):
            filename = f"{prefix}-{kind}"
            path = source_root / filename
            expected_hash = expected_artifacts.get(filename)
            if not expected_hash or sha256_file(path) != expected_hash:
                raise ValueError(f"source array hash mismatch: {filename}")
            arrays[kind] = path
        source_rows.append({
            "parent": planned["parent"],
            "event_row": planned["event_row"],
            "onset_seconds": planned["seconds"],
            "released_labels": planned["fields"],
            "arrays": arrays,
        })
    return result, source_rows


def _read_array(path: Path):
    import numpy as np

    return np.load(path, allow_pickle=False)


def _write_float32_wav(path: Path, pcm) -> None:
    """Write mono IEEE-float32 WAV without an undeclared SciPy dependency."""
    import numpy as np

    samples = np.asarray(pcm)
    if samples.dtype != np.float32 or samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("WAV input must be finite mono float32")
    payload = samples.astype("<f4", copy=False).tobytes()
    sample_count = len(samples)
    sample_rate = SAMPLE_RATE
    block_align = 4
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(payload), b"WAVE", b"fmt ", 16,
        3, 1, sample_rate, sample_rate * block_align, block_align, 32,
        b"data", len(payload),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + payload)
    if path.stat().st_size != len(header) + sample_count * block_align:
        raise ValueError("WAV byte count does not match its sample count")


def _verify_float32_wav(path: Path, expected) -> None:
    import numpy as np

    raw = path.read_bytes()
    if len(raw) < 44:
        raise ValueError("WAV file is shorter than its header")
    header = struct.unpack("<4sI4s4sIHHIIHH4sI", raw[:44])
    riff, riff_size, wave, fmt, fmt_size, encoding, channels, rate, byte_rate, block_align, bits, data, data_size = header
    if (riff, wave, fmt, fmt_size, encoding, channels, rate, byte_rate,
            block_align, bits, data) != (
            b"RIFF", b"WAVE", b"fmt ", 16, 3, 1, SAMPLE_RATE,
            SAMPLE_RATE * 4, 4, 32, b"data"):
        raise ValueError("WAV header is not mono IEEE-float32 at the expected rate")
    if riff_size != len(raw) - 8 or data_size != len(raw) - 44 or data_size % 4:
        raise ValueError("WAV RIFF/data lengths are inconsistent")
    decoded = np.frombuffer(raw, dtype="<f4", offset=44)
    np.testing.assert_array_equal(decoded, expected)


def _write_video(path: Path, rgb, pts, start_seconds: float, *, include_audio: bool, pcm=None) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", format="matroska") as output:
        video = output.add_stream("ffv1", rate=30)
        video.width = int(rgb.shape[2])
        video.height = int(rgb.shape[1])
        video.pix_fmt = "bgr0"
        video.time_base = Fraction(1, 90_000)
        video.codec_context.time_base = Fraction(1, 90_000)
        audio = None
        if include_audio:
            audio = output.add_stream("pcm_f32le")
            audio.sample_rate = SAMPLE_RATE
            audio.layout = "mono"
            audio.time_base = Fraction(1, SAMPLE_RATE)
        packets = []
        for image, absolute_pts in zip(rgb, pts, strict=True):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = round((float(absolute_pts) - start_seconds) * 90_000)
            frame.time_base = Fraction(1, 90_000)
            packets.extend(video.encode(frame))
        packets.extend(video.encode())
        if include_audio and audio is not None:
            for offset in range(0, len(pcm), 4_096):
                chunk = pcm[offset:offset + 4_096]
                frame = av.AudioFrame.from_ndarray(chunk[None, :], format="flt", layout="mono")
                frame.sample_rate = SAMPLE_RATE
                frame.pts = offset
                frame.time_base = Fraction(1, SAMPLE_RATE)
                packets.extend(audio.encode(frame))
            packets.extend(audio.encode())
        packets.sort(key=lambda packet: float(packet.dts * packet.time_base))
        for packet in packets:
            output.mux(packet)
    _verify_video(path, rgb, pts, start_seconds,
                  include_audio=include_audio, pcm=pcm if include_audio else None)


def _verify_video(path: Path, rgb, pts, start_seconds: float, *, include_audio: bool, pcm=None) -> None:
    import av
    import numpy as np

    with av.open(str(path), mode="r") as container:
        if len(container.streams.video) != 1:
            raise ValueError("review clip must contain exactly one video stream")
        if include_audio != (len(container.streams.audio) == 1):
            raise ValueError("review clip audio stream does not match its modality")
        container.streams.video[0].codec_context.thread_count = 1
        video_frames = list(container.decode(video=0))
        decoded_rgb = np.stack([frame.to_ndarray(format="rgb24") for frame in video_frames])
        np.testing.assert_array_equal(decoded_rgb, rgb)
        expected_pts = [round((float(value) - start_seconds) * 90_000) / 90_000
                        for value in pts]
        actual_pts = [float(frame.pts * frame.time_base) for frame in video_frames]
        if len(actual_pts) != len(expected_pts):
            raise ValueError("review video frame count changed")
        if include_audio:
            # With audio starting at clip time zero, Matroska preserves the
            # original video/audio offset. A video-only file may be rebased to
            # its first frame by the muxer, so only its internal intervals apply.
            compared_actual = actual_pts
            compared_expected = expected_pts
        else:
            compared_actual = [value - actual_pts[0] for value in actual_pts]
            compared_expected = [value - expected_pts[0] for value in expected_pts]
        if any(abs(actual - expected) > 0.002 for actual, expected in zip(
                compared_actual, compared_expected, strict=True)):
            raise ValueError("review video PTS spacing/sync changed by more than 2 ms")
        if include_audio:
            audio_stream = container.streams.audio[0]
            audio_stream.codec_context.thread_count = 1
            container.seek(0, stream=audio_stream, backward=True, any_frame=True)
            chunks = [frame.to_ndarray().reshape(-1) for frame in container.decode(audio=0)]
            decoded_pcm = np.concatenate(chunks).astype(np.float32, copy=False)
            np.testing.assert_array_equal(decoded_pcm, pcm)


def _render_html(rows: list[dict[str, Any]], reviewer: str) -> str:
    import json

    public_rows = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    option_map = json.dumps({field: options for field, options in FIELDS})
    observability_options = json.dumps(
        ("clear", "ambiguous", "not_observable", "out_of_scope", "uncertain"))
    return f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Greatest Hits blinded label-observability review</title>
<style>body{{font:16px system-ui;max-width:1050px;margin:2rem auto;padding:0 1rem;background:#f4f5f7;color:#182230}}article{{background:white;border:1px solid #ccd2da;border-radius:10px;margin:1rem 0;padding:1rem}}video{{max-width:100%;max-height:540px}}label{{display:inline-grid;gap:.25rem;margin:.5rem 1rem .5rem 0}}select,textarea,button{{font:inherit;padding:.35rem}}textarea{{display:block;width:min(100%,700px);height:3rem}}code{{font-size:.9em}}.mode{{font-weight:700}}</style>
<h1>Blinded label-observability review</h1>
<p>Reviewer: {html.escape(reviewer)}. Review every clip independently. Do not search for source filenames, dates, prior annotations, or earlier review notes. Do not discuss judgments with the other reviewer until both forms have been submitted.</p>
<p>The sample is a fixed, small TRAIN-only source review. It is not representative of the full label distribution and cannot estimate corpus accuracy. Judge evidence available in the shown modality only; do not infer a missing signal.</p>
<p>For each field, select the best-supported class or <code>cannot_assign</code>, then rate evidence as clear, ambiguous, not observable, out of scope, or uncertain. Confidence is 1 (low) through 4 (high). Use notes for the cues and uncertainties. Leave the original label unknown.</p>
<p>Source: Greatest Hits (Owens et al.), author release page and CC BY 4.0: <a href="https://andrewowens.com/vis/">https://andrewowens.com/vis/</a>. Retain attribution and follow the linked license.</p>
<button id="download">Download completed answers JSON</button>
<main id="items"></main>
<script>
const ITEMS={public_rows};
const FIELDS={json.dumps([field for field, _ in FIELDS])};
const OPTIONS={option_map};
const OBSERVABILITY={observability_options};
const main=document.getElementById('items');
for (let i=0;i<ITEMS.length;i++) {{
 const item=ITEMS[i], card=document.createElement('article');
 const title=document.createElement('h2'); title.textContent=`Item ${{i+1}} of ${{ITEMS.length}} · ${{item.modality.replace('_',' + ')}}`;
 card.append(title);
 const media=document.createElement(item.modality==='audio'?'audio':'video');
 media.controls=true; media.preload='none'; media.src=item.media_file; card.append(media);
 const code=document.createElement('code'); code.textContent='Review ID: '+item.review_id; card.append(code);
 for (const field of FIELDS) {{
   const row=document.createElement('div');
   for (const [name,key] of [['class','field'],['evidence','observability'],['confidence','confidence']]) {{
     const select=document.createElement('select'); select.dataset[key]=field;
     const prompt=document.createElement('option'); prompt.value=''; prompt.textContent='Choose '+name; select.append(prompt);
     const values=key==='field'?[...OPTIONS[field],'cannot_assign']:
       key==='observability'?OBSERVABILITY:[1,2,3,4];
     for (const value of values) {{
       const option=document.createElement('option'); option.value=String(value);
       option.textContent=String(value).replaceAll('_',' '); select.append(option);
     }}
     const label=document.createElement('label'); label.textContent=field+' '+name+' '; label.append(select); row.append(label);
   }}
   card.append(row);
 }}
 const notes=document.createElement('textarea'); notes.dataset.notes=''; notes.placeholder='Evidence, ambiguity, or timing notes (optional)'; card.append(notes);
 card.dataset.reviewId=item.review_id; card.dataset.modality=item.modality; main.append(card);
}}
document.getElementById('download').onclick=()=>{{
 const answers=[...main.children].map(card=>{{
   const row={{review_id:card.dataset.reviewId,modality:card.dataset.modality,fields:{{}},notes:card.querySelector('[data-notes]').value}};
   for (const field of FIELDS) {{
     row.fields[field]={{label:card.querySelector(`[data-field="${{field}}"]`).value,
       observability:card.querySelector(`[data-observability="${{field}}"]`).value,
       confidence:card.querySelector(`[data-confidence="${{field}}"]`).value}};
   }}
   return row;
 }});
 const blob=new Blob([JSON.stringify({{reviewer:{json.dumps(reviewer)},answers}},null,2)],{{type:'application/json'}});
 const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='{html.escape(reviewer)}-answers.json'; a.click(); URL.revokeObjectURL(a.href);
}};
</script></html>
'''


def build_package(source_root: Path, source_manifest_path: Path, output: Path, restricted_output: Path) -> dict[str, Any]:
    import numpy as np

    if output.exists() or restricted_output.exists():
        raise FileExistsError("both output directories must be new")
    output_resolved = output.resolve()
    restricted_resolved = restricted_output.resolve()
    source_resolved = source_root.resolve()
    if (output_resolved == restricted_resolved
            or output_resolved in restricted_resolved.parents
            or restricted_resolved in output_resolved.parents):
        raise ValueError("restricted key must be outside the public package directory")
    if (source_resolved in output_resolved.parents
            or output_resolved in source_resolved.parents
            or source_resolved in restricted_resolved.parents
            or restricted_resolved in source_resolved.parents):
        raise ValueError("outputs must be isolated from the immutable source directory")
    source_manifest = read_json(source_manifest_path)
    extraction_result, source_rows = validate_source(source_root, source_manifest)
    public_rows, restricted_rows = public_and_restricted_rows(source_rows)
    output.mkdir(parents=True, exist_ok=False)
    restricted_output.mkdir(parents=True, exist_ok=False)
    file_hashes: dict[str, str] = {}

    for reviewer, rows in public_rows.items():
        reviewer_root = output / reviewer
        reviewer_root.mkdir()
        for row in rows:
            source = source_rows[row["source_index"]] if "source_index" in row else None
            if source is None:
                key = next(x for x in restricted_rows
                           if x["reviewer"] == reviewer and x["review_id"] == row["review_id"])
                source = source_rows[key["source_index"]]
            pcm = _read_array(source["arrays"]["pcm96.npy"])
            rgb = _read_array(source["arrays"]["rgb.npy"])
            pts = _read_array(source["arrays"]["pts.npy"])
            if (pcm.shape != (SAMPLE_COUNT,) or pcm.dtype != np.float32
                    or not np.isfinite(pcm).all() or rgb.ndim != 4
                    or rgb.shape[1:] != (256, 456, 3) or rgb.dtype != np.uint8
                    or not 8 <= len(rgb) <= 16 or pts.shape != (len(rgb),)
                    or not np.isfinite(pts).all() or not (np.diff(pts) > 0).all()):
                raise ValueError("unexpected source waveform/frame schema")
            media_relative = Path(row["media_file"])
            media_path = reviewer_root / media_relative
            if row["modality"] == "audio":
                _write_float32_wav(media_path, pcm)
                _verify_float32_wav(media_path, pcm)
            else:
                onset_start = source["onset_seconds"] - 0.25
                _write_video(media_path, rgb, pts, onset_start,
                             include_audio=row["modality"] == "audio_video",
                             pcm=pcm if row["modality"] == "audio_video" else None)
            file_hashes[f"{reviewer}/{media_relative.as_posix()}"] = sha256_file(media_path)
        html_path = reviewer_root / "review.html"
        html_path.write_text(_render_html(rows, reviewer), encoding="utf-8")
        with zipfile.ZipFile(output / f"{reviewer}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for item in sorted(reviewer_root.rglob("*")):
                if item.is_file():
                    archive.write(item, item.relative_to(reviewer_root).as_posix())

    key = {
        "schema_version": 1,
        "experiment": "greatest-hits-label-observability-20261203",
        "restricted": True,
        "source_result_sha256": sha256_file(source_root / "result.json"),
        "source_plan_sha256": sha256_file(source_root / "plan.json"),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "rows": restricted_rows,
        "media_sha256": file_hashes,
        "labels_visible_in_public_package": False,
    }
    key_path = restricted_output / "answer-key.json"
    key_path.write_text(json.dumps(key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    key_hash = sha256_file(key_path)

    public_manifest = {
        "schema_version": 1,
        "experiment": "greatest-hits-label-observability-20261203",
        "status": "BLINDED_REVIEW_PACKAGE_READY",
        "source_cohort": "fixed 21-event TRAIN-only source-review cohort",
        "source_result_sha256": sha256_file(source_root / "result.json"),
        "source_plan_sha256": sha256_file(source_root / "plan.json"),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "reviewers": list(REVIEWERS),
        "events": len(source_rows),
        "conditions_per_event": list(MODALITIES),
        "review_rows_per_reviewer": len(source_rows) * len(MODALITIES),
        "media_sha256": file_hashes,
        "models_loaded": 0,
        "gpu_used": False,
        "optimizer_updates": 0,
        "validation_or_test_opened": False,
        "sealed_audit_opened": False,
        "source_labels_in_public_artifacts": False,
        "answer_key_sha256_restricted": key_hash,
        "built_utc": datetime.now(UTC).isoformat(),
    }
    (output / "package-manifest.json").write_text(
        json.dumps(public_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        """# Greatest Hits label-observability review

This package contains only 21 previously fixed TRAIN events, each shown as
audio-only, video-only, and synchronized audio+video. It is a convenience
sample selected for date coverage, not a representative sample. Do not calculate
corpus label accuracy or prevalence from it.

Each reviewer receives 63 items in a separate randomized order. Review the
modality shown, classify material/action/reaction, rate observability and
confidence, and keep judgments independent. Do not look up source IDs, dates,
released labels, earlier notes, validation or test material. Return the downloaded
`reviewer-*-answers.json` without editing item IDs.

`review.html` is an offline form. Open it in a modern browser with its `media`
folder next to it. It makes no network requests and does not auto-submit. The
button downloads a JSON response file.

The public archive contains no source IDs, dates, event-row numbers, or released
answers. The answer-key JSON is stored separately and must not be sent to reviewers.

The review can diagnose human observability and inter-reviewer agreement on this
small fixed set only. It cannot establish population-level label accuracy, AV
necessity, model quality, synchronization truth, or product quality.

Source: Greatest Hits (Owens et al.), author release page and CC BY 4.0:
https://andrewowens.com/vis/ . Please retain attribution and follow the linked
license.
""",
        encoding="utf-8")
    return {
        "public_manifest": public_manifest,
        "public_manifest_sha256": sha256_file(output / "package-manifest.json"),
        "restricted_answer_key": str(key_path),
        "restricted_answer_key_sha256": key_hash,
        "output": str(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--restricted-output", type=Path, required=True)
    args = parser.parse_args()
    result = build_package(args.source_root, args.source_manifest, args.output,
                           args.restricted_output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
