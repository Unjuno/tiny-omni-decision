# BSD35k-CS audio signal-quality audit — 2026-12-03

## Scope and result

Ran the existing label-blind technical audio audit on the pinned attempt-07
manifest prefix. It SHA-256-verified and decoded all **15,455** listed WAV
files, without changing them. It measured duration, normalized RMS, exact-zero
sample fraction, and near-full-scale sample fraction. No audio was played;
publisher labels, model outputs, public-test labels, and sealed evaluation
data were not read. No row was dropped or relabeled.

| Signal measure | p05 | Median | p95 | Maximum |
|---|---:|---:|---:|---:|
| Duration (seconds) | 0.535 | 13.495 | 30.000 | 30.000 |
| Normalized RMS | 0.00131 | 0.04745 | 0.24481 | 0.99618 |
| Exact-zero sample fraction | 0.00011 | 0.00397 | 0.20432 | 1.00000 |
| Near-full-scale sample fraction | 0.00000 | 0.00000 | 0.000064 | 0.98683 |

Twenty-four files (0.155% of the prefix) have over 10% of samples within
eight integer steps of full scale. The zero-fraction tail includes fully zero
audio, and the RMS distribution has a very quiet lower tail. These are
technical-quality flags, not automatic exclusions or evidence that the
publisher's semantic class is wrong. They should be included as context in
the independent audio-only review; preserve difficult and poor-quality
examples unless a future, predeclared policy says otherwise.

The input includes all 23 retained classes, 1,181 uploader groups, and 15,455
verified files. Per-class prefix row counts range from 16 to 2,792 (median
595), so this remains an acquisition-order prefix rather than a representative
frozen corpus. The encoded WAV manifest has six duplicate excess rows; the
separate exact decoded-PCM audit identifies seven duplicate groups because
one pair has different container bytes but identical decoded samples. Two
duplicate groups cross class labels. Duplicate adjudication is still needed.

## Label gate and interpretation

The two independent review sheets still contain 453 blank decisions each.
The two duplicate-adjudication sheets still contain eight blank decisions
each. Their SHA-256 hashes are unchanged from the earlier status receipt. No
inter-rater agreement or source-label validity can therefore be calculated.
BSD35k-CS remains **not admitted for fitting**. The measured signal tail makes
human review more important; it does not justify removing rows or training
around the unresolved labels.

Even if the source later passes its audio label and group gates, this is a
narrow 23-class environmental-audio task. It does not resolve the image, video,
text, or joint-multimodal quality gates and is not evidence for general Omni
accuracy.

## Reproduction and preservation

- Source commit: `2def3ff0d1b2fe4cc0b6601fd9072625a35ad680`.
- Audit source: `scripts/pretrained_reuse/audit_bsd35kcs_audio_content.py`,
  SHA-256 `f969206606e78949a15d31593fc58e6e232ac879c9a4a692f814be0e9b`.
- Command: `python -B scripts/pretrained_reuse/audit_bsd35kcs_audio_content.py
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-07
  --output
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-content-20261203-attempt-02\result.json`.
- Started 2026-12-03 18:54:31 JST; completed 19:23:05 JST. One local
  CPU process used about 1,435 CPU-seconds, 76.6 MiB peak working set; GPU use
  was zero. No cloud or paid compute.
- Input manifest SHA-256:
  `d84a26161ab82ffbb6241d8c243cfccbffb23df3fd602596280343c233464b4f`.
- External result SHA-256:
  `80b6940b28596c05334d6fa2a0fd153736a722cbdb7ff1e7cfd7b6fa5120da3e`.
  The file contains per-example technical outliers and remains outside Git.
- Blind review response sheets were only counted and hashed; none were edited.
- Machine-readable aggregate receipt:
  [`bsd35kcs-audio-signal-quality-20261203.json`](../../manifests/pretrained_reuse/bsd35kcs-audio-signal-quality-20261203.json).

No audio file, dataset manifest, reviewer response, checkpoint, or training
run was changed. The acquisition run's own status remains separate from this
completed read-only signal audit.
