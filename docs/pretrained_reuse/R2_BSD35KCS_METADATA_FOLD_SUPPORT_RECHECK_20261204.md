# BSD35k-CS metadata-only fold-support recheck — 2026-12-04

## Result

The pinned BSD35k-CS and BSD10k metadata archives were re-audited without opening audio or evaluation payloads. On the 28,590-row proposed train augmentation, the seed-17, uploader-grouped five-fold diagnostic assigns every one of the 23 classes to every fold; each fold contains 443–444 unique uploaders. The fixed train candidate after BSD10k development identity exclusion has zero sound-ID overlap and zero uploader overlap with the BSD10k development split.

This coverage result hides severe class scarcity: the smallest candidate classes have only 33 `is-w` rows, 38 `is-k`, 41 `sp-c`, and 57 `sp-p`. These counts do not demonstrate adequate per-class quality or 95% accuracy; they flag data coverage as a likely constraint to investigate. The metadata also contains `title`, `tags`, and `description`, while confidence labels are unavailable. Those fields must be excluded or explicitly justified for any content-based decision task to avoid shortcut leakage.

The fold audit operates on the **full selected metadata candidate before payload-duration exclusions**. It is not the final downloadable corpus split receipt. The active acquisition has not completed, and exact-media hashes, WAV integrity, duration attrition, publisher-label correctness, and independent human label review remain open. No fit or evaluation admission follows from this audit.

## Reproduction and provenance

- Repository branch: `codex/r2-bsd35kcs-admission-gate-20261204`
- Repository source commit: `7ab70f65ef60f86405cff416e8f7292819830ebd`
- Command: `python -B scripts/pretrained_reuse/audit_bsd35kcs_metadata.py <pinned-bsd35kcs-metadata.zip> <pinned-bsd10k-metadata.zip> --output <new-json>`
- Auditor output: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-metadata-fold-support-20261204-attempt01.json`
- Output SHA-256: `D99E3B2B2917D93C5E62066F5491B6FA218B8FF70540EECA5265FB58F9C6AFD7`
- BSD35k-CS metadata ZIP SHA-256: `b595129c00e65f098bee06aaf442ed454cb30430fadd28461bcdd6628b235a51`
- BSD10k reference metadata ZIP SHA-256: `c090b97e5cdac221f867d5a970b0a8326833e57cfe586c5886494170b25413f1`
- Media/audio accessed: no. Evaluation labels accessed: no. GPU/model used: no.
- `tests/test_audit_bsd35kcs_metadata.py`: 8 passed (temporary test files on D: because C: had zero free bytes).

The exact machine-readable result is preserved in [`bsd35kcs-metadata-fold-support-20261204-attempt01.json`](../../manifests/pretrained_reuse/bsd35kcs-metadata-fold-support-20261204-attempt01.json).

## Training-input integration check

At follow-up source commit `9ff60e68f9599590c4fd674a27018fdf22ea2f2d`, a repository search for `bsd35k`, `media-manifest.jsonl`, and `metadata_shortcut_fields` found no matches under `src/` or `configs/`. The matching scripts under `scripts/pretrained_reuse/` are acquisition, metadata/content audit, validation, and blinded-review utilities; there is no current BSD35k-CS fitting consumer in the checked training code. Therefore the metadata shortcut fields are not presently wired into a model input path, but neither is this audio corpus integrated into Path A training. Any future integration must explicitly use audio-derived inputs and the reviewed task labels, not publisher title/tags/description as convenient substitutes.
