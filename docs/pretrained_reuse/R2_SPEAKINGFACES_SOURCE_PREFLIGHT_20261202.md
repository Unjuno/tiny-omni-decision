# SpeakingFaces source preflight — 2026-12-02

## Decision

`CANDIDATE_NOT_ADMITTED_SIZE_SPLIT_AND_TASK_PENDING`. SpeakingFaces is a
promising synchronized audio/video/thermal source for studying speech-command
decisions, but current public evidence does not justify acquiring its large
archives or using it as a quality benchmark. This was a source and metadata
audit only: no media archive, audio/video/thermal payload, test labels, model,
GPU, or sealed audit was accessed.

The publisher declares CC BY 4.0 and says participants consented to public
sharing under an institutional ethics review. Treat these as publisher
statements; they do not independently establish every underlying media right.
The official download page describes 142 participants, while its linked paper
describes 142 subjects and more than 13,000 synchronized examples. The public
Hugging Face mirror is not gated, but its repository card has no machine-readable
license declaration. Publisher, paper, and mirror size claims differ materially
(7.5 TB, about 3.8 TB, and 2.15 TB respectively); reconcile these before any
acquisition.

This source is closer to multimodal fusion than generic action corpora, but the
available evidence does not show that a command decision requires both audio
and video. Speech recognition or command classification can be solved from
audio alone. Camera/operator text could leak prompts, and thermal imagery may
duplicate visible speech cues. The exact Decision task, option set, and
group-disjoint protocol therefore remain undefined.

## Pinned public evidence

- Publisher download page: [ISSAI SpeakingFaces download](https://issai.nu.edu.kz/download-speaking-faces/)
- Publisher overview: [Speaking Faces](https://issai.nu.edu.kz/speaking-faces/)
- Paper: [Sensors 2021, 21(10), 3465](https://www.mdpi.com/1424-8220/21/10/3465), also indexed at [PubMed](https://pubmed.ncbi.nlm.nih.gov/34065700/).
- Public mirror: [ISSAI/Speaking_Faces](https://huggingface.co/datasets/issai/Speaking_Faces), revision `a0721edd353d5fe630c80a573cfbf23ea001c33d`; API reported public and ungated.
- Mirror README at that revision: 1,590 bytes, SHA-256 `524384c65c1532a4452c79ccd09608148e0b2b566e51006e6b64d59d52be4214`.
- Metadata-code repository: [IS2AI/SpeakingFaces](https://github.com/IS2AI/SpeakingFaces), inspected tree `a71a259eac392d4f9e3e039b43593577e6d0ffd7`.
- Publisher's license statement: CC BY 4.0. The mirror API did not expose a license field, so this is not independently machine-verified against all assets or third-party rights.

The paper describes synchronized audio, RGB, and thermal recordings, command
utterances, and multiple camera positions. The publisher page describes 142
participants and command metadata. These properties make the source a useful
lead for a narrow command-selection task, not evidence of general-purpose
world reasoning.

## Split and label integrity findings

The pinned GitHub metadata tree contains alignment metadata and subject data,
but no separate, auditable command-label CSV matching the publisher page's
description of 284 per-subject command CSVs. The inspected session-2 `train.csv`
contains 200 subject/trial rows and Python alignment commands rather than
transcribed answer labels (211,010 bytes; SHA-256
`2200d863cb2e182e6635300a54250f63b9a6fda263b6dc7e4a6732a308d08d4e`). The
inspected `valid.csv` has 41 rows where the apparent subject/trial convention
suggests 40, and its header has an extra empty column (46,777 bytes; SHA-256
`277a5f1516bfa68da688e7d727a8d68ca18667f3b1f12f5af085ae6836353199`). Both are
alignment scripts, not answer labels. This discrepancy must be resolved against
the actual archive metadata before constructing examples.

Using the paper's stated subject split convention (train 1–100, validation
101–120, test 121–142), the public listing contains only 98 of the expected 100
train audio/video archives (subject IDs 16 and 28 are absent) and 20 validation
archives. The listed train+validation audio/video archive pointers total
769,859,582,519 bytes (about 716.99 GiB). Local free capacity at audit time was
about 214.50 GiB on D: and 0.23 GiB on C:, so even the full train+validation
audio/video subset cannot be staged locally. Listing and size metadata only
were used; no test archive was opened or downloaded.

The mirror listing reports 140 audio/video archives and 142 image-only
archives, plus metadata and a translation archive. These counts also differ
from the publisher's participant and archive descriptions. The dataset viewer
does not parse the large archive layout, so row-level validation is unavailable
without archive access.

## Gates before any future use

1. Reconcile publisher, paper, and mirror versions, license metadata, archive
   counts, and total-size discrepancies; verify rights and consent scope for
   each modality and split.
2. Obtain a feasible, explicitly permitted subset plan. Do not silently omit
   subjects 16/28 or alter the published split to fit storage.
3. Resolve the command-label and alignment-file discrepancies from authorized
   train/validation materials. Keep all subject/session recordings together;
   do not inspect or tune against test content.
4. Define an option-based task with programmatically verifiable answers and
   evaluate metadata-only, audio-only, RGB-only, thermal-only, and joint
   controls. Require evidence that both inputs are needed; otherwise this is
   not an R2-M fusion task.
5. Audit visible prompt text and other shortcut channels before model
   evaluation. Predefine group splits, metrics, and any development holdout.

## Access and compute record

The public publisher pages, public Hugging Face repository metadata/file
listing, pinned README, and pinned GitHub alignment metadata were inspected.
No audio/video/thermal archive, test archive, sealed audit, or model checkpoint
was accessed. No training or evaluation ran; no GPU or paid compute was used.
No legacy artifact, dataset, run, PR, or worktree was modified.

Machine-readable receipt: [speakingfaces-source-preflight-20261202.json](../../manifests/pretrained_reuse/speakingfaces-source-preflight-20261202.json).
