# SpeakingFaces source and data-quality screen — 2026-12-08

## Decision

`EXPLORATORY_CANDIDATE_NOT_ADMITTED_FOR_QUALITY_FIT`. SpeakingFaces is a
close task-shape match for a shared temporal representation with separate
audio, visible-video, thermal-video, and text-conditioned command outputs.
However, its independent validation cohort is only 20 speakers; its public
descriptions disagree on dataset counts and total bytes; the current public
Hub release has 141 per-subject archives per media family while the paper
describes 142 subjects; and the command text is displayed during the recording
so direct visual leakage has not been ruled out. The current archive is far
larger than local available storage. These issues make it unsuitable for the
project's quality gate without further reconciliation. No payload, labels,
audio, video, or thermal data were downloaded or opened.

## Pinned public metadata

- Publisher project page: <https://issai.nu.edu.kz/speaking-faces/>.
- Paper: <https://doi.org/10.3390/s21103465>.
- Dataset DOI: <https://doi.org/10.48333/smgd-yj77>.
- Public Hugging Face dataset revision observed 2026-12-08:
  `a0721edd353d5fe630c80a573cfbf23ea001c33d`.
- Dataset is stated by the paper and publisher to be CC BY 4.0. The paper says
  participants signed consent after being informed that identifiable images
  would be shared. This supports public release, but CC BY does not itself
  settle every intended privacy/publicity use; avoid biometric identification
  and verify task-specific rights before any model fitting or deployment.
- The paper describes 142 speakers and 13,711 command utterances, split by
  both speaker and command identity: 100 train speakers, 20 validation
  speakers, and 22 test speakers. Test content remains unopened. The same
  paper reports 7.1 TB; the publisher page reports 140 subjects / 14,000
  instances / 7.5 TB; the current Hub card reports 142 subjects / over 13,000
  instances / 3.8 TB and the Hub API reports 2,150,077,434,290 bytes
  (2,002.42 GiB) across 286 non-empty files. These are unresolved release
  discrepancies, not interchangeable estimates.
- At the pinned Hub revision, metadata-only file listing shows 141
  `image_audio` archives and 141 `image_only` archives, plus metadata and a
  separate thermal-to-visible archive. The per-subject correspondence and
  reason for the 141-versus-142 count were not inspected in the payload.
- Local storage at inspection: C: 2.87 GiB free, D: 34.74 GiB free. The
  largest per-subject visible/thermal-only archives in the public file index
  are about 9.6–10.4 GB each; even the 20-speaker validation cohort cannot be
  assembled within the available D: space using whole-subject archives.

## Task and data-quality risks

The paper records subjects reading commands while synchronized audio, visible
video, and thermal video are captured. It reports 1,297 unique train commands
and 250 unique validation commands, with disjoint speaker and command sets.
This offers a possible supplied-option command-recognition task, but command
phrases are shown on two screens during recording and the visual camera is a
768×512 stream. Whether the text is legible in the actual video frames or the
released clean stream is cropped away from those screens is `UNKNOWN`; until
that is tested on authorized TRAIN material, video-only performance could
reflect reading the displayed target rather than speech understanding.

The paper reports that 86% of utterances are free of marked artifacts; its
metadata flags can identify blur, frozen images, background noise, and text
transcription issues. Any future use must freeze an artifact-aware filtering
rule before looking at validation outcomes. The task is controlled English
command reading and does not establish broad natural-language or general
multimodal Decision quality.

## Architecture relevance

The source could support a narrow experiment with a shared temporal latent,
per-modality inputs, command-choice output, and auxiliary utterance/quality
targets, provided the targets are confirmed by the source metadata and visual
screen leakage is excluded. It is not evidence that separate losses improve
the requested model. No model or GPU was used, and no experiment is proposed
on the 20-speaker validation cohort.

## Reconsideration gates

1. Reconcile the current release's 141 archive IDs against the stated 142
   subject table and identify the governing file/license version.
2. Obtain a storage-feasible, group-complete subset large enough for a
   meaningful train/validation design; do not split utterances across speakers.
3. Inspect only authorized TRAIN clips to determine whether prompt screens are
   visible/readable, then freeze cropping and leakage controls before any
   validation use.
4. Pre-register a non-biometric supplied-option task and report speaker-group
   uncertainty, each modality alone, fused inputs, shuffled/missing streams,
   calibration, and artifact-filtered versus all-valid coverage.

Until these pass, keep this as a metadata-only lead and do not acquire the
dataset.

## Access boundary

Read only the paper, publisher project page, CC BY deed, and public Hub
metadata/file index. No download URL was followed; no terms were accepted; no
metadata annotation CSV, audio, image, video, thermal stream, evaluation label,
model, or GPU was accessed.
