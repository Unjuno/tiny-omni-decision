# HoloAssist source/task screen — 2026-12-08

## Disposition

`PREVIOUSLY_USED_NOT_ELIGIBLE_FOR_NEW_FIT_OR_BLIND_EVALUATION`.

This Dec 8 source screen consulted public documentation only. However, prior
work in this repository already acquired HoloAssist train/validation
annotations and selected media, exposed the official validation, extracted
frozen video/audio features, and fitted validation-selected readouts. The
historical readouts are useful diagnostic evidence, not a new blind result:
their session split does not establish participant/pair independence, and the
official validation has already been observed. Do not refit, reselect, or use
those results as independent confirmation. The public source still documents
useful synchronized RGB, audio, depth, IMU, hand/head pose, gaze, and human
labels for a narrow set of 20 object-centric tasks; this alone cannot establish
broad everyday competence or 95–98% quality.

Existing frozen-feature evidence from
`C:\\CodexArtifacts\\pretrained-reuse-r2\\holoassist-textfree-unused-train-recovery-02\\readout-v1-attempt-03\\run-metadata.json`
records 1,042 session groups / 9,763 training windows and 264 session groups /
2,373 validation windows, with 719 positive and 1,654 negative validation
windows. On the validation-selected checkpoints: video-only accuracy/NLL/
balanced accuracy were 0.7105/0.5771/0.5702; audio-only 0.7509/0.5405/0.6594;
joint 0.7493/0.5322/0.6652. Best steps were 1,024 / 960 / 960 respectively
after 2,048 optimizer steps. This is a modest joint NLL/balanced-accuracy gain
over audio-only, with no accuracy gain; validation selection and session-only
grouping limit inference. Separately, the pinned source train/validation audit
found correctness-positive rates of 94.97% / 94.76%, respectively, so raw
accuracy on that different official validation split is especially misleading.
These corpora/metrics are not interchangeable.

## Pinned source and license

- Official release repository: `Ember-HoloAssist/holoassist-release`.
- Observed `main` revision: `f53ad2b5c3889784ef068e11fea10ba4ecf99970`
  (single initial commit, dated 2024-07-31).
- Its pinned README identifies the dataset license as Community Data License
  Agreement — Permissive 2.0 (CDLA-Permissive-2.0).
- License text URL:
  `https://raw.githubusercontent.com/Community-Data-License-Agreements/Releases/main/CDLA-Permissive-2.0.md`
- Retrieved 2026-12-08: 2,371 bytes, SHA-256
  `a951f9708028f03044ed67405797915672bfbd3fb636887f837baea5204de170`.
- The agreement allows use, modification, and sharing if its terms are followed;
  shared data must carry the agreement text. Results, including models, have no
  additional obligations under this license. The agreement gives no warranty,
  including as to title or non-infringement. This is a license-text audit, not a
  legal conclusion about participant/privacy rights or third-party content.

## Task and annotation evidence

The official site reports 169 hours, 350 instructor-performer pairs, and
benchmarks for mistake detection, intervention-type prediction, and hand
forecasting. The 2023 paper reports 166 hours for the earlier release description;
the page/paper duration discrepancy must be reconciled against the actual pinned
release before estimating sample counts. The site describes eight streams:
RGB, depth, head pose, 3D hand pose, eye gaze, audio, IMU, and after-capture text
annotations. The official schema provides timestamped fine-grained actions with
correct/mistake labels and coarse-grained action sentences. Conversation records
have a transcription, speaker role, intervention purpose, and a transcription-
confidence field. The official project explicitly says actions and conversational
events are annotated by third parties, and the paper describes manual annotation.

This is stronger label provenance than automatically generated action text, but
the screen did not find or verify an independent inter-annotator agreement score.
Transcription confidence is itself a quality field; low-confidence or
unintelligible audio must be reported, not silently dropped. The presence of
paired streams does not prove every label is inferable from every modality.

## Size, split, and local feasibility

The official download page lists compressed videos at 144.62 GB, full videos at
184.20 GB, labels at 111 MB, depth at 560.46 GB, hand poses at 219.24 GB, gaze at
2.45 GB, head pose at 4.67 GB, IMU at 4.63 GB, and calibration at 10.07 GB.
It supplies train/validation/test splits and says each recording session is a
folder with synchronized modality files. The split files were not opened, so
participant-pair and parent-session disjointness are unverified. Current free
space observed on this machine is about 2.87 GiB on C: and 34.52 GiB on D:;
the full video release cannot be stored here. A bounded subset is only feasible
after a metadata-only audit demonstrates group-disjoint sessions and exact
compressed-file sizes, and writes are directed to D:.

## Recommended Decision test and leakage controls

Use the published mistake/intervention labels to define a frozen, task-specific
test before model fitting:

1. Primary task: from a short past window, choose whether the current action is
   correct or a mistake, using the supplied candidate labels. Evaluate video-only,
   audio-only, text-only, and paired video+audio/sensor conditions.
2. Secondary task: predict the instructor's intervention purpose from prior
   synchronized observations. Preserve transcript confidence and distinguish
   missing/unintelligible audio from a negative class.
3. Auxiliary task, only if needed to test multi-loss specialization: forecast a
   future hand-state representation from past observations. Keep this task's
   loss and metric separate from Decision accuracy.

Split and bootstrap by instructor-performer pair and parent recording, not by
frame or annotation row. Prevent adjacent-window leakage by assigning every
window from one recording to a single split. Compare candidate inputs with
modality ablations and shuffled/mismatched streams, and report source/task
strata. Because action-correctness labels are imbalanced (one later study reports
roughly 94–95% correct frames on its HoloAssist split), prioritize balanced accuracy, macro-F1, NLL,
calibration, and event-level metrics alongside raw accuracy. Never infer that a
high raw accuracy is useful without the majority-class baseline.

## Gates before feature extraction or fitting

1. Read the pinned release's split and label metadata without opening held-out
   labels, then prove participant-pair and recording disjointness. Check whether
   the official test split can remain sealed while validation selects models.
2. Reconcile 166/169-hour release counts; count session IDs, task balance,
   correctness classes, missing/low-confidence transcriptions, and modality
   availability using training/validation metadata only.
3. Estimate an approved session subset's compressed-video bytes; preserve group
   disjointness and retain all difficult/rare labels. Do not cherry-pick based on
   model outcomes.
4. Define fixed Decision options, windows, task weights, and output metrics.
   Verify the annotator schema and timestamp alignment on a permitted training
   sample before building examples.
5. Audit third-party/person rights and privacy obligations independently of the
   dataset license. No personal data has been supplied or submitted for this
   screen.

## Access and compute record

- This Dec 8 screen accessed public project documentation, the pinned release
  README, paper abstract/supplement, and CDLA-Permissive-2.0 text only; it added
  no data payload and launched no run.
- Prior repository work did download train/validation annotations, split IDs,
  and selected media; it accessed official validation and ran frozen-feature
  readouts. Those artifacts and exposures are summarized above and remain
  unchanged. Official test labels and sealed audit were not accessed in this
  screen; this does not claim that every prior workstream preserved the same
  sealed-audit boundary.
- No GPU or paid compute was used for this Dec 8 screen. Existing processes
  were left untouched.

## Primary sources

- [Official HoloAssist project/download page](https://holoassist.github.io/)
- [Pinned official release README](https://github.com/Ember-HoloAssist/holoassist-release/blob/f53ad2b5c3889784ef068e11fea10ba4ecf99970/README.md)
- [CDLA-Permissive 2.0 text](https://raw.githubusercontent.com/Community-Data-License-Agreements/Releases/main/CDLA-Permissive-2.0.md)
- [Microsoft Research paper page](https://www.microsoft.com/en-us/research/publication/holoassist-an-egocentric-human-interaction-dataset-for-interactive-ai-assistants-in-the-real-world/)
- [Microsoft Research dataset description](https://www.microsoft.com/en-us/research/blog/holoassist-a-multimodal-dataset-for-next-gen-ai-copilots-for-the-physical-world/)
- [ICCV 2023 supplementary material](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Wang_HoloAssist_an_Egocentric_ICCV_2023_supplemental.pdf)
- [Later mistake-detection study (distribution and task protocol)](https://doi.org/10.1109/TMM.2026.3716085)
