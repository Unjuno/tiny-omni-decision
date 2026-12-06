# Glasgow audio-video-radar source screen — 2026-12-06

## Decision

`NOT_ADMITTED_FOR_BROAD_QUALITY_SELECTION`. The University of Glasgow record
describes synchronized audio, video, and radar with 800 labeled utterance
samples, but the independent speaker count is only four. Each speaker repeats
the same ten phonetically challenging English words twenty times. The 800 rows
are repeated trials, not 800 independent examples or a diverse language task.
This source cannot support the project's broad multimodal quality claim or a
95–98% target.

It may be reconsidered only as a narrowly labeled, low-power speaker-held-out
speech/radar diagnostic if controlled access is approved and the actual split,
speaker/utterance mapping, transcript labels, and recording conditions are
verified first. Do not generalize such a result to language understanding,
general audio, or general audiovisual reasoning.

## Pinned public evidence

- Official University of Glasgow Research Data record, DOI
  [10.5525/gla.researchdata.2109](https://researchdata.gla.ac.uk/2109/),
  retrieved 2026-12-06. The HTTP 200 record response body was 51,800 bytes;
  SHA-256 `57dc5052df3d27462b71aa09ecdbfef0f319be71e5ed1e46e52d4b51c11f8e71`.
- The record describes 800 samples from four fluent but non-native English
  speakers aged 28–40; ten phonetically challenging words, each repeated 20
  times by each speaker; audio at 44.1 kHz/16-bit, video at 1080p/30 fps, and
  XeThru X4M03 IR-UWB radar approximately two metres away. The streams were
  segmented and aligned using pretrained ML models.
- The intended task is speech recognition with radar intended to improve
  robustness under noise or occlusion. This is a closed ten-word task, not
  open-vocabulary speech or a supplied-option decision task.
- The record declares CC BY 4.0 for the dataset. It also states that the
  identifiable audio-video recordings are shared only under controlled
  access. The associated approximately 17 GB data bundle requires a request;
  the public record does not describe an independent train/validation/test
  split or enough group metadata to evaluate generalization.
- The University of Glasgow proceedings record for the associated 2025 work
  reports 87.2% accuracy and 25.623 ms inference time. Those are the authors'
  published system results, not a reproduced result or a held-out quality
  estimate for this project. See [the proceedings record](https://eprints.gla.ac.uk/352488/)
  and [the DOI](https://doi.org/10.1109/ICDCSW63273.2025.00049).

## Data-quality gate

The effective independent unit is the speaker (four groups), with only ten
lexical targets repeated in a controlled setup. Random utterance splitting
would put the same speakers and words in both train and validation, and would
not answer speaker-disjoint generalization. A leave-one-speaker-out split
would have only four folds and low power. Repetition count and synchronized
modalities do not remedy that limitation.

Before even a narrow diagnostic, require the access conditions and human-data
consent scope to be confirmed, inspect the actual split and transcript/word
label mapping without touching any protected evaluation labels, and define
audio-only, video-only, radar-only, and fused controls. Keep speaker-level
results and avoid selecting the architecture from four held-out speakers.
If access or metadata do not support that protocol, stop this source route.

## Scope of this screen

Metadata-only. No access request, personal information, dataset bundle,
recording, label file, checkpoint, or model was accessed. No fitting,
inference, GPU, cloud, or paid compute was used. The 17 GB bundle was not
downloaded. No other worktree or artifact was modified.

The machine-readable receipt is
[`glasgow-av-radar-source-screen-20261206.json`](../../manifests/pretrained_reuse/glasgow-av-radar-source-screen-20261206.json).
