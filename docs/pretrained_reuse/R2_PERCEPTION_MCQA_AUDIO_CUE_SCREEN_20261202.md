# Perception Test MCQA audio-cue screen — 2026-12-02

## Disposition

`NOT_AN_AUDIO_VIDEO_DECISION_CANDIDATE_BY_ANNOTATION_TEXT_SCREEN`. A
train-only lexical audit found no clear evidence that the Perception Test
multiple-choice questions require audio. The 7,392 questions were scanned in
the pinned train-only annotation archive. The 75 rows matching a broad audio
vocabulary are explained by visible-action text (`clap`, 72 rows) and object
mentions (`music`, 3 rows, all “music book”); none of the 75 describes sound
perception, speech content, or an acoustic property. This is a lexical screen,
not semantic proof that audio is never useful. It does mean the MCQA task is
not presently justified as an audio-video joint Decision task or as evidence
for cross-modal multi-loss learning.

This makes the task/data distinction explicit: annotation co-location of
video, audio, and labels does not make every question multimodal. Perception
Test's separate sound-visibility label is inherently audiovisual by task
definition, but previous fixed-readout measurements did not establish useful
accuracy improvement over video-only and showed poor calibration. That
separate task remains a low-quality exploratory diagnostic, not an admitted
quality benchmark.

## Pinned input and method

- Source: Google DeepMind Perception Test, revision
  `3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf`.
- Input: local `train_annotations` ZIP from the retained Perception Test
  acquisition; SHA-256
  `E28BFB68F2B5DE827BB76053F9415261E057B29F33CF18174F234535E4DCF073`.
- ZIP member: `mc_question_train.json`, 1,955 train videos and 7,392 MCQA
  rows; every record was checked to have `metadata.split == "train"`.
- Search terms: `audio`, `sound`, `hear`, `heard`, `hearing`, `voice`, `music`,
  `noise`, `speech`, `spoken`, `speaking`, `talking`, `singing`, `loud`,
  `quiet`, `silent`, `whisper`, `shout`, `beep`, `ringing`, and `clap`. The
  question and all three options were scanned; matched context was retained for
  review.
- Reproduction: `python -m scripts.audit_perception_mcqa_audio_cues --archive
  <train_annotations> --source-revision 3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf
  --output <receipt.json>`.
- Analyzer and tests refuse validation/test rows and unexpected archive
  members. This is a train-annotation audit only; no media or model input was
  opened.

## Counts and interpretation

| Match | Rows | Context from the matched rows |
|---|---:|---|
| `clap` | 72 | MCQA options describe visible repetitions of clapping or pretend-clapping; tags are action recognition/adversarial action. |
| `music` | 3 | “music book” appears in an object-reference option; the question asks which visible object was shown. |
| All broad-vocabulary matches | 75 | 37 videos; every matching row was reviewed in context. |
| Clear sound/speech/acoustic question | 0 | No matching row asks for an audible event or spoken content. |

The lexical vocabulary can miss paraphrases and cannot measure whether acoustic
signals help a visually worded answer. Accordingly, the zero count is not a
semantic guarantee. A proper both-input task still needs an explicit target,
blind/grouped data, audio-only/video-only/joint controls, and label-quality
review before fitting.

## Scope and preservation

Only the already retained train MCQA annotation archive was read. No
validation/test/sealed-audit annotation, media, feature, checkpoint, prediction,
or GPU was accessed. No training or model selection was run. Existing
Perception Test readouts and prior metrics are unchanged; this result does not
authorize another fit on its exposed cohorts.

Machine-readable receipt:
[perception-mcqa-audio-cue-screen-20261202.json](../../manifests/pretrained_reuse/perception-mcqa-audio-cue-screen-20261202.json).
