# AVPS-360 source-track / target-construction audit — 2026-12-08

## Result

`DATA_TASK_MISMATCH_SUPPORTED_FOR_THIS_PROBE; NOT_A_GENERAL_AUDIO_CONCLUSION`.
The saved task target is a distribution over visible masks of every track
matching the queried sound class in a five-second window. It does not select a
single acoustic event/source. In 79.3% of the source-TRAIN examples, the
queried class has only one source track; video can locate that one visible
mask without using audio. Even in the 539 multi-track examples, the fixed
audio+video readout is worse than video-only and gains no measurable value
from the paired audio under a six-room grouped diagnostic.

This is an exploratory post-hoc data/task audit of saved source-TRAIN OOF
predictions. It does not change model weights, select a new model, touch
validation/test/sealed-audit labels, or establish that audio is unhelpful for
other tasks.

## Immutable inputs and reproduction

- Source corpus: `C:\CodexArtifacts\pretrained-reuse-r2\avps360-sector-decision-corpus-v1-attempt-03\examples.jsonl`
  SHA-256 `1f6d0dfc6288066d42106a933e57fd0bacef3145fce4b86b932f6531605b69b1`.
- Saved OOF predictions: `C:\CodexArtifacts\pretrained-reuse-r2\avps360-sector-path-a-v1-attempt-03\oof-predictions.jsonl`
  SHA-256 `d432e00ceb1ae8f4393761084cabb8807f50f886ebffd4272be3fdb147f6fb56`.
- Reproducer: `python scripts/audit_avps360_source_track_quality.py --examples <examples.jsonl> --predictions <oof-predictions.jsonl> --output <new-report.json>`.
  The script rejects any source split other than `train`, verifies both pinned
  input hashes, requires all five saved arms for all 2,606 IDs, and checks the
  saved targets against the corpus targets.
- Result: `C:\CodexArtifacts\pretrained-reuse-r2\avps360-source-track-quality-audit-20261208-attempt-02\report.json`
  SHA-256 `543f7aa135d0d5790105c2a5dfff56b4c70708bbd863b214303b634a0133b0d9`.
- The first scratch run (`attempt-01`) predates the room-bootstrap addition;
  the reproducible final result is `attempt-02`. Neither output overwrites the
  corpus, features, or previous OOF prediction artifacts.

## What the corpus actually represents

The existing builder groups annotated active frames by `(five-second window,
sound class)`, sums the sector counts of visible masks from all matching
tracks, then normalizes those counts into `target_probabilities`. The question
asks which sector contains a visible person producing the class. Thus a
single-track example is directly recoverable from the visual mask target; a
multi-track target asks for the aggregate spatial distribution of all
same-class sources, not which source produced one particular audio event.

| Data property | Count |
|---|---:|
| source-TRAIN decisions | 2,606 |
| unique five-second windows | 1,679 |
| recordings / rooms | 49 / 6 |
| one matching class/source track | 2,067 (79.3%) |
| multiple matching class/source tracks | 539 (20.7%) |
| one-hot sector targets | 2,014 (77.3%) |
| examples with unlocalized active frames | 6 (14 frames total) |
| one visible target frame | 489 |
| two to four visible target frames | 1,228 |
| five or more visible target frames | 889 |

These are properties of the fixed corpus and target builder, not newly
observed raw-media facts.

## Saved OOF metrics by source-track count

All rows below reuse the existing seed-17, six-room grouped OOF predictions;
no fitting or checkpoint selection occurred in this audit.

| Subset / arm | n | Top-1 mode Accuracy | Expected target occupancy | Soft-target NLL | Brier |
|---|---:|---:|---:|---:|---:|
| One track — audio only | 2,067 | 0.1471 | 0.1447 | 6.3220 | 1.3847 |
| One track — video only | 2,067 | 0.3812 | 0.3726 | 2.7901 | 0.9574 |
| One track — audio+video | 2,067 | 0.2850 | 0.2787 | 7.1163 | 1.2241 |
| One track — fusion, audio shuffled | 2,067 | 0.2864 | 0.2815 | 7.1141 | 1.2170 |
| Multiple tracks — audio only | 539 | 0.2078 | 0.1680 | 5.7951 | 0.9649 |
| Multiple tracks — video only | 539 | 0.5028 | 0.4270 | 2.1468 | 0.4770 |
| Multiple tracks — audio+video | 539 | 0.4137 | 0.3595 | 6.9450 | 0.7100 |
| Multiple tracks — fusion, audio shuffled | 539 | 0.4119 | 0.3529 | 6.4869 | 0.7403 |

For multiple-track examples, paired room bootstrap (5,000 replicates, seed
1700, six rooms resampled with replacement) gives fusion-minus-video expected
occupancy `-0.0675`, 95% percentile interval `[-0.0953, -0.0133]`. Fusion
minus same-weight audio-shuffled is `+0.0067`, interval
`[-0.0262, +0.0296]`. The interval for fusion versus video is diagnostic and
fragile with six rooms; the audio-shuffle interval includes zero. It does not
constitute a population-level or blind estimate.

## Data implication and next gate

This result points first to **target semantics and paired-event annotation**,
not another generic fusion or extra-loss branch. A stronger audio/video source
target should identify an individual sound event and its synchronized visual
source (or provide a human-verified event-level cross-modal match), preserve
that identity in the label, and include enough independent rooms/scenes. The
current probe has only six room groups, nine clapping examples, and its
previous development annotation schema was exposed; it cannot supply that
independent evaluation.

Do not reuse this dataset to claim both-modalities-required quality. Do not
repeat this same readout on the same six rooms. If these saved artifacts are
used again, restrict follow-up to data-label construction questions; a new
quality test requires a rights-cleared, group-independent event-source corpus.

## Verification boundary

The audit script and four focused CPU tests verify hash rejection, TRAIN-only
scope, exact prediction coverage/target parity, stratum accounting, and room
bootstrap behavior. Ruff passes. The audit used CPU only; it started no GPU
work and read no evaluation or sealed-audit labels.
