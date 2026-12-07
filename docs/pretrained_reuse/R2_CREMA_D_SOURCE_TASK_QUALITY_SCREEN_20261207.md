# CREMA-D source/task quality screen — 2026-12-07

## Disposition

`REVIEW_NARROW_AV_CANDIDATE`. CREMA-D has unusually useful data properties for
testing the user's shared-representation / multiple-loss idea: the same acted
speech clip has separate crowd ratings for voice-only, face-only, and
audio-visual perception, including vote counts rather than only one hard
label. This makes a bounded emotion-perception Decision task plausible.

Do not treat it as generic multimodal intelligence, natural emotion
understanding, or evidence for text/image/video breadth. It is small at the
independent-actor level, the emotional expressions are acted, and the product
use implications of the upstream data terms need a specific review before
training or distributing a model.

The official aggregate-vote CSV was fetched into process memory to compute a
SHA-256, but its rows were not parsed and no split-specific labels were read.
No video/audio media, model, hidden evaluation labels, or sealed audit was
accessed. No dataset file was persisted locally. No training or GPU work was
performed.

## Pinned release and provenance

- Official repository: `CheyneyComputerScience/CREMA-D`
- Observed `master` revision: `1658cd342dff90010aa843eaeebd53610a08b1dc`
- README SHA-256: `bf3d3a070bf3dfb8eaceb0378fdb007388796bd24924e71fb17d0f65564136da`
- `LICENSE.txt` SHA-256: `e76747a4efa4b338914bb3f930b5d3d3c3ac15b886bbaf897f6a19731f987f8`
- `.gitattributes` SHA-256: `ae26013bdbb0fb66858ff1676930823a82839a7ca95c4f24c367d477cf5898d7`
- Aggregate annotation table metadata: `processedResults/summaryTable.csv`,
  449,048 bytes, SHA-256
  `fb0e382700d32c0d9adc0c6815292215a36bcf912f2657048862c91e3bd2b317`.
  The content was not parsed; this hash identifies the artifact only.
- The repository declares Open Database License (ODbL) for the database and
  Database Contents License (DbCL) for individual contents. The upstream
  README asks users who access GitHub to fill out a usage form so the authors
  can track users. No form was submitted. This screen does not decide whether
  a trained model or distributed weights trigger database share-alike duties;
  keep product-artifact rights `REVIEW`.
- `tensorflow/datasets` builder revision checked: `252301af4a62f264bddf16491fd0bfe57db8140f`;
  `tensorflow_datasets/audio/crema_d.py` SHA-256
  `39cf66c4fd47c28e0be6e64b18f63ec72182de979eb2a639c255fe00469336dd`.
  This builder uses only audio and omits four known missing/invalid filenames.

The Git LFS repository's README estimates about 7.55 GB for a full clone with
audio and video. The TensorFlow Datasets catalog describes an audio-only
version, 579.25 MiB downloaded / 1.65 GiB extracted, with 5,144 train, 738
validation, and 1,556 test rows. Its code groups by actor for the audio-only
release, but that does not supply a verified split for a future audiovisual
manifest. At this check C: had 2,084,024,320 bytes free, below the preserved
2 GiB reserve, and D: had 43,784,278,016 bytes free. No media was acquired.

## Task and label quality

The source reports 7,442 acted clips from 91 actors (48 men, 43 women, ages
20–74), 12 fixed sentences, six intended emotion categories, and four acted
intensity codes. A total of 2,443 crowd raters each judged 90 clips: 30
voice-only, 30 face-only, and 30 audiovisual. The repository says 95% of clips
have more than seven ratings. It records ratings separately by presentation
mode and provides aggregated vote counts and response-level data.

This supports a specific target contract: predict the **crowd-perceived
emotion distribution** for an acted clip, with six supplied emotion options.
It does not establish the actor's actual internal emotional state. A valid
multitask design could use modality-specific vote distributions as separate
loss targets, while a matched fusion comparison predicts the AV-vote
distribution from audio-only, video-only, and paired inputs. Soft vote targets
would preserve disagreement rather than force every ambiguous clip into one
hard class. The 12 sentences are fixed and known; transcripts/file names must
not reveal the target emotion or intensity to the model.

The paper reports mean Krippendorff alpha 0.42 for all emotion labels and 0.79
for clips where at least 80% of raters agree. Reported average correlation to
reference ratings is 0.75 for AV, 0.72 for video-only, and 0.62 for audio-only.
The intended label does not always match human perception: matching,
non-matching, and ambiguous clips are all retained. Therefore an evaluation
must preserve the full agreed cohort and report soft-label NLL/Brier plus
accuracy against both human votes and intended emotion, with agreement
strata reported separately. A high-agreement-only score cannot replace the
full-set result.

The main limitation is independent support: 91 actors is not thousands of
independent examples. Actor identity is visible in the first four filename
digits and must be the outer split group. All clips from one actor, including
same-sentence / alternate-emotion recordings, must remain together. The TFDS
audio-only split is actor-disjoint, but the actual speaker-ID assignments and
an AV-specific manifest still need verification. Even a correct group split
leaves relatively few independent test actors; use actor-clustered uncertainty
and describe results as a narrow acted-speech task.

## Admission gates before any fit

1. Resolve the intended product use of ODbL/DbCL and whether model-weight
   distribution is covered. Do not accept a new agreement or submit user
   information as part of this screen.
2. Ensure at least the preserved local storage reserve after staging the
   minimum matched audio/video subset; avoid a full multi-format 7.55 GB clone
   if a hash-pinned official AV subset can be justified.
3. Build a metadata-only actor/clip inventory and hash a deterministic
   actor-disjoint train/validation/evaluation split before opening evaluation
   votes. Reconcile the 7,442 publisher count with the TFDS builder's four
   excluded file names and both modalities' actual file availability.
4. Predeclare whether the target is perceived-emotion soft probabilities or
   intended-emotion classification. Use no demographic attributes as inputs.
5. Freeze paired/unimodal/shuffled-input controls, question/options, losses,
   metrics, calibration, and actor-clustered bootstrap before model selection.

If admitted, start with frozen pretrained audio/video features and a small
readout. A three-head shared-latent test (voice, face, AV perceived vote
distributions) is a plausible, falsifiable experiment. It should be compared
with three separate single-task readouts and a simple concatenation baseline;
add cross-attention or a recurrent state only if the matched data show an
advantage. This is a diagnostic for task-specific feature reuse, not a product
quality pass.

## Sources

- [Official CREMA-D repository](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc)
- [Pinned README](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/README.md)
- [Pinned license file](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/LICENSE.txt)
- [Pinned TensorFlow Datasets builder](https://github.com/tensorflow/datasets/blob/252301af4a62f264bddf16491fd0bfe57db8140f/tensorflow_datasets/audio/crema_d.py)
- [TensorFlow Datasets CREMA-D catalog](https://www.tensorflow.org/datasets/catalog/crema_d)
- [Original CREMA-D paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618/)
