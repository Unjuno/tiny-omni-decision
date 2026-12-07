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
SHA-256, but its rows were not parsed. A separate audit downloaded the pinned
22,128,564-byte `finishedResponses.csv` into process memory, verified its Git
blob SHA-1, and aggregated perceived labels only after filtering to the 64
predeclared TRAIN actors. The held-out rows were present in the source bytes,
but their label fields were not accessed by the aggregation logic and no
validation/evaluation label summary was produced. No media, model, hidden
evaluation labels, or sealed audit was accessed. No dataset file was persisted
locally. No training or GPU work was performed.

## Pinned release and provenance

- Official repository: `CheyneyComputerScience/CREMA-D`
- Observed `master` revision: `1658cd342dff90010aa843eaeebd53610a08b1dc`
- Pinned Git tree SHA: `7b9c2b0c33f2fd9f8077d0d32b8616ec81422965`
- Metadata-only media pointer inventory: 22,326 entries, SHA-256
  `64816b3999d12f8b928e001f29d5d6aae5b3dfbb7437b096218682c17b73703d`.
  The digest covers sorted UTF-8 compact JSON rows `(path, Git blob SHA,
  pointer-file bytes)`; it does not hash the LFS media contents.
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

The pinned official Git tree contains exactly 7,442 `VideoFlash` and 7,442
`AudioWAV` entries. Their 7,442 filename stems match one-to-one, with zero
unmatched pairs. The paths identify 91 actor groups with 76–82 recordings per
actor. The same GitHub tree inventory has 7,442 `AudioMP3` entries. This is a
metadata-level join; no LFS media object was fetched. The paper says 20 of the
7,462 intended actor/sentence/emotion clips could not be extracted; the
published 7,442 inventory reconciles to its stated released count.

Before reading any vote table or media, a deterministic actor split was
generated from this pinned filename inventory for a future *development*
experiment: sort actor IDs by the SHA-256 of
`crema-d-av-actor-split-v1|seed17|<actor_id>`, then assign 64 actors to train,
9 to validation, and 18 to evaluation. The resulting clip counts are 5,235 /
737 / 1,470. All 91 actor groups and all 7,442 paired stems are assigned
exactly once. Hashes of sorted actor IDs and sorted clip stems (UTF-8, newline
separated, no final newline) are:

| Split | Actors | Paired clips | Actor-ID SHA-256 | Clip-stem SHA-256 |
|---|---:|---:|---|---|
| Train | 64 | 5,235 | `afa23991930caa197bdf2470b90e850e87cc485a16b896440d1a1df9ce65d515` | `dece3152f6a241e26b86995e8eff9328f4d943d435013d85e8a8c4d4158f8de9` |
| Validation | 9 | 737 | `9f9a202a3431c6fa897014bbc773be06e3fe737fef67fe19d81b5c45791f6377` | `659d9c517ad3e557f07585bff9c69538f8394e5075e1faf6576a3ff394cc3c84` |
| Evaluation | 18 | 1,470 | `0cad519decaabf2b3437e32ab21499f6ff49f8a0f5ced73e2dce75187d9c5ced` | `924cb1a5d3161ef2d033b0eca83acc44e75b07d6537d2852cef9cd220e9250ef` |

This is a preflight split, not an untouched sealed audit: the public paper and
filename conventions are already known. Keep the evaluation labels and media
out of iterative development if this task is admitted. The TRAIN-only vote
schema audit found six response codes in all three query modes; `N` is the
largest category in TRAIN. The primary paper explicitly says raters choose
anger, disgust, fear, happy, or sad, with “No Emotion” as the alternative;
the pinned README and vote tabulator instead name response code `N`
“Neutral”. The paper defines the response option but does not map stored code
`N` to it. Treat `N` → `no_emotion` only as an unresolved hypothesis, distinct
from actor-intended filename code `NEU`. The original response form or
codebook was not retrieved, and the upstream naming mismatch must remain
visible in derived data and documentation. Do not reinterpret `N` as an
actor-neutral target or train until the conversion from raw response code to
the paper's response-option semantics is independently checked against the
source form/codebook. The paper also reports
three intensity levels only for one sentence; intensity should not be promoted
to a general target based on this data.

The pinned TRAIN response audit covered 154,439 ratings from all 64 TRAIN
actors. Each of the 5,235 train clips had ratings in voice-only, face-only,
and AV modes. Per clip/mode, support ranged from 6–12 votes (upper median 10);
5,213 voice clips, 5,213 face clips, and 5,216 AV clips had at least 8 votes.
Mean per-clip majority-vote share was 0.624 for voice, 0.694 for face, and
0.720 for AV; mean vote entropy was 1.250, 1.035, and 0.948 bits respectively.
These are descriptive TRAIN-label statistics, not model scores or a reason to
drop ambiguous clips. Exact class counts and hashes are in the
[train-label audit manifest](../../manifests/pretrained_reuse/crema-d-train-label-audit-20261207.json).

## Task and label quality

The source reports 7,442 acted clips from 91 actors (48 men, 43 women, ages
20–74), 12 fixed sentences, six intended emotion categories, and four acted
intensity codes. There is a material label-schema mismatch: the paper says
raters selected one of five target emotions or “No Emotion,” while the pinned
README and vote-tabulation code label the six response codes `A,D,F,H,N,S` as
anger, disgust, fear, happy, neutral, and sad. The paper defines “No Emotion”
as a response option but does not identify which stored code represents it;
the tabulation's “Neutral” naming therefore cannot be resolved from the paper
alone. The TRAIN-only audit confirms that all six codes occur in every query
mode. Because the original response form or codebook has not been retrieved,
the mapping from stored codes to response options is unresolved and no target
mapping is cleared for construction. The candidate
output is five perceived emotions plus `no_emotion`, not a neutral-expression
classifier. A total of 2,443 crowd
raters each judged 90 clips: 30
voice-only, 30 face-only, and 30 audiovisual. The repository says 95% of clips
have more than seven ratings. It records ratings separately by presentation
mode and provides aggregated vote counts and response-level data.

The candidate target contract is to predict the **crowd-perceived emotion
distribution** for an acted clip, using five expressed-emotion classes plus a
`no_emotion` option if the original response form/codebook confirms the paper's
schema. It does not
establish the actor's actual internal emotional state. A valid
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
3. Preserve the upstream naming mismatch. Treat `N=no_emotion` as an
   unresolved hypothesis, never an established map or actor-intended `NEU`;
   the conversion from original response form to raw response code is still
   unverified. Retain the mismatch in derived labels.
4. Build a metadata-only actor/clip inventory and hash a deterministic
   actor-disjoint train/validation/evaluation split before opening evaluation
   votes. Reconcile the 7,442 publisher count with the TFDS builder's four
   excluded file names and both modalities' actual file availability.
5. Predeclare whether the target is perceived-emotion soft probabilities or
   intended-emotion classification. Use no demographic attributes as inputs.
6. Freeze paired/unimodal/shuffled-input controls, question/options, losses,
   metrics, calibration, and actor-clustered bootstrap before model selection.

If admitted, start with frozen pretrained audio/video features and a small
readout. A three-head shared-latent test (voice, face, AV perceived vote
distributions) is a plausible, falsifiable experiment. Different losses may
provide different gradients, but do not guarantee that branches learn distinct
functions. Compare the shared representation with three separate single-task
readouts and simple feature concatenation on identical actor splits. Measure
per-head calibration and performance, branch-to-branch representation
similarity, and paired audio/video ablations; add cross-attention or a
recurrent state only if these matched measurements show a remaining fusion or
temporal need. Since each modality is independently rated, AV superiority
would show a benefit for this acted emotion-perception task, not prove that
both inputs are necessary for a general decision. This is a diagnostic for
task-specific feature reuse, not a product quality pass.

## Sources

- [Official CREMA-D repository](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc)
- [Pinned README](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/README.md)
- [Pinned vote tabulation code](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/tabulateVotesV2.r)
- [Pinned license file](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/LICENSE.txt)
- [Pinned TensorFlow Datasets builder](https://github.com/tensorflow/datasets/blob/252301af4a62f264bddf16491fd0bfe57db8140f/tensorflow_datasets/audio/crema_d.py)
- [TensorFlow Datasets CREMA-D catalog](https://www.tensorflow.org/datasets/catalog/crema_d)
- [Original CREMA-D paper — response instructions and label discussion](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618/)
