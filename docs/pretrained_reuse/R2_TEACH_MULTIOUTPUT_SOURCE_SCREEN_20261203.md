# TEACh multi-output source screen (2026-12-03)

## Disposition

`CANDIDATE_FOR_NARROW_TEXT+VISION+ACTION_PILOT; NOT_ADMITTED_FOR_FITTING`.

TEACh is the strongest source screened in this branch so far for testing whether
different output losses can make a shared representation useful: it pairs
task-oriented dialogue, visual observations, demonstrated actions, and dialog
act labels. That is a concrete text+vision-to-action Decision task with a
plausible auxiliary output. It contains no audio or general sensor stream and
cannot support a four-modality claim. The source is not admitted yet because
train-vs-validation group disjointness, archive size/integrity, target support,
and exact image/state availability for a small feature-only cohort have not
been verified. No dataset payload, media, labels, or model weights were
downloaded or opened; no fitting, evaluation, or GPU use occurred.

## Pinned publisher evidence

- Official repository: [`alexa/teach`](https://github.com/alexa/teach), main
  revision `903191e256da866a603d1bbfb21db34e0874392d`.
- Pinned README SHA-256:
  `A9D684666822030685FD541FF22F42492342D6CFD0FBA864CCE73D38D9161CD5`.
- Pinned data-license SHA-256:
  `1940AEBD6113C5CFE46BB40EB19A14752F745D98DE1C34A7F726D0A8839D8886`.
- Pinned image-license SHA-256:
  `A8C70AE7F1619243D129015F417D37D5E0B632B7E41A808C847F84A2E5B32AF7`.
- Pinned download code SHA-256:
  `B8DAD37950E855A2E54B5B92B0F347C7BA15232A6BD3526D20821CE7EDBEC0ED`.
- Pinned action-schema code SHA-256:
  `E33BE6582DC036F61084FAACA047624BC279ED2B77E5A57B33016261F016BC73`.
- Pinned internal action-index mapping SHA-256:
  `EDCE3071139C9420A846F7EDDB6D1CCC207916097771C03AC726A1DA65B4730C`.
- Pinned inference action list SHA-256:
  `EB45B77F5ED65A766814D2F57449614A70AD2452CC879B062277131651131891`.
- The publisher assigns non-image data to CDLA-Sharing 1.0 and images generated
  with AI2-THOR to Apache 2.0. CDLA-Sharing permits computational use; its data
  publication conditions require preserving attribution and the license, while
  section 3.5 places no restrictions on results. This is a source-term screen,
  not legal advice or a determination of any individual contributor's rights.
- The downloader enumerates seven S3 archives, including dataset, image/state,
  baseline, and pretrained-model bundles. Anonymous HTTP HEAD requests to the
  public S3 endpoint returned `403 Forbidden`, so archive lengths and a minimal
  feature-only acquisition size remain `UNKNOWN`. No retry or archive transfer
  was attempted.

Publisher documentation describes 3,000+ human-human household-task dialogues,
EDH/TfD interaction/action records, precomputed `images_and_states`, and 39.5K
dialog-act annotated utterances. The primary dialog-act paper reports expert
English annotators and Cohen's kappa 0.87 on only a 235-utterance / 17-dialog
double-annotated subset; this is useful but does not certify the entire corpus
or rare labels. The published class histogram is highly imbalanced: `Instruction`
has 11,019 utterances while `FeedbackNegative` has 46 (about 239:1); the next
largest classes include `Acknowledge` (7,421) and `InfoObjectLocAndOD` (6,946).
Seven percent of utterances were segmented into multiple dialog-act spans.
Speaker role is strongly predictive: 99.4% of `Instruction` labels are by the
Commander, while 99.7% of `ReqForObjLocAndOD` labels are by the Follower. This
makes speaker-only and dialogue-history-only baselines mandatory for any
auxiliary-head claim. The paper reports dialog-act use improving EDH task
success by up to two points in its own benchmark; this motivates a narrow,
reproducible test, but is neither a result for our architecture nor evidence of
general multimodal quality. Action/argument support, simulator-template
shortcuts, and repeated floorplan or task-template leakage remain unmeasured on
the exact candidate data.

## Group and split evidence

Only the publisher's divided validation ID lists were read. They contain 83
`divided_val_seen` game IDs / 302 EDH IDs and 309 `divided_val_unseen` game IDs /
1,078 EDH IDs. In the supplied validation metadata, EDH parent-game references
are complete; seen and unseen game IDs and EDH IDs do not overlap. One seen game
and two unseen games have no listed EDH instance. The four exact list hashes are
in the companion manifest. These checks do not establish train/validation
disjointness, person/session disjointness, or independence across shared
floorplans and task templates. The official README explicitly warns that the
floorplans in `divided_val_unseen` and `divided_test_unseen` are identical. Thus
using unseen validation for any selection exposes the test environments; test
performance cannot then be called blind or unseen-floorplan generalization.
The public benchmark is exposed and cannot be called a blind audit.

## Why this data is relevant, and what it cannot show

A narrow experiment could use a frozen image encoder and frozen text encoder,
then compare an action-choice Decision output against the same shared latent
with an auxiliary next-dialog-act output. The primary target must be defined at
an actual observation/action boundary, preserving TEACh's structured action
arguments rather than collapsing them into a misleading single class. The
auxiliary dialog-act loss is justified only if its labels can be aligned to the
same history boundary without using future turns. Both targets need train-only
support, majority/role/history-only baselines, explicit long-tail reporting,
and held-out game-group evaluation before they can be admitted. The multi-act
spans must be handled without silently converting a multi-label annotation to
a single class; either choose an upstream-valid prediction unit or retain a
proper multilabel target and metric.

The pinned source action index defines 36 internal action IDs, while the
inference wrapper's agent action list has 17 names. Several actions require
structured arguments: object interactions carry click coordinates and an
object ID, map goals carry start/end coordinates, progress checks carry a
query, and keyboard actions carry utterance text. Therefore the faithful
product-shaped output is conditional structured JSON (action kind plus
arguments), not merely a 17-way softmax. The source does not provide a
validated set of alternative candidate actions at each observation. A
synthetic negative-option set would need its own validity audit; otherwise
four-choice accuracy could reward impossible or nonsensical distractors.
Action-kind CE, argument selection/regression, and auxiliary dialog-act loss
are plausible distinct heads only after exact state/time alignment and
candidate validity are verified. This dataset therefore tests embodied
structured Decision more directly than generic option scoring, but it is not
automatically a benchmark for the project's supplied-option JSON contract.

TEACh's official benchmark models predict action sequences in a simulator; this
project's supplied-option probability API is not automatically equivalent. A
conversion to structured JSON or candidate-action probabilities needs a
validated schema and an exact-match/action-argument metric. A gain in dialog-act
accuracy alone would not prove a better Decision model. The dataset is also
limited to language, simulated vision, and action labels; it does not advance
audio/video-native synchronized fusion or the broad 95–98% objective.

## Next data gate

Before any model fit, obtain metadata sufficient to verify the exact pinned
archive version, sizes and hashes; build a train-only inventory; confirm all
candidate train and validation examples are split by the complete game/session
identity; audit action and dialog-act support, label alignment, role/template
shortcuts, and exact media availability; then select a small, storage-bounded
feature cohort without opening public test or sealed-audit labels. If those
checks fail, reject the source rather than weakening the split or label gates.

The existing no-admission decision for a broad multimodal quality claim remains
unchanged. No new loss branch, shared Lens, or cross-attention fit is justified
by this metadata screen alone.
