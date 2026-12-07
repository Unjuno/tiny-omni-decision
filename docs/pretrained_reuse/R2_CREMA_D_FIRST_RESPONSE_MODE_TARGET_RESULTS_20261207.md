# CREMA-D first-response TRAIN mode-target audit — 2026-12-07

## Result

The published repeat-item protocol can be applied as a **TRAIN-only target
aggregation rule**: for each same-session `(clip, modality, rater)` key, retain
the response with the lowest original log position (`pos`); later presentations
are consistency checks, not additional independent votes. Applying this rule
resolved the two duplicate keys in the prior TRAIN audit (two later rows; one
later response differed from the first). No non-TRAIN response labels or rater
IDs were used.

Across 5,235 TRAIN clips, perceived-emotion vote distributions differed across
all three input-mode pairs. The actor-cluster bootstrap intervals are strictly
above zero. This is evidence that the human target distribution varies by
input presentation mode for this narrow task. It motivates testing a
mode-conditioned supervision/readout on CREMA-D if its remaining data and
licensing gates clear. It does **not** show that modality-specific losses,
separate branches, cross-attention, or any model improve accuracy, and it does
not substantiate the product's broader multimodal claims.

| TRAIN mode pair | Actor-macro unbiased squared-L2 distance | Actor bootstrap 95% CI | Clips | Shared same-clip raters |
|---|---:|---:|---:|---:|
| Voice-only / face-only | 0.27715 | [0.25842, 0.29660] | 5,235 | 0 |
| Voice-only / audio-visual | 0.21328 | [0.19854, 0.22794] | 5,235 | 0 |
| Face-only / audio-visual | 0.05738 | [0.05206, 0.06227] | 5,235 | 0 |

The estimator is the unbiased squared L2 distance between the two categorical
vote distributions for each clip, averaged within actors and then across
actors. Rater sets for the same clip do not overlap between paired modes in
this TRAIN split, satisfying the estimator's independent-vote condition for
these comparisons. The 95% intervals use 1,000 actor-cluster bootstrap draws,
seed 17, from 64 TRAIN actors. This is uncertainty within this exposed TRAIN
corpus, not a validation or audit interval.

## Repeat resolution and support

- Pinned CREMA-D revision: `1658cd342dff90010aa843eaeebd53610a08b1dc`.
- Response file: `finishedResponses.csv`, 22,128,564 bytes, Git blob SHA-1
  `aa3f2d9cd65eeccd65c3ea643bed42e0d41c3d29`, SHA-256
  `5eab9668f6adc2666b0179ae80553a50a5172dbc9812e582cd0ffa7bc0dd237e`.
- TRAIN actor split: 64 actors; actor-ID hash
  `afa23991930caa197bdf2470b90e850e87cc485a16b896440d1a1df9ce65d515`.
- The CSV contained 154,439 rows for those TRAIN actors. Two later repeated
  rows were excluded from the main vote targets, leaving 154,437 first
  responses. One of those two later responses disagreed with its first rating.
- All 5,235 video/audio stems had vote support in all three modes. Per-clip
  support ranged from 6 to 12 ratings, with median 10; between 5,213 and 5,216
  clips per mode had at least eight ratings.
- Non-TRAIN rows were skipped before response-label or rater-ID access: 65,249.
- No raw IDs, clip names, response labels, or individual vote records were
  written to the receipt.

## TRAIN label agreement and ambiguity

The same first-response TRAIN vote rows were also summarized per clip and
mode. This measures annotation concentration, not model accuracy. Mean
clip-macro majority share was `0.624` for voice-only, `0.694` for face-only,
and `0.720` for audio-visual. Mean normalized six-class vote entropy was
`0.483`, `0.400`, and `0.367`, respectively (0 is unanimous; 1 is maximally
spread over six labels). Voice-only had 463/5,235 clips with a tied plurality
and 207 unanimous clips; face-only had 322 ties and 653 unanimous clips;
audio-visual had 292 ties and 719 unanimous clips. Each clip had 6–12 votes,
so these summaries retain the varying support rather than treating the vote
share as equally precise for every item.

Nominal Krippendorff alpha across TRAIN ratings was `0.268` for voice-only,
`0.447` for face-only, and `0.486` for audio-visual. This is the pooled,
chance-corrected nominal agreement estimate over ratings within clips; no
confidence interval was computed for alpha. It reinforces the concern that
hard audio labels are noisier in this source, while remaining a TRAIN-only
annotation diagnostic rather than a ceiling estimate for any model.

The labels are less concentrated for voice-only in this TRAIN split, which
is a material data-quality limitation for any hard-label audio objective. At
the same time, the between-mode target-distribution differences remain, so
the result is not explained by equal targets with only a modality change.
These are descriptive summaries of exposed TRAIN annotations: they do not
identify whether disagreement reflects ambiguous performances, annotator
reliability, or audio quality, and cannot establish model capability or
multimodal fusion benefit.

The primary study states that three clips in each mode were repeated for
consistency and that the first rating contributes to the dataset, while the
later rating checks consistency ([Cao et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618/)).
The publisher README calls `pos` the original log-file order. The new audit
uses that explicit order, requires each duplicate key to belong to one
session, and fails closed if positions tie or the same key crosses sessions.
This is a transparent reconstruction of the paper's rule for these TRAIN
targets; it does not change the source CSV or assert that the publisher
intended its cleaned file to contain the remaining duplicates.

## Reproducibility and boundaries

- Script: [`audit_crema_d_train_mode_targets_first_response.py`](../../scripts/audit_crema_d_train_mode_targets_first_response.py).
- Focused tests: [`test_audit_crema_d_train_mode_targets_first_response.py`](../../tests/test_audit_crema_d_train_mode_targets_first_response.py), plus the prior mode-target and repeat-reconciliation tests.
- Reproduction command: `python -m scripts.audit_crema_d_train_mode_targets_first_response --output <new-empty-output-path>`.
- Script SHA-256: `9368a27ac65a81981e167f9e15f0f9e2d8a3a62f1a496aa4de3af979ae8f50cf`.
- Test SHA-256: `d26592ab71016445a1dc0badf6b331442ade522a755a8da05a60be6bee6bf544`.
- External aggregate receipt:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\crema-d-train-mode-target-first-response-20261207-attempt-03\result.json`
  (SHA-256 `40AA7AD8F698F5B8D4BB4305404A382E0DC7DE933C1C763681DB5A1101BFB104`).
- No validation/evaluation target labels, media, model weights, GPU, or sealed
  audit were accessed. No model fitting occurred.
- No target row was edited in the source; repeat resolution was applied only
  in memory for this separately named diagnostic.

## Label-code clarification

The pinned README and
[`tabulateVotesV2.r`](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/tabulateVotesV2.r)
name source response code `N` “Neutral” and place it in the fifth output
column. The original paper's survey-protocol text instead says the rater could
select one of five emotions or “No Emotion”. The stored output class is
therefore explicit as source-native `N`; its exact natural-language equivalence
to the form option remains unresolved because the original form/codebook was
not retrieved. This is distinct from the actor-intended `NEU` filename code.
Retain `N` without relabeling in any replication. See the [label-semantics
correction](R2_CREMA_D_LABEL_SEMANTICS_CORRECTION_20261207.md). Licensing and
validation-size limits also remain open.

## Interpretation and remaining gates

The result supports the data-side hypothesis that input-mode changes can
change the human supervision distribution even when clips share the same
underlying performance. The difference is largest for voice-only versus
face-only and smallest for face-only versus audio-visual. This is consistent
with audio and visual cues changing perceived emotion; it does not establish
that fusing them improves the ground-truth target.

CREMA-D is still a single subjective emotion-perception task with 64 TRAIN,
9 validation, and 18 evaluation actors. It cannot establish broad Decision
quality, temporal reasoning beyond short acted clips, or the user's proposed
speech/drawing/motion/prediction multi-output architecture. The validation
group count is small, so any future fitted result would need wide uncertainty
and explicit actor-level controls. Source/data/model-weight license
implications and whether these two cleaned-table residuals match the intended
repeat assignment slots still need source-level confirmation. No CREMA-D
fitting is admitted by this audit.
