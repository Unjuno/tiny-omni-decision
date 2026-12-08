# AVPS-360 query-conditioned output diagnostic

## Scope

This is a deterministic re-analysis of the already-saved source-TRAIN
out-of-fold predictions from the AVPS-360 Path A probe. It tests whether a
fixed head's predicted sector responds to different sound-class questions
about the same five-second audio/video window, and whether it answers both
questions correctly. It is a development diagnostic, not a blind evaluation.
No fitting, calibration, checkpoint selection, data acquisition, GPU use, or
label change occurred.

The inputs are pinned by SHA-256:

- TRAIN examples: `1f6d0dfc6288066d42106a933e57fd0bacef3145fce4b86b932f6531605b69b1`
- OOF predictions: `d432e00ceb1ae8f4393761084cabb8807f50f886ebffd4272be3fdb147f6fb56`

The analysis script rejects non-TRAIN examples, incomplete or duplicated
prediction coverage, target mismatches, unknown arms, and invalid probability
vectors. Tied maximum target sectors count as correct. The primary subset
contains pairs whose sets of tied target modes are disjoint; a stricter
full-support-disjoint subset is also retained as a supplementary count.

## Results

There are 2,606 examples in 1,679 windows. Of these, 778 windows contain
multiple queries, yielding 1,081 within-window query pairs. There are 759
pairs with disjoint target-mode sets and 667 with fully disjoint target
supports.

| Saved OOF arm | Top sector changed across the 759 pairs | Both queries' top sector in target mode | Both in target support on 667 stricter pairs |
|---|---:|---:|---:|
| Audio only | 622 (81.9%) | 7 (0.9%) | 6 |
| Video only | 548 (72.2%) | 68 (9.0%) | 57 |
| Audio + video | 539 (71.0%) | 25 (3.3%) | 21 |

The result shows that the frozen predictions often change with the query, but
query sensitivity alone is not reliable task performance. Video-only has the
highest both-query correctness of these three saved arms, while additive
audio-video fusion is lower. This agrees with the broader Path A finding that
simple addition did not establish useful audio-video complementarity for this
task. It does not determine whether a learned cross-attention/gating module or
separate output losses would help on better data.

## Interpretation limits

- All examples are from source TRAIN and the predictions are grouped OOF;
  model development has already used this source. This is not a fresh or blind
  test.
- Query pairs from one window and recording are correlated. Counts are
  descriptive and are not independent-sample confidence intervals.
- The task is narrow: predict an eight-sector distribution for the visible
  person associated with a sound-class query. It does not test speech,
  drawing, motion generation, general world prediction, or generic multimodal
  decision quality.
- The result is evidence that the task requires query-conditioned outputs and
  that current saved fusion is weak. It is not evidence that adding more
  architecture can compensate for limited/biased data. New data must provide
  reliable, rights-cleared targets for multiple outputs on aligned examples
  and independent source groups before a multi-loss architecture comparison.

## Reproduction

From the repository root, with the frozen external artifacts present:

```powershell
python scripts/pretrained_reuse/audit_avps360_query_switch.py `
  --examples C:\CodexArtifacts\pretrained-reuse-r2\avps360-sector-decision-corpus-v1-attempt-03\examples.jsonl `
  --predictions C:\CodexArtifacts\pretrained-reuse-r2\avps360-sector-path-a-v1-attempt-03\oof-predictions.jsonl `
  --output C:\CodexArtifacts\pretrained-reuse-r2\avps360-sector-query-switch-v1-attempt-02\query-switch-result.json
```

The output is created with exclusive mode so an existing attempt is not
overwritten. Focused CPU tests cover TRAIN-only enforcement, tied targets,
target matching, and probability validation.
