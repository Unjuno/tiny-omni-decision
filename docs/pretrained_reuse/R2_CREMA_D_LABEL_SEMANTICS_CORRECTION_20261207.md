# CREMA-D label-semantics correction — 2026-12-07

## Corrected interpretation

Earlier records alternately called code `N` unresolved or claimed its semantics
were fully resolved. The evidence supports a narrower statement:

- The pinned README and vote tabulator name the source-native response code
  `N` “Neutral”. The tabulator puts it in the `NeutralMeanResp` output column.
- The original paper's survey instructions say crowd raters chose one of five
  emotions or “No Emotion”. The paper separately describes `neutral` as an
  actor-intended expression category.
- The original response form/codebook linking the displayed “No Emotion”
  option to the stored response code was not recovered. Thus code `N` is explicit
  in the released processing schema, but whether its human-facing category
  should be interpreted as “Neutral” or “No Emotion” remains unresolved.

For faithful reproduction, retain the publisher's raw code `N` and the
publisher's tabulated class name as metadata. Do not rename it to `no_emotion`,
collapse it with actor-intended filename code `NEU`, or claim that the survey
response measures actor emotional state. The same six-code vote distributions
may be described as *source-native perceived-response distributions* without
asserting the disputed natural-language alias.

## Data-quality consequence

This clarification corrects wording; it does not admit CREMA-D for fitting.
The residual repeated-response provenance question remains, the actor-disjoint
validation has only nine actors, and the ODbL/DbCL implications for model
weights remain under review. The TRAIN-only mode-distribution statistics in
the existing receipt are unchanged. No annotation rows, labels, splits, media,
features, or model artifacts were changed or reread for this correction.

## Pinned primary evidence

- [Original CREMA-D paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618/),
  especially its survey-option description and distinction between perceived
  response and actor-intended emotion.
- [Pinned README at source revision
  `1658cd342dff90010aa843eaeebd53610a08b1dc`](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/README.md).
- [Pinned tabulation code](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/tabulateVotesV2.r),
  which names the fifth source-code class `NeutralMeanResp`.
- [Existing TRAIN-only first-response result](R2_CREMA_D_FIRST_RESPONSE_MODE_TARGET_RESULTS_20261207.md)
  and [source/task screen](R2_CREMA_D_SOURCE_TASK_QUALITY_SCREEN_20261207.md).

This was a documentation and manifest correction only: no model, GPU, new
labels, held-out labels, or sealed audit were accessed.
