# CLEVRER-Humans branch-training data fitness (2026-12-01)

## Disposition

`REVIEW_ONLY_NOT_ADMITTED_FOR_MULTI_OUTPUT_FIT`. This source is promising for
one human-informed, video-and-question explanatory Decision task. It does not
currently provide enough independent task outputs to test the proposed
multi-branch loss architecture, and its apparent unused validation pool is
not yet proven unused. No model was fitted or selected from it.

The proposed shared latent, cross-attention, task-specific outputs, and distinct
losses have already been exercised in several bounded forms in this repository.
The expanded RoboCasa comparison is the closest match to the user's proposal:
it used four task-specific losses on a common representation and compared both
late fusion and cross-attention against an action-only control.

- RoboCasa used video, state, and instruction streams, shared temporal/core
  layers, cross-attention, a Decision output, and separate action/future-state/
  future-video losses. The Decision Accuracy difference was +3.4 points, but
  its scene-bootstrap interval crossed zero; NLL was slightly worse, and both
  future-prediction branches lost to persistence. The train/validation target
  and instruction distribution also had material limitations. See
  `R2_ROBOCASA_SHARED_LATENT_MULTITASK_20261130.md`.
- The larger four-task RoboCasa comparison used 695 `(layout_id, style_id)`
  groups (556 train / 139 validation), 9,846 train windows, and 3,001
  validation windows. It trained action, future state, simulator stage, and
  next-video-feature outputs. Cross-attention multi-output reduced macro
  normalized action MAE to 0.3249 from late-fusion multi-output's 0.3478, but
  the matched cross-attention action-only arm was better still at 0.3189.
  Future-video MSE beat persistence only on NavigateKitchen; it lost on the
  other three tasks. The stages were simulator-derived, action channels meant
  different things across tasks, and validation language composition shifted.
  So this experiment demonstrates that the branches can train, but not that
  their additional losses help the primary decision/action output. See
  `R2_ROBOCASA_EXPANDED_DATA_QUALITY_20261201.md` and
  `R2_ROBOCASA_EXPANDED_MULTIOUTPUT_RESULTS_20261201.md`.
- CLEVRER experiments already compared shared text/video fusion and related
  readouts on scene-grouped video reasoning. Those results were near chance or
  showed no reliable advantage over simpler controls; validation and scenes
  were development-exposed. See `R2_SHARED_TEXT_VIDEO_RESULTS_20261012.md`,
  `CLEVRER_BINARY_REASONING_PROBE_20261011.md`, and
  `CLEVRER_VIDEO_TEXT_CONTROLS_20261011.md`.

These findings do not establish that branching or cross-attention cannot help.
They do show that more capacity, extra heads, or gradient surgery on the same
RoboCasa/CLEVRER task families would not resolve the main uncertainty. The
next fit needs validated, synchronized data with at least two distinct,
observable output targets and a source-grouped evaluation cohort whose prior
exposure is resolved.

## Source and handling

- Source: CLEVRER-Humans Zenodo record 7250812, version 1; its README states
  CC0 and says it uses a subset of CLEVRER and follows CLEVRER's split. The
  original CLEVRER source also states CC0 in its official dataset README.
- Only `README.md` and `train_question.json` were analyzed. The source README
  and train questions are train-split materials. `train_ceg_data.p` was
  downloaded but not unpickled or read.
- `causal_cloze.json` was downloaded and accidentally emitted once by a
  single-line format check before its split scope was established. Its split
  scope is `UNKNOWN`; it is excluded from every count, comparison, fit, and
  validation decision in this report. No validation/test labels or sealed
  audit were intentionally loaded.
- Zenodo-published MD5 checksums match the local files. Full local SHA-256
  values are in the companion manifest.
- No video assets, pretrained weights, or feature caches were accessed for
  this audit. No GPU work was run.

## Train-question checks

| Check | Result |
|---|---:|
| Unique scene/video IDs | 535 |
| Questions | 1,197 |
| Question types | 1,197 explanatory |
| Choices per question | exactly 1 |
| Candidate labels | 618 `correct`, 579 `wrong` |
| Duplicate `(scene, question_id)` keys | 0 |
| Repeated normalized question strings | 232 keys / 448 additional rows |
| Repeated normalized `(question, candidate)` pairs | 11 keys |
| Conflicting labels for repeated normalized pairs | 0 |

Every question is therefore a binary candidate-truth observation, not an
original four-option, one-correct-answer question. A faithful Decision
conversion can put the source question plus candidate statement in the input,
use `[wrong, correct]`, and map the source label to the target. The frequent
question-template repetition and 191 repeated candidate phrases across scenes
make question-only and candidate-only baselines essential. Scene-group splits
are mandatory.

The paper describes a staged annotation pipeline: human-written event-cloze
descriptions, language-model-generated event candidates, then human annotation
of event validity and causal relations. The question file is derived from
these causal-event graphs; the natural-language candidate statements are not
all direct human utterances. The paper reports substantial disagreement
between human causal judgments and CLEVRER's synthetic causal rules, supporting
the value of this source while limiting label equivalence with original
CLEVRER.

## Exposure and sample-size gate

The existing train-exposure inventory recognizes 396 of these 535 scenes in
previously scanned corpus manifests. The other 139 are only **not found in
that scan**, not certified unused: the inventory explicitly describes its
coverage as an upper bound and excludes or omits historical receipts. This
audit does not inspect sealed/audit/holdout sources to close that gap.

There is one output type, one candidate per question, and 535 underlying
videos. It is insufficient for a fair comparison of independently trained
speech, drawing, movement, and prediction branches, or for a meaningful
ensemble of those outputs. It could support a narrow explanatory binary
readout study if exposure review establishes a defensible scene-group split,
but it must not be used to claim multi-output Omni quality.

## Next decision

Keep the existing simple frozen-feature Path A as the reference. Do not add
PCGrad, extra fusion depth, or model averaging based on this source. Continue
the data gate for a rights-cleared synchronized task with multiple measured
targets, per-target simple baselines, and independent source groups. Only then
compare: (1) single shared Decision readout, (2) shared latent with
task-specific output queries/heads and per-task losses, and (3) a fixed
probability ensemble. Record each task separately, input ablations, calibration,
group-bootstrap uncertainty, parameter count, package size, and measured
runtime.

## References

- CLEVRER-Humans NeurIPS Datasets and Benchmarks paper:
  <https://proceedings.neurips.cc/paper_files/paper/2022/file/32fea358f4811ec6d703e8c17028ce1d-Paper-Datasets_and_Benchmarks.pdf>
- CLEVRER-Humans dataset record: <https://zenodo.org/records/7250812>
- Official CLEVRER dataset README: <https://data.csail.mit.edu/clevrer/README.txt>
- Perceiver IO: <https://arxiv.org/abs/2107.14795>
- PCGrad: <https://arxiv.org/abs/2001.06782>
- DreamerV3: <https://arxiv.org/abs/2301.04104>

