# Social IQa annotation and split quality addendum — 2026-12-08

## Disposition

`RETAIN_AS_NARROW_TEXT_DIAGNOSTIC; DO_NOT_RETUNE_OR_USE_AS_95_PERCENT_GATE`.

This addendum reconciles the existing Social IQa readout with the dataset's
primary paper. It changes no split, model, checkpoint, prediction, or metric,
and it does not reopen the official test set or project sealed audit.

## Data construction and split evidence

The primary paper describes 37,588 three-option questions: 33,410 train,
1,954 dev, and 2,224 test. Contexts were generated from ATOMIC events, and the
publisher assigned each context to the partition of its originating ATOMIC
event. The paper describes this as a source-event-grouped publisher split.
The released Social IQa rows used by this project do not include the source
event ID, so the grouping rule cannot be independently recomputed from the
local examples.

The project's seed-17 internal train-only split groups exact NFKC-normalized
contexts. Its zero exact-context and normalized-example overlap checks are
valid, but they do not prove ATOMIC-event disjointness: paraphrased contexts
from one source event could cross that derived split. Therefore the internal
validation result is a development estimate with a weaker grouping guarantee
than the publisher split. Do not interpret the difference between the two
scores as an isolated model-capacity effect.

## Label quality and task ceiling evidence

The authors collected candidate answers through several crowdsourcing stages.
Training tuples were checked by three workers; dev and test tuples received a
second check by five workers. The final set retained items with a majority
answer and discarded items without a majority. The paper reports Cohen's
\(\kappa=0.70\) for the answer-annotation agreement task. In a separate
sample of 900 items per split, human accuracy was 87% on dev and 84% on test.

These human measurements are not a universal ceiling, but they show that this
particular social-inference benchmark is not an appropriate 95–98% acceptance
task. A high product target must be evaluated on objectively decidable tasks
whose annotation reliability supports that target; benchmark accuracy must not
be raised by dropping ambiguous cases after observing model predictions.

## Existing results and interpretation

- Existing frozen MiniLM-L6 scorer: 53.81% Accuracy on the 6,659-example
  context-grouped internal validation, selected at epoch 8.
- The one-time official public-dev audit: 43.40% Accuracy on 1,954 items.
- The official dev labels are exposed in this project. The official test labels
  remain unopened.
- The 10.41-point gap is descriptive, not a causal estimate. In addition to
  source-group differences, the publisher reports a second annotation pass
  and adversarial filtering on dev/test. No model or data change is justified
  from that gap alone.

Do not train another encoder, select a different checkpoint, or tune prompts,
options, or calibration against either Social IQa validation set. A future
text-quality experiment needs a fresh, source-grouped task cohort and a
predeclared task-specific target; this dataset remains only a narrow diagnostic.

## Access and provenance

- Primary paper: [Social IQa: Commonsense Reasoning about Social
  Interactions](https://aclanthology.org/D19-1454/), DOI
  `10.18653/v1/D19-1454`; the cited v3 PDF is
  `https://arxiv.org/pdf/1904.09728`.
- Local source and split audit: [`R2_SOCIAL_IQA_SOURCE_SCREEN_20261123.md`](R2_SOCIAL_IQA_SOURCE_SCREEN_20261123.md).
- Existing readout result: [`R2_SOCIAL_IQA_MINILM_READOUT_RESULT_20261123.md`](R2_SOCIAL_IQA_MINILM_READOUT_RESULT_20261123.md).
- Existing one-time public-dev audit: [`R2_SOCIAL_IQA_PUBLISHER_DEV_AUDIT_20261123.md`](R2_SOCIAL_IQA_PUBLISHER_DEV_AUDIT_20261123.md).
- This addendum used the publisher paper and existing reports only. No dataset
  records, predictions, model, GPU, validation labels, test labels, or sealed
  audit were newly opened or evaluated.
