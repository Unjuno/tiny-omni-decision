# NLVR train metadata quality audit — 2026-12-07

## Decision

Keep this source at `REVIEW_NOT_ADMITTED_FOR_MODEL_FIT`. The pinned train
metadata offers a useful synthetic text/image Decision task and its publisher
states CC BY 4.0 for the original synthetic images, structured
representations, and annotations. However, the train-only metadata audit found
strong dependence on original presentation position, contradictory labels on
repeated canonicalized inputs, and no writer identity for a writer-held-out
split. Do not use a score on the current generated development split as visual
reasoning quality evidence.

This was a metadata-only audit. No PNGs, publisher development/test data, model
weights, GPU, or sealed audit were accessed. No model was fitted.

## Provenance and scope

- Repository: `lil-lab/nlvr`, pinned at
  `18924841aa96d519cfb8584f0945350f07a6d860`.
- Input was only the official `nlvr/train/train.json` metadata JSONL from that
  revision; its SHA-256 is
  `4232e234aa1a9765206c578e60b370230d9ec07517a2b0d8973acc0176c399e2`.
- The accompanying tree listing SHA-256 is
  `5fa9a75f59d80d592ded36dc5c7208674f0ca9c6e18740cbd8c81d4c3a61ef2e`. It
  describes 74,460 train PNGs / 217,752,653 bytes, but no image payload was
  fetched or inspected.
- Official README says identifier suffix `m` means original presentation
  position (`0=A`, `1=B`, `2=C`, `3=D`) and recommends grouping original
  presentations and image permutations to avoid leakage. It also states CC BY
  4.0 for the original synthetic NLVR data. See the
  [pinned corpus README](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/README.md)
  and [pinned licensing README](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/README.md).
- Only the publisher `train` split was examined. Public/hidden test and
  publisher development labels were not loaded.

The metadata audit and its fixed split assignment are external artifacts at
`C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\audit.json`
(SHA-256
`cef793423f7fe63294e4368d66e55e2de1d87ba5e44100fd92b37a53c5de7442`). The
sample assignment hash is
`cc55372fd58793601134709adfab4303b62206362d6c5b028f4990d731a2dd34`. The
audit grouped numeric parent IDs, normalized sentence text, canonicalized
three-box structured representations, and all six exact image Git blob IDs.
It reports zero cross-split overlap for those keys, with 10,786 train rows in
1,298 components and 1,624 development rows in 301 components. The largest
component contains 985 presentations. This is a development split constructed
from publisher train, not a new publisher validation set. Writer identity is
absent from the source fields.

## Findings

| Check | Train | Generated development |
|---|---:|---:|
| Rows | 10,786 | 1,624 |
| `true` / `false` | 6,082 / 4,704 | 914 / 710 |
| Train-fitted position-only accuracy | 85.76% | 84.42% |
| Train-majority accuracy | 56.39% | 56.28% |
| Position-rule gain over train-majority | +29.37 pp | +28.14 pp |

The per-position train counts fit the rule `m=0,1 → true; m=2,3 → false`;
it reaches 84.42% on the fixed generated development rows. The position is
metadata and is not an allowed model input, so this is **not** a claimed
achievable model score. It does show that the source label distribution is
strongly coupled to the original presentation slot. Any future evaluation
must explicitly exclude IDs/order from model inputs and include a
position-balanced or order-counterbalanced diagnostic before attributing
performance to visual grounding.

The canonicalized audit reports 11 exact-sentence + canonical-scene keys with
both labels; two also collide under the ordered three-box representation.
The two ordered collisions were checked directly in the source JSONL. In each,
the sentence and ordered `structured_rep` are exactly equal, while the two
rows have opposite final labels and different single validators:

| Source IDs | Sentence | Labels / recorded validators |
|---|---|---|
| `2938-1`, `2938-2` | “The bases of the three towers are all the same.” | true (`r7`) / false (`r5`) |
| `2274-1`, `2274-2` | “There is 1 yellow block” | true (`r2`) / false (`r0`) |

The pinned tree metadata reports three shared PNG Git blob IDs for each pair.
This is direct evidence of unresolved annotation disagreement on repeated
metadata-identical inputs; it is not enough to determine which label is
correct. The other nine canonicalized collisions have differing ordered box
representations and may depend on box order, so they must not be called label
errors without semantic/image review. Before a quality fit, either obtain an
independent adjudication or exclude the exact repeated-input pairs under a
predeclared rule, then re-audit the source-group split.

Each row has one recorded `evals` judgment, and all 12,410 judgments match the
final `label`. That provides no inter-rater agreement estimate. Ten evaluator
IDs appear in both generated train and development; the split is not
evaluator-held-out. This is another reason not to call the development cohort
independent human-label validation.

## Reproduction

The compact aggregate output is
[`R2_NLVR_TRAIN_POSITION_AUDIT_20261207.json`](R2_NLVR_TRAIN_POSITION_AUDIT_20261207.json).
The script reads only JSONL metadata and the saved split assignment:

```powershell
python scripts/audit_nlvr_train_position_shortcut.py `
  --train-jsonl C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train.json `
  --audit-json C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\audit.json `
  --output C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\position-shortcut-recheck.json
```

The script validates ID/split coverage and uniqueness, fits the per-position
majority rule on generated train only, and reports its held-out development
accuracy alongside the train-majority baseline. It does not inspect media or
select a model.

## Next data gate

Before using NLVR for Path A quality work:

1. Keep sample ID, presentation position, row order, and source split metadata
   out of all model features; verify this at the serialized-input boundary.
2. Resolve the 11 structured label conflicts using source images plus the
   publisher's exact image mapping, or freeze a conservative exclusion rule
   before model fitting.
3. Make a position-balanced, parent-grouped evaluation cohort and report its
   class counts; keep the current generated development set as exploratory
   only.
4. Do not describe the current split as writer-independent: writer identity
   is missing and evaluator IDs cross the split.
5. Use this synthetic task only for a narrow image+text Decision pipeline
   check. It cannot establish natural-image, audio, video, sensor, or general
   world-representation quality.

Until those checks pass, prioritize reliable source labels and independent
groups over BERT-family or fusion-architecture expansion.
