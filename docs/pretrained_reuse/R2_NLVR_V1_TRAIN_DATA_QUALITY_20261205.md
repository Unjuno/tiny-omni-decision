# NLVR v1 TRAIN data-quality audit (2026-12-05)

## Decision

**Potential narrow image+text Path A diagnostic; not yet admitted for fitting.**
NLVR v1 is a binary visual-reasoning task over synthetic images and crowd-written
sentences. The pinned publisher README explicitly applies CC BY 4.0 to the
original NLVR images, structured representations, and annotations. The current
TRAIN-only screen supports a reproducible leakage-resistant split, but the
training labels contain unresolved contradictions and the source does not
expose writer identities. No feature extraction or model fitting is justified
until these limitations are carried into a frozen protocol.

## Pinned source and scope

- Repository: `lil-lab/nlvr`, revision
  `18924841aa96d519cfb8584f0945350f07a6d860`.
- Publisher license statement: original NLVR synthetic images, structured
  representations, and annotations are CC BY 4.0; NLVR2 image rights are
  explicitly separate.
- TRAIN annotation file: 10,434,205 bytes, SHA-256
  `4232e234aa1a9765206c578e60b370230d9ec07517a2b0d8973acc0176c399e2`.
- TRAIN-only Git tree object:
  `59c841ba74f0182b85c428e97f6f4b69c8846ffd`; the complete API response is
  17,260,829 bytes, SHA-256
  `5fa9a75f59d80d592ded36dc5c7208674f0ca9c6e18740cbd8c81d4c3a61ef2e`.
- The TRAIN tree declares 74,460 PNGs / 217,752,653 bytes, or 12,410 `k=0`
  images / 36,276,723 bytes. These sizes come from Git tree metadata; no PNG
  content was fetched or decoded.
- Only the official TRAIN JSONL and its TRAIN image-tree metadata were read.
  Official development/test data, publisher test labels, sealed audit data,
  model weights, image pixels, and existing feature caches were not read.

## Frozen group split

The audit used seed 17. The official `identifier` is `n-m`; the numeric `n`
prefix keeps examples originally presented together in one atomic group, as
specified by the publisher. To block additional reuse, the audit unions these
groups when they share a case-folded normalized sentence, the same three-box
structured scene (object order ignored; box order ignored for leakage checks),
or any of the six exact PNG Git blob IDs. The PNG IDs are source tree object
identifiers, not locally recomputed image hashes.

The resulting closure has 1,599 components from 3,163 original presentations.
The largest component contains 985 presentations / 3,869 rows, so rows are not
independent observations. The deterministic hash split assigns 1,298 components
to train and 301 to development:

| Split | Rows | Presentations | Components | True rows | False rows | Components with both labels |
|---|---:|---:|---:|---:|---:|---:|
| Train | 10,786 | 2,748 | 1,298 | 6,082 | 4,704 | 1,172 |
| Development | 1,624 | 415 | 301 | 914 | 710 | 265 |

Cross-split overlap is zero for sample ID, original presentation ID, normalized
sentence, canonical scene, and exact PNG Git blob ID. The sample-to-split
assignment SHA-256 is
`cc55372fd58793601134709adfab4303b62206362d6c5b028f4990d731a2dd34`.
This split prevents the measured forms of example leakage; it does not prove
that 301 components correspond to 301 independent writers or populations.
The TRAIN schema has no writer/author/participant ID. Its `evals` map contains
exactly one validation entry per row and 11 validator IDs in total, so
inter-rater reliability cannot be estimated from TRAIN.

## Label and task audit

- TRAIN has 12,410 unique rows: 6,996 `true`, 5,414 `false`.
- There are 2,166 normalized sentence forms; 1,965 appear with both labels
  across different scenes. This makes text-only shortcut controls necessary.
- Eleven exact sentence + canonical-scene keys have both labels. Two are
  direct internal contradictions: `2274-1` / `2274-2` and `2938-1` /
  `2938-2` have identical ordered structured inputs and identical sentences
  but opposite labels. Each row has one validator, and each validator agrees
  with that row's label; the paired annotations still cannot both be correct.
  The other nine keys differ in box order. The publisher's original paper
  describes checking label invariance under the six box permutations, so all
  11 require explicit accounting. No example was removed or relabeled.
- The publisher documents a two-stage crowdsourcing task and describes the
  binary target as whether a natural-language statement is true of the
  synthetic visual input. This is a useful narrow text+image task, not a
  natural-image, temporal, audio, sensor, or general-purpose Decision result.

The contradiction counts are an automatic metadata/structured-scene screen,
not a human adjudication. Before fitting, review the 11 TRAIN cases against
the exact rendered inputs and source procedure without using publisher
development/test data. Preserve every case in the exported manifest and
report whole-set and contradiction-subset metrics. If the target remains
ambiguous, keep that ambiguity visible rather than resolving it by deleting or
rewriting examples.

## Next gate

If the contradiction and label-provenance review is acceptable for a narrow
diagnostic, freeze this split and compare on the same development IDs:

1. statement-only;
2. image-only with a fixed neutral query;
3. image+statement;
4. shuffled or replaced images as a visual-grounding control.

Use the supplied binary options `[false, true]` and report Accuracy, NLL,
Brier, ECE, group-level uncertainty, and the 11-case subset. Keep all six
permutations inside their source component and test permutation consistency.
Do not claim writer-independent generalization from this corpus, use its
official dev/test splits, or treat it as evidence for four-modality quality.

## Reproduction and artifacts

- Audit code: `scripts/pretrained_reuse/audit_nlvr_train_quality.py`.
- Tests: `tests/test_audit_nlvr_train_quality.py`.
- Command and source details are in
  [`nlvr-v1-train-data-quality-20261205.json`](../../manifests/pretrained_reuse/nlvr-v1-train-data-quality-20261205.json).
- Local inputs and complete split/conflict receipt remain outside Git at
  `C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\`.
- No model, GPU, paid compute, official evaluation split, or media payload was
  used.

## Primary sources

- [Pinned NLVR repository README and license](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/README.md)
- [Pinned NLVR TRAIN format README](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/README.md)
- [Suhr et al., *A Corpus of Natural Language for Visual Reasoning*](https://aclanthology.org/P17-2034/)
