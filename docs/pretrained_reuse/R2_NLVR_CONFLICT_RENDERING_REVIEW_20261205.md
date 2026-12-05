# NLVR v1 TRAIN conflict-rendering follow-up — 2026-12-05

## Decision

The 11 same-sentence/same-scene label-conflict groups found in the metadata
screen also match the publisher's rendered TRAIN images. Keep NLVR
`NOT_ADMITTED_FOR_FIT_PENDING_LABEL_PROVENANCE_REVIEW`. This visual follow-up
confirms the conflicts; it does not resolve every proposition's intended
truth value or authorize relabeling/removing examples.

## Pinned scope and execution

- Publisher repository: `lil-lab/nlvr` revision
  `18924841aa96d519cfb8584f0945350f07a6d860`.
- TRAIN JSONL SHA-256:
  `4232e234aa1a9765206c578e60b370230d9ec07517a2b0d8973acc0176c399e2`.
- Complete TRAIN image-tree object:
  `59c841ba74f0182b85c428e97f6f4b69c8846ffd`; pinned tree-response SHA-256:
  `5fa9a75f59d80d592ded36dc5c7208674f0ca9c6e18740cbd8c81d4c3a61ef2e`.
- Prior conflict receipt SHA-256:
  `cef793423f7fe63294e4368d66e55e2de1d87ba5e44100fd92b37a53c5de7442`.
- The frozen scope contains 11 label-conflict groups / 22 TRAIN rows. The
  audit downloaded all six publisher PNG permutations for each row: 132 files,
  259,996 bytes total. Every file matched its pinned Git blob SHA-1 and tree
  byte count. Pillow decoded the images; four contact sheets were retained for
  visual review.
- Rendering receipt SHA-256:
  `94058bbec3a78df80131be5b6572007ec1ef6bd5b3c814c434d9a981250faaa7`.
  Contact-sheet SHA-256 values are in the machine-readable manifest.
- All files remain outside Git at
  `C:\CodexArtifacts\nlvr-train-conflict-review-20261205-attempt-01\`.
  No image, media cache, or evaluation record was added to the repository.

The pinned publisher format README says each TRAIN row contains the final
label and a three-box structured representation, and that each example has
six PNG permutations of its boxes. It also distinguishes the `label` from the
separate `evals` validation field. The audit inspected only those 22 TRAIN
rows and their 132 corresponding TRAIN PNGs. It did not access official
development/test data, sealed audit data, or model weights.

## Findings

Each pair has the same sentence, the same unordered three-box scene, and
opposite final labels. The sentences describe counts or within-tower
properties; none refers to the left/middle/right ordering of the three boxes.
The six PNG permutations preserve the scene while changing box order. This
confirms that the opposite labels are not caused by a missing or mismatched
rendered asset.

| TRAIN IDs | Same ordered structured representation? | Sentence |
|---|---:|---|
| `2063-1`, `2063-2` | No | One tower has 2 blocks of the same colour |
| `2087-1`, `2087-2` | No | There is a tower with 1 blue block and 1 yellow block |
| `2167-1`, `2167-2` | No | There are 3 black blocks |
| `2213-1`, `2213-2` | No | There is 1 tower with a yellow block at the top |
| `2274-1`, `2274-2` | **Yes** | There is 1 yellow block |
| `2938-1`, `2938-2` | **Yes** | The bases of the three towers are all the same. |
| `3296-1`, `3296-2` | No | There is exactly one black block as the base of a tower. |
| `3574-1`, `3574-3` | No | There is a yellow block as the top of a tower with exactly two blocks. |
| `3667-1`, `3667-2` | No | There is one tower with exactly two blocks |
| `3799-1`, `3799-2` | No | one of the tower with two blocks has a black block at the base |
| `3802-1`, `3802-2` | No | there is at least one tower with exactly one block which is of blue color |

For `2274-1` and `2274-2`, the ordered structured representations and
renderings are identical: there is one yellow block among the three boxes,
but the final labels differ. For `2938-1` and `2938-2`, the ordered inputs and
renderings are also identical: all three bases are yellow, but the final
labels differ. These two cases are direct label contradictions. The other
nine pairs have the same box multiset in a different order and a proposition
that is order-invariant; they are also conflicting supervision. This is a
case-selected audit, not an estimate of corpus-wide label error.

The `evals` map contains one validator entry per row in these pairs, and each
validator agrees with that row's final label. Because paired rows have
different validator IDs, that agreement does not independently establish
truth. No examples were dropped or relabeled. An independent source-procedure
and label-provenance review remains necessary before any fit.

## Reproduction

The download/integrity utility is
`scripts/pretrained_reuse/audit_nlvr_conflict_renderings.py`. It accepts only
the pinned TRAIN JSONL, complete pinned image tree, and the prior 11-conflict
receipt; rejects any other IDs; verifies size and Git blob SHA-1; stages output
atomically; and refuses to overwrite an existing destination.

```powershell
python scripts/pretrained_reuse/audit_nlvr_conflict_renderings.py `
  --train-json C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train.json `
  --train-tree C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train-tree.json `
  --audit-receipt C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\audit.json `
  --output-dir C:\CodexArtifacts\nlvr-train-conflict-review-20261205-attempt-01
```

Primary source references:

- [Pinned publisher format README](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/README.md)
- [Pinned publisher TRAIN annotations](https://raw.githubusercontent.com/lil-lab/nlvr/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/train/train.json)
- [Pinned publisher TRAIN image tree](https://api.github.com/repos/lil-lab/nlvr/git/trees/59c841ba74f0182b85c428e97f6f4b69c8846ffd?recursive=1)

## Effect on the data decision

This strengthens the reason not to fit NLVR yet: the issue is confirmed label
ambiguity/inconsistency, not just possible duplicate rows. It remains a
narrow synthetic image+text visual-reasoning source and cannot support video,
audio, sensor, or broad Omni claims. Multi-head architecture experiments
should wait for data where the additional targets are independently grounded
and the same held-out groups can test their utility.

No GPU, model, fitting, evaluation, sealed audit, or cloud compute was used.
