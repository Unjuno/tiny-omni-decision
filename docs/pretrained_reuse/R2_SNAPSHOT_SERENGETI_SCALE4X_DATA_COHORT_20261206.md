# Snapshot Serengeti 4x training-data cohort

## Purpose

The Path A pilot fit on 2,030 unique events from a train-only metadata pool of
227,538 eligible events. Its 992 count queries represented 0.54% of the
cross-file-agreed count rows for the eight selected species. The pilot also
underrepresented count bins 5–10 within each selected species. This follow-up
changes training sample size while keeping the frozen development questions,
site groups, species, selector, model architecture, and input preprocessing
fixed. It is a data-coverage experiment, not a quality claim.

## Frozen cohort

- Seed 17; same 143 fit / 36 development sites as the Path A pilot.
- Same eight species, event-level grouping, site-stratified round-robin,
  deterministic SHA-256 ordering, human-event exclusion, exact image-path and
  species-set crosswalk, and Dryad/LILA count-bin agreement rule.
- Fit positive and negative presence sample sizes increased from 128 to 512
  per species. Development remains 128 positive and 128 negative per species.
- Fit contains 7,931 unique events, 20,676 unique images, 8,192 presence
  queries, and 3,930 count queries. The previous fit contained 2,030 events,
  5,300 images, 2,048 presence queries, and 992 count queries.
- Development remains exactly 1,990 events, 5,106 images, and 3,040 query
  rows in the same order. Its event-ID hash is unchanged. Fit/development
  event and media identity overlap are both zero.
- The 3,930 count queries are still derived from the selected 512 positive
  examples per species when source count labels agree across files. This
  attempt scales unique data under the existing sampler; it does not yet
  stratify the count bins directly.

The fit still selects eight of 47 species. The train-only metadata coverage
audit finds 3,930/184,069 (2.14%) cross-file-agreed count rows for these
species. Bins 5–10 increase from 82 to 337 fit queries, but their unweighted
mean share within species is still 8.70% versus 10.94% in available agreed
train metadata; all eight species remain below the available share. This
distinguishes added sample volume from a count-bin-balanced sampling policy.
Neither comparison proves that more examples will improve the model.

## Extraction smoke and current status

The expanded cohort passed the existing media-ownership gate and a DINOv2
feature smoke on four events across fit and development. The smoke used the
same pinned DINOv2-small weights (`ae1e99…14be1`), produced finite `[257,384]`
float16 features, and downloaded 2.56 MB across four unique image paths. It
used a separate output directory; the original Path A features and checkpoints
were not touched. The default cohort hash remains pinned to the original
pilot; both feature extraction and training now accept an explicit
`--cohort-sha256` for this separate cohort and verify it before use.

Full feature extraction and model training have **not** started. At the
resource check, the unrelated Orbitune Python process remained alive on the
RTX 3080 and held about 8.3 GiB of GPU memory. It was not stopped or modified.
The small smoke completed while it remained active. No claim is made that full
extraction or training can safely share the remaining VRAM; monitor memory and
stop only this experiment on OOM or numerical failure. No paid compute is
used.

## Planned matched-update comparison

Use the same Path A three-arm model, seed 17, optimizer, batch sizes, loss,
text/image checkpoints, validation rows, metric code, and checkpoint selector.
Set 6 epochs instead of 24 so optimizer-update budgets match the baseline:

| Arm | Baseline (24 epochs) | 4x cohort (6 epochs) |
|---|---:|---:|
| Presence only | 64 × 24 = 1,536 updates | 256 × 6 = 1,536 updates |
| Count only | 62 × 24 = 1,488 updates | 246 × 6 = 1,476 updates |
| Joint | 64 × 24 = 1,536 updates | 256 × 6 = 1,536 updates |

This holds optimizer updates approximately fixed while providing more unique
examples per update and fewer repeats. Select best checkpoints only on the
same already-exposed internal development set. Do not read or score the sealed
audit. Compare the new run with the old baseline on identical development IDs
and preprocessing, and label the result as development-only.

## Artifacts

- Cohort metadata: `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\multitask-pilot-cohort-scale4x-attempt-01\pilot-cohort.json`
- Cohort SHA-256: `6999f4c0c7ac13c0225d5cb8b28a7ac7db8afdcbb0792e41b4fe8dd394173724`
- Four-event smoke: `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\patha-cross-attention-scale4x-smoke-attempt-01\feature-extraction-manifest.json`
- Compact receipt: [scale-4x cohort manifest](../../manifests/pretrained_reuse/snapshot-serengeti-multitask-scale4x-cohort-20261206.json)

The original pilot cohort, feature cache, checkpoints, and results remain
unchanged. The 4x cohort is exploratory and has not been admitted as a product
Teacher or as evidence for general multimodal accuracy.
