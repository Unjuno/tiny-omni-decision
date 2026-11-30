# R2 RoboCasa expanded human-demo data quality (2026-12-01)

## Scope and decision

This is a task-specific development study of frozen world representations on
four RoboCasa human-pretraining tasks. It is not a generic supplied-option
Decision benchmark and does not support claims about audio or broad Omni
quality. The data contains video, proprioception, action demonstrations,
instructions, and simulator-derived stages. No audio is present.

The pinned upstream repository is `robocasa/robocasa` at
`e1e5355827e76b937255d252d053017e9a225bbd`. The upstream README at that
revision states CC BY 4.0 for assets/datasets and MIT for code; the source
screen advises checking third-party provenance before redistribution. This
work used the four listed human-pretraining archives locally and does not
redistribute them.

| Task | Archive bytes | SHA-256 | Episodes |
|---|---:|---|---:|
| CloseBlenderLid | 129,208,320 | `43657ad7d0d23c1892221419cf24acf344e5a60db8a9c786f8d3bb1b7d0ab6a9` | 102 |
| NavigateKitchen | 503,367,680 | `14dadc526f8d80ed874a8d38d1fe23da88aca42aa3983db76845015db981cea4` | 256 |
| LoadDishwasher | 319,201,280 | `cb13add8410b5021c5835a8294db20c7e358041238ff065bf9de49f00295d0bd` | 203 |
| StirVegetables | 427,714,560 | `46c3fd0ea4e84308493e20ac0cb0757eb6407a508d791d6d05db7f9a0ea82589` | 253 |

Total acquired archive size was 1,379,491,840 bytes. Archive-member safety
screening found no duplicate member names, unsafe paths, or links. The pinned
registry reports 300 human-pretraining tasks, 50 target tasks, and 34 shared
tasks. This experiment used four pretraining tasks only; it did not use target
archives.

## Split and data-quality findings

A deterministic seed-17 split grouped by `(layout_id, style_id)` has 695 scene
groups: 556 train and 139 validation. Its split hash is
`49335e3cd50a7a4fb24e525099e702f9e9e91934ce66bf1933ce5698ea27302d`; the
frozen split manifest SHA-256 is
`dc6b9ffbd8afd28e7a32e21e83292f45be878948a8d70cf187893ee8c27b347d`.
The sampled windows are 9,846 train rows across 548 scenes and 3,001
validation rows across 137 scenes. Exact video hashing covered 2,442 files:
all hashes were unique, with zero within-split or cross-split duplicate
hashes. These checks establish exact-duplicate separation, not semantic
scene independence beyond the available layout/style grouping.

The 12,847 one-Hz samples contain 15,256 unique sampled frame features and
102 unique instruction strings. Instruction coverage shifts substantially:
CloseBlenderLid and LoadDishwasher each have one shared instruction type;
NavigateKitchen has 13 train / 12 validation types, 12 shared; StirVegetables
has 69 train / 25 validation types, only 7 shared. Eighteen validation-only
StirVegetables instruction types cover 1,001 validation windows. This is a
real language/task composition shift and limits interpretation of pooled
scores.

The train-only action-label audit found task-dependent channel support:
NavigateKitchen varies mainly in action axes 0–2 while the manipulation tasks
mostly vary in axes 5–10 and sometimes binary/control channels. A single
unmasked global action loss therefore does not give each task the same target
semantics. Stage labels exist only for LoadDishwasher and StirVegetables and
are simulator-derived, not independent human correctness judgements. Their
training vocabulary has eight numeric IDs with repeated task-local names.
Validation stages are masked when absent from the train-only vocabulary.

Train action rows by task are CloseBlenderLid 1,142; LoadDishwasher 3,022;
NavigateKitchen 1,698; StirVegetables 3,984. Validation rows are respectively
325, 845, 499, and 1,332. Stage labels cover 7,006 train and 2,177 validation
windows. Aligned next-query DINO targets cover 9,212 train and 2,832
validation windows (94.37% of validation); alignment is constrained to the
same task, episode, scene, split, and future timestamp.

## Reproducibility artifacts

All data, features, checkpoints, and per-example outputs remain outside Git
under `C:\CodexArtifacts\pretrained-reuse-r2-local\`.

- Pinned source: `robocasa-expanded-pretrain-data-20261201-attempt-02`.
- Frozen samples: `robocasa-expanded-stage-samples-20261201-attempt-01`;
  config SHA-256 `7439580ea9f2d8d5f5eb00775538fcb936138f6160bfb7bfb81c12175c5854af`,
  records SHA-256 `ab2f026862794c229b83d2d9459e20be27a1fdfaa0cb801db13838b80d67330a`.
- Frozen feature cache: `robocasa-expanded-stage-frozen-features-20261201-attempt-01`;
  cache SHA-256 `b6f1bbf6176bda0e8c0b9b7bc77f7eb4c3cc62cf27521d654f4c1259089445fd`.
- Split manifest SHA-256: `dc6b9ffbd8afd28e7a32e21e83292f45be878948a8d70cf187893ee8c27b347d`.
- Train action-label audit SHA-256:
  `684391070e952839b4aa23f26f37c8803ce66badc98a8fe0a381bf78cc0ab064`.
- Media identity / task coverage audit SHA-256:
  `9e718cf8d518d50f19bf3930c3f6b11c4eb2c5fbeff8f22de760b0decf019dbe`.

### Source-to-fit integrity recheck (2026-12-01)

The earlier `robocasa-expanded-pretrain-data-20261201-attempt-01` directory is
an incomplete retrieval attempt: its four `.tar.partial` files are zero bytes
and its receipt records `CONTENT_LENGTH_MISMATCH`. It is not the source of the
fitted samples. The source named above is attempt-02; its receipt records all
four archives as `VERIFIED`, totaling 1,379,491,840 bytes. The archive
SHA-256s in that receipt match the per-task `archive_sha256` values in the
stage-samples config. The fit summary points to that stage-samples config and
records SHA-256 `ab2f026862794c229b83d2d9459e20be27a1fdfaa0cb801db13838b80d67330a`
for its sample records, matching the frozen stage-samples file. The fit
summary also binds to the reported feature-cache SHA-256 and split hash.
Therefore the failed attempt-01 partials are a retained acquisition failure,
not evidence that the evaluated fit consumed unverified or empty source data.

The full-fit runner read the frozen train and validation samples only. No
publisher target data or sealed audit was loaded. The target archive was not
used. The DINOv2 and MiniLM checkpoints and their parameter counts are recorded
in the results report.

## Data conclusion

This is a substantially larger and more varied RoboCasa pretraining cohort
than the earlier OpenDrawer-only experiment, but it still has a weak target
contract for the desired product. Actions are continuous demonstrations,
stages are simulator-derived, tasks have highly different active channels,
language coverage shifts, and there is no audio. Do not interpret the fitted
readouts as general calibrated option probabilities. The next data gate should
require task-specific, independently valid outcomes/options and enough held-out
scene groups before expanding architecture or fitting more capacity.
