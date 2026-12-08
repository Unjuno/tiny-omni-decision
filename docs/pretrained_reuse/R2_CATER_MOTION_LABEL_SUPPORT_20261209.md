# CATER motion-label support audit — 2026-12-09

## Decision

Do not fit the proposed binary target “did any visible foreground object move
in this eight-frame window?” on these data. Its positive rate is strongly
dependent on window position. A model can exploit that temporal prior, and a
four-window expansion creates highly correlated rows per underlying video.
This result rejects this label contract; it does not reject CATER as a source
or establish any model-quality ceiling.

## Fixed target contract audited

- Source: pinned CATER-with-masks TRAIN from
  `google-deepmind/multi_object_datasets@a32c3bcbb4c75cb7243894d45fb6f226cd906f65`.
- Four windows: frames 0–8, 8–16, 16–24, and 24–32.
- Eight deterministic input frames per window, including both endpoints.
- The binary label is positive only when at least one foreground object has a
  finite world-XYZ displacement greater than `1e-4` between consecutive
  sampled input frames, and that object's foreground mask is visible at both
  sampled endpoints.
- Background channel 0 is excluded; mask channels 1–10 map to object-position
  rows 0–9. Unsampled frame 4 in the first interval is deliberately excluded
  from both input and target so labels cannot leak an unseen frame.
- Options are fixed as `[No, Yes]`. All windows from one underlying video
  must stay in one split. Content hashes are grouping proxies, not canonical
  publisher scene IDs.

## Data support

Three noncontiguous pinned TRAIN shards (0, 50, 99) were streamed and parsed:
1,197 records total. GCS generation, byte count, MD5, zlib completion and each
TFRecord CRC32C passed. No raw shard was persisted. All 1,197 exact video
hashes and initial-state grouping hashes were unique in this sample. These are
TRAIN-only support counts, not performance metrics or an independent test.

| Window | No movement | Movement | Positive rate |
|---|---:|---:|---:|
| 0–8 | 203 / 1,197 | 994 / 1,197 | 83.04% |
| 8–16 | 40 / 1,197 | 1,157 / 1,197 | 96.66% |
| 16–24 | 39 / 1,197 | 1,158 / 1,197 | 96.74% |
| 24–32 | 120 / 1,197 | 1,077 / 1,197 | 90.00% |

All clips had at least one observed foreground transition. When each video is
expanded into four binary examples, 4,788 rows share only 1,197 video groups;
the split unit must remain the video. The strong positive-rate variation by
time window makes this version a poor primary Decision target without a
separately justified task redesign and fresh support audit.

## Reproducibility

- Executable audit: `scripts/pretrained_reuse/audit_cater_motion_task_support.py`.
- Label implementation: `src/tiny_omni_decision/cater_motion_task.py`.
- Focused CPU tests: `tests/test_cater_motion_task.py`.
- Inventory: `C:/CodexArtifacts/pretrained-reuse-r2-local/cater-with-masks-gcs-audit-20261209-attempt-03/inventory.json`
  (SHA-256 `c896696ea24b9a679814b96b36df757789e1794cc4a268aede4d0ad09544673c`).
- Data receipt: `C:/CodexArtifacts/pretrained-reuse-r2-local/cater-motion-label-support-20261209-attempt-03/support.json`.
- Receipt SHA-256: `129c39cdaf91090d5593ad6543191f6fed2303518c75c3558cf80786a1379e76`.
- Source, integrity, and exact label counts are frozen in that receipt; no
  validation or TEST payload, model, GPU, or fit was used.

## Next data step

Keep the full CATER integrity/alignment result, but do not turn this target into
a training run. A replacement task must have a useful target tied to the
visible sampled inputs, enough independent video groups, acceptable label
support across temporal positions, and a group-disjoint train/validation
protocol. Check these properties on data before considering a branch, shared
latent, or additional loss.

### Secondary exact-count target screen

The same pinned TRAIN sample was checked for a more direct target: count the
visible foreground objects at frame 24 from mask channels 1–10, using the
eight RGB frames 17–24 as model input. On 1,197 videos, the observed counts
were `4:22, 5:207, 6:210, 7:194, 8:201, 9:203, 10:160`. This target is
directly derived from exact masks and includes every class 4–10 in this sample;
count 4 is still a minority class (22 clips, 1.84%). It is a better-supported
task candidate than the rejected movement bit, but 1,197 clips are not enough
for a stable seven-class training/evaluation split. The full 39,364-video TRAIN
identity audit suggests enough total source records may exist, but exact
count-label support, external-corpus overlap, and a frozen split must still be
measured before fitting. No model input was run and no quality result exists.

The per-frame count histogram is in the same external receipt (SHA-256
`b2d39563437489d0812541c351de4f1b9c646e2a00770d3b4290ac6ac4c3501a`).
