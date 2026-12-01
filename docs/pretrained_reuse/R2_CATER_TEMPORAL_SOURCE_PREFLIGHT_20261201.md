# CATER temporal-reasoning source preflight — 2026-12-01

## Disposition

`REVIEW_NOT_ADMITTED_FOR_FIT`. CATER is a promising *synthetic video-only*
diagnostic for temporal composition and object tracking. It is not natural
multimodal evidence and cannot replace the synchronized real-world audio/video
or sensor data still needed for the broader Omni objective. No dataset archive,
video, scene metadata, labels, model weights, or GPU was accessed.

## Pinned source and task fit

- Official code repository: `rohitgirdhar/CATER`, detached at
  `13a19643f1a2fb24e931df25abd74353e4f2fdcb` (remote HEAD observed 2026-12-01).
- The pinned README describes CATER as a diagnostic for compositional actions
  and temporal reasoning, lists primitive action recognition, compositional
  action recognition, and adversarial target tracking, and claims CATER is
  Apache-2.0 licensed. The paper describes synthetic, controllable rendered
  videos and long-term reasoning under occlusion/containment.
- The published task list files are video-level IDs plus labels; the project
  supplies train/validation lists. A future adaptation could use supplied
  candidate statements with a fixed option set, but task-label conversion,
  group identity and leakage controls must be tested before fitting.
- This could diagnose whether a frozen pretrained video representation retains
  temporal evidence on controlled synthetic scenes. It cannot substantiate
  natural video quality or shared audio/video/sensor benefits.

## Availability and reproducibility gates

The pinned generation README points to three Box archives per variant and
requires Blender 2.79b; it says the generator was run through an old Singularity
image. The label-generation script documents a Caffe2-era Python environment
and imports `cPickle`. The current Windows environment is Python 3.11.9 and has
no Blender executable on PATH. The generator was not run and no legacy runtime
was installed.

On 2026-12-01, ordinary HTTP HEAD requests to the official `max2action`
`videos.zip`, `scenes.zip`, and `lists.zip` Box static links returned HTTP 404.
The official Box share page was not accessible through the available read-only
page fetch. No alternate mirror, Baidu link, or access-control workaround was
used. The advertised archive sizes/hashes and a storage-safe subset path remain
unknown. Therefore the data cannot currently pass local acquisition and
integrity preflight.

The repository README states Apache-2.0 for CATER and the pinned LICENSE is
Apache-2.0. The repository also acknowledges building on CLEVR code. The
individual provenance/terms for all embedded Blender scene, shape, and
material assets have not been independently resolved; this is an additional
rights gate before regenerating or redistributing videos.

## Decision and next gate

Do not fit a model or rank checkpoints on CATER at this time. Reopen only if an
ordinary official download becomes available or the upstream owners provide a
reproducible supported generator environment, and the generated asset
provenance, exact bytes, split identity, task conversion, unique scene counts,
baseline heuristics, and local storage budget can be pinned first. If admitted,
keep CATER as a temporal-reasoning diagnostic alongside natural-media results;
never report it as natural video or multimodal quality.

## Reproduction record

Read-only source checkout reused from the earlier attempt:
`C:\\CodexArtifacts\\cater-source-audit-20261127-attempt-01` (same pinned
revision, clean checkout). A duplicate 2026-12-01 source-only checkout was
created before the earlier attempt was discovered. It has the same revision
and README hash, contains no dataset payloads or experiment output, and remains
at `D:\\CodexArtifacts\\pretrained-reuse-r2\\cater-source-audit-20261201`.
An attempt to remove this verified duplicate was rejected by the environment's
automatic review; no deletion occurred. Do not interpret it as a second data
acquisition or experiment.
SHA-256 of pinned source files:

| File | SHA-256 |
|---|---|
| `README.md` | `EC1924CAA09E9DB3A72A445D366B612CF300DA424A282124A559E80D589C3CB4` |
| `generate/README.md` | `41B16EF0ED6D8A1EF70424D3AA3638D475052E112D2EAB33FAB3C91E01005612` |
| `LICENSE` | `1EB85FC97224598DAD1852B5D6483BBCF0AA8608790DCC657A5A2A761AE9C8C6` |
| `generate/launch.py` | `81E189534C49504DA2AE53458F35D69B09271D06B92B4C6E8D28EBFDCEE6E7B9` |
| `generate/gen_train_test.py` | `2A1935BA81988F1A670441CD152B7017852C3D75CC23C2D227BFE2E71A13356C` |

Primary references: [pinned CATER repository](https://github.com/rohitgirdhar/CATER/tree/13a19643f1a2fb24e931df25abd74353e4f2fdcb), [pinned generation instructions](https://github.com/rohitgirdhar/CATER/blob/13a19643f1a2fb24e931df25abd74353e4f2fdcb/generate/README.md), and [CATER paper](https://arxiv.org/abs/1910.04744).
