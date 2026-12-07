# OpenMarcie source/task screen — 2026-12-07

## Decision

`REVIEW_NOT_ADMITTED_FOR_PATH_A_FIT`. OpenMarcie is the closest new public
source found so far to the proposed shared latent with distinct action,
caption, and cross-modal objectives: it aligns video, inertial sensors,
instrumental audio, text annotations, and action labels. This is a promising
**narrow industrial activity** study, not a general supplied-option Decision
benchmark or a four-modality result.

Do not download the corpus or start a fit yet. The four public Kaggle parts
report `CC BY-SA 4.0`, while the official GitHub `Apache-2.0` file applies to
code; the implications of the data's share-alike license for this product
model's outputs/weights are not resolved here. The participant-grouped split
claimed by the paper is not reproducible from the released code or metadata
reviewed. The Kaggle list and detail APIs also disagree on the sum of part
sizes by 174.09 GB. Full data are far beyond current local free space.

## Pinned source and rights

- Official project page: [OpenMarcie CVPR 2026](https://hymalaidfki.github.io/OpenMarcieCVPR/).
- Official paper: [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Bello_OpenMarcie_Dataset_for_Multimodal_Action_Recognition_in_Industrial_Environments_CVPR_2026_paper.pdf).
- Official code repository, pinned `main` revision: `fd72cf1ff11961520aafebc1f52587fd5bc2e74f`.
- Pinned repository README SHA-256: `df4fb37d5c792a0457fb38cc2b06a6cd5ff1fe636d128be433c270ec1ed2c2c6`.
- Pinned repository LICENSE SHA-256: `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6`.
- Code repository declares Apache-2.0. Kaggle metadata for all four dataset parts declares CC BY-SA 4.0. These are separate works and licenses.
- The paper states participants signed an ethical agreement and that faces were blurred; released audio contains instrumental components after voice removal. This is useful privacy context, not a substitute for reviewing the dataset license scope and consent for model training.
- The project page lists both Kaggle downloads and a DFKI-hosted access page. No credentials, access agreement, or dataset terms were submitted or accepted.

## Data and task evidence

The paper describes 37+ hours, 36 participants across two settings (12 bicycle
assembly participants and 24 valid 3D-printer participants), synchronized
camera and wearable signals, and more than 200 channels. Its benchmarks include
12-class activity recognition, open-vocabulary captioning, and cross-modal
alignment. The paper reports subject-disjoint splits for activity recognition,
but the exact subject-to-split assignments were not present in the code or
metadata inspected here.

Label provenance differs by setting. Scenario A action segments were manually
annotated from an exocentric view using verb/object/tool labels. Scenario B
uses an observer narration, Whisper transcription, and a DeepSeek/GPT pipeline
to convert descriptions into hard action labels. The paper's consistency
checks are not an independent inter-rater audit. Published results are macro
F1, caption similarity, and retrieval metrics; they are not calibrated
supplied-option Decision accuracy/NLL/Brier/ECE.

The audio stream has speech removed and retains instrumental/environmental
sound. It can probe sound-action cues, but cannot supervise speech generation
or test listening to natural user speech. No drawing/image-generation target
is described. The data can at most test a bounded video/audio/sensor/text
activity task; it cannot establish the product's text/image/audio/video
quality targets.

## Version and size reconciliation

Kaggle's public `datasets/view` metadata reported the following current
versions and `totalBytes` values:

| Part | Kaggle ref | Version | Detail API bytes |
|---|---|---:|---:|
| OpenMarcieA_Main | `openmarciea/openmarciea-again` | 14 | 197,089,042,550 |
| OpenMarcieB1 | `hymalaibello/openmarciescenariobpart1` | 15 | 171,173,429,024 |
| OpenMarcieB2 | `openmarciebpart2/openmarcieb2` | 14 | 214,184,101,020 |
| OpenMarcieB3 | `openmarcie3/openmarcieb3` | 11 | 182,935,259,074 |
| **Total** |  |  | **765,381,831,668** |

The same-day Kaggle `datasets/list?search=OpenMarcie` response listed 591,290,808,729
bytes across the same four records, a difference of 174,091,022,939 bytes.
The API size semantics or metadata versions may differ; the discrepancy is
unresolved. The publisher description says `Vol1_ScenarioA` is housed in B3
because there was no room in the first partition. Therefore Kaggle part names
are not a verified subject split. No complete file inventory was downloaded;
only the first 20 file-path metadata entries of part A were observed, totaling
4,528,911,000 bytes on that page.

At the time of this screen, C: had 2,090,323,968 bytes free and D: had
43,784,278,016 bytes free. No archive, annotation payload, embedding, or media
was fetched. A justified small subset and its group-safe split have not been
established.

## Released code and split audit

The pinned GitHub repository contains code but no corpus or pretrained model.
Its `fixedwindowloader.py` reads precomputed `.pt` files from a supplied
directory; training examples use externally prepared `train` and `val`
folders. The classifier training script hard-codes
`E:\\precomputed_data\\train` and `E:\\precomputed_data\\val`. The public
code does not generate a participant-grouped split, publish split IDs, or
assert that subject/session/scene groups are disjoint. Its train/validation
feature files are outside this repository. Thus the paper's subject-disjoint
claim cannot be verified from the released implementation alone.

## Relevance to the proposed branches

If rights, storage, and group separation are resolved, the most defensible
Path A experiment would retain frozen audio/video/sensor feature encoders,
compare a simple shared temporal readout against a small time-aware shared
latent, then attach separate heads for (1) multi-label activity recognition,
(2) a clearly sourced future-action target, and (3) caption semantics only
where its annotation provenance is appropriate. Measure each head's own
baseline and simple prior, per-head loss/metrics, input-shuffle controls, and
gradient cosine at the shared latent. Add cross-attention only if token/time
alignment improves held-out participant decisions over the matched simple
fusion. An ensemble is a later prediction-level comparison only if separately
trained candidates have complementary errors on untouched groups.

The 36-person cohort is below the project's provisional 200-independent-group
quality screen. Even if admitted, it could be an exploratory architecture
probe, not a high-confidence product-quality claim. Reusing the paper's
published splits/results also cannot create a blind audit.

## Work performed and limits

Pinned and read official project/paper/code metadata; checked public Kaggle
dataset license, version, and size metadata; cloned only the 393,252-byte
official code repository into a temporary source-screen directory and verified
its commit. No dataset files, annotations, media, models, or hidden/test labels
were opened. No model, GPU, training, inference, or sealed-audit evaluation
was used. No existing run, checkpoint, worktree, or data was changed.

## Sources

- [Official OpenMarcie project and download links](https://hymalaidfki.github.io/OpenMarcieCVPR/)
- [Official CVPR paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Bello_OpenMarcie_Dataset_for_Multimodal_Action_Recognition_in_Industrial_Environments_CVPR_2026_paper.pdf)
- [Pinned code README](https://github.com/HymalaiDFKI/OpenMarcie/blob/fd72cf1ff11961520aafebc1f52587fd5bc2e74f/README.md)
- [Pinned code LICENSE](https://github.com/HymalaiDFKI/OpenMarcie/blob/fd72cf1ff11961520aafebc1f52587fd5bc2e74f/LICENSE)
- [Kaggle A metadata](https://www.kaggle.com/datasets/openmarciea/openmarciea-again)
- [Kaggle B1 metadata](https://www.kaggle.com/datasets/hymalaiBello/openmarciescenariobpart1)
- [Kaggle B2 metadata](https://www.kaggle.com/datasets/openmarciebpart2/openmarcieb2)
- [Kaggle B3 metadata](https://www.kaggle.com/datasets/openmarcie3/openmarcieb3)
