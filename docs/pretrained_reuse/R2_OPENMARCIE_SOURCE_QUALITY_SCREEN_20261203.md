# OpenMarcie source and label-quality screen — 2026-12-03

## Disposition

`REVIEW_NOT_ADMITTED_FOR_FIT`. OpenMarcie is a strong *technical* multimodal
candidate for video + wearable sensor work, with audio and text streams, but
the current evidence does not meet this project’s data-admission gate. Its
participant count is small for product-quality selection, published results
do not show that adding every modality helps, task-label support has not been
independently checked, and the applicable data-rights scope for model weights
has not been resolved. Do not fit, evaluate, or select a model from it yet.

This is a public-source metadata and paper screen only. No dataset archive,
annotation table, video, audio, sensor stream, checkpoint, or benchmark split
was downloaded or opened. No DFKI or Kaggle login was used; no terms were
accepted; no GPU or model was used.

## Source and release facts

- The official project page describes 37+ hours, 36 participants, synchronized
  egocentric/exocentric video, wearable sensors, and audio. It links to four
  Kaggle parts and separately gives a reviewer/password pair for a DFKI file
  server. This screen did not use that access.
- The official code repository was pinned at
  `fd72cf1ff11961520aafebc1f52587fd5bc2e74f`. Its `Apache-2.0` license is a
  code license and does not itself license data.
- The four linked Kaggle listings each declare `CC BY-SA 4.0` in their public
  page metadata. Their pinned dataset versions, identifiers and declared
  compressed sizes are:

  | Part | Kaggle identifier | Version | Declared bytes |
  |---|---:|---:|---:|
  | OpenMarcieA_Main | 7,391,133 | 14 | 139,274,818,467 |
  | OpenMarcieB1 | 7,387,960 | 15 | 131,915,306,620 |
  | OpenMarcieB2 | 7,389,510 | 14 | 171,538,118,613 |
  | OpenMarcieB3 | 7,389,984 | 11 | 148,562,565,029 |

  Combined declared size is 591,290,808,729 bytes (about 550.7 GiB). These
  are listing values, not verified archive hashes or independently verified
  content sizes. The CC BY-SA declaration is recorded as presented by the
  Kaggle listings; the project’s source-specific grant, provenance for all
  embedded media, and obligations for resulting trained weights have not
  received the required rights review. Treat rights as unresolved for this
  product-directed fit.

## Task and data quality evidence

The paper reports two settings: bicycle assembly/disassembly with 12
participants and 3D-printer assembly with 24 valid participants. It reports
37+ hours and 36 total participants, but that is far below the roadmap’s
provisional 200-independent-group screening floor. The paper says its HAR
evaluation uses subject-disjoint splits. This screen did not independently
reconstruct split membership, count groups per class, or establish whether the
same people occur across the two settings.

The dataset offers useful task-aligned signals: egocentric and exocentric
video, IMU and other wearables, text narrations, and audio. The audio is
instrumental-only after speech removal, so it is not speech understanding.
The printer-scenario annotation description includes an LLM-assisted step to
convert human descriptions into hard labels. This is a plausible annotation
pipeline, not independent evidence of label reliability; per-class human
agreement and a source-blind label audit were not established here.

The paper’s published subject-disjoint macro-F1 table is relevant counter-
evidence to “more modality branches/losses must help”:

| Scenario | IMU + video | IMU + audio + video | Three-way minus IMU + video |
|---|---:|---:|---:|
| Bicycle, excluding null | 0.882 | 0.859 | −0.023 |
| Bicycle, including null | 0.851 | 0.831 | −0.020 |
| Printer, excluding null | 0.773 | 0.763 | −0.010 |
| Printer, including null | 0.685 | 0.676 | −0.009 |

The paper’s metrics are published benchmark results, not results reproduced
by this project. They use macro F1, not calibrated option probabilities; no
NLL, Brier, ECE, abstention, or confidence intervals for the proposed Decision
interface were found in the cited table. The source does not currently define
a task-specific, supplied-option probability evaluation for this project.
Published test/validation benchmarks are exposed and cannot be relabeled as a
new blind audit.

## Decision and next gate

Do not download or train on the 591-GB collection. Reconsider only if all of
the following are resolved: (1) a source-authoritative grant covers intended
model training and the intended treatment of model weights; (2) a bounded
metadata-only audit proves subject/session-disjoint group membership and
per-class support for a frozen task; (3) the task is specified as a Decision
with fixed labels/options and a non-exposed grouped evaluation; and (4) a
feasible rights-compliant subset can be obtained without treating the
published benchmark as blind. If group counts remain below the provisional
screen, it can at most be a limited development study and must not be used to
support broad quality claims.

For any later study, compare video-only, sensor-only, audio-only, and matched
fusion arms; preserve the reported IMU+video baseline; specifically test
whether the instrumental audio adds value; and report per-task calibration as
well as classification performance. Do not allocate extra loss branches on
the assumption that specialization alone improves the shared representation.

## Sources

- [Official OpenMarcie project page](https://hymalaidfki.github.io/OpenMarcieCVPR/)
- [Official code repository at the screened revision](https://github.com/HymalaiDFKI/OpenMarcie/tree/fd72cf1ff11961520aafebc1f52587fd5bc2e74f)
- [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Bello_OpenMarcie_Dataset_for_Multimodal_Action_Recognition_in_Industrial_Environments_CVPR_2026_paper.pdf)
- [OpenMarcieA_Main Kaggle listing](https://www.kaggle.com/datasets/4942046dbb2608f5a0c3e76c9bd53c6b9b2784d738da7db37f7739b89c2c7f95)
- [OpenMarcieB1 Kaggle listing](https://www.kaggle.com/datasets/9707fa8bcc1441bc7794afd43c64af8462487db326448e24a015740e218af2cb)
- [OpenMarcieB2 Kaggle listing](https://www.kaggle.com/datasets/106440bd5392b49fc4b732a8205f768af76db808cd70a94f4aa1b7ded115eb21)
- [OpenMarcieB3 Kaggle listing](https://www.kaggle.com/datasets/4a3e662eeea0e2fbeec209f9c617da36aa057186221b017ec39564ba74d781bf)
