# MAVC100 audio-visual source gate — 2026-12-01

## Decision

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`. MAVC100 is unusually close to the
proposed branch-specific objective design: its source describes separate
audio, visual, and fused audio-visual predictions with different label
semantics and separately weighted losses. The dataset README explicitly
restricts MAVC100 to research purposes, while the original videos came from
the Internet and their upstream rights are not resolved. A secondary catalog
reports CC BY 4.0, which conflicts with the provider's direct use restriction.
Do not download or inspect annotation archives, media, or labels for this
product-directed goal. The architecture can inform a future fit on admitted
data; the source cannot currently provide that data.

## Pinned source inspection

- Official repository: `Yuanbo2020/Audio-Visual-VAD`.
- Default branch: `main`; pinned commit `f14749de7116247b097cef070ae7d32491170fc3`.
- Git tree SHA: `f3512e8befa296d6aaf5457583a9a6103ee5f720`.
- Dataset README blob: `9831487e722f6e547868a097e6db1fe0e05f416f`.
- Root README blob: `b49ee7840bc6ab310f413bcf86308489577bc6a7`.
- Root `LICENSE` blob: `de20fb86ebeefd62e124cb0952d2b369bd81c16d` (MIT; applies to
  repository software, not a clear grant for the dataset or source media).
- Pinned [dataset README](https://github.com/Yuanbo2020/Audio-Visual-VAD/blob/f14749de7116247b097cef070ae7d32491170fc3/Open_dataset_MAVC100/README.md),
  [root README](https://github.com/Yuanbo2020/Audio-Visual-VAD/blob/f14749de7116247b097cef070ae7d32491170fc3/README.md),
  and [root code license](https://github.com/Yuanbo2020/Audio-Visual-VAD/blob/f14749de7116247b097cef070ae7d32491170fc3/LICENSE).
- The pinned tree lists eight `Backup_of_source_video_streams/part*.rar`
  objects totaling 775,168,311 bytes, plus separate 52,122-byte audio-label
  and 54,058-byte audio-visual-label archives. These are Git object metadata
  sizes only; no archive was fetched or opened.

The [official dataset README](https://github.com/Yuanbo2020/Audio-Visual-VAD/blob/f14749de7116247b097cef070ae7d32491170fc3/Open_dataset_MAVC100/README.md)
says the original video data came from the
Internet, warns that infringing source video may be removed on contact, and
states: “The MAVC100 can only be used for research purposes and not for other
purposes.” It separately says annotations are free to use for research while
the provider reserves legal rights. The root MIT license is not a dataset
license. The [NLM catalog](https://datasetcatalog.nlm.nih.gov/dataset?q=0002226000)
reports CC BY 4.0, but its linked
identifier is the paper DOI and it does not resolve the conflicting direct
provider restriction. Treat rights as unresolved and follow the more
restrictive direct source statement.

## Task fit and limitations

The [provider paper](https://arxiv.org/abs/2010.14168) describes three output branches:

- Audio branch: silence, any speech, any singing, and other sound.
- Visual branch: whether the visible anchor vocalizes.
- Audio-visual branch: anchor-specific speech/singing, silence, and other.

The paper combines per-branch objectives with separate loss weights and
reports that its audio-visual branch outperforms its audio-only branch on its
private MVD500 benchmark. This is a strong architectural analogy to the
requested modality-specific losses and shared fusion. It is not independent
evidence for our product: the reported principal test used MVD500, while the
public MAVC100 result is a narrow musical voice-activity task; the paper
reports only event/segment detection metrics, not calibrated option
probabilities. The public source does not establish a person/session-grouped
split suitable for a new held-out evaluation. It also does not provide broad
image, text, or general video decisions.

## Access and exposure boundary

This was a metadata-only audit of the pinned root/dataset READMEs, Git tree,
repository license, paper, and catalog listing. No RAR archive, annotation
row, source URL list, video, audio, feature, checkpoint, or model output was
opened. No license was accepted and no request was sent. No GPU or model
training was used.

## Disposition

Keep the existing measured RoboCasa multi-output comparison as the closest
admitted architecture test. Do not repeat its exposed validation. MAVC100
does not clear the rights gate. Continue the R2 search for synchronized
audio-video or sensor-video data with a product-compatible grant, human
labels, independent groups, and a task whose outcomes justify each output
branch. If the provider later grants suitable rights, rescreen the terms and
split before opening any payload; approval to use a source would not itself
establish task quality.
