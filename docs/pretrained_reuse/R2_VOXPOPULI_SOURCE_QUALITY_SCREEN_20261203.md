# VoxPopuli English source-quality screen — 2026-12-03

## Disposition

`RESEARCH_LEAD_NOT_ADMITTED_PENDING_TRANSCRIPT_QUALITY_AND_SOURCE_RIGHTS_REVIEW`.

VoxPopuli is a substantial English speech-text candidate, but its size alone
does not make its transcripts reliable Decision labels. The English corpus is
reported as 543 hours from 1,313 speakers. The paper says its ASR train/dev/test
groups are speaker-disjoint, and the manifests carry speaker IDs. Those facts
make it worth retaining as a later scale candidate. The source paper also says
the transcript segments may be incorrect because of incomplete source
transcripts or inaccurate alignment; it filters against the same ASR system at
a permissive maximum 20% character error rate. The Hugging Face card exposes
an `is_gold_transcript` field but does not explain it. We cannot treat this as
human-verified ground truth without a separate audit.

The publisher repository and Hub card declare CC0 for VoxPopuli data, while
the repository also points to the European Parliament legal notice for raw
recordings. That notice allows reuse of EU-owned content subject to attribution
and other conditions, while explicitly excluding third-party and personality
rights from the blanket permission. This is not enough to establish rights for
every speech recording or a trained artifact; the data remains unadmitted for
product-directed fitting until those source rights are resolved.

No audio, Parquet payload, labels, test examples, model, or GPU was accessed.
Only pinned public README/card metadata, the official paper, and official
rights pages were reviewed. No user-specific terms were accepted.

## Pinned source evidence

- Official code/data repository: `facebookresearch/voxpopuli`, `main` at
  `f7a3bb98d664e1d031763ec4f7639c4a530c64e9`.
- Pinned upstream README SHA-256:
  `4133d4ac56b283e295b1704e762a85df88700072fca4d675b914a0f396c855e8`.
- Hub dataset card: `facebook/voxpopuli`, `main` at
  `42f01879c780b4a2e90ec0b4f616c2ece526e4f1`.
- Pinned Hub README SHA-256:
  `eb1a3f01c5529449ce57a4bbbe5343361860a5e1335d8fec43657506d4059b45`.
- Upstream reports 543 hours of transcribed English speech and 1,313
  transcribed speakers. Its ASR manifests contain IDs, transcripts, speaker
  IDs, and split labels.
- The pinned Hub card's English config reports 182,482 train examples and
  1,753 validation examples; it reports an overall 98.8 GB download and
  120.7 GB prepared dataset for the full English config. This is a storage
  estimate from metadata, not a local transfer measurement. We did not fetch
  any split.
- The paper describes speaker-disjoint train/dev/test assignment. Exact
  speaker-overlap checks against the pinned Hub rows remain unperformed.

## Task and data-quality assessment

The only immediately plausible task is audio-conditioned transcript choice:
given one parliamentary speech segment and fixed transcript options, return
probabilities over the supplied options. This is a narrow speech-text
discrimination task, not general audio reasoning or multimodal fusion.
Distractor construction would need to preserve the source sentence as the
single target, avoid repeated/near-duplicate speeches across splits, balance
option positions, and include text-only and prompt-only controls. The source's
alignment and transcript noise must be measured on train/validation before any
fit. The test split must remain unopened.

The large storage footprint and uncertain transcript quality make this a
fallback to the smaller Common Voice Spontaneous English candidate, whose
validated-transcript rows and speaker-disjoint partitions are already
documented. Common Voice still requires the account owner to accept official
access terms and place the archive locally before its labels can be checked.

## Source references

- [Pinned upstream README](https://github.com/facebookresearch/voxpopuli/blob/f7a3bb98d664e1d031763ec4f7639c4a530c64e9/README.md)
- [Pinned Hub dataset card](https://huggingface.co/datasets/facebook/voxpopuli/tree/42f01879c780b4a2e90ec0b4f616c2ece526e4f1)
- [VoxPopuli paper](https://aclanthology.org/2021.acl-long.80/)
- [European Parliament legal notice](https://www.europarl.europa.eu/legal-notice/en)
- [European Parliament audiovisual conditions of use](https://www.europarl.europa.eu/website/multimedia-centre/en/about_us.html)
