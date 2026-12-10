# FOSDEM slide plus recording source screen — 2026-12-10

## Decision

`REVIEW_NOT_ADMITTED`. FOSDEM 2025 is a promising metadata-level candidate for
a narrowly grounded audio+image Decision task, but rights are inconsistent
across official materials, and schedule counts do not establish independent
groups, valid labels, or both-input necessity. No recording or slide was
downloaded or opened; do not train or evaluate on this source yet.

## Pinned schedule metadata

The official schedule XML was retrieved from
`https://archive.fosdem.org/2025/schedule/xml` on 2026-12-10. The 3,439,712
byte response has SHA-256
`958c70712f080ba4e55a35f9eb6bbec9e00c7e4482f7e2724d894ccc3cb45d94`.
It contains 1,105 event records. A deterministic structural count found:

| Schedule filter | Events / IDs |
| --- | ---: |
| Exactly one credited person | 864 events |
| Single credited person + MP4 link + PDF slides attachment | 452 events |
| Distinct credited person IDs among those 452 | 424 |

These are metadata candidates, not independent sampling units or labeled
examples. A speaker may recur, collaborate under one organization, reuse a
slide deck, or present materially similar content. A split must group by
speaker, deck/content identity, and any shared source or affiliation that can
cause leakage. The official schedule has no per-item license field.

## Rights finding

Official FOSDEM materials are inconsistent: the presentation call says
recordings, slides, and other submitted content are under CC-BY; the speaker
manual says speakers grant FOSDEM the right to publish video under CC BY-SA.
The archived event website's footer separately says CC BY 2.0 Belgium, but does
not specifically identify that as the media license. A specific devroom CFP
gives its own CC BY 4.0 wording for recordings and slides, which cannot be
generalized to all program items. The old schedule XML does not expose
event-specific consent or license evidence. This screen therefore does not
infer an applicable license for any particular MP4/PDF pair. Embedded
third-party slides, logos, screenshots, and code may have separate rights even
when the recording itself is licensed.

## Potential task and data-quality gates

Potential task: from synchronized speech audio and a slide image, choose which
of two plausible visual regions the speaker is describing. This is only valid
for examples where neither audio alone nor slide alone reliably determines the
answer. Exclude explicit left/right or region-name cues, visible pointers,
highlights, and examples answerable from metadata or memorized talk content.

Before any media acquisition or fit, all of these gates must pass:

1. Resolve applicable rights at the individual recording and slide level,
   including permission for model training and retention of derived features.
2. Establish a source-group split by speaker plus deck/content and affiliation;
   show at least 200 independent groups for the intended quality claim, if
   available, before treating the source as a product-quality evaluation.
3. Blindly annotate a fixed pilot with independent reviewers under AV, audio-
   only, and image-only views, including abstain/uncertain. Report agreement,
   ambiguity, usable yield, and group counts; no published schedule count is a
   gold label.
4. Freeze train/validation/sealed-audit IDs and normalized-content/media hashes
   before fitting. Keep the sealed audit out of normal iteration.
5. Compare modality-only, paired AV, shuffled, missing, and stale/cross-talk
   controls on the same groups. Do not call the task multimodal if AV does not
   beat the best unimodal control under a predeclared rule.

## Access boundary and next action

Only the official schedule XML and public policy/documentation pages were
accessed. No names were retained in the repository; only aggregate counts and
the source hash are recorded. No audio, video, PDF, model, validation labels,
or sealed audit was accessed. No media acquisition, training, evaluation, or
GPU use occurred.

Next action: resolve FOSDEM's item-level recording/slide permissions using
public terms or proceed to another source. Do not contact speakers or submit
personal information on the user's behalf. If rights are resolved, first run a
small blinded annotation-yield pilot; do not infer that 424 credited IDs imply
424 independent eligible groups or enough difficult both-input examples.

## Primary sources

- [Official schedule XML](https://archive.fosdem.org/2025/schedule/xml)
- [FOSDEM 2025 call for presentations](https://archive.fosdem.org/2025/news/2024-11-03-call-for-presentations/)
- [FOSDEM 2025 speaker manual](https://archive.fosdem.org/2025/manuals/program/speaker/)
- [FOSDEM 2025 archived event site and footer](https://archive.fosdem.org/2025/)
- [Example devroom CFP with explicit CC BY 4.0 wording](https://lists.fosdem.org/hyperkitty/list/fosdem@lists.fosdem.org/thread/4UFMZZMBB43ZKCDWVMSGM2VPFTRUWIRP/)
