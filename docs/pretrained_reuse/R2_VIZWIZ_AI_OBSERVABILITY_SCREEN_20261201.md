# VizWiz train-only AI observability screen — 2026-12-01

## Disposition

A separate AI visual-language screen was completed on the existing 60-card,
seed-17 stratified **train-only** observability packet. It is supplemental data
quality evidence only. The independent human-review gate remains open; these
judgments must not be treated as human consensus, a prevalence estimate, or a
reason to remove examples or fit/select a model.

## Protocol and integrity

The reviewer saw only each opaque review ID, question and selected image. The
review assessed whether the requested evidence was visible, whether question
and image matched, image quality, and confidence. Exact runtime build is
`UNKNOWN`. No crowd label, publisher label, validation/test annotation or
private answer key was opened. The existing `responses.csv` was left untouched;
its SHA-256 before and after this screen is
`8ef4d6638073e003759ca94a996671413b4de88cadfcf460d907d1486d24cb45` (still
blank). The source packet's train-only property and stratified sampling are
retained; the 60 cards are not a random prevalence sample.

## AI screen counts

| Field | Counts |
|---|---|
| Visual answerability | 19 answerable; 16 unanswerable; 25 unclear |
| Question-image relevance | 45 relevant; 7 not relevant; 8 unclear |
| Image quality | 27 clear; 19 blurred; 7 misframed; 6 other; 1 privacy-redacted |

Mean self-rated confidence was 3.07/5. These are AI judgments on a small,
stratified sample, not adjudicated ground truth. Several visible mismatches were
flagged for independent human confirmation (for example, an animal question
paired with a paper/table image, a sandwich question paired with an empty floor,
and a shoes question paired with a device display). No row was removed or
relabelled in the dataset.

## Artifacts and next gate

- Row-level blind screen and contact sheets are in
  `C:\\CodexArtifacts\\pretrained-reuse-r2-active\\vizwiz-assistant-observability-review-20261201-attempt-01\\`.
- The repository receipt, including row-level assessments and source/artifact
  hashes, is `manifests/pretrained_reuse/vizwiz-train-ai-observability-review-20261201.json`.
- Source packet: `D:\\CodexArtifacts\\pretrained-reuse-r2-local\\vizwiz-train-observability-packet-20261129-attempt-02\\`.

The required next step is an independent human reviewer completing the original
blind form. Freeze and hash the completed responses before any key comparison.
Until then, the observed model errors and these AI judgments do not establish
which labels are wrong or what fraction of VizWiz is visually answerable.
