# Snapshot Serengeti train media sample, attempt 02 — 2026-12-06

## Result

**Train media access and decoding passed for this small deterministic sample;
the source is still not admitted for fitting.** This confirms that exact
metadata crosswalks reach real decodable images. It does not establish model
accuracy, per-image label correctness, or multimodal performance. The earlier
six-path fixed check remains preserved in the original report.

The official split has 179 train sites and 46 validation sites. The existing
label audit found 227,538 train events with exact species-set and image-path
agreement across Dryad/LILA metadata, excluding human-tagged events. A
seed-17017 site-stratified sample selected 16 events from 16 distinct train
sites. Their 44 unique images (32,605,186 bytes) returned HTTP 200 from the
pinned HTTPS LILA Azure host, matched declared content lengths, and decoded as
JPEG. The sampler retained no image bytes; a separate no-label contact sheet
was generated for visual inspection. This was not a blinded human annotation:
species summaries had already been inspected, and no independent label
adjudication was performed.

Fourteen sampled events have three indexed images each and two have one. Labels
are event/sequence-level. In the first image of each event, some examples are
blurred, obstructed, nocturnal, or show no obvious animal. Embedded camera/time
stamps are visible too. A model trained on individual images with inherited
sequence labels would receive label noise.
The task must aggregate event images or use a separately human-verified
image-level subset.

## Scope and limitations

- Only official train sites were used for candidate selection. Validation IDs
  and labels did not affect eligibility, ranking, or sample composition.
- The LILA JSON archives contain train and publisher-validation metadata and
  were decoded in memory; records were filtered by train site before event
  labels and paths were accumulated. The publisher validation is already
  exposed by the earlier audit and is not a blind set.
- Exact Dryad/LILA species and path agreement is metadata consistency, not
  independent confirmation that each animal is visible in every frame.
  Publisher consensus/expert-subset agreement is not model accuracy.
- Human-tagged events were excluded. This audit covers species only; behavior
  labels lack independent gold and count bins have notable crowd/expert
  disagreement.
- This is image-only camera-trap data; it cannot validate audio/video fusion
  or general Omni Decision quality.
- LILA reports its metadata under a CDLA-Permissive variant and the original
  project images as CC BY 4.0. Preserve attribution and notices. Checkpoint
  pretraining overlap and downstream deployment obligations remain open.

## Reproduction and artifacts

The probe hash-checks source files before parsing, enforces per-image and
aggregate download limits, rejects redirects away from the pinned HTTPS host,
does not persist raw media, and uses no model or GPU. CPU time was about three
minutes for hashing, parsing, selection, retrieval, and JPEG verification.

Run from the repository root:

```powershell
python -m scripts.pretrained_reuse.audit_snapshot_serengeti_train_media_sample `
  --metadata-directory D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01 `
  --download-manifest D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01\download-manifest.json `
  --site-split D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\SnapshotSerengetiSplits_v0.json `
  --consensus D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\consensus_data.csv `
  --all-images D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\all_images.csv `
  --output-directory D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\train-media-sample-attempt-02 `
  --sample-size 16 --max-total-bytes 536870912
```

Output manifest: `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\train-media-sample-attempt-02\media-sample-manifest.json`, SHA-256
`f61349048b8a5b8adbb1bd19a1483333b6c23d27204105f0f0dfcc2be49a572d`.
No-label contact sheet (not a blinded review): `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\train-media-sample-attempt-02\sample-contact-sheet-no-labels.png`, SHA-256
`9acdf115bedfdcd26c3700ad4cd635ceab1496631229a47c09350925e8f252b1`.
Both remain outside Git.

## Gate decision

Media availability is no longer the blocker. Before a Path A image Decision fit,
complete a checkpoint-level license and pretraining-overlap audit, freeze an
event-level task and target policy from train data, and define a justified
task-specific evaluation protocol without treating exposed publisher
validation as blind. This sample makes no fit or quality claim.
