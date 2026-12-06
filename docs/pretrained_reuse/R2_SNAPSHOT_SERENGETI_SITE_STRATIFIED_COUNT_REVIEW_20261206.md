# Snapshot Serengeti site-stratified count-label review — 2026-12-06

## Status

**Attempt 02 is ready for independent review; no responses have been submitted.**
This is a purposive, fit-only label audit, not model evaluation and not a
population-level estimate of label accuracy. No training labels or existing
cohorts were changed.

## Why this review was prepared

The frozen Path A scale4x cohort underrepresents source count bins 5–10, and
the available expert table is sparse and not probability-sampled. A previous
10-case packet deliberately targeted expert/crowd disagreements and matched
controls; it was too small and too selected to inspect coverage across the
weak count bins. Attempt 02 samples directly from the frozen fit-site
population, without using expert labels to select cases.

## Frozen selection and source checks

- Publisher TRAIN was split with the existing seed-17, 143-fit-site partition.
  The parser excludes non-fit sites before reading target labels.
- Eligible examples exclude human-tagged events and require exact image-path
  sets, species sets, and count-bin agreement between the pinned consensus and
  LILA metadata for the selected species.
- 140,156 fit events passed those eligibility checks.
- The eight species were crossed with all 12 source count bins. The six bins
  5–10 requested four examples per species/bin; bins 1–4, 11–50, and 51+
  requested one control each. A fixed seed (`20261207`), unique event IDs,
  unique source media paths, and a maximum of three reviewed cases per site
  were enforced.
- The result contains 223 unique events from 105 of the 143 fit sites. The
  primary strata yielded 180/192 requested cases; the controls yielded 43/48.
  Missing support is retained rather than duplicated. The five underfilled
  primary cells are giraffe counts 6 (3/4), 7 (1/4), 8 (2/4), 9 (2/4), and
  10 (0/4). Five control cells have no eligible cases: elephant, Grant's
  gazelle, and impala at 51+, and giraffe at 11–50 and 51+.
- The sample is balanced by source count bins, not by population prevalence.
  Repeated sites across different strata are capped at three cases and still
  induce dependence. Do not compute a population error rate from this packet.

## Blinding, rights, and media handling

The reviewer packet contains 223 PNG pages (629 source frames), a blank CSV,
and a public manifest. It has no source count targets, event IDs, or site IDs.
The answer key is stored separately and contains the consensus target and
source identities. Its content was not opened; only its SHA-256 was checked.
Two independent reviewers should fill separate copies of `review-form.csv`
without consulting source labels. Disagreements, uncertain answers, and
partially/obscured cases require adjudication. The scorer opens the key only
after both forms pass all preflight checks and never edits training labels.

After both independent forms are complete, keep them outside the packet and
score them with the pinned manifest/key gate:

```powershell
python -m scripts.pretrained_reuse.score_snapshot_serengeti_site_stratified_count_review `
  D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\site-stratified-count-review-attempt-02 `
  D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\reviewer-one.csv `
  D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\reviewer-two.csv `
  D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\site-stratified-count-review-key-attempt-02\answer-key.json `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\site-stratified-count-review-scored-attempt-01\results.json
```

The scorer rejects incomplete/reordered forms and page mutations before it
reads the restricted key. Its per-bin match rates describe this purposive
sample only and must not be treated as population rates.

Images are from Snapshot Serengeti/LILA. The project page reports CC BY 4.0
for the images; the LILA record describes metadata under CDLA-Permissive and
requests citation of Swanson et al. (2015). Raw JPEGs were held in memory and
not persisted. Only masked PNG review pages were retained outside Git; EXIF
was not copied and the bottom 12% was masked. The page-level and source-image
SHA-256, byte-length, MIME, and dimension receipts all validate.

## Reproduction and integrity

- Seed: `20261207`; selection: four cases per species/bin for 5–10, one per
  species/bin for the other bins, at most three cases per camera site.
- Base source commit before the run: `4e365a5d5afe43a086a3606c4796cc91a0ef7ecf`.
  The runtime script was in the working tree with bounded retries/concurrency;
  its exact SHA-256 is recorded below.
- Packet build interval from attempt directory creation to completed receipt:
  2026-12-06 20:37:02–20:52:48 JST (about 15m46s). The unrelated RTX 3080
  process remained active and untouched; no GPU or cloud compute was used.
- Attempt 01 timed out during a sequential media request after 41/223 pages.
  Its partial pages remain in a separate directory with an explicit
  `INCOMPLETE-NOT-FOR-REVIEW.md`; no key or complete packet manifest was
  created for that attempt. Attempt 02 is a new output directory and includes
  transient HTTP/timeout retries and three bounded download workers.
- Raw source-response bytes fetched for attempt 02: `484470968` bytes under a
  `536870912`-byte cap. Persisted PNG pages total `135119110` bytes. Disk space
  remained ample. No raw media was added to Git.
- Packet directory:
  `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\site-stratified-count-review-attempt-02\`.
- Separate key:
  `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\site-stratified-count-review-key-attempt-02\answer-key.json`.
- Builder receipt:
  `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\site-stratified-count-review-attempt-02-summary.json`.
- Packet manifest SHA-256:
  `45acc46593d3cd9adf137764d070343ab1b95d0bae7284c83b1996eb7374aa9c`.
- Separate key SHA-256 (bytes hashed; content not opened):
  `7e369657b0f1114ec644b802b9b4e15b50d9fb767a77883c3aa4babc9c374827`.
- Builder receipt SHA-256:
  `1c4772bf178345e10109bfca40aaceaeb649ef9230b11437bab0094e3643fc27`.
- Runtime builder SHA-256:
  `b15457c26d91e03d1f57779a38096e974ae7aa193c892ed27b6c33f9344ab06d`.
- Reviewer scorer SHA-256:
  `e5c666ddcecfb8ac00341f66ec432518f377670a25a69e18ae938f5faefd45b7`.
- The completion check found 223/223 pages present, matching page hashes and
  sizes; all 223 per-source-image receipt groups passed HTTP 200, JPEG MIME,
  content-length, and byte-hash checks. The response form has 223 blank rows in
  manifest order. Packet flags confirm no target/identity leakage and no
  validation or sealed-audit access.

The machine-readable receipt is
[`snapshot-serengeti-site-stratified-count-review-20261206.json`](../../manifests/pretrained_reuse/snapshot-serengeti-site-stratified-count-review-20261206.json).

## Interpretation and next gate

This packet can identify clear source-count disagreements and visibility
problems across underrepresented bins. It cannot, by itself, validate every
count label or establish model accuracy. The next gate is two independent
completed reviews followed by adjudication of uncertain/disagreeing cases.
Until then, keep the existing corpus, sampling policy, and Path A checkpoints
unchanged; do not fit or reweight count bins based on this packet.

The sample is image-only. It adds no evidence for audio, video, text, sensor,
or cross-modal decision quality, and does not close R2-M or the overall Omni
goal.

### Sources

- [Snapshot Serengeti project and image rights](https://www.zooniverse.org/projects/zooniverse/snapshot-serengeti/about/research)
- [LILA Snapshot Serengeti dataset and metadata terms](https://lila.science/datasets/snapshot-serengeti)
- [Swanson et al. (2015), dataset description](https://doi.org/10.1038/sdata.2015.26)
