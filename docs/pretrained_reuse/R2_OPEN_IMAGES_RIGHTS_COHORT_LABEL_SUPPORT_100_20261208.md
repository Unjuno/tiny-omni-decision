# Open Images rights-pilot TRAIN label support — 2026-12-08

## Decision

**The 100-row rights pilot is too small to define even one minimally supported
binary image-presence task with a useful uploader-disjoint train/validation
split. Open Images remains not admitted for fitting.** This is a statement
about this pilot, not about the full 1.7-million-image corpus.

## Frozen inputs and method

- Rights pilot: `open-images-train-rights-pilot-100-20261208`, fixed summary
  SHA-256
  `dd23146cfac88015a0d447a077ebecdcbac48547a3e286c8e1872958a19ac58d`.
- Human-verified Open Images TRAIN labels: SHA-256
  `f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de`.
- Only the 82 pilot rows whose original Flickr landing pages displayed CC BY
  2.0 were joined to rows with `Source=verification`. No image pixels, media,
  validation/test labels, models, or model scores were read.
- The rights sample was selected independently of labels. It contains one
  record from each of 100 distinct uploader groups; the 82 displayed-license
  rows therefore remain group-distinct for this support calculation.
- Duplicate image/class labels and unexpected input hashes fail closed.

## Observed label support

| Measure | Result |
|---|---:|
| Pilot images checked | 100 |
| Pages displaying CC BY 2.0 | 82 |
| Those images with at least one human-verified label | 82 |
| Human-verified image/class rows on those 82 images | 409 |
| Classes with at least one positive and one negative | 36 |
| Classes with at least 5 positive and 5 negative images overall | 6 |
| Classes with at least 10 positive and 10 negative images overall | 0 |
| Classes able to supply 5 positive and 5 negative images to each of two disjoint splits | 0 |

The last threshold follows directly from the counts: two disjoint splits with
five examples on each label side require at least ten positive and ten
negative images in the combined cohort. No class meets that floor, even before
asking whether the examples are sufficiently diverse or visually verified.
The 82 displayed licenses are only candidate evidence, not legal clearance or
proof of uploader authority.

## Data-quality interpretation

The pilot demonstrates why rights filtering must precede task construction:
after page-level filtering, this small sample has too little verified label
support for a minimally useful split. It does not estimate how much support a
larger rights-cleared cohort would contain. Open Images human verification is
also incomplete: a missing class row is unknown, not a negative example.

Before considering any fit, a future cohort needs a larger, rights-cleared set,
preserved attribution, independent uploader-group splits, a predetermined
class/task list, and a label-quality plan that does not convert missing labels
into negatives. Do not download the full corpus based on this pilot.

## Reproduction

CPU-only audit command:

```powershell
uv run python scripts/pretrained_reuse/audit_open_images_rights_cohort_label_support.py `
  --rights-summary C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261208-attempt-02\rights-pilot-100-summary.json `
  --labels D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-label-consistency-20261208-attempt-01\train-human-verified-labels.csv `
  --output C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261208-attempt-02\label-support-result-v2.json
```

The aggregate JSON remains outside Git. Its SHA-256 is
`14e37770a4491990f91637ddddea748d7dfb1cfebc5c58b627c19ea0943f6296`.
The audit implementation and its three CPU regression tests are hash-pinned
in [the manifest](../../manifests/pretrained_reuse/open-images-rights-cohort-label-support-100-20261208.json).
The focused tests and Ruff both pass. No corpus, model, checkpoint, run, or
legacy worktree was changed.
