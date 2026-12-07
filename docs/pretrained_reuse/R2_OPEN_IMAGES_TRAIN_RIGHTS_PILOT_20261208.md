# Open Images TRAIN per-item rights pilot — 2026-12-08

## Disposition

**Rights gate remains open; no training cohort is admitted.** A deterministic
20-image pilot found the metadata-declared CC BY 2.0 link on 15 Flickr landing
pages, four source pages returned 404, and one reachable page had no
machine-readable Creative Commons license link. The 15 visible license links
are useful candidate-level evidence, but do not prove the uploader owns all
rights or clear privacy, publicity, or other rights. This pilot is too small
to justify large-scale acquisition or fitting.

## Frozen selection and scope

- Input was the official TRAIN image metadata CSV at GCS generation
  `1526567626302755`, SHA-256
  `05f3d68dbbb03728d1a37e51479f4f35c062b871e1a6cae8c4cefbe0e0c80ed0`.
- The CSV contained 1,743,042 TRAIN rows, all declaring CC BY 2.0, and 77,023
  distinct uploader profile groups.
- Before opening landing pages, seed 17 ranked records by SHA-256 of
  `17:ImageID`; the lowest-ranked eligible image per uploader was retained,
  then the 20 lowest-ranked uploader groups were selected.
- No labels were loaded to select examples. No image pixels, model, GPU,
  validation/test data, or sealed-audit data were accessed.
- Twenty landing-page HTML responses were fetched as text. No media URL was
  requested. One HTML response was retained as a local receipt; the remaining
  results store status and extracted license IDs only.

## Results

| Landing-page check | Count |
|---|---:|
| Page exposed CC BY 2.0 license link | 15 |
| Page unavailable (HTTP 404) | 4 |
| Page returned HTTP 200 but no machine-readable CC license link | 1 |

The pilot confirms that source metadata alone overstates what is verified at
the item level: 5/20 sampled pages did not expose a usable matching license
link. Even the 15 matches remain **candidate rights evidence**, not a legal
determination. The official dataset README explicitly says it makes no warranty
about each image's license and asks users to verify image licenses
individually. CC BY 2.0 requires attribution and itself warns that other rights
such as privacy or publicity may limit a use. See the [Open Images dataset
README](https://github.com/openimages/dataset/blob/main/READMEV2.md) and the
[CC BY 2.0 deed](https://creativecommons.org/licenses/by/2.0/deed.en).

The sample's failure rate must not be projected as a population rate: the
sample was a deterministic rights pilot, not an estimate of all Open Images
records. Four 404s are unusable unless the source can be independently
re-established. A page with no license link is unresolved. No sample item is
approved for model fitting by this audit.

## Reproduction and artifacts

The source metadata is retained outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-rights-pilot-20261208-attempt-01\train-image-metadata.csv`.
The 20-row public-metadata selection, rights-check aggregate, and one HTML
receipt are in the same directory. The selection manifest and results have
hashes in the companion [evidence manifest](../../manifests/pretrained_reuse/open-images-train-rights-pilot-20261208.json).

```powershell
py -3 scripts/pretrained_reuse/prepare_open_images_rights_pilot.py `
  --metadata D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-rights-pilot-20261208-attempt-01\train-image-metadata.csv `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-rights-pilot-20261208-attempt-01\rights-pilot-sample.json `
  --expected-sha256 05f3d68dbbb03728d1a37e51479f4f35c062b871e1a6cae8c4cefbe0e0c80ed0 `
  --sample-size 20 --seed 17

py -3 scripts/pretrained_reuse/audit_open_images_rights_pilot.py `
  --sample D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-rights-pilot-20261208-attempt-01\rights-pilot-sample.json `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-rights-pilot-20261208-attempt-01\rights-pilot-results.json `
  --delay-seconds 1.5
```

Focused tests cover deterministic group-disjoint sampling, pinned input hashes,
visible license parsing, conflicting licenses, and unavailable pages. The
sample data and landing-page results stay outside Git; only aggregate evidence
and the reproducible audit code are committed.

## Next data gate

Do not fit from this source yet. A viable next step would be a bounded,
rights-checked TRAIN cohort sized for the intended image Decision task, with
every chosen image's landing-page license and required attribution frozen,
privacy/publicity concerns screened, uploader groups split disjointly, and
the task labels joined only after the license cohort is fixed. If checking each
item is not practical, reject Open Images for this product path and use a
source with clearer item-level rights. This source is image-only and cannot
support a claim about joint audio/video performance.
