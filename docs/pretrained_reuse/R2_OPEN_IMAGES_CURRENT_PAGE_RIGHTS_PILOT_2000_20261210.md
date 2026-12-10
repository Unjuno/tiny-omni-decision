# Open Images current Flickr-page license visibility pilot — 2026-12-10

## Finding

A fixed seed-17 set of 2,000 Open Images TRAIN rows was checked against the
current Flickr landing-page HTML referenced by each row. The two consecutive
1,000-row parts are disjoint by both image ID and author profile and exactly
reconstruct the frozen 2,000-row sample. In this fixed pilot, **1,624/2,000
(81.2%)** pages currently expose a machine-readable CC BY 2.0 license. The
remaining page observations were 19 pages showing a different CC license, 318
unavailable pages, 36 pages without a machine-readable license, and 3 fetch
timeouts.

| Current page result | Rows | Share |
|---|---:|---:|
| Page shows CC BY 2.0 | 1,624 | 81.2% |
| Page shows a different CC license | 19 | 0.95% |
| Landing page unavailable | 318 | 15.9% |
| No machine-readable CC license found | 36 | 1.8% |
| Fetch timeout / unverified | 3 | 0.15% |
| **Total** | **2,000** | **100%** |

The different CC licenses displayed were BY-SA 2.0 (3), BY-NC 2.0 (3),
BY-NC-SA 2.0 (9), BY-ND 2.0 (1), BY 3.0 (1), and BY 4.0 (3). These are
current page observations; they do not prove what license applied when Open
Images collected the image, who had authority to grant it, or whether the
rights cover this project's intended model use. The 81.2% is not a rights
clearance rate and the hash-ranked sample is not a population-rate estimate.
Unavailable and unparseable pages remain unknown, not cleared or denied.

**Disposition remains `RIGHTS_REVIEW_OPEN_NOT_ADMITTED_FOR_FITTING`.** Do not
use this pilot as a license whitelist. The separate Open Images label-support
screen still found too little person-excluded support for the proposed task;
page-level license visibility does not fix that data limitation. No image
pixels, annotations, model, GPU, training, or sealed-audit data were used.

## Reproduction and provenance

The aggregation script checks SHA-256 for every input, verifies that the two
1,000-row samples exactly reproduce the ordered 2,000-row sample, verifies
zero repeated image IDs and author profiles, and checks complete result-ID
coverage. It writes only to a new external output path.

```powershell
python -m scripts.pretrained_reuse.aggregate_open_images_rights_pilot_2000 `
  --full-sample C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261210-attempt-01\sample-top2000.json `
  --first-sample C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\sample-top1000.json `
  --first-results C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\rights-pilot-1000-summary.json `
  --second-sample C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261210-attempt-01\sample-next1000.json `
  --second-results C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261210-attempt-01\rights-next1000-results.json `
  --output C:\CodexArtifacts\open-images-rights-pilot-2000-aggregate-20261210-attempt-01\result.json
```

- Source metadata SHA-256: `05f3d68dbbb03728d1a37e51479f4f35c062b871e1a6cae8c4cefbe0e0c80ed0`.
- Ordered 2,000-row sample SHA-256: `a592fdeda44d59be947fa2df4f9c791c6920f4e99913a47f95b7bd4de1099ff1`.
- First 1,000-row sample/results SHA-256: `aca63feb72037d361b9a33605bac0c2a0f779fc3725168351cdffb8c108344bd` / `0e6f317c32c085bdbfcbf0d38ff857149517065eb041b4a4ba8ee997471350b2`.
- Second 1,000-row sample/results SHA-256: `57ccdfd7b1f27de722dd1a7c5dec1aa465a929823a47b9257eb9354cef70582b` / `683a76035d6bf0f7c0f6eb206338cc192015c62cb7761af5f00dfe97f4e00835`.
- Aggregated result SHA-256: `483b3e771a76345bd99144116fdec4995c8c6fa87f58649a8b119166aa54ba0f`.
- Script SHA-256: `37ae3e8ba4ec19bf4fc8bfd0c8b045da78c21e4ad98084f6d520afc7e878515f`.
- Focused tests: 3 passed; Ruff passed.
- The sequential page scan took approximately 2 h 42 min on CPU. No cloud or GPU was used.

Machine-readable summary: [`open-images-current-page-rights-pilot-2000-20261210.json`](../../manifests/pretrained_reuse/open-images-current-page-rights-pilot-2000-20261210.json).
