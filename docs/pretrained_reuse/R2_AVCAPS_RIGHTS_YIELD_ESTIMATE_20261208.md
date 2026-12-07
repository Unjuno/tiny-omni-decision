# AVCaps rights-route yield estimate — 2026-12-08

## Decision

Do not extend the Flickr page crawl as the next data action. Under an explicit
exchangeability assumption, the existing 20-item pilot implies that fewer than
1,000 of the 1,661 TRAIN IDs are likely to be discoverable as CC BY through the
same public-page route. This is a feasibility screen, not legal clearance or
proof that any sampled video is authorized for model training.

## Exact finite-population sensitivity

The analysis inverted the lower hypergeometric tail for a one-sided 95% upper
count. It used the already frozen, hash-selected sample; no IDs were replaced,
and no new pages or dataset fields were accessed.

| Scenario | Observed in 20 | 95% upper count in 1,661 | P(X ≤ observed \| 1,000 eligible) |
|---|---:|---:|---:|
| CC BY 2.0 displayed | 4 | 664 | 0.000274 |
| CC BY + CC BY-SA displayed (reported separately) | 6 | 841 | 0.005863 |
| CC BY plus all 7 unresolved treated as eligible | 11 | 1,229 | 0.396579 |

The third row is a deliberately permissive sensitivity bound. Unresolved pages
are not rights evidence. BY-SA is also not silently treated as compatible with
the product; its row only shows the numerical sensitivity if separately
reviewed. The BY-only upper count falls below the provisional 1,000-example
screen, so a full crawl of the same route is not the best next step. The
unresolved IDs need an independent source-provenance route before further
requests could change that conclusion.

## Sampling and interpretation limits

The 20 IDs were deterministically selected by a pre-query SHA-256 ordering,
not drawn using a recorded random-number generator. The interval is therefore
not design-based. It treats this sample as exchangeable with simple random
sampling without replacement; if license status correlates with ID/hash order,
the bounds need not hold. The calculation estimates item counts discoverable
through this one public-page procedure. It does not estimate rights for the
underlying audiovisual work, uploader authority, exact asset/version match,
independent uploader-group count, caption correctness, or whether audio and
video are both required for a task.

The original pilot found 13 distinct uploader hashes among 13 resolved pages.
That is not a source-group census. No captions, media, validation/test data,
models, GPU, or sealed audit were accessed. No training occurred and no
existing source data or run changed.

## Reproduction

```powershell
python scripts/pretrained_reuse/estimate_avcaps_rights_yield.py `
  --manifest manifests/pretrained_reuse/avcaps-flickr-rights-pilot-20261208.json `
  --output manifests/pretrained_reuse/avcaps-rights-yield-estimate-20261208.json
```

The pure-Python calculation uses integer binomial coefficients. Focused tests
cover finite-population inversion and unresolved-row sensitivity. The input
pilot receipt SHA-256 is
`e972dadf094d197bfefc1a91d42834979ffcb8951a12bc9f17dfa8ae96071351`.
The computed receipt is
[`avcaps-rights-yield-estimate-20261208.json`](../../manifests/pretrained_reuse/avcaps-rights-yield-estimate-20261208.json).
At this revision, the analysis script SHA-256 is
`096e91205ab2a9bdcdcd3d4028ce3aecd2330c901c893a8622d4425219299a16`, the
focused test SHA-256 is
`eaeb5ab50de106a968f4e263b2b684e9ef4ec3c2bfc8945deab5e0eb92bc42fd`, and the
computed receipt SHA-256 is
`0c9d992a248003c37af7b2cbb2126840bb15f56b9fe91b4bc30f9b5daf795092`.

## Next data gate

Before considering another rights crawl, check whether an independent public
provenance record can resolve the seven existing ambiguous IDs to exact source
assets, uploader groups, and item-level terms. If not, stop this candidate and
seek a different rights-cleared source with enough independent groups and
human-checked paired audio/video targets. Do not train on AVCaps from this
estimate.
