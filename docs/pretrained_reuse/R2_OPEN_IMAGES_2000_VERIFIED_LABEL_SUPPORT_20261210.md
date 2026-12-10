# Open Images 2,000-row TRAIN verified-label support — 2026-12-10

## Finding

The fixed 2,000-image TRAIN rights pilot was joined to the existing
human-verified TRAIN labels, retaining only rows whose current Flickr page
showed CC BY 2.0. This yielded 1,624 candidate images in the page-display
filter; 1,623 had at least one human-verified class label, for 8,135 explicit
image/class observations. Missing label rows were treated as unknown, never as
negative examples.

For support counting only, the 2,000 author profiles were assigned by a fixed
seed-17 hash rule to an internal 80/20 train/validation partition. The 1,624
page-display candidates fell into 1,342 train and 282 validation images. This
partition is a TRAIN-only support diagnostic, not an official validation set
or an estimate of model quality.

| Minimum required in each split for both labels | Classes meeting floor |
|---:|---:|
| 5 positive and 5 explicit negatives | 17 |
| 10 positive and 10 explicit negatives | 10 |
| 25 positive and 25 explicit negatives | 1 |
| 50 positive and 50 explicit negatives | 0 |

The sole class meeting the 25-per-cell floor is Plant: 197 train positives,
135 train explicit negatives, 40 validation positives, and 25 validation
explicit negatives. At the 10-per-cell floor, supported categories include
Plant, Woman, Man, Footwear, Clothing, Tree, Vehicle, Person, Girl, and Wheel.
Class names were mapped using the pinned boxable class descriptions (SHA-256
`2fa47fb1b87e71c90b9fbee2dc1184eb8c59601bb811ea4424b200653cedff8e`).

This is a small, hash-ranked TRAIN sample and does not clear Open Images for
fitting. A current Flickr page license is not proof of collection-time rights,
uploader authority, or intended model-training permission. The count also does
not assess visual quality, ambiguity, or privacy; no image pixels were opened.
The result shows that the current 2,000-row pilot has sparse balanced support
for a broad image Decision task, while leaving any narrow task definition for
future evidence. No model, validation/test annotation, GPU, training, or sealed
audit was accessed.

## Reproduction

The script pins hashes for the ordered 2,000-row cohort, its two disjoint
1,000-row halves, page-rights results, prior aggregate, and human-verified
TRAIN label CSV. It verifies row/order/ID agreement, restricts to current-page
CC BY 2.0 candidates, and computes class support under the fixed author-profile
split.

```powershell
python -m scripts.pretrained_reuse.audit_open_images_rights_pilot_2000_label_support `
  --sample C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261210-attempt-01\sample-top2000.json `
  --first-sample C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\sample-top1000.json `
  --first-results C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\rights-pilot-1000-summary.json `
  --second-sample C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261210-attempt-01\sample-next1000.json `
  --second-results C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261210-attempt-01\rights-next1000-results.json `
  --rights-aggregate C:\CodexArtifacts\open-images-rights-pilot-2000-aggregate-20261210-attempt-01\result.json `
  --labels C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\train-human-imagelabels.csv `
  --output C:\CodexArtifacts\open-images-rights-label-support-2000-20261210-attempt-01\result.json
```

- Ordered sample SHA-256: `a592fdeda44d59be947fa2df4f9c791c6920f4e99913a47f95b7bd4de1099ff1`.
- Current-page rights aggregate SHA-256: `483b3e771a76345bd99144116fdec4995c8c6fa87f58649a8b119166aa54ba0f`.
- TRAIN verified-label CSV SHA-256: `f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de`.
- Result SHA-256: `d2beb65cb667c1850941fdd1ceb6d7b9b9801225e884598a78c75c1b56c82a73`.
- Independent rerun in attempt 02 produced the same result SHA-256.
- Script SHA-256: `9724e506545ab854e782f86ee4d5eb47a8ebd17ef4e704703e49ad4aa951d022`.
- Focused tests: 3 passed. This analysis used CPU only.

Machine-readable summary: [`open-images-rights-pilot-2000-label-support-20261210.json`](../../manifests/pretrained_reuse/open-images-rights-pilot-2000-label-support-20261210.json).
