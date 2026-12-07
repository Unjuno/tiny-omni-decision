# NLVR publisher development split leakage audit — 2026-12-07

## Decision

Do not use the publisher's NLVR `dev` split as independent image-reasoning
quality evidence or for checkpoint selection. It overlaps the pinned `train`
split on exact image assets and content keys and has an extreme presentation-
position shortcut. The public test split was not accessed. The dev labels are
now exposed by this audit and should not be treated as blind going forward.

## Pinned data and measurements

- Repository revision: `lil-lab/nlvr@18924841aa96d519cfb8584f0945350f07a6d860`.
- Train metadata: 12,410 rows / 3,163 original presentation groups.
- Publisher dev metadata: 989 rows / 267 original presentation groups;
  547 true / 442 false. Its Git blob SHA-1 is
  `e9dd8318fa537aff7e22a57ea968f96f38756564` and SHA-256 is
  `0d312c3d7309393c0e36d286c70b884fb276819699e9f8f2bcea2854ad46537b`.
- Cross-split identity overlap despite zero shared parent IDs:
  822 exact PNG Git blob IDs, 102 normalized sentences, and 145 canonicalized
  structured representations.
- A presentation-position-only classifier fit on train labels predicts the
  dev labels with 917 / 989 accuracy (`0.92720`). It maps positions 0 and 1 to
  true, and 2 and 3 to false. Presentation position is source metadata and is
  not a valid model feature; the score diagnoses label/source bias, not model
  quality.
- Train contains 11 exact sentence/structure keys with opposing labels. After
  quarantining the two image-confirmed conflicting parent groups, 12,402 rows
  form 1,604 connected components when linked by original presentation,
  normalized sentence, canonical scene representation, and all six image
  permutation blob IDs. The rare position/label cells have 184, 185, 315, and
  338 independent components respectively. A stricter 200-component target
  for every counterbalanced cell would not be feasible from this train split;
  that per-cell target is a diagnostic threshold, not an existing roadmap
  requirement. More raw rows do not create more independent evidence.

| Presentation position | False-label components | True-label components |
|---:|---:|---:|
| 0 | 184 | 1,454 |
| 1 | 185 | 1,453 |
| 2 | 1,303 | 338 |
| 3 | 1,326 | 315 |

The dev file and image-tree listing are stored outside Git under
`D:\CodexArtifacts\pretrained-reuse-r2-local\nlvr-publisher-dev-data-audit-20261207-attempt-01\`.
The image-tree listing is metadata only; no dev PNG payloads were downloaded.
The reproducible aggregate receipt is
`audit-reproduced-03.json` (SHA-256
`18f1a5ea34727d10c55b7ee4848637394b11231c569fdbd5c801752d9a5af7d8`).

## Scope and limits

The publisher's train and dev metadata plus train/dev image-tree Git metadata
were read at the pinned source. No public test labels, images, model weights,
GPU, or sealed audit were accessed. No fitting or relabeling occurred. This
does not show that every NLVR example is wrong; it shows the publisher dev
split is not independent of train for image/content keys and that the
presentation-position label shortcut transfers strongly.

If NLVR is retained for a narrow synthetic image+text Decision engineering
probe, exclude parent groups `2274` and `2938` wholesale, prevent all parent,
sentence, canonical-scene, and image-blob overlap across train/development,
exclude presentation IDs/order at the serialized model input boundary, and
pre-register position-by-label support before fitting. The current internal
development split and publisher dev labels have both been inspected, so neither
is a blind final audit. The source also has one recorded validator per item
and no writer identity; do not present it as independently adjudicated human
truth or as evidence for natural video/audio/sensor quality.

Reproduction command (new output path required):

```powershell
python -m scripts.audit_nlvr_publisher_dev_leakage `
  --train-jsonl C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train.json `
  --dev-jsonl D:\CodexArtifacts\pretrained-reuse-r2-local\nlvr-publisher-dev-data-audit-20261207-attempt-01\dev.json `
  --train-tree-json C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train-tree.json `
  --dev-images-tree-json D:\CodexArtifacts\pretrained-reuse-r2-local\nlvr-publisher-dev-data-audit-20261207-attempt-01\dev-images-tree.json `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\nlvr-publisher-dev-data-audit-20261207-attempt-01\new-attempt.json
```

Sources: [pinned NLVR repository README](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/README.md),
[pinned train README](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/README.md),
[pinned dev metadata](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/dev/dev.json),
and the [machine-readable manifest](../../manifests/pretrained_reuse/nlvr-publisher-dev-leakage-20261207.json).
