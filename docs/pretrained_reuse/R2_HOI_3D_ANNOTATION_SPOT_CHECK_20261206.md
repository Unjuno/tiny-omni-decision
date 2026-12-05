# Hoi! 3D annotation spot check — 2026-12-06

## Decision

**The inspected file contains useful static geometry annotations, but Hoi!
remains not admitted for fitting.** This spot check narrows one open question in
the existing source screen; it does not establish a usable train/validation
corpus, synchronized video-to-label examples, or an input-necessity task.

## Scope and pinned source

- Official Hoi! page and license: <https://timengelbracht.de/Hoi-Dataset-Website/>.
  It states CC BY 4.0 and describes 3,048 sequences, 381 articulated objects,
  and synchronized sensor streams.
- Dataset record: <https://bonndata.uni-bonn.de/dataset.xhtml?persistentId=doi%3A10.60507%2FFK2%2FQODWTV&version=1.0>
  (DOI `10.60507/FK2/QODWTV`, version `1.0`).
- Public index:
  <https://timengelbracht.github.io/Hoi-Dataset-Website/static/data/manifest.json>.
- The index hash matches the prior screen:
  `736625d38c093ab45e8e414a5348121e7c33f9309ae10fc251bbe5e20a4fd609`.
- Inspected public Dataverse file ID: `50888`,
  `bathroom_1/leica/001/instance_annotations_3d.zip`.
- Index-declared size: 85,370 bytes. In-memory download SHA-256:
  `e8a84cf6214d876fbbcf4aba466fac47145fd1458ab38d6365f3402dc1f0c876`.
- Dataverse API: <https://bonndata.uni-bonn.de/api/access/datafile/50888>.

Only this small annotation archive was read. It was held in memory and not
saved to the repository or artifact directories. The two PLY members were
read as archive bytes to inspect their headers and vertex counts; their point
coordinates were not analyzed. No RGB/video, force/tactile payload, hidden
challenge split, model, or GPU was accessed.

## Observed annotation structure

The archive contains `instance_annotations_3d/instances.json` and two PLY point
clouds. The JSON describes two instances in setup `001`:

| Instance | Type | Description | 3D points | Handle support points |
|---|---|---|---:|---:|
| 1 | revolute | Toilet seat with black cover | 5,200 | 11 |
| 2 | revolute | Pull wooden drawer | 2,277 | 16 |

Each instance has a 2D polygon and mask pixel count, an annotated handle image
point, a 3D handle point, a 3D bounding box, and a point-cloud path. This is
evidence for static object/handle geometry labels. It does not expose an
annotated temporal joint axis, changing object state, force target, or a
sample-level join from the Leica setup to a specific gripper RGB/force/tactile
recording.

The `bathroom_1` location has no verified role in a published train/validation
split in this screen. Therefore the examples must not be treated as train or
evaluation examples. The two instances are also far below independent-group
support for model-quality claims.

## Data-quality implication

This resolves the narrow schema question: 3D instance annotations exist and
include articulation type plus handle geometry. It does not resolve the
larger data bottleneck. Before this source can support a Path A fit, a pinned
split must bind objects and recordings without sharing physical object,
participant, or environment identity; annotation generation and coordinate
frames must be documented; and synchronized sensor/video timestamps must be
verified for actual examples. Until then, the correct disposition remains
`NOT_ADMITTED_FOR_FIT_OR_MODEL_SELECTION`.

The existing Hoi source screen remains authoritative for the full 22-group
stream index, storage estimate, hidden challenge exclusion, and remaining
gates: [`R2_HOI_VIDEO_FORCE_DATA_SCREEN_20261206.md`](R2_HOI_VIDEO_FORCE_DATA_SCREEN_20261206.md).

## Reproduction

The archive can be fetched into memory and its JSON schema/hash checked without
writing a local copy:

```python
import io
import json
import zipfile
from urllib.request import urlopen
import hashlib

payload = urlopen("https://bonndata.uni-bonn.de/api/access/datafile/50888", timeout=30).read()
assert len(payload) == 85_370
assert hashlib.sha256(payload).hexdigest() == (
    "e8a84cf6214d876fbbcf4aba466fac47145fd1458ab38d6365f3402dc1f0c876"
)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    instances = json.loads(archive.read("instance_annotations_3d/instances.json"))
    assert len(instances["items"]) == 2
    for member in ("instance_annotations_3d/points/001.ply", "instance_annotations_3d/points/002.ply"):
        header = archive.read(member).split(b"end_header", maxsplit=1)[0]
        print(member, header.decode("ascii"))
```

The JSON observations above were made from the in-memory ZIP payload. The PLY
headers and vertex counts were inspected, but their coordinates were not
parsed; no archive member was extracted to disk or retained.
