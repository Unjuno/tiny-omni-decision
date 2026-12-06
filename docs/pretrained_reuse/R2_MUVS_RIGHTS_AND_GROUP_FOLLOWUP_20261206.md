# MUVS rights and group-quality follow-up — 2026-12-06

## Updated source status

The current official [Zenodo MUVS v1.0 record](https://zenodo.org/records/20708683)
now displays **CC BY 4.0** for the deposited record. The already-present
9,742,259-byte `data.zip` matches the official MD5 and a recorded SHA-256.
This corrects the 2026-10-28 source screen's then-current observation that the
Zenodo license field was blank. The [publisher project page](https://swperfi-project.github.io/Pages-dev/MuvsDataset-page/)
states that videos are held separately on public GCS, reports face blurring,
and describes roughly 164.9 GB of periods. The record license does not by
itself verify rights or consent for those separately hosted video recordings;
no GCS video was requested or opened.

## Train-only metadata audit

The pinned archive was opened only for `data/fragments/train/*` and matching
`data/annotations/*` members. Test CSV contents and labels were not opened;
only event filenames from the ZIP directory were used for the split screen.
The read-only script is
[`audit_muvs_train_metadata_quality.py`](../../scripts/pretrained_reuse/audit_muvs_train_metadata_quality.py).

| Train-only measure | Result |
|---|---:|
| Event files | 12 |
| Sensor rows | 128,193 |
| Labelled fragments | 3,208 |
| Candidate-set / selected-label mismatches | 0 |
| One / two / three camera options | 27 / 1,063 / 2,118 |
| `cam_1` / `cam_2` / `cam_3` labels | 675 / 1,684 / 849 |
| Global majority label fraction | 52.49% |

The majority fraction is a train-label prior, not model performance. The 27
one-option rows are deterministic choices and must be reported separately in
any future metric. Candidate IDs are fragment-relative and should be scored as
supplied options, not treated as globally stable camera classes.

The metadata has **six filename-derived venue/date proxy groups** on the train
side and three on the test side. `naperville/20240608` occurs on both sides:
two train event filenames and three test event filenames share that proxy.
This does not prove that the same camera, person, or recording session is
shared, but it means the publisher split is not demonstrably independent at
that source-group level. A global `cam_2` prior already reaches 52.49%; the
task also needs a candidate-order and metadata-only shortcut baseline.

Most accelerometer, gyroscope, magnetometer, light, pressure and proximity
fields are present in 128,135/128,193 sensor rows. GPS and orientation fields
are present in 103,355/128,193 rows (80.62%); missingness must be explicit in
any feature contract. There are only 12 train events and six coarse
venue/date proxies, far below the roadmap's provisional independent-group
screen. The camera-choice labels are described as expert-selected, but this
archive supplies no multi-reviewer agreement measure.

## Disposition

MUVS is **not admitted for paired video+sensor fitting or validation-based
selection**. The archive license supports inspection/use of the deposited
metadata under attribution, but the video-rights gate, source independence,
and task controls remain open. The metadata supports only a possible narrow
train-only sensor-mechanism diagnostic; no such fit was run because the group
support and split-proxy overlap are too weak for a quality claim. Do not read
test labels, fetch GCS videos, or describe this as general multimodal Decision
evidence. No model, feature extractor, GPU, or sealed audit was used.

Pins and machine-readable counts are in
[`muvs-train-metadata-quality-followup-20261206.json`](../../manifests/pretrained_reuse/muvs-train-metadata-quality-followup-20261206.json).
