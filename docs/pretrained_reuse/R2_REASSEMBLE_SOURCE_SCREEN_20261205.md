# REASSEMBLE source screen — 2026-12-05

## Decision

`NOT_ADMITTED_FOR_BROAD_QUALITY_SELECTION`; retain as a high-value,
narrow multimodal task candidate. It is the strongest current source found for
an authentic synchronized audio/video/sensor action task, but the published
recording-level split has only 148 groups (111 train, 37 public test), does not
identify independent operators, and the test split is already publicly
reported. It cannot support the project's provisional 200-group screening
floor or a general four-modality quality claim. No model fitting or test-set
inspection was performed.

## Pinned publisher record and license

- TU Wien Research Data record: `10.48436/0ewrv-8cb44`
  (`https://researchdata.tuwien.ac.at/records/0ewrv-8cb44`)
- Record revision ID: `6`; version index `1`, latest at audit time.
- Official API declares `CC-BY-4.0` for the dataset. Attribution is required.
  This is a publisher declaration, not an independent legal opinion on every
  recorded person/object or downstream use.
- Official metadata file checksums:
  - `data.zip`: 58,881,334,586 bytes, MD5
    `812103a652ca9201e87a3bcecfee4ef3`
  - `splits.zip`: 1,094 bytes, MD5
    `641882928ef3a8b2c3db41ac7c60b994`
  - `README.txt`: 8,138 bytes, MD5
    `2e1394a2fa65e4ebb6c1fd64136cb0a0`
  - `poses.zip`: 89,431 bytes, MD5
    `2f3f86b65dc6312b504072a2460314c2`
- Raw record API JSON SHA-256: `9abf9ec1cf3474ede5b8b1ffc3132362ef20270697771ab8fd5e27d713fbc006`.
- Official GitHub code was pinned read-only to commit
  `432cc15ce3e028edc2f98a786f28bf6baf31ac6`; its software license does not
  replace the dataset license.

## Data and task evidence

The publisher describes 4,551 demonstrations, 4,035 successful and 516
unsuccessful, from a single robot setup and one assembly board across four
actions and 17 objects. It contains three RGB views, three microphone streams,
event-camera video/events, force/torque and proprioception with per-stream
timestamps. Segment labels include start/end, success, action text, and
hierarchical low-level skills. Publisher materials say synchronization was
validated, transcripts corrected automatically or manually, and labels
reviewed. This supports narrow action segmentation, action-object choice,
success prediction, or sensor-conditioned temporal prediction; it does not
provide drawing tasks or broad open-world video decisions.

The small official `splits.zip` was fetched in memory and MD5-verified; its two
members were separately SHA-256 hashed. `train_split1.txt` contains 111 unique
recording IDs (`18f48738a11300ffb49f96733cbd0a47e550a1ed7eb4e29736477e45edd1afd8`),
and `test_split1.txt` contains 37 unique recording IDs
(`2f88ff557e741c2ca8b48048659d3bb51e3b95ca35ff352425c3c4686e1de881`), with
zero overlap. Each ID maps to one timestamped HDF5 recording, so recordings,
not the 4,551 segments, are the split groups. Both sets include recordings
from all five collection dates. The publisher README calls the latter a
validation split while the actual member is named `test_split1.txt`; preserve
that discrepancy and treat it as public test. Published dataset results make
it unsuitable as a blind audit.

The publisher lists ten recording-level defects: seven map to train, two to
test, and one is absent from both split lists. They include missing/partial
hand-camera data, invalid final force/torque, a broken gripper, missing pose,
and absent initial idle segments. These records must remain visible with
per-modality missingness and task-specific exclusion accounting; do not drop
them silently. Operator/session identity beyond the recording timestamp is
not published, and the method describes an operator in the singular. Thus 148
recordings are not evidence of 148 independent people or independent sites.
The action-object and success distributions still need a label-blind inventory
from HDF5 metadata before any fit.

## Storage and disposition

The full data archive is 58.88 GB decimal. At the audit observation, D: had
68.56 GB free while the concurrent BSD35k-CS acquisition still needed the
remaining selected audio records; a full archive download was therefore not
safe. No data.zip bytes, HDF5 rows, video, audio, action/sensor values, public
test labels, or model outputs were opened. Only the small README/split metadata
was read in memory; no file was written to a run or dataset directory. No GPU,
cloud compute, or paid resource was used.

Do not change the 200-independent-group threshold or call this a product
quality dataset. Reconsider it only for a predeclared narrow mechanism study
if a label-blind HDF5 inventory confirms class/segment support and the study can
retain the official test untouched while using recording-grouped validation
inside the 111 train recordings. Report the resulting low power and the single-
lab/operator limits explicitly. This candidate may justify a later action plus
future-state or success auxiliary-loss comparison; it does not by itself
justify a shared Lens, cross-attention, or a broad model claim.

## Sources

- [Official TU Wien research-data record](https://researchdata.tuwien.ac.at/records/0ewrv-8cb44)
- [Official REASSEMBLE project page](https://tuwien-asl.github.io/REASSEMBLE_page/)
- [Official code repository at pinned commit](https://github.com/TUWIEN-ASL/REASSEMBLE/tree/432cc15ce3e028edc2f98a786f28bf6baf31ac6)
