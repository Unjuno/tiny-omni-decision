# M3ED synchronized sensor source screen (2026-12-01)

## Disposition

`REVIEW_NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`. M3ED is a technically relevant
temporal RGB/event/LiDAR/IMU corpus, but its official license is CC BY-SA 4.0.
This project has not established whether training derived model weights would
trigger share-alike obligations compatible with the intended product and
artifact distribution. Do not ingest or fit it until that rights question is
resolved. The source also contains no audio and is not itself an option-based
Decision benchmark.

## What the source establishes

The official site describes synchronized, labeled recordings across a car,
quadruped robot, and UAV, in urban, indoor, forest, and other environments.
The sensor suite includes stereo event cameras, grayscale and RGB cameras,
IMU, 64-beam LiDAR, and RTK localization. The site describes 110 minutes of
outdoor driving; this is a focused robotics corpus, not broad everyday-world
coverage. The download page provides sequence-level links and a list supporting
train/test selection. The sequence page visibly marks some car sequences as
test; those test assets and labels were not opened or downloaded.

The task labels are principally geometric/robotics supervision (depth, pose,
semantics, point clouds, scans), not human-authored candidate decisions. They
could support a narrowly defined temporal state/prediction task after rights,
train/validation grouping, and label semantics are audited. They cannot by
themselves establish high-accuracy general Decision behavior or audio-video
fusion.

## Scope and next gate

This was a metadata-only screen of the official project pages and AWS Open Data
Registry. No bucket listing, sequence payload, test labels, model, GPU, or paid
compute was accessed. Before any data acquisition, require: (1) project review
of CC BY-SA implications for trained weights and derivative artifacts; (2) a
pinned dataset-list revision and byte-level subset inventory; (3) a train and
validation partition grouped by recording/scene, with test untouched; (4) a
specific temporal Decision target that can be derived without label leakage;
and (5) a storage/runtime estimate. If those gates fail, retain M3ED as a
research reference only and prioritize permissively licensed sources with
human-verified, source-grouped decision targets.

## Primary sources

- [Official M3ED overview and license](https://m3ed.io/)
- [Official data overview](https://m3ed.io/data_overview/)
- [Official sequence inventory](https://m3ed.io/sequences/)
- [Official download instructions](https://m3ed.io/download/)
- [AWS Open Data Registry entry](https://registry.opendata.aws/m3ed/)
- [Pinned source code and dataset-list repository](https://github.com/daniilidis-group/m3ed)
