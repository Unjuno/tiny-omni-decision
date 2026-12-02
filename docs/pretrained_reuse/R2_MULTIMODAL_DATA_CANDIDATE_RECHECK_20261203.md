# Multimodal data candidate recheck — 2026-12-03

## Decision

Data coverage and independent labels remain the limiting gates. No candidate
below is admitted for model fitting by this metadata-only recheck. No dataset
payload, labels, or participant-level records were downloaded or opened.

## CUHK-X

The official project page describes 64,267 samples, 40 actions, seven
modalities, and 30 participants, with human activity recognition, understanding,
and reasoning tasks. It says non-RGB recordings for 18 participants are
released, spanning 812 sequences and depth, infrared, thermal, IMU, mmWave
radar, and skeleton data. This is the closest lead found for testing
cross-modal action reasoning, but the public landing page does not state a
reusable dataset license. The linked download page was inaccessible in this
read-only review, so governing terms, exact file inventory, subject/split
structure, label provenance, and media permissions remain **UNKNOWN**. Do not
download or fit it until those gates are resolved from an authoritative source.

## MMCSG

Meta describes spontaneous, human-annotated conversations with transcripts,
segmentation, video, seven-channel audio, and IMU; participant faces are
blurred. The page states that the dataset is intended for research under its
Data License. That statement is insufficient to establish permission for the
product-directed training path, and the license terms and group/split counts
have not been audited here. Keep it as a research-only lead pending a pinned
license review; do not download or use it for product training yet.

## Ambient multimodal ADL dataset

The dataset paper identifies CC BY 4.0 and 8,615 synchronized activity
instances from 14 participants, with audio, vibration, infrared array, light,
and environmental readings. The task labels are supervised activity classes;
some low-rate environmental fields are averaged per activity instance. It is a
potential small sensor-fusion pilot, but 14 people do not support a robust
cross-person quality claim, and it does not provide ordinary video or broad
text/image tasks. It is not a substitute for the four-modality objective.

## Data-quality consequence

- Do not compensate for missing independent groups by treating repeated
  windows, five sensor placements, or multiple segments from one participant
  as independent people.
- For any candidate, first pin the license, obtain exact group and source
  identities, establish label provenance/ambiguity, and define group-disjoint
  validation before downloading or fitting.
- Continue the already authorized BSD35k-CS acquisition and human label-review
  gate without changing its run. Its current metadata-only prefix is not yet
  sufficient evidence of audio-label quality.
- The iNaturalist expansion is exhausted under its frozen observer-disjoint
  eight-taxon gate: only 20 Mallard records remained and the other seven taxa
  had no new records. Do not relax that gate.

## Access and compute

Official project/publisher pages and the already committed local reports were
consulted on 2026-12-03. No archive, dataset labels, or media were downloaded;
no model, feature extraction, training, evaluation, GPU, or paid compute was
used. The live BSD35k-CS acquisition was left untouched.

## Sources

- [CUHK-X official project page](https://openaiotlab.github.io/CUHK-X/)
- [Meta MMCSG official dataset page](https://ai.meta.com/datasets/mmcsg-dataset/)
- [Ambient multimodal ADL dataset paper and license](https://www.mdpi.com/2306-5729/9/12/144)
- [iNaturalist ascending-page coverage gate](R2_INATURALIST_ASCENDING_COVERAGE_20261031.md)
- [BSD35k-CS training data preflight](R2_BSD35KCS_AUDIO_TRAIN_DATA_PREFLIGHT_20261202.md)
