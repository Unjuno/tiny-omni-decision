# MAVD audio/video temporal annotation quality — 2026-12-01

## Result

The MAVD-only annotation subset contains 540 clips. Across the 663 selected
audio vehicle-class interval rows, 126 (19.0%) are marked
`non_identifiable_vehicle_sound`. The source defines this flag as a vehicle
sound whose individual source cannot be uniquely identified; it does not mean
the vehicle class is unknown. It therefore blocks claims that an audio event
has been matched to a particular visible vehicle instance.

For each vehicle class, this audit compared audio intervals with timestamps of
visible (`visibility >= 1`) video annotations. Of 524 clip/class pairs marked
present in both modalities, 520 have at least one observed video frame time
inside an audio interval. Four pairs (three car, one bus) have no such sampled
frame. Because the annotation table records object frames rather than a
continuous visibility interval, those four cases are unresolved; absence of a
sampled frame inside the interval does not prove the visual object was absent.

| Class | Video clips | Audio-labeled clips | Both in clip | Observed frame in audio interval |
|---|---:|---:|---:|---:|
| Car | 471 | 356 | 350 | 347 |
| Bus | 107 | 125 | 96 | 95 |
| Motorbike | 76 | 72 | 60 | 60 |
| Truck | 33 | 20 | 18 | 18 |

The 520/524 observed overlap is a useful consistency signal, but it does not
establish same-instance audio/video correspondence. The task remains a
coarse class-presence conjunction, with only four physical recording sites
and a particularly sparse truck positive class. It is suitable only for a
narrow development pilot with site-held-out folds and unimodal controls; it
cannot support a general AV fusion or product-quality claim.

## Reproduction

Run `scripts/pretrained_reuse/audit_mavd_av_temporal_alignment.py` with the
MAVD-filtered Urbansas video and audio CSVs. The script filters video rows to
`subset=mavd`, uses visible frame times and audio interval endpoints as
published, and reports per-class counts. It does not use media pixels or
waveforms. Two synthetic regression tests passed; Ruff passed.

The local audit receipt is outside Git at
`C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-temporal-audit-20261201-attempt-01\audit.json`.
No model was loaded and no training/evaluation was performed by this audit.

## Source semantics

The [Urbansas record](https://zenodo.org/records/6658386) describes audio
annotations as time intervals and video annotations as timestamped object
observations. Its non-identifiable flag means an individual audible vehicle
cannot be uniquely identified. The source is licensed CC BY 4.0 for these
annotations; the MAVD media subset is separately documented as CC BY 4.0.
