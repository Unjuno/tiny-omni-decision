# MAVD site-level rare-class support audit — 2026-12-06

## Result

The fixed MAVD conjunction corpus has 540 unique ten-second clips from four
physical sites. Recounting the existing target rows by site shows that the
scarce positive classes are poorly supported across independent groups:

| Candidate | Positive clips | Positive support by site | Sites with positives | Largest site's share |
|---|---:|---|---:|---:|
| Car | 350 | 147 / 39 / 104 / 60 | 4/4 | 42.0% |
| Bus | 96 | 39 / 23 / 12 / 22 | 4/4 | 40.6% |
| Motorbike | 60 | 46 / 6 / 7 / 1 | 4/4 | 76.7% |
| Truck | 18 | 10 / 4 / 0 / 4 | 3/4 | 55.6% |

The ordered site counts are `-34.9030472,-56.1482198`,
`-34.9107634,-56.1655152`, `-34.9111738,-56.178331`, and
`-34.9121037,-56.1656882`. This makes the rare-class issue concrete: truck
has a site with no positive clip, and nearly all motorbike support comes from
one site. Four-fold site-held-out scores for these classes therefore have
very low positive denominators and cannot establish robust rare-class quality.

This is a label-support audit of the already-used development task, not a new
model result or a claim that label quality is poor. A new data cohort should
increase independent parent recordings/sites and support for the rare targets;
repeating the 540 clips cannot do that. Before fitting, register the group
split and minimum per-group target support from the intended uncertainty and
power analysis. Do not balance or duplicate the current clips and call them
new evidence.

## Provenance and method

- Source task corpus: `decision-examples.jsonl`, SHA-256
  `818bf4acc39695e23e4e7c3b27afcf8ee5809e220830b8f59e5e323e7d171a8b`.
- Corpus summary: `summary.json`, SHA-256
  `66a79364391b28236397fe64b607475167996924ed5fa549934902db6b856abc`.
- The audit requires the exact pinned corpus hash, rejects duplicate decision
  IDs and targets that disagree with `audio_target AND video_target`, and
  counts unique positive clips for each candidate/site.
- Output: `C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-site-support-audit-20261206-attempt-01\result.json`,
  SHA-256
  `dd6b963268d35d95bc38814d47ad8ee3fa989f5eec2ade3477ec45fff3fcc427`.
- The run read only the existing JSONL labels. It opened no media, model,
  checkpoint, validation predictions, official test labels, or sealed audit;
  it used no GPU and made no optimizer updates.
- Reproduction:

```powershell
python scripts/audit_mavd_site_class_support.py `
  --examples C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-decision-task-20261201-attempt-02\decision-examples.jsonl `
  --expected-sha256 818bf4acc39695e23e4e7c3b27afcf8ee5809e220830b8f59e5e323e7d171a8b `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-site-support-audit-20261206-attempt-01\result.json
```

The script hash, input hashes, result hash, counts, and access-scope flags are
recorded in the companion manifest. Three unit tests cover unique support,
duplicate rejection, and conjunction-label consistency.
