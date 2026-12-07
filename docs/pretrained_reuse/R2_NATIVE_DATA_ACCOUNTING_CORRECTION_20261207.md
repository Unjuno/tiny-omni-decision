# Native Path A data-accounting correction — 2026-12-07

## Why this correction was needed

The readiness report paired the full-extent repeat run with the **center-crop**
fresh run, then labeled that pair full-extent × fresh coverage. It also said
selected-step consumption was unavailable, although all four saved fit
receipts contain `selected_accounting`. The original readiness manifest is
preserved; this report and its companion manifest correct its interpretation.
The preserved readiness manifest also mismatches `tracked_config_sha256` in
`fresh_coverage_run`: result `c93da...` and config `7a6...` identify the
center-crop fresh run, while tracked config `7758...` belongs to full-extent
fresh attempt 04. The original manifest is left untouched; the mismatch is
explicitly captured in the correction manifest.

The factorial analyzer also defaulted to nonexistent
`native-full-extent-fresh-long-fit-01`. The verified successful run is attempt
04. The script default and a regression test now point to attempt 04.

One accounting distinction matters: the receipt key `unique_questions` counts
distinct sample IDs. It does not count normalized question/candidate content.
The separate corpus-content audit found 24,950 exact question/candidate pairs.
Those numbers answer different questions and must not be conflated.

## Provenance and common conditions

All four runs used seed 17, 32,768 optimizer updates, 262,144 run-wide example
presentations, the same initialization lineage, the same 24,346 ordered
validation IDs (`db7d0f1d09319a48a7725ed36ccb515cdcc85a409f019400cf0062be38768f30`),
and the same hierarchical macro-NLL selector. The 2×2 factorization varies
visual preprocessing (center crop/full extent) and sampling pool (repeat/fresh).
Run receipt and config hashes, selected-step accounting, and endpoint metrics
are recorded in the [machine-readable correction](../../manifests/pretrained_reuse/native-data-accounting-correction-20261207.json).

## Selected checkpoints

| Cell | Best step | Presentations to best | Distinct sample IDs / repeats | Media assets | Macro Accuracy | Macro NLL | Macro Brier | Macro ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Center crop, repeat pool | 8,192 | 65,536 | 6,656 / 58,880 | 3,114 | 37.42% | 1.63025 | 0.70567 | 0.12608 |
| Center crop, fresh pool | 8,192 | 65,536 | 12,800 / 52,736 | 5,385 | 36.38% | 1.65908 | 0.72152 | 0.13224 |
| Full extent, repeat pool | 12,288 | 98,304 | 6,656 / 91,648 | 3,114 | 38.76% | 1.67351 | 0.71743 | 0.13535 |
| Full extent, fresh pool | 4,096 | 32,768 | 12,800 / 19,968 | 5,385 | 33.79% | 1.64253 | 0.72099 | 0.08767 |

The selected full-extent fresh checkpoint used twice as many distinct sample
IDs as full-extent repeat, but macro Accuracy was 4.97 percentage points lower.
Its NLL improved by 0.03098 and ECE by 0.04768, while Brier worsened by
0.00356. These are validation-selected checkpoint comparisons on already
observed development data.

## Fixed 32,768-step endpoint

The preserved factorial analysis evaluates the same final step for each arm.
Fresh minus repeat at full extent is +5.55 percentage points macro Accuracy,
but macro NLL is 0.20689 worse. Macro Brier improves by 0.08406 and ECE by
0.05767. Video Accuracy changes by −0.75 points and Video NLL worsens by
2.8411. The 10,000-replicate paired group bootstrap estimates the macro
Accuracy gain at +5.35 points (95% percentile interval +3.17 to +8.76), while
the macro-NLL interval includes zero. Video NLL increases by 2.841 (interval
+1.741 to +3.962).

At center crop, fresh minus repeat at the same endpoint increases macro
Accuracy by 3.07 points and improves macro NLL, Brier, and ECE. Thus the
fixed-budget endpoint supports a task-specific Accuracy benefit from the
larger sample-ID pool, while the selected-checkpoint comparison has the
opposite Accuracy direction and calibration/Video trade-offs remain. The
validation was already exposed and informed checkpoint selection; these
results are diagnostic, not a blind quality claim or proof that data quantity
is the only cause.

## Input-specific unique coverage

A follow-up CPU audit joined the sampler prefixes back to the pinned 100,580
training rows. It identified a decision input by modality, observation ID,
NFKC/casefold/whitespace-normalized question, and sorted normalized option
set. Under this explicit rule, each distinct ID is a unique decision input,
and duplicate normalized inputs have no target conflicts. At selected steps,
repeat-pool arms contain 6,656 decision inputs / 5,107 observation IDs / 3,114
media assets, while fresh-pool arms contain 12,800 / 8,417 / 5,385. Every arm
has the same 512 CLEVRER decision rows from 256 scenes; the additional fresh
coverage is from non-video sources. The complete source-by-source result and
input hashes are in the companion decision-coverage manifest and audit JSON.
This confirms the sampler's distinct rows are meaningful input-specific
decisions, but it also shows these runs do not test a larger independent Video
pool.

## Scope

This is a read-only reconciliation of existing receipts and saved validation
predictions. No model was trained, no GPU was used, no corpus or checkpoint was
changed, and no sealed audit was loaded. The original readiness manifest
remains intact; this correction supersedes its mislabeled factorial
interpretation and missing selected-step accounting statement.
