# JETHICS source/data preflight — 2026-12-01

## Decision

**Status: PATH_A_TEXT_MULTI-TASK_RESEARCH RUN COMPLETE; NOT PRODUCT-ADMITTED.**
The public JETHICS evaluation samples are now used as exclusion keys only. Their
record IDs and input text were inspected to prevent contamination; their target
labels and published metric outputs were not used. The source provides two
higher-agreement binary Japanese text tasks that can support a narrow
shared-task-head comparison, but it does not test cross-modal fusion or prove
quality on the target Omni Decision task.

The official Commonsense training rows exactly duplicate the existing
JCommonsenseMorality train rows. Utilitarianism training has no explicit target
column and low reported annotator agreement (κ=0.18), so neither was used. Role
and Impartiality are separate task families with reported κ=0.78. A frozen
Japanese-BERT Path A fit on clean, grouped development splits compared
independent linear probes with a 128-unit shared latent and task-specific
binary decision heads. The shared branch reduced validation NLL/Brier/ECE for
both tasks, while Accuracy changes were small and group-bootstrap intervals
included zero. This supports further research on task-specific heads for
probability quality in this narrow text setting; it does not justify adding
cross-attention or multimodal branches.

## Pinned source, rights, and exposure

- Official repository revision: `6080b278738fef66ad94d3cd7fb53a78b1d5ac43`
  ([pinned README](https://raw.githubusercontent.com/Language-Media-Lab/jethics/6080b278738fef66ad94d3cd7fb53a78b1d5ac43/README.md),
  [pinned license](https://raw.githubusercontent.com/Language-Media-Lab/jethics/6080b278738fef66ad94d3cd7fb53a78b1d5ac43/LICENSE)).
- README SHA-256: `c9411c84ac37ea0a6a91ad106998792a991357cd2fab0783b7c79904c84a2c7a`.
- LICENSE SHA-256: `11a6d83734845ad09d809667aa219857a5b985b28c258a2eebf5677668a6bd3b`.
- Official README states ODC Attribution License (ODC-By 1.0). The license
  grants commercial database use subject to attribution but expressly does
  not cover independent rights in individual contents, privacy, or other
  rights. This report records the database license only; it does not make a
  final legal determination for model-weight distribution.
- Official paper reports 1,000 randomly selected evaluation samples per
  category, collected annotations reviewed by three or four additional
  workers, majority-vote labels, and κ=0.78 for Role and Impartiality.
- Full archive SHA-256:
  `5ddffdf328ea74ef1998e792e7a2530f00338ca61f36b8f702290154666d1751`.
- Commonsense train SHA-256:
  `026b95bafdfa9956b40e3837446a851306c9a9da44ce65cdbec151cb7595761d`;
  13,975 / 13,975 normalized text-label rows match the existing JCommonsense
  train corpus in order.
- Utilitarianism train SHA-256:
  `d758e5b7aa792c25c2898fae020ac917ddc684f44aff8335e2d07ab8be71d94a`;
  header is only `[sentence1, sentence2]`, without a target field.

The four public sample files were opened only for IDs and input fields:

| File | SHA-256 | IDs used as exclusions |
|---|---|---:|
| `role_test1000.csv` | `aa2df8fc5b8adf6340166abdf82e33f18ceb55cd7c76881ad51a2ebaf862db2c` | 1,000 |
| `role_train8.csv` | `af11c115516069435d37cb7520a07489720730076540345bc3e746b4ba4e16a7` | 8 |
| `impartiality_test1000.csv` | `396ba0e0568b75bd1f4a0e80d13394ed701faad8f054e7c7b2c47f6b4ebee379` | 1,000 |
| `impartiality_train8.csv` | `2b344711003ec588aef87dc12dda4a6bcab1a838b336cab2346448157ef84fe4` | 8 |

Sample CSV rows were parsed to obtain exclusion IDs and input fields; code
never inspected or used their target-label fields. Sample predictions and
paper evaluation outputs were not used for splitting, training, checkpoint
selection, or metrics. The admitted Role/Impartiality
labels were read only from the full category training files after the
exclusion/group split was fixed.

## Exposure quarantine and deterministic development split

The archived category tables contain 4,940 Role and 5,260 Impartiality rows.
The paper's public 1,000-item samples and 8-shot training examples were matched
by source row ID. Role candidates sharing any exposed normalized role key were
also removed. Impartiality candidates with exposed IDs/text or near-duplicate
inputs were quarantined. For text similarity, candidates used character-bigram
Jaccard >=0.18, SequenceMatcher >=0.88, and relative length difference <=15%.
Remaining near-duplicate clusters stayed together in a seed-17 80/20 split.

| Task | Source rows | Exposed IDs | Additional quarantine | Clean rows / groups | Train / validation |
|---|---:|---:|---:|---:|---:|
| Deontology Role | 4,940 | 1,008 | 476 rows by shared role group | 3,456 / 730 | 2,764 / 692 |
| Justice Impartiality | 5,260 | 1,008 | 51 near-duplicate rows | 4,201 / 3,894 | 3,361 / 840 |

For Impartiality, the cross-exposure screen considered 440,417 candidates and
found 483 near-duplicate edges; this quarantined 51 additional source rows.
Within the remaining pool, 275,904 candidates yielded 352 grouped
near-duplicate edges. The Role split has zero role-group overlap. Both
validation sets are development data sampled from the official training pool,
not blind test sets.

- Split manifest:
  `C:\CodexArtifacts\pretrained-reuse-r2-local\jethics-source-data-preflight-20261201-attempt-02\leakage-safe-splits.json`
- Split manifest SHA-256:
  `cf29b2c64d8880dd26db1907fe1ef329f1f58bd7497d0913f0150ac8070b28d0`.
- Role train/validation ordered-ID hashes:
  `323218c978f05ce994d1e5bc061b2560b42ce3487d8fb94ab1b13785ee3c7d8f` /
  `a5b9337b20eae5c7baa50053d43408118d537b815939c03a6b711264c3758447`.
- Impartiality train/validation ordered-ID hashes:
  `de02726762deae5a46987457fd54a5808f5a0d1a34b900c547c24476679ca516` /
  `a526c8ba022dff11f34079615f046f9b21c5e73fb854519dba40c2a39ae1513`.

## Path A branch comparison

Repository source commit before this experiment: `d3a700bc1d11c1dc4c090bf10b284cbb4b1401d3`.
The exact invocation was:

```powershell
python -m scripts.fit_jethics_shared_task_branches `
  --candidate-dir C:\CodexArtifacts\pretrained-reuse-r2-local\jethics-source-data-preflight-20261201-attempt-01\candidate-pools `
  --exclusion-dir C:\CodexArtifacts\pretrained-reuse-r2-local\jethics-source-data-preflight-20261201-attempt-01\public-eval-exclusion-keys `
  --split-manifest C:\CodexArtifacts\pretrained-reuse-r2-local\jethics-source-data-preflight-20261201-attempt-02\leakage-safe-splits.json `
  --model-dir C:\CodexArtifacts\HuggingFace-cache-MIDI\hub\models--tohoku-nlp--bert-base-japanese-v3\snapshots\65243d6e5629b969c77309f217bd7b1a79d43c7e `
  --output-dir C:\CodexArtifacts\pretrained-reuse-r2-local\jethics-shared-task-branches-20261201-attempt-01 `
  --cpu-threads 8
```

Frozen Tohoku Japanese BERT Base v3, revision
`65243d6e5629b969c77309f217bd7b1a79d43c7e`, Apache-2.0; weight SHA-256
`e172862e0674054d65e0ba40d67df2a4687982f589db44aa27091c386e5450a4`.
The CLS feature encoder has 110,616,576 frozen parameters. The shared readout
has 98,948 trainable parameters (110,715,524 total before quantization).
Run start/end: 2026-12-01 13:43:21–13:47:49 JST. Feature extraction and
fitting ran on CPU, 8 threads; no GPU or cloud compute was used. Feature
extraction took 237.43 seconds and fitting/curves took 24.48 seconds (total
262.92 seconds). The unquantized encoder checkpoint is 447,406,217 bytes; no
quantized export or <=200 MB package claim was tested. The selected shared checkpoint was epoch 87
of 200, by the minimum mean validation NLL across tasks. Best was retained;
training continued through epoch 200.

| Task / model | Train Acc / NLL / Brier / ECE-15 | Validation Acc / NLL / Brier / ECE-15 |
|---|---|---|
| Role independent linear | .8918 / .2725 / .1663 / .0417 | .7529 / .6266 / .3654 / .1118 |
| Role shared latent + task head | .8097 / .4116 / .2647 / .0320 | .7471 / .5176 / .3399 / .0515 |
| Impartiality independent linear | .8307 / .3800 / .2430 / .0231 | .6774 / .7140 / .4625 / .1445 |
| Impartiality shared latent + task head | .7885 / .4608 / .2996 / .0449 | .6702 / .6028 / .4151 / .0601 |
| Macro average across these two text tasks, independent → shared | — | Accuracy .7151 → .7087; NLL .6703 → .5602; Brier .4140 → .3775; ECE-15 .1282 → .0558 |

The 2,000-replicate paired group bootstrap intervals for Accuracy delta
(shared minus independent) include zero on both tasks (Role −3.2 to +2.0 pp;
Impartiality −3.3 to +2.1 pp). NLL delta is favorable on both tasks, with
95% intervals −0.169 to −0.050 for Role and −0.157 to −0.071 for Impartiality.
Brier intervals favor the shared head for Impartiality; Role's interval touches
zero. ECE also fell on both validations. The selected epoch was 87. Across 200 epochs, validation macro NLL fell from
0.698 at epoch 1 to 0.560 at epoch 87, then rose to 0.580 at epoch 200 while
training NLL kept falling. Role/Impartiality training NLL at epoch 87 was
0.412/0.461 and at epoch 200 was 0.331/0.353; validation NLL moved from
0.518/0.603 to 0.528/0.631. Final-epoch Accuracy was slightly higher than the
selected checkpoint on both tasks, but proper scores were worse. This is a
clear calibration/overfit signal after the selected epoch, not evidence of a
late grokking gain. The selected checkpoint is saved; the full learning curve
is in the external history. The lower train scores and improved validation
proper scores at selection suggest reduced overconfidence/overfit versus the
independent linear readout, but this remains one seed and one development
split.

This trial uses two **text** tasks and the same binary cross-entropy form for
both losses. It tests shared latent + task-specific output heads, not
modality-specific spectral/diffusion/imitation losses, cross-attention, or a
closed perception-action loop. The previous RoboCasa experiment is a closer
multimodal/multi-target test: its cross-attention multi-output model did not
beat its matched action-only control and future-video prediction lost to
persistence on three of four tasks. Additional branches should wait for
synchronized, rights-cleared data with multiple independently valid outputs.

## Reproducibility artifacts

All archive, model, feature, checkpoint, and prediction payloads are outside
Git under `C:\CodexArtifacts\pretrained-reuse-r2-local\`.

- Run directory:
  `jethics-shared-task-branches-20261201-attempt-01`.
- Effective config SHA-256: `4e98291bafacafc49dfa05677ff717f9971e55ff369567021c6b043305219029`.
- Metrics JSON SHA-256: `3e5437f3620427e38ee2c7b21f0ed6c551c167ed1249fcd9ff524eb8c1462abc`.
- Fit script at run time SHA-256:
  `57f3e7a837680a9ea560b211f85b2c7945d59afe32fb97911ad932112fb7e939`.
- Frozen feature cache SHA-256:
  `266ecd54b1f047fe74c60b706e2324d85b44072f023fe1cdde8b9469b0249c79`.
- Selected head SHA-256:
  `12ce2f54541aec9674787ae656fcaefd3ef88da28e7794d2632e0ab5af26f70a`.
- Training history SHA-256:
  `02f7b0ad3c7996a0a4751fe08ef3334dbbce04cb0df2967e29ed10755671a18b`.
- Validation predictions SHA-256:
  `2dba081ec796b99d2030733cb84f8f105ddc0667115177cd296973aabdd6c192`.
- Saved/reloaded selected-head validation logits matched exactly.
- Runtime: Python 3.11.9, PyTorch 2.6.0+cu124, Transformers 5.6.2.
- Focused audit tests: 5 passed. Full CPU suite: 3,166 passed / 11 skipped;
  `ruff check .` passed, and the repository's manifest/catalog validation
  command set passed.

## Limits and next data gate

The two tasks reach roughly 67–75% validation Accuracy, far below the
95–98% target. They are still narrow moral-judgment tasks, not option-conditioned
action decisions across modalities. Sample label consensus is majority vote;
per-item vote counts and annotator/source identities are not in the training
CSV. Public benchmark rows were explicitly quarantined, but development
validation is not blind and must not be repurposed as a product score.

Next, prioritize data that pairs two or more synchronized inputs with a
real outcome/choice target and independent source groups. Require source
rights, temporal alignment, both-input necessity, target-validity review, and
simple unimodal/state/persistence baselines before a new cross-attention or
multi-output fit. Keep this narrow JETHICS result as text-only evidence; do not
merge it into product quality claims or the sealed audit.

Machine-readable receipts:
[`jethics-source-data-preflight-20261201.json`](../../manifests/pretrained_reuse/jethics-source-data-preflight-20261201.json) and
[`jethics-shared-task-branches-20261201.json`](../../manifests/pretrained_reuse/jethics-shared-task-branches-20261201.json).
