# JETHICS source/data preflight — 2026-12-01

## Status

**Role and Impartiality are admitted only for a narrow, train-derived Path A
research comparison.** The official public evaluation samples are excluded by
row ID and input content. Their labels and paper-reported scores were not used.
This does not admit the dataset for product release or establish model quality
beyond two Japanese text-classification tasks.

## Pinned source and rights

- Official repository revision: `6080b278738fef66ad94d3cd7fb53a78b1d5ac43`.
- README SHA-256: `c9411c84ac37ea0a6a91ad106998792a991357cd2fab0783b7c79904c84a2c7a`.
- LICENSE SHA-256: `11a6d83734845ad09d809667aa219857a5b985b28c258a2eebf5677668a6bd3b`.
- Database terms: ODC Attribution 1.0. The license grants use of the database
  subject to attribution, but explicitly excludes independent rights in
  individual contents, privacy, and other rights. No final legal conclusion is
  made here about distributing weights trained on these items.
- Paper: <https://arxiv.org/abs/2506.16187>. It reports 1,000 randomly
  selected evaluation examples per category and κ=0.78 for Role and
  Impartiality. It describes majority-vote review by three or four workers.

The pinned full archive is SHA-256
`5ddffdf328ea74ef1998e792e7a2530f00338ca61f36b8f702290154666d1751` and is
stored outside Git. The Commonsense train file (13,975 rows) exactly duplicates
existing JCommonsenseMorality training rows. The Utilitarianism train file has
no explicit label column and the paper reports κ=0.18; neither was fitted.

## Public-example exclusion and data splits

Public `*_test1000.csv` and `*_train8.csv` files were opened only for record
IDs and input fields. Target labels were not referenced. Role rows sharing an
exposed role key were removed. Impartiality rows with exposed IDs/text and
near-duplicate inputs were removed using character-bigram Jaccard >=0.18,
SequenceMatcher >=0.88, and <=15% relative length difference. Remaining
near-duplicate groups were kept intact in a deterministic seed-17 80/20 split.

| Task | Source | Public IDs excluded | Extra group/near-text rows excluded | Remaining rows / groups | Train / validation |
|---|---:|---:|---:|---:|---:|
| Role | 4,940 | 1,008 | 476 | 3,456 / 730 | 2,764 / 692 |
| Impartiality | 5,260 | 1,008 | 51 | 4,201 / 3,894 | 3,361 / 840 |

For Impartiality, 440,417 cross-exposure candidate comparisons produced 483
near-duplicate edges; 51 distinct additional rows were quarantined. Within the
remaining pool, 275,904 candidates produced 352 edges used to keep related
items in the same fold. The ordered train/validation ID hashes and source
checksums are in the split receipt. Validation is sampled from official train
and is development-exposed, not a blind benchmark.

The fit comparison and full receipts are in
[`R2_JETHICS_SHARED_BRANCHES_20261201.md`](R2_JETHICS_SHARED_BRANCHES_20261201.md)
and [`jethics-source-data-preflight-20261201.json`](../../manifests/pretrained_reuse/jethics-source-data-preflight-20261201.json).

No model read public evaluation targets, and no sealed audit was opened.
