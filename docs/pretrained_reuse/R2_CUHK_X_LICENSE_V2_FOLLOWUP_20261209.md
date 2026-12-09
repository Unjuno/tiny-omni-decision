# CUHK-X License v2 follow-up — 2026-12-09

## Disposition

`NOT_ADMITTED_FOR_PRODUCT_FITTING`. CUHK-X remains a strong *technical*
reference for synchronized sensor streams and multiple action-oriented output
tasks, but the current governing terms do not permit the intended product-
directed use. Do not request, accept, or use the dataset under the current
terms. Reconsider only after the rights holder issues a separate written grant
covering the intended commercial model development and evaluation.

This follow-up supersedes the 2026-12-08 screen's description of the older
code/annotation license terms for the current repository revision. It does
not erase that historical screen or imply that previously downloaded data
were accessed; no dataset payload, task annotations, or participant files were
accessed in this follow-up.

## Pinned source and integrity

- Official repository: `OpenAIOTLab/CUHK-X`.
- Observed `main` revision via `git ls-remote` on 2026-12-09:
  `515953dea50593cfee620ec8084c3f17a5c3df60`.
- Pinned README SHA-256:
  `10787a601b35d1582b0477b27c2ac05763d67f056064fd052bdbffee44e1320d`.
- Pinned LICENSE SHA-256:
  `f91f3c1aee1491a919a88cf2cdcd247532ef0d21b2b412882163ccac5ea06a03`.
- Pinned LICENSE Git blob ID:
  `fb627d0fe1edec2766d645fcc00e9dadc9f007e9`.
- Retrieval used raw files at the exact commit URL and computed hashes in
  memory; no source checkout or dataset download was made.

## Current terms and source claims

The pinned `LICENSE` states Version 2.0 and says it replaces all prior terms
for the project materials. It limits use of all project materials to
non-commercial research, academic, and educational purposes; reserves
commercial rights to the owner; defines development/evaluation of a commercial
product as a commercial purpose; and says the dataset is non-redistributable,
requires explicit written permission before access, and is governed by a Data
Use Agreement. The separate section for derived annotations, splits, and
metadata is also CC BY-NC 4.0, not commercial-use permission.

The pinned README continues to describe 64,267 samples, 30 participants,
seven synchronized modalities, and action recognition, action understanding,
sequential ordering, action selection, and next-action tasks. It says data
are distributed under a DUA and access is requested through the dataset
portal. The project page reports that the currently released non-RGB
recordings cover 18 of 30 participants and 812 sequences. These are publisher
descriptions, not independently audited data counts or quality measurements.

## Data and modeling implications

The source is well aligned with a narrow multimodal action-reasoning research
question: multiple synchronized streams feed distinct action, ordering, and
next-action outputs. Its cross-subject design is also a useful data-splitting
reference. It is not an admitted source for this product objective under the
current terms, and its labels are not calibrated supplied-option decisions.
The 30-person cohort would in any event require careful subject-grouped
uncertainty reporting; the apparent number of clips cannot substitute for
independent participants.

No access request, license acceptance, personal data submission, dataset
download, model load, training, evaluation, or GPU use occurred. No prior
CUHK-X artifact, worktree, or data was modified.

## Reproduction

```text
git ls-remote https://github.com/OpenAIOTLab/CUHK-X.git refs/heads/main
515953dea50593cfee620ec8084c3f17a5c3df60  refs/heads/main
```

Pinned primary sources:

- [README at pinned revision](https://github.com/OpenAIOTLab/CUHK-X/blob/515953dea50593cfee620ec8084c3f17a5c3df60/README.md)
- [LICENSE at pinned revision](https://github.com/OpenAIOTLab/CUHK-X/blob/515953dea50593cfee620ec8084c3f17a5c3df60/LICENSE)
- [Official project page](https://openaiotlab.github.io/CUHK-X/)
