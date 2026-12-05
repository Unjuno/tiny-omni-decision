# BSD35k-CS media-identity split correction — 2026-12-03

## Change

The completed-corpus validator previously rejected an exact duplicate waveform
when its records belonged to uploader groups assigned to different folds. The
split builder now joins uploader groups connected by identical, file-verified
audio SHA-256 values, including transitive connections, before assigning the
resulting source components to five folds. Class-presence stratification,
seed 17, deterministic tie-breaking, and all source rows are retained. Long
duration exclusions remain outside the included-media split.

The validator computes hashes from the acquired files after checking their
manifest hashes. It then verifies that exact duplicate media stays in one fold,
reports the media-identity assignment hash, counts duplicate groups with
conflicting source classes, and keeps duplicate rows in the corpus. This is a
split-integrity check only: a `PASS` does not certify label correctness or
admit BSD35k-CS for fitting. Cross-class duplicate groups still require the
separate blinded human review and adjudication gate.

The metadata-only uploader assignment remains useful as a preliminary
diagnostic, but is not the media-identity split. The final split hash can be
computed only after acquisition is complete and all included audio has been
verified.

## Verification

- Synthetic regression fixture: six uploader groups, with two different
  uploaders sharing one byte-identical waveform and conflicting source labels.
- The validator retains all six rows, places the duplicate media in one fold,
  reports one cross-class duplicate group and zero cross-fold duplicate hashes.
- Media-identity assignment is deterministic under reversed input row order;
  mismatched IDs and invalid SHA-256 values fail closed.
- Targeted CPU tests: 13 passed across the metadata split and completed-corpus
  validator suites.
- Ruff and `git diff --check`: passed.
- Full acquisition validation: not run because attempt-07 is still in progress.
- Model fitting, GPU use, label adjudication, and sealed evaluation: not run.

## Disposition

This corrects how future completed-corpus splits handle exact media identity;
it does not change or reassign any existing corpus, review package, checkpoint,
or live acquisition. Do not fit until full media closure, cross-class duplicate
review, independent label review, rights, and task-validity gates pass.
