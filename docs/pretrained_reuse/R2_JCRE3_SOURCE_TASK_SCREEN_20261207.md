# J-CRe3 AV Decision source screen

**Disposition: REVIEW_NOT_ADMITTED.** This is a promising task-shaped source,
but its current public split and identity evidence do not support a clean
source-held-out development experiment. No media archive, test labels, or
dataset payload was downloaded or opened.

## Pinned source and task fit

- Source repository revision:
  [`riken-grp/J-CRe3@ca6f5e86a4939f60158ea2999ffab6bea6924527`](https://github.com/riken-grp/J-CRe3/tree/ca6f5e86a4939f60158ea2999ffab6bea6924527)
- The pinned README describes Japanese dialogue audio and egocentric video
  recorded during household assistance, with phrase-to-object links and object
  boxes. This could support a fixed-choice referent Decision where the phrase
  alone is insufficient and the visual stream determines which instance is
  meant.
- Official counts are 93 dialogues: 75 train, 9 validation, and 9 test. The
  public statistics list 1,383 direct references in train and 92 in validation.
  Test labels were not accessed. These counts are small for broad modality
  quality claims.
- The repository README states CC BY-SA 4.0 for the dataset. The associated
  LREC-COLING paper itself displays CC BY-NC 4.0. The repository gives a
  dataset license, but the difference in scope should be clarified before any
  product-directed reuse; no license acceptance or legal conclusion is made.

## Split and label risks

- At the pinned revision, only `id/train.id` and `id/valid.id` were read. They
  contain 75 and 9 IDs, with zero exact ID overlap; train has 8 date prefixes,
  and all 5 validation date prefixes also appear in train.
- The maintainer states that each actor combination was recorded on a
  different day and that actor identifiers are not available. The same issue
  clarifies that utterance timestamps are on the video clock and frame drops
  can cause audio/video misalignment. See the
  [maintainer's response](https://github.com/riken-grp/J-CRe3/issues/1#issuecomment-5645895741).
- With five actors in one lab and no stable actor IDs, the public split cannot
  establish an actor-disjoint validation set. Matching recording dates across
  splits is a material identity-leakage concern; visually recognizing clothing
  or actor pairs would require a human review protocol that is not yet approved.
- The paper reports a concrete target shortcut: the robot actor may look at or
  grasp the referent after a request, making later video frames reveal the
  answer. Any future task must end the input at the request time and verify
  temporal alignment. See [paper §4.2.5](https://aclanthology.org/2024.lrec-main.829.pdf).
- Archive size and selective-access behavior were not verified; the repository
  points to a Box archive. Do not fetch it until group independence, intended
  license scope, and local capacity are resolved.

The split check used public index metadata only. No test split ID file or test
annotation was opened.

## Next decision

Do not train on the official train/validation division. A narrow within-lab
experiment would first need an authorized, train-only audit that maps dialogue
IDs to recording days and actor pairs without opening the test partition,
quantifies eligible direct-reference examples with a pre-response cutoff,
measures audio/video alignment, and defines candidate options independently
of target labels. The small actor-pair count may still leave no defensible
three-way split. If so, reject this source for model selection and keep it as a
qualitative task-design reference.

This candidate does not change the product target or establish that a
cross-attention branch, multi-loss tree, or ensemble will work. It only shows a
plausible real-world task whose data gates currently fail.
