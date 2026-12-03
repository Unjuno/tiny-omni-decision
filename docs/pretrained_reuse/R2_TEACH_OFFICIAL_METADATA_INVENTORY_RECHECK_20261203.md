# TEACh official metadata inventory recheck — 2026-12-03

## Decision

Keep the TEACh source `CANDIDATE_FOR_NARROW_TEXT+VISION+ACTION_PILOT;
NOT_ADMITTED_FOR_FITTING`. This metadata-only recheck confirms that the pinned
official GitHub tree does not provide the missing train game-ID inventory,
per-archive size/checksum manifest, or a validation-to-training group closure.
The official data archive HEAD was already observed returning 403 in the
source screen; this check did not repeat that request or attempt another route.
No archives, payload records, images, labels, models, or media were accessed.

## Pinned inventory

- Official source: `alexa/teach` at commit
  `903191e256da866a603d1bbfb21db34e0874392d`.
- GitHub's recursive tree response at that commit was complete (`truncated =
  false`) and contained 170 entries.
- Relevant checked-in game/EDH list files are only the four validation/test
  files for `divided_{val,test}_{seen,unseen}`. Their publisher object byte
  sizes are 2,650 / 9,887 bytes for validation games, 3,135 / 9,695 bytes for
  test games, 9,697 / 34,595 bytes for validation EDH instances, and 9,819 /
  34,350 bytes for test EDH instances. There is no checked-in train game-ID
  list or archive checksum/size manifest in this pinned tree.
- The repository README directs users to download `experiment_games`,
  `all_games`, `images_and_states`, `edh_instances` and `tfd_instances` from the
  S3-backed downloader. The exact archive sizes remain unknown under the
  already recorded 403 response; do not estimate or retry transfer around the
  access response.

## What this closes, and what it does not

This closes one narrow question: the public pinned code tree itself does not
contain a compact train game inventory that would let us prove train-to-val
game-group disjointness without inspecting an archive. The existing source
screen's val seen/unseen lists can be checked against each other, but that does
not establish train-vs-validation or person/session independence. The official
validation/test unseen splits also share floorplans, so unseen-validation
selection cannot be presented as blind unseen-floorplan generalization.

The missing game inventory, unknown archive sizes, and lack of person/pair IDs
remain admission blockers. Do not start fitting, download archives, treat
third-party re-packaging as publisher authority, or add synthetic candidate
actions to manufacture a supplied-option benchmark. Reconsider only if the
publisher exposes a verifiable compact train/group inventory and the required
label, target-time, structured-argument and split checks can be completed.

## Provenance and scope

The source commit and file paths were queried through GitHub's read-only
repository tree API. No file contents beyond the already pinned README, license
and action-schema sources were fetched in this recheck. No model, GPU, test
labels, or sealed audit were used. See the original [TEACh multi-output source
screen](R2_TEACH_MULTIOUTPUT_SOURCE_SCREEN_20261203.md) for license, task and
label-quality findings.
