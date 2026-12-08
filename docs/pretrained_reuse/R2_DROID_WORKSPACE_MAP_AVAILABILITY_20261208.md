# DROID workspace-map availability follow-up — 2026-12-08

## Result

The pinned public DROID source-code inventory does not expose a mapping from
collection-time `scene_id` values to the paper's 564 manually consolidated
physical workspaces. The official preprocessing schema extracts the raw
collection `scene_id` (defaulting to `-1`) along with lab, building, robot,
user, timestamp, and UUID fields; it does not return a consolidated workspace
ID. In the complete 293-entry source tree at commit
`33ae6a67274f36d2e29525b86f23a56616ef43a7`, no tracked path matched
`scene|dedup|workspace|supplement`.

The DROID authors' public issue #6 points to `DROID_scene_classification.zip`
when describing a supplemental release for scene **types**. This is the
GPT-4V room-category table already audited in
[the scene-label join report](R2_DROID_SCENE_LABEL_JOIN_AUDIT_20261208.md),
not evidence of the physical-workspace deduplication map. The attachment was
not downloaded or inspected in this follow-up.

This is a bounded search of those pinned public artifacts, not proof that no
map exists in any private, unindexed, or separately hosted release. For the
current evidence, the 2,080 collection IDs cannot be substituted for the
paper's 564 workspaces. DROID remains outside quality fitting until the
authors provide an auditable mapping or a licensed TRAIN-only visual
deduplication process produces one with sufficient held-out groups.

## Evidence and access boundary

- Official code commit: `droid-dataset/droid@33ae6a67274f36d2e29525b86f23a56616ef43a7`.
- Recursive tree: 293 entries; zero path names matched the four workspace-map
  search terms. The relevant schema blob is
  `ad7fa20e9245cdf68d7397437866c733a123fd78`.
- Official issue comment #2070866470 describes the linked archive as a
  scene-type metadata release:
  <https://github.com/droid-dataset/droid/issues/6#issuecomment-2070866470>.
- The pinned DROID paper describes manual duplicate consolidation within
  robot/lab/building groups, including nonsequential returns to the same
  workspace: <https://droid-dataset.github.io/>.
- No issue attachment, DROID media/trajectory, validation/test/sealed-audit
  data, model, or GPU was accessed.

Machine-readable aggregate: [manifest](../../manifests/pretrained_reuse/droid-workspace-map-availability-20261208.json).
