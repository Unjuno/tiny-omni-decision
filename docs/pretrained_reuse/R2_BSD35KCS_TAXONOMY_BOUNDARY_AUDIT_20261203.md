# BSD35k-CS taxonomy boundary review — 2026-12-03

## Scope

This is a metadata-only review of the pinned `metadata/BST_description.csv`
inside the official BSD35k-CS metadata archive (archive SHA-256
`b595129c00e65f098bee06aaf442ed454cb30430fadd28461bcdd6628b235a51`; member
SHA-256 `a37276ed45c79deffe21b21b2bed8b48079f5c03541e2619c9c9651c50e3c664`).
The 33 taxonomy rows include five parents, 23 retained leaf labels, and five
`*-other` leaves excluded from the current training candidate. No audio,
model, or evaluation data was accessed.

## Expected boundary ambiguities to probe

The source descriptions define useful categories, but several axes overlap.
These are hypotheses for the blinded review, not observed errors:

- `m-sp` is a percussion music excerpt while `is-p` is a percussion sample;
  the distinction depends on musical context and whether the sound is an
  isolated sample or a phrase/loop.
- `fx-n` is an individual event from a natural process while `ss-n` is a
  natural-habitat soundscape. A short crop from a longer ambience may plausibly
  fit either depending on crop context.
- `fx-el` covers designed/computer-made effects while `fx-ex` covers
  experimental or heavily processed recordings; processing can satisfy both
  descriptions.
- `sp-s` describes one speaking voice while `sp-p` describes indirect,
  processed, or synthesized voice. A single radio or synthesized speaker can
  meet both descriptions.
- `fx-h` excludes speech, but breath and vocalizations can border on speech;
  the source does not define a minimum speech-content threshold.
- `fx-o` covers everyday/small objects, while `fx-m` covers machines but
  excludes small household electrical devices. Some appliances and tools sit
  near that boundary.
- Event labels such as `fx-a` or `fx-v` may be appropriate for an animal or
  vehicle event, while `ss-n`, `ss-i`, or `ss-u` describe the wider acoustic
  environment containing that same event.

## Consequences for the label audit and Decision task

The review must preserve the source's 23-way target and expose an
`ambiguous/outside these 23` response. Reviewers should judge the sound itself
without being shown the source class or descriptive metadata. The source
taxonomy descriptions and examples should be provided, but not interpreted as
proof that every clip has one unambiguous label. Review disagreement and
source-label disagreement must be counted by class; do not resolve ambiguity
by relabeling after seeing model predictions or by dropping difficult clips.

The eventual Decision evaluation should use a fixed 23-option class task and
include sibling-class distractors. Accuracy must be accompanied by macro and
per-class metrics, calibration, and a reported ambiguous/out-of-scope rate.
Results would measure this taxonomy task only, not generic audio understanding
or general Omni quality.

The 457-record review sample remains frozen and unreviewed; this boundary
audit does not admit the corpus for fitting. See the [sampling protocol](R2_BSD35KCS_LABEL_AUDIT_SAMPLING_20261202.md).
