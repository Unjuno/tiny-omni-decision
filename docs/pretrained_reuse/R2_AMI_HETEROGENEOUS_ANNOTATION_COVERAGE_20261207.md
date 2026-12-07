# AMI heterogeneous annotation coverage gate — 2026-12-07

## Decision

`REJECT_THIS_ES_SPLIT_FOR_MULTI_OUTPUT_EVALUATION`. The proposed paired targets
are dialogue acts and head movement, drawn from the same meeting intervals.
The official availability table and the existing frozen ES scenario roster
show joint coverage in 8/44 train submeetings across 2/11 teams, 2/8
development submeetings across 1/2 teams, and 0/8 evaluation submeetings
across 0/2 teams. This split cannot provide an independent evaluation for the
two-output task. Do not fit or score a model on this basis.

## Pinned metadata and method

- Official source: [AMI annotations-present table](https://groups.inf.ed.ac.uk/ami/corpus/annotationpresent.shtml), which identifies the table as manual-annotation v1.6.
- Existing frozen scenario roster: `AMI_ES_SCENARIO_ROSTER_20261029.json`, SHA-256 `c2f844eab813446cf95e1d3ca3fc50e8ef0fbcffac3c168a4cf05c13aef652bb`.
- The roster pins the official annotation-table HTML SHA-256 as `0bc08fa2a6c722f88ee72c8a432b57037bb5114dac4f1dfd81e1922d611fa19e`; the current official table still matches that pinned content.
- Existing roster partitions contain 11 train teams, 2 development teams, and 2 evaluation teams, each with four ES submeetings (60 total).
- Coverage was counted by requiring both `dialogue acts` and `head movement` flags in the official table, then intersecting with the existing scenario roster. This checks availability only; it does not open annotation values, audio, or video.

| Partition | Teams with both targets | Eligible submeetings | All submeetings |
|---|---:|---:|---:|
| Train | 2/11 (`ES2008`, `ES2009`) | 8 | 44 |
| Development | 1/2 (`ES2003`) | 2 | 8 |
| Evaluation | 0/2 | 0 | 8 |

The official page separately states that dialogue-act entries for `ES2003`
and `ES2011` are automatic annotations. Therefore the only joint development
team (`ES2003`) does not provide two human-annotated targets. This further
weakens the proposed validation. The evaluation failure is decisive regardless
of whether the train annotations are otherwise suitable.

## Remaining gates

AMI's license page describes CC BY 4.0 coverage for released signals,
transcripts, and some annotations; it does not by itself establish the terms
for these two annotation layers or for every recording. No layer-specific
license reconciliation, label-quality review, media access, fitting, or model
evaluation was performed in this gate. A future AMI task would need a different
predeclared group split with adequate joint target coverage, verified layer
rights, and a truly independent evaluation cohort. Reassigning the present
evaluation teams after observing coverage would not create a blind evaluation.

This is a negative metadata result. It does not establish that multi-output
learning is ineffective; it shows that this particular ES split cannot test
the hypothesis. No data, model, checkpoint, GPU process, or other worktree was
modified.
