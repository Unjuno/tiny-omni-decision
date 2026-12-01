# Action-centered multimodal data alternatives recheck — 2026-12-02

## Decision

No new action-centered multimodal corpus is admitted for fitting by this
metadata recheck. The finding reinforces the data-first gate: the currently
interesting sources either have unresolved governing terms, too few independent
people, or product-incompatible licenses. Do not start a fit or claim broad
decision quality from these sources.

## AVC and AVC extension

The official OFAI AVC page describes synchronized audio, video, hand/arm
motion, and German descriptions across 46 recordings, 12 people, and 390
take/put/push actions. It advertises CC BY 4.0. The already-pinned Zenodo
record's structured license field says CC BY 4.0, but its version description
says CC BY-NC-SA 4.0. This conflict remains unresolved; payload access stays
prohibited under the existing source gate. Zenodo's record/API endpoints timed
out during this recheck, so the archive inventory and size were not refreshed.

OFAI's AVC extension page describes 41 recordings by two experienced users,
with take/put/push actions performed without instructions. Its focus is visual
action recognition; the associated paper says the extension includes RGB-D and
first-person video, hand/object tracking, and speech. It is complementary
content, but two users do not add useful independent-subject support. The page
points to the same DOI as AVC, so it does not resolve the version/license
conflict or establish a separate governed payload. The extension is not
admitted.

## LKG-Corpus

OFAI describes LKG as 22-person recordings with eye tracking, motion capture,
first-person video, self-explaining utterances, and manual gaze/action
annotations. This is a potentially richer action/sensor research source, but
the official license is CC BY-NC-SA 4.0. It is therefore not admitted for the
product-directed model-development path. No archive, annotations, media, or
person-level records were accessed.

## Data-quality implications

- AVC remains a narrow mechanism-pilot lead only if OFAI resolves the license
  conflict in writing and payload-level group/label/alignment checks pass.
- The original AVC view can show task instructions; any eventual evaluation
  must prevent instruction text from acting as a label shortcut and include a
  prompt-only control.
- AVC and AVC extension must not be randomly mixed across train/evaluation:
  the extension has only two experienced users, and its users/recording
  relationship to the original set must be established before any split.
- LKG cannot be pooled into a product-directed fit under its current license.
- The next source search should prioritize independently grouped real tasks,
  rights consistent across the publisher and pinned record, aligned labels,
  and modality ablations that establish which inputs are necessary. A large
  row count without those properties is not enough.

## Access and compute

Metadata and official publications only; no dataset payload or labels were
downloaded/opened. No model, feature, training, evaluation, GPU, or paid
compute was used. Existing source gates and artifacts remain unchanged.

## Sources

- AVC: <https://www.ofai.at/resources/avc>
- AVC original paper: <https://www.ofai.at/media/resources/avc/GrossEA-LREC2018.pdf>
- AVC extension: <https://www.ofai.at/resources/avcext>
- AVC extension paper: <https://www.ofai.at/media/resources/avcext/ARW2018.pdf>
- LKG: <https://www.ofai.at/resources/lkg-corpus>
- Existing AVC pinned source gate: [R2_ACTION_VERB_CORPUS_SOURCE_GATE_20261201.md](R2_ACTION_VERB_CORPUS_SOURCE_GATE_20261201.md)
