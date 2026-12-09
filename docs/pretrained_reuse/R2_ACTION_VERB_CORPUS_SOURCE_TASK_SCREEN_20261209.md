# Action Verb Corpus source/task screen — 2026-12-09

## Decision

**`REVIEW_NOT_ADMITTED`; do not acquire or fit this corpus for the current
product-directed multimodal Decision objective.** AVC has meaningful aligned
speech, video, and hand/object motion annotations, and its 390 actions are
clearly described. However, license representations conflict: the OFAI page
and Zenodo API say CC BY 4.0, while the Zenodo landing page's visible license
summary says CC BY-NC-SA 4.0. The corpus also has only 12 people, and its
participants were instructed to verbalize the actions they perform, giving the
audio/text stream direct label cues for the three action classes. Neither a
license interpretation nor genuine multimodal necessity should be guessed.

This was a metadata and paper screen only. The small Zenodo metadata JSON was
retrieved and hashed; no dataset files, media, transcripts, annotations, model,
GPU, or paid compute were accessed. No provider contact or permission request
was made.

## Pinned source evidence

- OFAI corpus page, observed 2026-12-09: <https://www.ofai.at/resources/avc>.
  It identifies version 1.0, DOI `10.5281/zenodo.5140014`, and CC BY 4.0.
- Zenodo record: <https://zenodo.org/records/5140014>, DOI
  `10.5281/zenodo.5140014`. The record reports 10 files totaling
  590,654,857 bytes, with file-level MD5 values. Its landing-page summary text
  says CC BY-NC-SA 4.0, but its REST API metadata field says `cc-by-4.0`.
- Retrieved only the Zenodo record metadata endpoint
  <https://zenodo.org/api/records/5140014>: 11,438 bytes, SHA-256
  `708dcf7e5bdb4afab3b5f9c809b95a3408dcc0953f8bfa89ccf656c830e619d8`;
  API `updated` value `2024-07-18T21:25:37.134345+00:00`.
- Peer-reviewed source: Gross et al., *Action Verb Corpus*, LREC 2018:
  <https://aclanthology.org/L18-1338/>.

## Data and label quality

The corpus contains 46 episodes from 12 people and 390 instances: 140 TAKE,
140 PUT, and 110 PUSH. It includes speech, video, hand/arm motion, object
tracks, transcripts, and annotations for moved objects, destinations, hand
contact, and object/table contact. The paper says transcription and some
object/hand annotations are manual; other annotations are automatically
generated and manually corrected. Coordinate alignment is performed in
post-processing, with some action/speech alignment based on heuristics.

The study instructed participants to perform TAKE, PUT, and PUSH tasks and to
verbalize what they were doing; it even specified use of the corresponding
verbs in task instructions. Therefore an audio or transcript-only classifier
could use the spoken label. A benchmark built from this corpus would need a
separate, predeclared target that removes direct label words and explicit
instruction cues, followed by audio-only, video-only, motion-only, and fused
controls. The current corpus description does not establish such a task.

The 12 people are the independent human groups, not the 390 action instances.
The paper's 46 recording episodes do not establish participant-disjoint
train/validation/test splits. Reusing episode chunks across splits would risk
person and session leakage. This is below the roadmap's provisional 200-group
screen for product-quality evaluation, even if the license discrepancy were
resolved.

## Admission gates

Keep the corpus out of fitting and evaluation unless all of these are met:

1. The dataset authors/rights holder resolve in writing whether the Zenodo
   record is CC BY 4.0 or CC BY-NC-SA 4.0 and confirm the applicable terms for
   the actual media and annotations.
2. A label contract is fixed that does not expose the answer directly through
   the participants' spoken action verbs or task instructions.
3. A participant-held-out split and a source/session overlap audit are
   demonstrated from the data metadata.
4. The limited 12-person support is explicitly scoped as a pilot, not evidence
   for general multimodal quality or a product-level target.

Even if admitted for a narrow research pilot later, the current sample cannot
support the broad 95–98% text/image/audio/video goal. Do not use a favorable
small-set score as a substitute for broad, independent data.

## Sources

- [OFAI corpus page](https://www.ofai.at/resources/avc)
- [Versioned Zenodo record](https://zenodo.org/records/5140014)
- [Zenodo record API](https://zenodo.org/api/records/5140014)
- [LREC 2018 paper](https://aclanthology.org/L18-1338/)
