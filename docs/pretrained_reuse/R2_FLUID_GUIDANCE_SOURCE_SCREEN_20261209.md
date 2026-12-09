# FLUID situated-guidance source and data screen — 2026-12-09

## Decision

`PROMISING_TASK_SHAPE; NOT_ADMITTED_FOR_PRODUCT_FIT_OR_EVALUATION`.

FLUID is unusually close to the intended Decision use case: from unfolding
audio/video, dialogue, and task context, decide whether to intervene, what
evidence supports the intervention, when it remains useful, and what kind of
response to make. It is a research lead for task definition and label design,
not a usable product-training corpus at the inspected release state.

The FLUID website says its annotations are **CC BY-NC 4.0**, applies that
license to original FLUID annotations only, and says it does not distribute
source audio/video. Its Code and Dataset links are currently disabled and
marked as coming soon. The annotated WTaG and HoloAssist sessions are source
test sessions, not a train/validation corpus. WTaG additionally requires a
separate signed agreement for its audio-video. Do not acquire source media or
use the FLUID annotation targets for this product-directed training path.

## Pinned public evidence

- FLUID arXiv paper: `2611.26491v1`, submitted 2026-11-19. The arXiv paper's
  CC BY 4.0 notice applies to the paper, not to the separately licensed
  benchmark annotations or source media.
- FLUID project site repository: `fluid-guidance/fluid-guidance.github.io`,
  commit `cca79416b828475c08b1f818ff8c7e87eae0c644` (API current `main` at
  2026-12-09 06:02 UTC). The fetched project page text was 43,142 UTF-8 bytes;
  SHA-256 `b5e6eec8bffb964d23032f3722a65b2d636d65f3b1b205c10f06d45624c29f3b`.
- Official WTaG repository: `sled-group/Watch-Talk-and-Guide`, commit
  `526b22ca6de8c23e91f0a9c57b84d263387dac50`. Its MIT repository license is
  for code; the README separately says audio-video requires an additional
  signed licensing agreement.
- Official HoloAssist project page states that source data are under
  CDLA-Permissive-2.0. That source license does not change the separate
  CC BY-NC 4.0 term for FLUID's annotations.
- No FLUID annotation or source-media payload was downloaded. The current
  website markup exposes no active Code or Dataset URL.

## Task and data-quality fit

The paper annotates 43 WTaG and 72 HoloAssist **test sessions**. It reports
7.57 video hours and 2,324 user / 1,482 instructor utterance units for WTaG,
and 6.29 video hours and 1,358 user / 2,736 instructor utterance units for
HoloAssist. These rows are highly correlated within sessions and people; they
must not be counted as thousands of independent training examples. WTaG has
17 user participants, three instructors, and three recipes across its 56
source videos. The FLUID subset does not establish a large independent-group
training split.

The label design is a better match for real Decision behavior than a generic
caption score. It distinguishes necessary, optional, and excluded
interventions; links an intervention to an utterance/action/state trigger; and
annotates evidence-onset and latest-useful timing. The target is temporal and
multi-output, so raw frame/utterance accuracy alone would be inadequate.
Further, only observed interventions are linked: the paper notes that the
framework cannot fully label silent moments where an intervention might have
been appropriate. This limits claims about a complete speak-versus-silence
decision policy.

Label review is substantive but not uniform across sources. All four layers of
the 43 WTaG test sessions were manually reviewed after model-assisted proposal;
reviewers changed 68.1% of proposed evidence-start anchors, 78.6% of
evidence-onset anchors, and 56.1% of latest-useful anchors. The HoloAssist
release was frozen first, then 399 utterances and 301 trigger links across
eight sessions were audited. Reported corrections are not applied to the
released labels. These facts support careful label provenance, but do not
override the non-commercial annotation license or test-only release.

## Admission gates

Reconsider only if all of these are resolved:

1. The authors publish an accessible, pinned annotation release and training
   code, with a license permitting product-directed model training, or grant
   compatible written terms.
2. WTaG audio-video access terms and HoloAssist source-data terms are reviewed
   separately from the FLUID annotation license.
3. A lawful training split exists; the currently annotated WTaG/HoloAssist
   test sessions are held out and never used for fitting.
4. Source-level participant/session grouping and cross-source overlap can be
   audited, with enough independent groups for uncertainty estimates.
5. The task contract separates necessity, trigger evidence, timing, and
   response type; candidate selection uses only a new development split and
   includes dialogue-only, video-only, audio-only, missing/shuffled-stream,
   and timing controls.

Even if these pass, the current 43/72 test-session annotation set can support a
narrow evaluation benchmark, not broad 95–98% quality claims across text,
image, audio, video, or sensors.

## Access boundary and primary sources

This was a public paper/site/repository metadata screen only. No dataset
payload, source media, annotation file, model, GPU, or paid compute was used.

- [FLUID paper, arXiv:2611.26491v1](https://arxiv.org/abs/2611.26491)
- [FLUID project page](https://fluid-guidance.github.io/)
- [FLUID project-page source at pinned commit](https://github.com/fluid-guidance/fluid-guidance.github.io/tree/cca79416b828475c08b1f818ff8c7e87eae0c644)
- [WTaG source repository at pinned commit](https://github.com/sled-group/Watch-Talk-and-Guide/tree/526b22ca6de8c23e91f0a9c57b84d263387dac50)
- [WTaG README and audio-video licensing notice](https://github.com/sled-group/Watch-Talk-and-Guide/blob/526b22ca6de8c23e91f0a9c57b84d263387dac50/README.md)
- [HoloAssist source-data license and download page](https://holoassist.github.io/)
