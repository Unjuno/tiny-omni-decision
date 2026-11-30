# Fresh audiovisual source screen — 2026-11-30

## Disposition

No newly screened source is admitted for fitting. The official Perception Test
release remains relevant and CC-BY-4.0 for its non-code materials, but this
repository has already exposed and exhausted its available development AV
cohorts for selection. OST-DiagBench has unusually direct audio-intervention
controls, but its current dataset card restricts use to non-commercial
academic research, disclaims rights in upstream media, and derives donor audio
from CC-BY-NC-3.0 ESC-50. It is not suitable for the product-directed path.
Neither source was downloaded or evaluated in this screen.

## Perception Test recheck

- Official source: `google-deepmind/perception_test`, observed `main` at
  `3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf` on 2026-11-30.
- The official README says non-code materials are CC BY 4.0 and publishes
  synchronized video/audio plus train, validation, and test labels. It lists
  train archives as 26.5 GB video, 12.3 GB audio, and 30.6 MB annotations;
  validation archives as 70.2 GB video, 33.1 GB audio, and 81.5 MB
  annotations.
- The small annotation bundle is not a clean new task cohort: earlier
  repository work already used Perception Test train annotations, exposed
  several development cohorts, and documented weak or confounded AV results.
  The task admission matrix says not to continue validation-guided tuning on
  those IDs. This recheck does not reopen the data or justify another fit.
- Sources: [pinned official README](https://github.com/google-deepmind/perception_test/blob/3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf/README.md)
  and [existing AV task disposition](R2_PERCEPTION_SOURCE_TASK_DISPOSITION_20261029.md).

## OST-DiagBench metadata-only screen

- Source page: [official Hugging Face dataset card](https://huggingface.co/datasets/EnjunDu/OST-Diagbench), observed 2026-11-30. A stable repository revision was not verified, so this is only a lead screen, not an admitted/pinned source audit.
- The card describes 2,040 cases across MUTE, SWAP, MIX, and CLASH. The
  interventions are relevant to measuring whether a model follows audio
  instead of visually suggested or subtitle content.
- The card requires gated access and sharing contact information. It states
  non-commercial academic research only, prohibits commercial model training
  and productization, identifies user-uploaded YouTube source media without
  claiming ownership, and says there is no blanket license covering all
  bundled media. Donor sounds derive from ESC-50 under CC BY-NC 3.0.
- No gate was accepted; no contact information, manifest, label, media, or
  prediction was accessed. The rights restrictions alone disqualify this
  source from the product-directed workstream.

## Data-first consequence

This screen adds no training data and changes no prior result. Do not substitute
more model capacity or more steps for the missing evidence. The next candidate
must have a pinned, compatible source grant; a fresh source-grouped split; a
task-specific label rule that is observable in the claimed inputs; and
predeclared matched input-necessity controls. Keep the existing VizWiz and
Physion++ blinded review gates open until actual reviewer judgments are
provided; do not infer them from model predictions.
