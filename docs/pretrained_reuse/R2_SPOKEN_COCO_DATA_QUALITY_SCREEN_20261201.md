# Spoken image-caption source data-quality screen (2026-12-01)

## Decision

`REVIEW_NOT_ADMITTED` for the current product-directed multi-output experiment.
No dataset payload, annotation files, images, audio, labels, or model outputs were
downloaded or inspected. No fit or GPU work was performed.

This is a source identity, rights, task-fit, and local-capacity screen. It finds
two distinct releases commonly called “SpokenCOCO”/“SpeechCOCO”; their content
and license statements must not be conflated:

| Release | Pinned identity / primary record | What the publisher says | Current disposition |
|---|---|---|---|
| SpokenCOCO (MIT SLS, 2020) | MIT SLS corpus page, accessed 2026-12-01; Hsu et al. NeurIPS workshop paper | About 600k recordings of speakers reading MS COCO captions; audio is 64 GB compressed; MIT page states CC BY-SA for the listed SLS corpora. | The scale and image/audio correspondence are interesting, but the dataset license has share-alike terms, and each COCO image remains subject to Flickr terms. The AV task is caption-to-image retrieval, not diverse action, drawing, or future-state supervision. Not admitted. |
| SPEECH-COCO (Havard et al., 2017) | Zenodo record 4282267, version v1, published 2017-06-01; author repository HEAD observed as `7849347dbf6b84560084a4f5cccb1b2fc6c6f92b` | 616,767 MS COCO captions rendered with Voxygen TTS; eight synthetic voices; 30% of captions were altered with disfluencies; about 75 GB after decompression. Zenodo and the pinned author repository state CC BY 4.0. | Distinct from the later human-recorded SLS corpus. Same COCO image-rights issue remains; the MIT SLS index applies CC BY-SA to its listed corpora and does not clearly reconcile this older release. The highly scripted/synthetic audio is a weak fit for natural audio decisions. Not admitted pending rights/scope reconciliation. |

The official COCO terms license annotations under CC BY 4.0 but say COCO does
not own image copyrights; users must follow Flickr terms. This means the COCO
annotation grant alone does not clear the paired images. No per-image license
or attribution filtering was performed.

## Data quality and task fit

The later MIT SLS SpokenCOCO release offers many aligned speech/image examples,
but the audio is read caption speech and the natural target is “which image
matches this spoken caption?” That is a useful narrow audio+image Decision
task. It does not provide multiple independent action/future/prediction labels
per shared state, so attaching unrelated output heads would not create valid
multi-task supervision. The older Zenodo release instead uses TTS, making it
particularly unsuitable as evidence of robust real-world speech understanding.

Any future bounded evaluation would need a new split grouped by image ID,
normalized caption, and speaker, with all five captions and their audio kept
together. It would also need transcript-only, image-only, audio-only,
shuffled-image, and option-prior controls; source/image identity deduplication;
and pretraining-exposure checks for the exact frozen encoders. Public COCO
validation/test partitions are not assumed to be blind. These requirements
have not been implemented because the source has not passed admission.

## Local feasibility and experiment relevance

At this screen, C: had approximately 15.7 GB free. The later audio archive is
64 GB compressed; the older corpus is approximately 75 GB decompressed. Neither
can be stored in the current C: headroom, and no streaming/subset path was
verified. The RTX 3080 Laptop GPU showed 8,259 MiB / 16,384 MiB allocated and
66% utilization during the read-only snapshot; it was left untouched.

For the user's proposed shared-latent model, the existing controlled RoboCasa
multi-output result is still the nearest measured architecture evidence, and
it did not beat the matched action-only control. The data need to improve
before another architecture comparison: one shared episode should have
multiple valid, independently meaningful targets, reliable source/scene
grouping, and enough held-out independent groups. SpokenCOCO supplies a narrow
paired AV retrieval target, not that broader multi-output cohort.

## Next admission gate

Continue metadata-only discovery for a rights-clear, locally feasible corpus
with synchronized audio/video (sensor optional) and multiple quality-checked
targets for the same underlying episode. Before acquisition or fitting, freeze
the exact release/revision, rights for every modality, source-group split,
human/physical grounding of each target, baseline heuristics, and modality
necessity controls. If no such source clears those gates, preserve the current
Path A results and report the data limitation instead of manufacturing task
branches from weak or unrelated labels.

## Primary sources

- [MIT SLS spoken-image-caption corpora](https://sls.csail.mit.edu/downloads/placesaudio/) — later SpokenCOCO description and CC BY-SA statement.
- [SPEECH-COCO Zenodo v1](https://zenodo.org/records/4282267) — 2017 corpus description, CC BY statement, contents, and size.
- [SPEECH-COCO author repository at observed HEAD](https://github.com/William-N-Havard/SpeechCoco/tree/7849347dbf6b84560084a4f5cccb1b2fc6c6f92b) — source description and CC BY statement.
- [Official COCO terms](https://cocodataset.org/dataset/termsofuse.htm) — annotation license and separate Flickr image terms.
- [Spoken ObjectNet publisher page](https://sls.csail.mit.edu/downloads/son/index.cgi) and [ObjectNet license/download page](https://objectnet.dev/download.html) — checked as a nearby alternative; Spoken ObjectNet audio is also CC BY-SA, while the image dataset license forbids model-parameter tuning and the archive is 184 GB. It is not a training fallback.

## Audit boundary

- No data files were opened; only official catalog/publisher text and dataset
  record metadata were read.
- No annotations, question/answer labels, validation/test examples, or sealed
  audit records were read.
- No source data, legacy worktree, checkpoint, running process, or GPU job was
  changed.
- This does not close R2, prove a dataset is legally unusable, or make a general
  quality claim; it records that the source does not currently pass this
  repository's conservative product-directed admission gates.
