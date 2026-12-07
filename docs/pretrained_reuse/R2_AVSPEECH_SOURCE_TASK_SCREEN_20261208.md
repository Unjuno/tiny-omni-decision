# AVSpeech source/task fit screen — 2026-12-08

## Disposition

**Promising source for a narrow audio-visual speech-separation teacher; not admitted as a Path A Decision dataset.** The label shape is tied to a real synchronized task where visual speaker identity conditions separation of speech from a mixture. However, the released metadata is not itself a supplied-option probability benchmark, and the CSV release does not include the underlying videos/audio.

## Official source facts

- The [official AVSpeech download page](https://looking-to-listen.github.io/avspeech/download.html) lists `train.csv` for segments from 270k videos (128 MB) and `test.csv` from a separate 22k videos (9 MB). Each row contains YouTube ID, segment start/end, and normalized X/Y center of the target speaker's face at the start of the segment.
- The page states train/test speakers are disjoint and says the released data are under CC BY 4.0. It does not provide uploader/source-group separation or an exact version/hash for the CSVs. Treat its license statement as covering the release as described there; do not infer that every referenced third-party media file has been independently cleared.
- The project provides video segment annotations, not the audiovisual files. Model input reconstruction would require retrieving source media, subject to current source/platform availability and per-asset rights.
- The [paper](https://arxiv.org/abs/1804.03619) describes speech separation from mixtures and explains that video lets the model associate the separated speech with the selected visible speaker. Its task and results are not typed Decision accuracy or calibrated option probabilities.
- The project page also describes separate non-speech mixtures sourced from AudioSet videos without a Speech label. Those records and media rights are not assumed covered by the AVSpeech release grant.

## Data-quality and product-fit assessment

AVSpeech is more promising than generic audio-video caption data for studying conditional cross-modal use: the face location is a human-targeted visual condition and the desired output is the corresponding speech. It could support a narrow auxiliary teacher or a controlled test of whether visual speaker cues help isolate speech.

For this project's Decision interface, a new task contract would still be needed. The release gives one target face location and speech interval, not a set of alternative speakers with verified negative labels. A binary “does this audio belong to this candidate face?” or multi-candidate Decision would require constructing and validating negatives, matching candidate difficulty, and proving that audio-only and video-only controls fail for the intended reason. The speaker-disjoint test is a useful grouping property but is not a sealed audit after public results or labels have been used; uploader independence and AV encoder-pretraining overlap are also unknown.

## Gate

1. Do not download the 137 MB annotation CSVs or source media while C: remains below the project's 2 GiB reserve.
2. Before any media retrieval, establish item-level source rights and a reproducible, source-group-disjoint partition; the official speaker split alone is insufficient for independence claims.
3. If the rights and split gates pass, first audit TRAIN-only annotation reliability, face-point validity, duration/class support, source duplicates and aligned audio/video availability.
4. Only after that audit, preregister a Decision adaptation with human-verified positives and hard negatives, matched unimodal/paired controls, and an untouched independent audit. Otherwise retain AVSpeech solely as a source/task reference.

No CSV, video, audio, model, feature, or label file was downloaded or opened. No request, registration, term acceptance, training, model evaluation, GPU use, or sealed-audit access occurred. The source page is not versioned; this record pins its facts by citation URL and observation date, not by a fabricated source revision.

Machine-readable receipt: [`avspeech-source-task-screen-20261208.json`](../../manifests/pretrained_reuse/avspeech-source-task-screen-20261208.json).
