# MMCSG multi-output source screen — 2026-12-08

## Decision

`NOT_ADMITTED_FOR_PRODUCT_FITTING`. MMCSG has synchronized audio, video, and
IMU with human transcripts and speaker-activity labels, making it a close
technical fit for separate objectives on a shared temporal representation.
The publisher describes it as research-purpose data; the archived baseline
repository declares CC BY-NC 4.0, and no separate product-compatible dataset
grant was verified. Its published development cohort also has too few speaker
groups for the project's provisional independent-validation floor. No access
was requested or accepted, and no payload was acquired.

## Pinned evidence

- Meta's [official dataset page](https://ai.meta.com/datasets/mmcsg-dataset/)
  describes two-party conversation recordings from Aria glasses with 7-channel
  audio, RGB video, accelerometer and gyroscope. It says the data are intended
  for research under Meta's Data License and that participants consented to
  inclusion; faces are blurred.
- The CHiME-8 paper reports manually labeled transcriptions and speaker
  activity, plus 172 train recordings / 8.5 hours / 49 speakers, 169 dev
  recordings / 8.4 hours / 45 speakers, and 189 evaluation recordings / 9.4
  hours / 44 speakers. Evaluation labels were not accessed.
- The archived [official baseline repository](https://github.com/facebookresearch/MMCSG)
  is pinned at commit `6683f9aea58c77dbe9f12eedf0c8e09163102222`; its README
  says MMCSG is CC-BY-NC licensed. Its `LICENSE` file is 19,333 bytes with
  SHA-256
  `336255dc30193e8e15d689d9481bb05673d89055718f3a96923a7ffb99adbbaf`.
  Because this is the baseline repository's license and the dataset page also
  refers to a separate Data License, the exact dataset-license scope remains
  `UNKNOWN`; no commercial-use permission is inferred.

## Fit and limits

The source could train distinct speech-transcription, speaker-activity, and
possibly IMU-conditioned temporal objectives from a shared latent. The supplied
benchmark is streaming speaker-attributed ASR scored by multi-talker WER and
algorithmic latency, not calibrated probabilities over supplied Decision
options. Converting it to a product Decision task would require a separately
validated task contract.

The reported 45 development speakers are below the provisional 200 independent
validation-group floor; whether train and development speakers are disjoint is
not established here. Recording count and overlapping conversational windows
must not be treated as independent sample count. Faces are blurred, which also
limits visual speech evidence. Therefore MMCSG cannot support the required
quality-bearing shared-latent/multi-output experiment under current gates.

## Access boundary

Read only the public Meta dataset page, the CHiME-8 paper, and pinned baseline
README/license metadata. No download link was followed; no account, personal
information, or license acceptance was submitted. No dataset annotations,
audio, video, IMU, dev/evaluation labels, model, or GPU were accessed or used.

## Gate to reconsider

Reconsider only if the dataset's governing terms explicitly permit the intended
product-directed training, a speaker/session-independent cohort with adequate
validation groups is established, and a supplied-option probability task is
pre-registered. Until then, retain this as a research lead only.
