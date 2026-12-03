# MotorSense source screen and evidence reconciliation — 2026-12-03

## Decision

**`REVIEW_NOT_ADMITTED` for data fitting, checkpoint reuse, and product-quality evaluation.** MotorSense is a strong task-fit lead for a narrow video-plus-wearable-sensor action model. Its pinned Hub release has no audio paths, says frames are not face-blurred, and does not establish usable dataset/model terms. Its action split reuses participants across folds and all recordings were used in released self-supervised pretraining. Do not acquire additional dataset files or checkpoints or use its reported scores as this project's evidence unless the rights, privacy, and independent-evaluation gates are resolved.

## Pinned source snapshot

- Author repository: [`edess442/MotorSense`](https://github.com/edess442/MotorSense), `main` resolved on 2026-12-03 to `536180c611834ae81a8dea14716896284057da77` using `git ls-remote`.
- Dataset card: [`edessa/motorsense`](https://huggingface.co/datasets/edessa/motorsense), reviewed 2026-12-03; card license field is `other`.
- Pinned dataset-card revision: `3fec7844694f692a11d2818735aec535a001b7f7`, last modified 2026-10-28. The existing metadata-only receipt records README SHA-256 `c91d2cd304d6861576bb688f567c84820951857fd278fa3d8df005e099425f2e` and repository size `883506309985` bytes. See [`R2_MOTORSENSE_SOURCE_QUALITY_SCREEN_20261203.md`](R2_MOTORSENSE_SOURCE_QUALITY_SCREEN_20261203.md) and [`motorsense-source-quality-screen-20261203.json`](../../manifests/pretrained_reuse/motorsense-source-quality-screen-20261203.json).
- Publisher project page: [UMD MotorSense](https://www.cs.umd.edu/~edessale/motorsense/).
- Paper: [arXiv:2610.41127v1](https://arxiv.org/abs/2610.41127), submitted 2026-10-30. The arXiv page's CC0 label applies to the paper/article, not by itself to the dataset or checkpoint.
- Reviewed author files: [`README.md`](https://github.com/edess442/MotorSense/blob/536180c611834ae81a8dea14716896284057da77/README.md), [`LICENSE`](https://github.com/edess442/MotorSense/blob/536180c611834ae81a8dea14716896284057da77/LICENSE), and [`docs/DATA.md`](https://github.com/edess442/MotorSense/blob/536180c611834ae81a8dea14716896284057da77/docs/DATA.md). The Hugging Face dataset repository README was also retrieved through the official Hub metadata connector; it confirms the `other` license tag but provides no explicit dataset terms.

## Data and task fit

The project page and pinned dataset card describe 370 recordings / 70.4 video hours / 5.97M frames and 5,209 verb–noun action segments on 85 recordings plus 4,700 hand-contact intervals on 57 recordings. The paper reports 100 hours, leaving a duration discrepancy. The project page and paper claim synchronized audio, but the pinned Hub inventory contains no audio paths; this release cannot support an audio-video experiment as currently published. Video and bilateral EMG/IMU can support a narrow temporal action/contact task. The source does not provide calibrated multiple-choice Decision examples; mapping action labels into candidate options would create a new task requiring its own controls and validation.

The data are highly task-relevant to the user's interest in temporal sensor fusion, but they are kitchen/household manipulation recordings and should not be represented as general-purpose multimodal evidence. The paper says participants were instructed not to speak and inadvertent-speech segments were removed, so the synchronized audio does not establish a speech-understanding task.

## Rights, privacy, split, and checkpoint gates

1. **Dataset terms are unresolved.** Hugging Face labels the dataset `other`; no license text is exposed in the reviewed card. The paper says research-use terms are stated in its appendix and alongside the released assets, but the reviewed public project/repository metadata did not expose a concrete license or the complete terms. The repository's MIT `LICENSE` covers software, not automatically the dataset, participant recordings, derived labels, or weights. Do not infer dataset rights from either MIT or arXiv's article-level CC0 label.
2. **Human-data privacy descriptions conflict.** The pinned Hub card states frames are not face-blurred. The paper reports IRB review, written consent for research use/public release, de-identification, face blurring, and removal of bystanders/inadvertent speech. Treat this pinned release as privacy-sensitive unless the publisher reconciles which safeguards apply. The paper also identifies privacy risks from home recordings and EMG as sensitive physiological data.
3. **Official action validation is not participant-independent.** Author `docs/DATA.md` states that Aria validation participants also appear in training, while smartphone recordings are split by recording and the smartphone participants are unattributed. Contact validation uses 12 smartphone recordings from the action validation set. This does not pass an independent-person generalization gate.
4. **The released representation has seen validation inputs.** Author documentation says all 370 recordings, including action/contact validation recordings, are used without labels for contrastive video–sensor pretraining. This does not invalidate their published benchmark as reported, but it prevents treating the supplied validation as an untouched evaluation of the pretrained representation for our reuse study.
5. **Released checkpoints are not yet admitted.** The authors list a 50.8M-parameter Hiera-B checkpoint (216 MB) and a 23.6M ResNet-50 checkpoint (113 MB), both trained on all 370 recordings. The smaller checkpoint is within the provisional 200 MB file-size target but does not establish the full deployed model budget or rights. Checkpoint license / terms were not independently established, and no weight was fetched or loaded.
6. **Acquisition is disproportionate before gates pass.** The pinned Hub reports 883,506,309,985 bytes versus 188.98 GB free on D: at the existing source-quality screen. The previous metadata-only card receipt is already preserved outside Git; no additional dataset files were fetched in this reconciliation.

The authors report frozen-backbone action top-1 of 34.89% on their MotorSense action task and hand-contact IoU of 64.76. Those are source-reported task-specific results, not our reproduced results, calibrated option probabilities, or evidence toward 95–98% accuracy.

## What was checked and not done

- Read public publisher, author repository, dataset-card, and paper pages; resolved the author repository's public `main` ref to the commit above.
- The public Hugging Face viewer rendered its schema and a small sample of labeled rows; those previews were not copied, analyzed, or used. The pinned README was checked through the Hub metadata connector; a previous metadata-only receipt is referenced above. No annotation files, media, raw signals, model weights, or checkpoints were downloaded or opened in this reconciliation.
- No training, evaluation, feature extraction, GPU, paid compute, or changes to existing runs/artifacts occurred.

## Re-entry gates

Revisit only after the publisher makes dataset and derived-checkpoint terms explicit, reconciles audio availability and privacy handling for the pinned revision, and provides a storage-feasible lawful cohort. Then audit participant/session IDs, label counts, split membership, and records included in pretraining. Evaluation must use recordings excluded from both supervised fitting and unsupervised pretraining; the published action validation cannot evaluate this pretrained representation independently. If no eligible cohort exists, use a different source. Any later action task requires video-only, sensor-only, and joint controls, grouped splits, option-order controls, calibration metrics, and full model size/runtime measurements.
