# MotorSense source screen — 2026-12-03

## Decision

**`REVIEW_NOT_ADMITTED` for data fitting, checkpoint reuse, and product-quality evaluation.** MotorSense is a strong task-fit lead for a narrow synchronized video-plus-wearable-sensor action model. The reviewed public sources do not establish usable dataset/model terms, and the supplied action split is not independent of the released pretraining. Do not download its metadata, media, or checkpoints or use its reported scores as this project's evidence unless those gates are resolved.

## Pinned source snapshot

- Author repository: [`edess442/MotorSense`](https://github.com/edess442/MotorSense), `main` resolved on 2026-12-03 to `536180c611834ae81a8dea14716896284057da77` using `git ls-remote`.
- Dataset card: [`edessa/motorsense`](https://huggingface.co/datasets/edessa/motorsense), reviewed 2026-12-03; card license field is `other`.
- Publisher project page: [UMD MotorSense](https://www.cs.umd.edu/~edessale/motorsense/).
- Paper: [arXiv:2610.41127v1](https://arxiv.org/abs/2610.41127), submitted 2026-10-30. The arXiv page's CC0 label applies to the paper/article, not by itself to the dataset or checkpoint.
- Reviewed author files: [`README.md`](https://github.com/edess442/MotorSense/blob/536180c611834ae81a8dea14716896284057da77/README.md), [`LICENSE`](https://github.com/edess442/MotorSense/blob/536180c611834ae81a8dea14716896284057da77/LICENSE), and [`docs/DATA.md`](https://github.com/edess442/MotorSense/blob/536180c611834ae81a8dea14716896284057da77/docs/DATA.md). The Hugging Face dataset repository README was also retrieved through the official Hub metadata connector; it confirms the `other` license tag but provides no explicit dataset terms.

## Data and task fit

The project page and current author README describe 370 recordings / 70.4 video hours / 5.97M frames, with synchronized egocentric video, bilateral 8-channel surface EMG, bilateral 6-axis IMU, camera timing/pose, and audio. The paper abstract instead says 100 hours; its appendix also uses 100 hours while the project/repository statistics total 70.4 hours. This count discrepancy needs clarification before sizing a data cohort. Sources report 5,209 verb–noun action segments on 85 recordings and 4,700 hand-contact intervals on 57 recordings. These labels support a meaningful narrow task: predict a temporally grounded action/hand-contact state from synchronized visual and sensor observations. The source does not provide calibrated multiple-choice Decision examples; mapping action labels into candidate options would be a new task construction requiring its own controls and validation.

The data are highly task-relevant to the user's interest in temporal sensor fusion, but they are kitchen/household manipulation recordings and should not be represented as general-purpose multimodal evidence. The paper says participants were instructed not to speak and inadvertent-speech segments were removed, so the synchronized audio does not establish a speech-understanding task.

## Rights, privacy, split, and checkpoint gates

1. **Dataset terms are unresolved.** Hugging Face labels the dataset `other`; no license text is exposed in the reviewed card. The paper says research-use terms are stated in its appendix and alongside the released assets, but the reviewed public project/repository metadata did not expose a concrete license or the complete terms. The repository's MIT `LICENSE` covers software, not automatically the dataset, participant recordings, derived labels, or weights. Do not infer dataset rights from either MIT or arXiv's article-level CC0 label.
2. **Human data need the stated limits preserved.** The paper reports IRB review, written consent for research use/public release, de-identification, face blurring, and removal of bystanders / inadvertent speech. It also identifies privacy risks from home recordings and EMG as sensitive physiological data. This is relevant context, not a substitute for reviewing and accepting the dataset's actual usage terms.
3. **Official action validation is not participant-independent.** Author `docs/DATA.md` states that Aria validation participants also appear in training, while smartphone recordings are split by recording and the smartphone participants are unattributed. Contact validation uses 12 smartphone recordings from the action validation set. This does not pass an independent-person generalization gate.
4. **The released representation has seen validation inputs.** Author documentation says all 370 recordings, including action/contact validation recordings, are used without labels for contrastive video–sensor pretraining. This does not invalidate their published benchmark as reported, but it prevents treating the supplied validation as an untouched evaluation of the pretrained representation for our reuse study.
5. **Released checkpoints are not yet admitted.** The authors list a 50.8M-parameter Hiera-B checkpoint (216 MB) and a 23.6M ResNet-50 checkpoint (113 MB), both trained on all 370 recordings. The smaller checkpoint is within the provisional 200 MB file-size target but does not establish the full deployed model budget or rights. Checkpoint license / terms were not independently established, and no weight was fetched or loaded.
6. **Acquisition is disproportionate before gates pass.** Full data are reported as about 0.9 TB (840 GB frames, 70 GB signals); annotations and metadata are only a few MB, but even metadata is dataset content and was not downloaded because terms remain unresolved.

The authors report frozen-backbone action top-1 of 34.89% on their MotorSense action task and hand-contact IoU of 64.76. Those are source-reported task-specific results, not our reproduced results, calibrated option probabilities, or evidence toward 95–98% accuracy.

## What was checked and not done

- Read public publisher, author repository, dataset-card, and paper pages; resolved the author repository's public `main` ref to the commit above.
- The public Hugging Face dataset viewer rendered its schema and a small sample of labeled rows; those preview rows were not copied, analyzed, or used. Its repository README was retrieved to check the license metadata. No dataset files, media, raw signals, model weights, or checkpoints were downloaded.
- No training, evaluation, feature extraction, GPU, paid compute, or changes to existing runs/artifacts occurred.

## Re-entry gates

Revisit only after the publisher makes the dataset and derived-checkpoint terms explicit (including any commercial/product model-development restrictions), and after a lawful access path is available. Then perform a metadata-only, pinned audit of participant/session identities, action/contact label counts, split membership, and the exact records included in pretraining. A valid evaluation must use people/recordings and source assets excluded from both supervised fitting and unsupervised pretraining; if such a cohort is unavailable, use a different source. Only after those gates pass should a small feature-only action/temporal-decision task be designed, with video-only, sensor-only, and joint controls, proper group splits, option-order controls, calibration metrics, and measured full-model size/runtime.
