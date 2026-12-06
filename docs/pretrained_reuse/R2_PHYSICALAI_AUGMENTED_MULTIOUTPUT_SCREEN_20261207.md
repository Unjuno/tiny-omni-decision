# NVIDIA PhysicalAI augmented multi-output source screen — 2026-12-07

## Decision

`NOT_ADMITTED_FOR_MULTIMODAL_DECISION_OR_GENERALIZATION_CLAIMS`. The source
does contain aligned video, depth, robot/object state, action, and cube-pose
targets that could support distinct output losses. But its 1,000 trajectories
are automatically generated from only 10 human teleoperation demonstrations,
all execute one fixed-order three-cube stack, and all use a single robot arm in
simulation. The publisher page does not identify the ten source demonstrations
or establish independent train/validation groups. Counting the 1,000 generated
trajectories as 1,000 independent examples would overstate evidence. It has no
audio stream, speech target, or drawing target.

The source therefore cannot currently test whether heterogeneous output heads
improve a general multimodal decision model. It may be useful later as a narrow
synthetic action/state prediction check if source-demo lineage and a valid
group-held-out protocol are provided, but that would not establish broad task
generalization. Do not download the 69.4 GB payload for the present objective.

## Pinned publisher metadata

- Dataset: `nvidia/PhysicalAI-Robotics-Manipulation-Augmented`
- Hugging Face revision: `9a9167bcf5e59f130b115395c5da411c11e3cebc`
- `README.md` size: 5,783 bytes; SHA-256:
  `766bf264a09fcd6e153ecc11e1ab517ff9551da3512b5cb903d43f7d24ff016f`
- LFS files in the pinned repository tree:
  - `mimic_dataset_1k.hdf5`: 25,525,699,662 bytes;
    SHA-256/LFS OID `c69a2ad08a0896b190575dde92710168567c6cbfe954683e402d39d272fd7c9c`
  - `cosmos_dataset_1k.hdf5`: 43,886,691,674 bytes;
    SHA-256/LFS OID `decb375a667cbb9376c59a6a74f80494cd81a36badf0e19aad7c94f5609a7e5e`
- Publisher declares dataset CC BY 4.0 and commercial use. Its card says the
  1,000 trajectories were generated from ten human demonstrations using Isaac
  Lab Mimic, then augmented visually with Cosmos Transfer1.
- The card describes 7D robot action, joint/gripper state, end-effector and
  cube poses, and table/wrist RGB; table-camera depth, segmentation, and normals
  are also available. All trajectories share the fixed blue-bottom,
  red-middle, green-top task order.
- The data card cites Cosmos Transfer1. This screen treats the publisher's
  dataset declaration as a source claim, not an independent legal opinion on
  every derivative asset or any model that might later be trained on it.

No dataset payload, annotation, checkpoint, or sealed-audit data was opened.
No process, existing run, checkpoint, or other worktree was changed. This was a
metadata-only screen; no fit or evaluation was performed.

## Implication for heterogeneous output losses

The proposal is technically testable: a shared state could feed separate
action, object-state, and future-state heads, with their losses jointly
backpropagated into the shared representation. But distinct loss functions do
not guarantee branch specialization or positive transfer. With one task and
ten source demonstrations, a comparison could easily measure memorization of
the fixed stack order or synthetic visual style. Any future test must split by
the originating human demonstration or collection session, report group
counts, compare against single-head and simple shared-readout controls, and
measure gradient conflict as well as each target's held-out quality.

For the present goal, prioritize a source that provides independent,
rights-cleared task/session groups and genuinely aligned inputs plus outputs.
Do not add cross-attention, ensembling, or extra heads to compensate for this
source's weak independent support.

## Sources

- [Pinned NVIDIA dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Augmented/tree/9a9167bcf5e59f130b115395c5da411c11e3cebc)
- [Pinned metadata file](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Augmented/blob/9a9167bcf5e59f130b115395c5da411c11e3cebc/README.md)
- [Cosmos Transfer1 model license notes](https://github.com/nvidia-cosmos/cosmos-transfer1)
