# Path A audio CUDA parity recheck (2026-12-03)

## Result

The frozen Speech Commands sample that exceeded the `1e-5` probability parity
threshold in the CPU replay was re-evaluated on the local RTX 3080 Laptop GPU.
The fixed sample contains four query templates and uses the existing packaged
audio model/readout and the same WAV and saved validation predictions. No
training, checkpoint modification, sealed-audit access, or source-data change
occurred.

| Replay | Device | Maximum probability delta | Prediction changes | Threshold result |
|---|---|---:|---:|---|
| Existing current-code replay | CPU | `6.17743e-4` | 0 | Fail |
| This replay | RTX 3080 Laptop GPU | `8.38191e-9` | 0 | Pass |

The CUDA feature hash is `b00e8fb9f708495ec8a4402e4ea27e9efe8a2dd434d441dfee2bbafd27d97e26`;
the earlier CPU feature hash is
`630229ba230b770867490726e5f7a316c2ad578128abfbb3e4a0eddbc10e68bb`. Both
were computed from the same media SHA-256
`77ad54371520bd5381b7758694bc6d98193e8f8864750ea56ea7f8085f2daaa1`. This
points to device-dependent feature numerics as the likely source of the CPU
parity gap. It does not prove that every CPU environment will fail or that all
audio examples have identical behavior. The parity threshold was not changed.

The CUDA inference took 0.771 seconds after a 1.258-second model load and peaked
at 251,823,104 allocated / 283,115,520 reserved CUDA bytes. Runtime audio
weights SHA-256:
`7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395`;
readout SHA-256:
`4efa7939a686ad97b38f9eec0b8171e6e62d125ba4eb373e5d83e33ac4df42c7`.

Machine report: `D:/CodexArtifacts/pretrained-reuse-r2-local/path-a-audio-cuda-parity-attempt-07/cuda-parity.json`, SHA-256
`7f8c80b97041ecbd6dc16602889c52ea02aad92df8882861fe4fda0b9ccf129d`.
Source commit: `27abce58cc852aea915cd9b8fc026a5065750480`.

## Relevance to multi-output shared representations

The proposal to give branches distinct objectives and backpropagate them into
a shared representation is already represented by the seed-17 RoboCasa
development experiment in
[`R2_ROBOCASA_SHARED_BRANCHES_RESULTS_20261130.md`](R2_ROBOCASA_SHARED_BRANCHES_RESULTS_20261130.md):
action, one-second future-state, and simulator-stage losses were attached to
shared video/state/instruction features and compared with late fusion and an
action-only control. Cross-attention multi-task improved over late fusion on
the selected scene-grouped validation, but did not consistently beat the
cross-attention action-only arm. The fixed ensemble improved continuous-output
validation metrics while worsening some stage metrics. These are narrow,
selection-exposed robotics results; they do not validate language/audio/image
generation branches or the general multimodal Decision target.

The next decision should be driven by admitted, independently grouped data
with reliable targets for each proposed output. The current data-quality
review admits no new source for a broad multimodal fit. Do not add speech,
drawing, or action losses without a task where those targets are both valid
and useful to the Decision product. The architecture hypothesis remains
plausible but its broad product value is unproven.
