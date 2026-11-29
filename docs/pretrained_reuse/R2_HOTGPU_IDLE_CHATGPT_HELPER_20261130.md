# HotGPU opt-in for the idle desktop model helper (2026-11-30)

## Why this exists

On this workstation `nvidia-smi` reports ChatGPT's Windows Store
`OnDeviceModelService` as a compute PID even when it retains only 174 MiB and
the GPU is idle. The existing HotGPU policy correctly rejects unknown compute
PIDs, but this exact desktop helper blocked a small frozen-feature experiment
after the separate Orbitune workload yielded.

## Narrow opt-in behavior

The default policy is unchanged: arbitrary active compute PIDs block HotGPU.
The opt-in flag `--allow-idle-chatgpt-ondevice-service` permits only a process
whose executable is under `WindowsApps/OpenAI.Codex_*`, whose process name is
`ChatGPT.exe`, and whose arguments include the exact
`--type=utility` and
`--utility-sub-type=on_device_model.mojom.OnDeviceModelService` identity.
No other ChatGPT process is allowed.

This does not bypass the resource checks. The guard still waits for all other
compute processes to yield, requires GPU utilization below 5%, reserves GPU
memory, leaves at least 12 GiB free for the child, and verifies those values
again in the child preflight. The child receives the explicit opt-in in its
environment so the same identity and reservation checks apply before loading
the experiment inputs. Without the flag, the service remains a blocker.

This exception is for the current bounded frozen-feature comparison, not a
general license to share the GPU with model-training workloads. The desktop
service can wake later; the free-memory and utilization constraints are
therefore retained. No process is terminated by this change.

## Verification

- Added exact-identity allow/reject coverage and a test for the opt-in value
  passed from the guard to the child.
- Focused HotGPU and multitask readout tests: 30 passed.
- Ruff passed for the gate, guard and focused tests.
- `git diff --check` passed.
