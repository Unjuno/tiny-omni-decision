# BridgeData V2 demonstration-source follow-up — 2026-11-30

## Decision

Keep the official BridgeData V2 demonstrations as a **review candidate for a
narrow video + robot-state + instruction → recorded-action task**. Do not treat
this source as evidence for audio understanding, successful/optimal behavior,
general Decision quality, or the full Omni target. No model was fitted from this
screen.

This is a more relevant motion-output source than the saturated Perception Test
corpus, but it is not ready for a quality experiment until a session-grouped
subset and validation design are frozen. The complete teleoperated archive is
far larger than the current D: free space; only small indexed samples were
retrieved.

## Why inspect this source

The previous three-arm pilot exhausted its 7,392 unique Perception Test train
rows by its selected checkpoint and then repeated them. It did not provide a
strong motion-action target. BridgeData could supervise the user's proposed
motion branch using an image, proprioceptive state, language instruction, and
the recorded next action. The [official project page](https://rail-berkeley.github.io/bridgedata/)
describes each trajectory as carrying a natural-language instruction, singular.
The [pinned converter](https://github.com/rail-berkeley/bridge_data_v2/blob/bc60a35b701a12021c8c95e9d8601274d3acd928/data_processing/bridgedata_raw_to_numpy.py)
preserves every non-confidence line from `lang.txt` as a list. It provides no
per-line provenance or confidence mapping beyond removing confidence lines.
This is a format/description ambiguity; the list does not prove every line is
a verified equivalent instruction.

The external attempt-02 result, hashes, session overlap, and environment
counts are summarized in the [RSS payload audit manifest](../../manifests/pretrained_reuse/bridgedata-rss-payload-audit-20261130.json).
