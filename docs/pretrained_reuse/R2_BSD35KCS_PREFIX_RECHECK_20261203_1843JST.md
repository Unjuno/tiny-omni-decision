# BSD35k-CS current-prefix data integrity recheck — 2026-12-03 18:43 JST

## Scope and result

This read-only recheck inspected the latest local attempt-07 manifests, saved
decoded-audio identity audit, class/uploader coverage audit, and the existing
blind-review response sheets. It did not reopen or play audio, inspect any
publisher labels, use a model, fit a readout, or access public-test or sealed
evaluation data. The acquisition files and review sheets were not changed.

The latest saved prefix contains **15,455 completed audio examples** of
28,590 selected, with 53 explicit duration exclusions. The exact manifest
SHA-256 is
`d84a26161ab82ffbb6241d8c243cfccbffb23df3fd602596280343c233464b4f`.
The saved attempt-03 identity audit says that all 15,455 encoded WAV hashes
matched and all payloads decoded exactly. It found 15,448 exact decoded-audio
identities, seven duplicate groups (seven excess rows), two cross-class groups,
and one cross-uploader group. One exact PCM duplicate uses different WAV
container bytes, which is why encoded-file hashes find six groups while decoded
identity finds seven. This establishes integrity for the pinned prefix only;
it is not a label-quality or model-quality result.

The later class/uploader coverage snapshot reports all 23 classes, with
per-class row counts min/median/max of 16/595/2,792. It has 1,181 uploaders;
per-class uploader support is min/median/max 10/69/258. The ten largest
uploaders contribute 58.86% of prefix rows, down from 69.78% at the earlier
6,197-row snapshot. These counts are still acquisition-order-biased and do not
describe the final corpus. The two cross-class duplicate groups remain an
unresolved label conflict; no rows were removed or relabeled.

## Independent label review remains the admission gate

At 18:43 JST, the metadata-stripped review package still had 453 rows per
reviewer and zero judgment or confidence entries. The duplicate adjudication
package still had eight rows per reviewer and zero entries. Therefore there is
still no independent agreement, publisher-label agreement, or human-verified
label quality result. BSD35k-CS remains **not admitted for fitting**. The
cross-class duplicate labels must be adjudicated, then the independent
audio-only review must be completed before the source can be considered for a
task-specific Path A fit.

## Acquisition process and storage observation

The run metadata still says `IN_PROGRESS`, with 15,508 processed examples and
15,455 completed media rows. The manifest and the coverage receipt did not
change during a 10-second observation. Their last writes were 17:37:57 and
17:51:07 JST, respectively. At 18:43 JST, two Python processes existed, but
the executable paths did not identify either one as this downloader; one was
under the unrelated MIDI-GPT/Orbitune directory and the other was the system
Python executable. Their command lines were not read, so downloader liveness
is **UNKNOWN**. No process was stopped or restarted. The RTX 3080 showed 0 MiB
used and 0% utilization. C: had 0 bytes free; D: had approximately 190.3 GB
free. No new media was downloaded in this recheck.

Because the status is stale/ambiguous and human label review is still pending,
do not resume or complete the 28,590-row acquisition automatically. The next
data-quality decision is the independent review, not another model or fusion
experiment. Even if the audio source passes, it supports only a narrow audio
taxonomy task; it does not resolve the video or joint-multimodal gates.

## Reproduction receipts

- Source branch base: `codex/r2-data-next-20261202` at
  `2def3ff0d1b2fe4cc0b6601fd9072625a35ad680`.
- Attempt directory:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-07\`.
- Run metadata SHA-256:
  `2e20d8d5107cf1538ff54c7f3d6e04cf4e36df907c6cb5f28fe4ef1fd7bf9778`.
- Decoded-identity audit SHA-256:
  `2b89f55ecb0191e024efd7c210e9b05c6b7cf63fc75d1251e26bcc438a6c98c3`.
- Group-coverage audit SHA-256:
  `603b42097dddde4f2406273ff8cf72f2069dcd789eeefb993b01f966192d6f1d`.
- Blind review package manifest SHA-256:
  `d9f83e9d463641f8627863c172fab9fc3c950e4088bc791528c11622b92e36fd`.
- Duplicate review package manifest SHA-256:
  `6fdbd39ced21c575bc4034278f04e702b869f51848f244592d72e50a5bf6b573`.
- Machine-readable aggregate receipt:
  [`bsd35kcs-current-prefix-recheck-20261203.json`](../../manifests/pretrained_reuse/bsd35kcs-current-prefix-recheck-20261203.json).

No checkpoint, model, code path, source dataset, split, reviewer response, or
existing worktree was modified. This report is an integrity and readiness
update only; no learning run is authorized by these results.
