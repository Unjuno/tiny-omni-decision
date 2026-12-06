# BSD35K-CS attempt-08 final media validation — 2026-12-06

## Result

The previously live full candidate acquisition is now terminal `COMPLETE`.
The unchanged attempt-08 corpus passed the repository's fail-closed,
full-candidate validator: **28,488 audio files passed byte hash and WAV/PCM
checks; 102/28,590 selected rows were explicitly excluded for duration over
30 seconds**. The validator found 2,193 uploader proxies, 28,458 unique exact
file hashes, and 28,457 unique decoded-PCM identities. It found no duplicate
file-hash or PCM group crossing the seed-17 uploader/media-identity folds.

The audit did find **three exact-media groups whose rows carry different
publisher class labels**. This is a label-quality issue to resolve, not a
reason to remove or relabel examples automatically. Individual IDs and
label-pair mappings are withheld here to preserve the independent blind-review
packet. All 23 classes appear, but the existing full metadata ceiling already
shows that 17/23 classes have fewer than 200 uploader proxies after reserving
the blinded review sample; uploader is only a proxy for independent source
identity.

Integrity validation is not task-quality admission. The two independent
453-item reviewer sheets and two 8-item duplicate-adjudication sheets remain
blank in the latest recorded status. Accordingly this corpus remains
`NOT_ADMITTED_FOR_FIT`; no model, validation score, or product claim is made.

## Execution and pins

The validator ran CPU-only from 2026-12-06 09:09:32 to 09:20:47 JST
(approximately 11 minutes 15 seconds). No GPU, paid compute, DCASE evaluation
media/labels, or sealed evaluation was used. It read the completed attempt-08
audio and manifests without modifying them and wrote a separate validation
receipt into that attempt directory.

Command:

```powershell
python scripts/pretrained_reuse/validate_bsd35kcs_audio_corpus.py `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-08 `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-metadata-audit-20261202-attempt-01\metadata.zip `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd10k-metadata-audit-20261201-attempt-01\metadata.zip `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-08\validation-attempt-01.json
```

| Artifact | SHA-256 |
|---|---|
| Repository validation code commit | `721dd0f0` |
| BSD35k-CS metadata ZIP | `b595129c00e65f098bee06aaf442ed454cb30430fadd28461bcdd6628b235a51` |
| BSD10k metadata ZIP | `c090b97e5cdac221f867d5a970b0a8326833e57cfe586c5886494170b25413f1` |
| Attempt-08 `run-metadata.json` | `81951c427361dd4e3b2851fb7d7fb79849ae22f569f0dc54c9452a43b5ff358b` |
| Attempt-08 `media-manifest.jsonl` | `1d497008cbe1c76f6dd2cebf570e5d45e731210fc52af93850f34e9923092497` |
| Validation JSON | `47eb754ace0d2e4b166c8a95bd396c39c7c75ad6602345f61f76a5584c91d237` |

The compact counts, source pins, conflict totals, and artifact hashes are also
in [`the machine-readable receipt`](../../manifests/pretrained_reuse/bsd35kcs-attempt08-final-media-validation-20261206.json).
The full validator output is preserved at
`D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-08\validation-attempt-01.json`.

## Next data gate

Wait for the existing independent review sheets. Then use the already-pinned
scorers on those completed sheets, including duplicate adjudication, before
making any fit decision. Do not use the public DCASE evaluation partition or
drop sparse classes to satisfy the provisional group screen. If label quality
or independent per-class group support remains inadequate, reject this source
for fitting and move to an admitted alternative rather than optimize around
the weak classes.
