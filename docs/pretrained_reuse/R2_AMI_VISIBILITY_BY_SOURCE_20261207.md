# AMI development visibility, stratified by source — 2026-12-07

## Result

The earlier pooled review result (69 clear, 42 not clear out of 111) mixes ES,
IS, and TS meeting families. Regrouping the existing counts by the pinned
meeting preflights shows that the visibility problem is concentrated in TS;
the pooled fraction should not be applied to an ES-only candidate.

| Source family | Parent meeting groups | Clear | Limited | No clear face | No clear person | Total | Clear fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| ES | 2 | 30 | 4 | 2 | 2 | 38 | 78.9% |
| IS | 1 | 16 | 0 | 0 | 0 | 16 | 100.0% |
| TS | 2 | 23 | 2 | 0 | 32 | 57 | 40.4% |
| **All reviewed** | **5** | **69** | **6** | **2** | **34** | **111** | **62.2%** |

The 34 `no_clear_person` rows are mostly in TS (32/34). For the ES subset,
8/38 reviewed intervals (21.1%) were not labeled `clear`, across only two
parent meeting groups. ES looks better in this sparse visibility screen, but
two groups do not provide a robust held-out estimate. The review also does not
identify the speaker, validate AV synchronization, or verify the transcript
label against visible mouth motion. These rows were not removed or used to
select examples or a model.

## Method and provenance

This is a descriptive aggregation of the existing single-reviewer visual
labels, which were based on three sampled frames per candidate interval.
The aggregation read only those saved visual-review labels and pinned preflight
metadata; it did not reopen raw media or speech annotations. It did not access
predictions or model weights. No training, model selection, sealed/test access,
or GPU work occurred.

Reproduction command:

```powershell
python -m scripts.audit_ami_visibility_by_source `
  --review-json C:\CodexArtifacts\pretrained-reuse-r2\ami-av-development-visual-review-attempt-03\manual-review.json `
  --preflight-json C:\CodexArtifacts\pretrained-reuse-r2\ami-av-probe-20261021\media-and-annotation-preflight-expanded-20261021.json `
    C:\CodexArtifacts\pretrained-reuse-r2\ami-av-probe-20261021\preflight-is1008a-ts3006a-20261021.json `
    C:\CodexArtifacts\pretrained-reuse-r2\ami-av-probe-20261021\preflight-ts3004a-20261021.json `
  --output-json C:\CodexArtifacts\pretrained-reuse-r2-local\ami-visibility-by-source-20261207-attempt-01\audit.json
```

Targeted tests: `3 passed`; Ruff passed. Input SHA-256 values are embedded in
the output. Machine-readable output SHA-256:
`7f1267ece79f14e49f4f04ee349c08c176baea4e65061547912c0cf0e1193736`.

## Disposition

The ES-only speaker-to-face task is more promising than the pooled AMI screen
suggested, but remains `REVIEW_NOT_ADMITTED`: only two ES development groups
were included in this review, and synchronization, speaker-label validity,
and modality-necessity controls remain unresolved. The current evidence does
not justify an AV fit or a claim that cross-attention, multiple losses, or an
ensemble improves decision quality.
