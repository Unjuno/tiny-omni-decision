# HoloAssist split-ID parsing recheck — 2026-12-03

The official pinned `data-splits-v1_2.zip` has complete session identifiers on lines, and one train and one test identifier contain embedded spaces. Treat each nonempty line as one ID; splitting on whitespace would corrupt those IDs and misstate split membership. The existing audit already uses line-based parsing; a regression test now preserves that behavior.

Re-ran the aggregate audit against the exact local inputs. SHA-256 matched the existing receipt for both the split ZIP and the train/validation annotation JSON. Counts also reproduced: 1,466 train, 207 validation, 438 test IDs (test labels not acquired), and 1,758 annotation records, of which 1,466 train and 207 validation match; 85 remain unmatched. The annotation schema still has no participant/pair identity fields. These results do not resolve the annotation/split version mismatch or permit an independent-subject claim, so HoloAssist remains unadmitted for fitting.

The existing targeted tests passed (5 passed) after adding the embedded-space regression. Ruff passed. No media, test labels, model, feature, GPU, or training run was accessed. Aggregate evidence is in `manifests/pretrained_reuse/holoassist-split-id-whitespace-recheck-20261203.json`.
