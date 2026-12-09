# AVSET-10M metadata shard audit — 2026-12-09

## Decision

**Do not admit AVSET-10M for Path A fitting or quality evaluation.** The
repository is an interesting large-scale audio/video correspondence lead, but
the pinned Hub snapshot exposes only one small JSON shard per advertised
subset, the larger shard is pseudo-labeled and highly source-repeated, the
metadata shards do not include a publisher validation/test split, and the
actual YouTube media remain subject to per-source rights. No media or model was
loaded.

This is a metadata-only gate. It does not say the full AVSET-10M release has
the same distributions as these shards, and it does not assess downstream
Decision quality.

## Pinned source and procedure

- Authors' repository HEAD observed: `AVSET-10M/avset-10m@d9b3db810ab273328eb8c1819cb39bd8561845fd`.
- Hub dataset snapshot: `avset10m/avset10m@6de69fe95580d859ce467b7bccd04ea7345bb9e2`.
- Hub tree contains one JSON in each subset: `unbalanced_train_segments_part00.json`
  (5,709,546 bytes) and `split_000.json` (12,579,080 bytes), plus a 342,780-byte
  ontology. The authors' README describes 41 and 400 shard files respectively;
  the public Hub issue reporting the incomplete upload remains open.
- Downloaded only those two metadata shards and the ontology to the external
  artifact store. SHA-256 and Git-LFS/Git-blob identifiers were checked against
  the pinned Hub tree. No YouTube URLs were resolved; no audio/video, labels
  from other splits, model, or GPU were accessed.
- Aggregate receipt:
  `C:/CodexArtifacts/pretrained-reuse-r2-local/avset10m-metadata-audit-20261209-attempt-02/aggregate.json`.
  SHA-256: `3e612b8e8b5d7877d3a50635cee97e6a154b24cad462d3bca880c9485a160e3f`.
- A preliminary receipt in `attempt-01` was invalidated after schema inspection:
  it parsed the Panda shard's `HH:MM:SS.sss` timestamps as plain floats and
  treated free-text captions as ontology IDs. The corrected parser supports
  both timestamp/label schemas and produced the separately hashed `attempt-02`
  receipt. Do not use the preliminary JSON (SHA-256
  `ad6691fa6bce85e512dfc06e1e746c8fd5d2f1ff6c1fea25f0a4e51e98d2840a`).

## Measured metadata quality

| Pinned file | Rows | Unique video IDs | Label provenance | Data checks |
| --- | ---: | ---: | --- | --- |
| AudioSet-derived `part00` | 25,247 | 25,247 | 25,232 rows of ontology IDs; 15 free-text rows | 0 duplicate rows; all parsed fields in range |
| Panda-70M-derived `split_000` | 30,325 | 4,910 | 30,325 free-text captions plus PANNs pseudo-labels | 3,772 video IDs repeated; maximum 174 rows/video; 0 duplicate rows |

The second shard's 30,325 rows contain 27,060 distinct normalized captions
(3,265 repeated rows). Its 32,616 PANNs label predictions span 228 labels;
one label accounts for 22,482 predictions (68.9%). Median pseudo-label
confidence is 0.789 (range 0.300–0.990). The per-row AV correspondence value
has median 0.330 (range 0.256–0.610), while text/video confidence has median
0.456 (range 0.366–0.526). These are generator metadata, not independently
verified correctness or calibrated probabilities.

The AudioSet-derived shard has 52,972 ontology-label assignments across 495
IDs; median support is 14 and the most frequent class has 12,730 assignments.
Its AV correspondence value has median 0.359. These figures show substantial
class skew even in one shard of the manual-label subset. Fifteen rows have
free-text in the `Label` field where the rest use ontology IDs; preserve these
as a schema anomaly rather than silently coercing them.

The `split_000` filename is a shard index, not a demonstrated held-out split.
Rows repeat their YouTube ID because a source video can yield many segments;
any split must group the full YouTube source ID, not individual segments. The
two downloaded shards had no shared video IDs, but this does not prove
source-disjointness across the complete release.

## Rights and task fit

The repository's CC BY 4.0 license covers its declared work/metadata, while
its README explicitly tells users to follow the license of the underlying
public-source video. Those video-specific rights were not resolved. The
primary source list is YouTube IDs, so the metadata license alone is not enough
to admit the actual media for fitting.

The 700K subset has human AudioSet category labels, potentially useful for a
narrow audio decision task, but video is not necessary to predict those labels.
The Panda subset contains captions and PANNs-derived audio categories; its
generated labels are weak supervision, not ground-truth multimodal Decision
targets. Audio/video retrieval or matching might be a distinct paired task,
but no held-out source split or source media rights are established here.

## Reproducibility

Run `scripts/pretrained_reuse/audit_avset_metadata_shards.py` against the
three pinned metadata files. The script verifies byte hashes before parsing,
aggregates group/label/time/confidence integrity without persisting source IDs
or caption text, and refuses to overwrite an output receipt. Five synthetic
unit tests cover schema, grouping, range failures, privacy of aggregates, and
pinned-source rejection.

The result is `REVIEW_NOT_ADMITTED`. Reconsider only after the publisher
releases the advertised complete, versioned shard manifest; source media
rights are cleared for the intended use; and an untouched, source-video-ID-
grouped validation set plus matched audio-only/video-only/joint Decision
controls are established. This metadata audit alone does not justify new
architecture or training.
