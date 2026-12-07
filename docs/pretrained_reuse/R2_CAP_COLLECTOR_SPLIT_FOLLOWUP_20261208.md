# CAP collector split and bounded-access follow-up — 2026-12-08

## Correction to the prior source screen

The 2026-12-07 CAP screen marked collector/person/session split independence
`UNKNOWN` because the pinned GitHub metadata tables did not expose a
record-level collector ID join. A subsequent check of the official WACV 2023
supplement changes that conclusion for the **publisher's intended split**:
Appendix B.5 states that the recommended 80/10/10 train/validation/test split
randomly partitions collector IDs, assigns every video from each collector to
one partition, and leaves collector IDs disjoint. The same appendix says those
splits are included in release metadata. This is stronger primary-source
evidence than was recorded in the earlier screen.

The available public classification tables inspected in the prior audit still
do not contain a collector-ID column or a public ID-to-collector join. Thus we
can report the publisher's explicit collector-disjoint split guarantee, but
have not independently recomputed overlap from item-level collector IDs. The
previous wording that collector split policy was wholly unknown is superseded;
record-level independent verification remains open.

## Pinned evidence and scope

- CAP repository revision: `8a04fd865667cd80c661e552e260ea0de8ab41d5`.
- Official WACV 2023 supplemental appendix: section B.5, “Recommended Splits”
  (stable conference PDF URL below). It specifies an 80/10/10 collector-ID
  split and says all videos from one collector stay in that collector's split.
- Official CAP page describes short (at most three seconds), visually grounded
  fine-grained activity labels; collection uses consented actors, and submitted
  videos are reviewed. The paper also describes intended motion-focused
  discrimination and explicitly discusses actor, sequence, center, and consent
  biases. This supports a narrow supervised video activity task, not general
  Decision quality.
- Read-only S3 listing for prefix `train/`, queried 2026-12-08, returned exactly
  two payload objects and no per-video or smaller training shard:

| Object | Bytes | ETag |
| --- | ---: | --- |
| `train/cap_classification_clip.tar.gz` | 308,736,485,473 | `ca39e49a488d8601f0ddbde089d258b2-9202` |
| `train/cap_classification_pad.tar.gz` | 414,871,950,280 | `c07c2115dd5eb4b2aa58d0c0ff6d9092-6183` |

The exact listing response is captured by SHA-256
`9bfd4cd839f96bcef6054e91ddd42f98481d4d24db49d6a0d5bbf48e6dcf0a41` after
UTF-8 encoding the response body. No object bytes, video, evaluation labels,
model, features, or test data were fetched. The sequestered CAP test was not
accessed.

## Data-quality and admission impact

This improves CAP's **video-only** data case: the source has a stated CC BY 4.0
release, consented primary subjects, broad collector coverage, visually
grounded fine activity labels, and an explicit collector-held-out split policy.
The consent description is framed around visual-AI research; whether it covers
commercial product development is not established by the inspected evidence.
The earlier audit still found 490/512 fine classes in train, validation support
as low as one, no measured inter-rater agreement, exposed public validation
labels, and an unsuitable 288 GiB-class archive size for this machine. No
public collector-ID join was located, so the exact group split cannot be
audited from the small metadata files already inspected.

Disposition remains **promising video-only source; not admitted for a new
Path A fit**. The full clip archive is about 288 GiB (308.7 GB decimal), far
above the current D: free space of about 38.1 GiB; the padding archive is about
386 GiB. The bucket exposes no smaller train object, and C: remains below the
preserved 2 GiB reserve. The classification task also does not supply synchronized
audio or sensor inputs, so it cannot close the immediate ROADMAP R2 gate for a
rights-cleared, both-input-required synchronized AV task.

Do not acquire CAP video or start a fit on this evidence. Reconsider only if a
publisher-supported, rights-compatible, bounded training subset becomes
available and a record-level collector split can be checked without opening
the exposed validation for model selection. Preserve the previous source screen
as its own dated record; this follow-up supersedes only its characterization of
collector split policy.

## Primary sources

- [Official WACV 2023 supplemental PDF, Appendix B.5](https://openaccess.thecvf.com/content/WACV2023/supplemental/Byrne_Fine-Grained_Activities_of_WACV_2023_supplemental.pdf)
- [Official CAP project page](https://visym.github.io/cap/)
- [Official CAP repository at pinned revision](https://github.com/visym/cap/tree/8a04fd865667cd80c661e552e260ea0de8ab41d5)
- [Official AWS Open Data listing](https://registry.opendata.aws/visym-cap/)

Machine-readable receipt: [`cap-collector-split-followup-20261208.json`](../../manifests/pretrained_reuse/cap-collector-split-followup-20261208.json).
