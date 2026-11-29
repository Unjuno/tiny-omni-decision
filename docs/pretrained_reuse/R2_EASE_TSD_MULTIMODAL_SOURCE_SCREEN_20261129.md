# EASE-TSD synchronized multimodal source screen — 2026-11-29

## Decision

**`REVIEW_NOT_ADMITTED` for this project's model fitting or product reuse.**
The OSF node declares CC BY 4.0, but the participant consent form separately
limits dataset use to noncommercial research, prohibits attempts to identify
participants, and restricts onward sharing to people bound by the same rules.
The published videos/audio are expressly described as unaltered and potentially
identifying. The repository's CC BY label therefore does not establish that
this project's intended model/product use is allowed. Do not use session
payloads unless the provider clarifies in writing that the intended use is
permitted. This is a data-rights gate, not a model-capacity question.

The official tutorial does identify a public MinIO S3 bucket. An unauthenticated
list-only inventory found 83 session prefixes, 46,637 objects and 301,643,776,095
bytes (280.93 GiB). No object content was fetched. The local C: drive had 19.20
GiB free and D: had 265.20 GiB free at the check; the full inventory would not
fit on either drive alone. More importantly, the data remains inadmissible for
this project under the consent terms described above.

No session data, annotation payload, video, audio, sensor stream, or sealed
evaluation was downloaded or opened. Read-only work covered OSF metadata, S3
object listings, and supplementary documents. The consent form and annotation
instructions/schema were text-extracted for rights and annotation review. The
participant-information PDF is image-based; its text was not extracted or
OCRed. No account, access request, or license acceptance was submitted. No GPU,
paid compute, or session-payload transfer was used; only small supplementary
PDFs were fetched.

## Source identity and rights

- Dataset: [EASE Table Setting Dataset (EASE-TSD)](https://osf.io/rbyfk/)
- OSF node ID: `rbyfk`; API `date_modified`: `2026-03-26T08:51:23.718881`.
- OSF node license relation: `563c1cf88c5e4a3877f9e96a`; OSF API name:
  `CC-By Attribution 4.0 International`; legal code:
  <https://creativecommons.org/licenses/by/4.0/legalcode>.
- Paper: Meier et al., *Scientific Data* 13, 721 (2026), DOI
  [10.1038/s41597-026-07077-7](https://doi.org/10.1038/s41597-026-07077-7).
  The paper is CC BY 4.0 and states that 78 participants consented to
  publication of the data. The OSF data-node license was checked separately;
  the paper's license was not used as a substitute for the dataset license.
- This screen establishes the repository's declared dataset license only. The
  participant consent form was also read. It limits dataset use to
  noncommercial research and requires non-identification and restricted onward
  sharing; these terms are stricter than a general CC BY interpretation for
  this product-oriented project. Participant-information PDF is image-based;
  its text was not extractable in this environment and was not OCRed.

## Task and annotation evidence

The paper describes a controlled table-setting task with six trials per
session and eight synchronized sensor types, including environmental and
first-person video, microphones / think-aloud speech, motion capture, eye
tracking, acceleration, EMG, EDA, and EEG. It reports a three-level phase,
action, and motion annotation structure with object tiers. Activity annotation
and manual speech transcription use ELAN; the paper also describes a separate
Whisper transcription. Annotators received written instructions and discussed
ambiguous cases, but the paper's reported material does not establish a
numeric inter-annotator reliability score for the task labels. Motion boundaries
and hand/object assignments are explicitly described as challenging.

The published paper reports 78 released sessions, six trials per session, and
50 sessions analyzed in the paper. Its dataset-comparison table lists 49
participants, while the abstract and data-availability statement say 78
participants consented. These figures may describe different units or
subsets; the participant-to-session mapping is UNKNOWN until a permitted
catalog is inspected. The paper's earlier baseline used a person-independent
train/test split, but that exposed split cannot be treated as a new blind
evaluation for this project.

If the payload becomes available and grouping/label checks pass, a bounded
Decision construction could use past-only multimodal windows to score a fixed
set of next-action IDs. A train-only auxiliary head could predict a subsequent
phase or sensor state from the same shared representation. Both would need
participant-disjoint grouping, session/trial integrity, exact temporal
alignment checks, and video-only / audio-only / sensor-only / paired-input
controls. Retrospective speech must not enter a past-context input when it can
describe future events. This is a task proposal, not an admitted benchmark or
an architecture result.

## Public file-list audit

Read-only OSF API endpoints:

- `GET https://api.osf.io/v2/nodes/rbyfk/`
- `GET https://api.osf.io/v2/licenses/563c1cf88c5e4a3877f9e96a/`
- `GET https://api.osf.io/v2/nodes/rbyfk/files/osfstorage/`
- `GET https://api.osf.io/v2/nodes/rbyfk/files/osfstorage/69036105afac555bf89c35a9/`

The OSF tree contains one `Supplementary Material` folder and 10 files,
24,366,269 bytes total. The OSF tree alone contains no session records. The
official `tsd-rclone-tutorial.md` points to the public MinIO endpoint
`csl-data-sets.informatik.uni-bremen.de:9000`, bucket `tsd1`; example config
credentials in the tutorial are placeholders. The bucket permitted an
unauthenticated ListObjectsV2 metadata query. It returned 83 top-level session
prefixes, 46,637 objects, and 301,643,776,095 bytes (280.93 GiB); the metadata
listing reports a latest object modification time of `2026-02-05T16:45:36.496Z`.
The inventory had 20,596 Parquet, 17,441 YAML, 5,508 MP4, 2,196 WAV, 793 PNG,
84 YML, 6 EAF and 9 other files. Median session-prefix size was 3.43 GiB; range
was 16.98 MiB to 8.21 GiB. These are object-list metadata only, not payload
hashes or proof of annotation completeness. No object content was requested.

The canonical OSF metadata rows are sorted by relative path and encoded as
UTF-8 with a final newline using `id|kind|path|size`; their SHA-256 is
`dc4e3eaa73f51e0614cb701c0c469f29b23a451c1ca3bdcc9eabb28bb7f7da1f`. This
hash covers the OSF file listing, not the bucket inventory or dataset payload.
The consent PDF was `TSD_consent_form_German.pdf`, SHA-256
`6d26fb543b6bdfff5f9277bd53f6bc339d9ad7baebac41416c17628a361bdcab`; the
annotation instructions and schema hashes are recorded in the manifest.
The consent wording says use is restricted to noncommercial research, users
must not attempt participant identification, and data or derived data may only
be passed to third parties accepting the same restrictions. This is why the CC
BY node label alone is insufficient for this project's intended use. The S3
list metadata was captured at `2026-11-29T02:49:24Z`; its canonical UTF-8 rows
`key|size|LastModified`, sorted by key and terminated by a newline, hash to
`8bd176d80176bfebf318117df1171b7d82e6672cfc666a6fd1842514b5b9c42c`.

Machine-readable values are in
[`ease-tsd-source-screen-20261129.json`](../../manifests/pretrained_reuse/ease-tsd-source-screen-20261129.json).

## Next gate

Before any data access or model fitting:

1. Obtain written clarification from the provider that the intended model
   development and any downstream product use fit the consent restrictions;
   otherwise reject this source for the project.
2. Reconcile session IDs, participant IDs, consented-release counts, and the
   prior published split without opening any sealed evaluation.
3. Verify label provenance, synchronization, missing-stream patterns, and
   group support for one predeclared Decision target.
4. Freeze participant-grouped train/validation/sealed-audit partitions and
   ensure no session, trial, media, or temporal window crosses partitions.
5. Estimate a permissible selected camera/sensor subset's storage and CPU/GPU
   cost before acquiring payloads. The full listed bucket is 280.93 GiB and
   exceeds both checked local drive free-space amounts.

The source currently has at most 49 reported unique participants in the
paper's comparison table (78 sessions); this falls below the roadmap's
provisional 200 independent scene/clip validation floor when participant
identity is the proper grouping unit. The source may support a small,
explicitly exploratory research study if rights are clarified, but it cannot
support a claim of robust generalization at that scale. The screen provides no
basis for a 95–98% quality claim or for adding output branches to the product
model. Continue reviewing rights-cleared sources with stronger label and group
support instead of compensating with architecture complexity.
