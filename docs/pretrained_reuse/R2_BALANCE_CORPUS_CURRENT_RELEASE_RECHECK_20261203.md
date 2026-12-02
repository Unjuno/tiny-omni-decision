# Balance Corpus current-release metadata recheck

Date: 2026-12-03. Disposition: **not admitted for Decision fitting or multimodal quality evaluation**.

## Why recheck

The earlier option-shortcut screen used the official Zenodo record associated with DOI `10.5281/zenodo.21648711`. A separate current V1 record now exists at [Zenodo 19853626](https://zenodo.org/records/19853626), DOI `10.5281/zenodo.19853626`, concept DOI `10.5281/zenodo.19853625`. The current record API reports CC BY 4.0, revision 26, updated 2026-06-10, eight files totaling 129,558,255,654 bytes. This recheck tests whether its released task metadata fixes the previously observed answer shortcut before considering any media transfer.

## Pinned input and method

Only the current record's official `metadata.csv` was downloaded. The API declares 530,030 bytes and MD5 `982190e564ffa0cf7935b65a314c3778`; both matched. Its SHA-256 is `cd502d1a5f9dd84c7aa48ed8ce586819549e15c442196554b48c567f7e01b988`. The exact API response is hashed in the machine receipt. No audio, video, gyroscope, transcript, demographic, or other archive was downloaded or read.

The existing metadata-only shortcut auditor was run on this file. It reads pair IDs, board/ground condition, target, and five taboo words; output contains aggregate counts and the input hash only, not identifiers or raw words. The same audit script's focused tests passed (3 passed), and Ruff passed for the script and tests.

## Result

The V1 metadata has 1,200 trials from 30 dyads (40 trials each), evenly split between 600 board and 600 ground trials. It contains 40 unique unordered six-word option sets and 40 targets. Every option set is shared across dyads and always maps to the same target (`40/40` deterministic repeated sets). A dyad-held-out split therefore leaks the answer through the exact option set. There are no duplicate options within a row.

This reproduces the prior task-validity failure in a separate official release: the current release does not resolve the shortcut. The 30 dyads are also far below the roadmap's provisional 200-independent-group screen. The source contains synchronized audio/video/gyroscope, but this target does not prove that any of those streams is needed because the answer is recoverable from the options alone. Do not spend the roughly 129.6 GB media budget or fit a model for this task.

## Reproducibility and limits

- Official API: `https://zenodo.org/api/records/19853626`
- Metadata endpoint: `https://zenodo.org/api/records/19853626/files/metadata.csv/content`
- Record response SHA-256: `0382b5f91f2fd99ea136dcf5513b870bf532c8c4dbcdfab27cb97276a03d0831`
- Aggregate shortcut summary SHA-256: `cad50497fd2c5a052d76fb07ad5feb1b7947eb056b404c07e4b01b26b22c589f`
- Local evidence directory: `D:\CodexArtifacts\pretrained-reuse-r2-local\balance-corpus-record-19853626-recheck-20261203-attempt-01` (outside Git)
- No media, held-out labels, model, features, GPU, training, or evaluation was accessed/run.

This is a task-construction and label-shortcut finding, not a statement about the quality of the corpus for other research questions. A different target would require independently sourced labels and a new source/task/group audit; it cannot be inferred from the existing Taboo target labels.
