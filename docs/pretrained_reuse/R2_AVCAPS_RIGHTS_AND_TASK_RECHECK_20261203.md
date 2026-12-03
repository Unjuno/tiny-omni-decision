# AVCaps rights and task recheck — 2026-12-03

## Disposition

`NOT_ADMITTED` for product-directed fitting or evaluation. This recheck does
not supersede the original screen. It records a newly verified conflict in
the publisher-facing rights metadata and reconfirms that the corpus does not
provide a supplied-option Decision task. No dataset files, captions, labels,
or video/audio media were downloaded or opened.

## Evidence

- The official Hugging Face dataset page labels the dataset `cc-by-nc-4.0`
  and says it is for academic research and non-commercial use only.
- The official Zenodo record for the same AVCaps release labels the complete
  record Creative Commons Attribution 4.0 International.
- The paper says AVCaps was derived from VidOR and describes VidOR's source
  videos generally as Creative Commons licensed. The material checked here
  does not map the individual AVCaps clips to each original creator, source
  URL, and exact license. A blanket paper or collection statement is not an
  item-level rights receipt.
- The dataset contains 2,061 AV clips and audio-only, visual-only, and joint
  captions, with a 1,661 / 200 / 200 train/validation/test split. These are
  caption targets; the publisher describes captioning and retrieval, not
  calibrated probabilities over supplied decision options. Any conversion
  into a decision task would require constructing labels and demonstrating
  that both input modalities are necessary, which has not been done.
- The paper describes removal of irrelevant captions and clips without at
  least one relevant caption per modality, but this does not establish
  source-group split integrity or item-level licensing.

## Consequence

The rights discrepancy must be resolved by the publisher and the item-level
source-video licenses must be checked before use. Until then, do not ingest
the corpus into training or evaluation. Even if rights are clarified, AVCaps
would remain auxiliary caption/retrieval data; it would not by itself satisfy
the project's multimodal Decision-data gate.

## Sources

- Hugging Face dataset page and card: <https://huggingface.co/datasets/TUT-ARG/AVCaps>
- Zenodo record 10.5281/zenodo.14536325: <https://zenodo.org/records/14536325>
- AVCaps paper: <https://trepo.tuni.fi/bitstream/handle/10024/229331/AVCaps_An_Audio-Visual_Dataset_With_Modality-Specific_Captions.pdf?sequence=1>
- VidOR dataset description: <https://xdshang.github.io/docs/vidor.html>

## Scope limits

This is a metadata-only source/task screen, not legal advice, a license
acceptance, a dataset quality audit, or evidence of model performance.
