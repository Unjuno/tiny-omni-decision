# ActionSense and CASTLE multimodal source screen — 2026-12-03

## Decision

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`. Both sources have attractive
time-aligned multimodal data, but their official data terms prohibit
commercial use. No access request was submitted, no dataset payload or
annotations were downloaded, and no model was trained.

## ActionSense

The official [dataset information page](https://action-sense.csail.mit.edu/dataset_info.html)
describes roughly 778 minutes from 10 subjects, 20 activity labels, wearable
and environment-mounted sensors, RGB/depth cameras, and microphones. Its
official [project page](https://action-sense.csail.mit.edu/) publishes
CC BY-NC-SA 4.0 and says use is non-commercial only. The official data page
also documents incomplete wearable streams for some subjects and unreliable
finger tracking in early recordings. The authors report real-time labels for
64.9% of activity time; that does not make every sensor window a verified
Decision target. Participant-level support is only 10 people, too small for
the project's provisional 200-independent-group screen, and additional
identity/privacy protections are stated by the authors.

## CASTLE 2024

The [official project site](https://castle-dataset.github.io/) describes four
collection days with 10 participants, 15 time-aligned video streams, over 600
hours of UHD video with audio, 6DoF IMU, GPS, biometrics, and an 8.22 TB corpus.
Its official terms specify CC BY-NC-SA 4.0, research-only use, no commercial
use, and no redistribution of the dataset or derivatives. Its 10 participants
and four collection days also do not establish a large independent
participant/site evaluation. The CASTLE 2025 challenge included temporal event
and object retrieval and natural-language QA, but those task formats do not
remove the license or independent-group constraints.

## Next action

Do not acquire either dataset for this product-directed model. Use them only as
research references for synchronization and task design. Continue seeking
commercially usable, independently grouped sources with verified task labels;
keep the BSD35k-CS audio route gated on full media integrity and human label
review. No dataset has been newly admitted by this screen.

## Sources

- ActionSense official site, dataset details, and license: <https://action-sense.csail.mit.edu/>;
  <https://action-sense.csail.mit.edu/dataset_info.html>;
  <https://action-sense.csail.mit.edu/data.html>
- CASTLE official site and license: <https://castle-dataset.github.io/>;
  <https://castle-dataset.github.io/challenges/mm25/>
