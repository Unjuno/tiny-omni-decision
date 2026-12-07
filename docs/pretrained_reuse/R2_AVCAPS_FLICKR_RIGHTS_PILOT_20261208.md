# AVCaps Flickr source-rights pilot — 2026-12-08

## Decision

`MIXED_ITEM_LICENSES; SOURCE_NOT_ADMITTED`. The AVCaps dataset-level CC BY 4.0
declaration does not establish a uniform license for the original Flickr items.
In a preregistered 20-ID sample from the existing TRAIN annotations, 13 public
item pages exposed a matching Flickr item ID and a license URL; seven returned
a generic page with no verifiable item ID or license. Among the 13 resolved
items, only four displayed CC BY 2.0. The others displayed BY-SA (2), BY-ND
(3), or an NC variant (4). No media or thumbnails were requested.

This result is a source-rights feasibility signal, not a complete rights census
or legal determination. The Flickr account's displayed license does not prove
that the uploader had authority over every element in an audiovisual recording.
The public item page also does not prove that the AVCaps asset is the same
version of the item. Keep AVCaps out of media acquisition, fitting and product
evaluation until a complete source-identity/rights workflow is available.

## Fixed sample and method

- Source file: existing `train_captions.json` from the pinned AVCaps TRAIN
  artifact; SHA-256
  `583ceb03a913d53e9483fcd1912783b5fa004fbeff35ec093a5190b2c2ac16ba`.
- The JSON top-level keys yielded 1,661 unique numeric TRAIN IDs. Caption text
  and all validation/test files were not read for this pilot.
- Before requesting pages, the 20 IDs were selected by ascending
  `SHA256("avcaps-flickr-rights-pilot-v1" + NUL + numeric_id)`.
- Ordered sample ID-list SHA-256:
  `d716606e98ef074c0c298ad794e9a1dccb4a192992412a661f76ec6428481862`.
- Only the public Flickr metadata page for each selected numeric ID was
  requested. The audit extracted HTTP status, matching numeric canonical item
  ID, license URL and owner-ID hash. Owner identifiers/names and item titles
  were not retained; only owner-ID hashes are in the receipt.
- All requests returned HTTP 200. Thirteen canonical page IDs matched the
  requested source ID and seven pages gave no matching ID or license. A 200
  status alone was not counted as a resolved source.
- No Flickr API key, Webscope agreement, account login, source media, thumbnails,
  model, GPU, or sealed-audit data were used. No artifact or corpus was changed.

## Results

| Page outcome / displayed item license | Count |
|---|---:|
| Matching item ID and CC BY 2.0 | 4 |
| Matching item ID and CC BY-SA 2.0 | 2 |
| Matching item ID and CC BY-ND 2.0 | 3 |
| Matching item ID and CC BY-NC 2.0 | 2 |
| Matching item ID and CC BY-NC-ND 2.0 | 1 |
| Matching item ID and CC BY-NC-SA 2.0 | 1 |
| Generic page; item ID/license unresolved | 7 |
| **Total sampled** | **20** |

The 13 resolved pages had 13 distinct owner IDs (recorded only as SHA-256
digests). This is a tiny deterministic sample, not evidence that the entire
1,661-item split has independent creators or stable uploaders. CC BY 2.0
requires attribution and allows broad reuse under its terms; BY-SA permits
commercial adaptation under share-alike terms; BY-ND and NC restrictions need
separate compatibility review for this model-training/product use. No license
was treated as an automatic admission.

## Data-quality implications and next gate

The item-level license mix means the Zenodo CC BY 4.0 label cannot be copied to
the underlying videos without checking each item's source record. A full TRAIN
census would need a permitted, reproducible metadata route that verifies the
exact item/video identity, explicit license, required attribution fields, and
uploader/source group for every retained record. Pages that are missing,
private, generic, noncommercial, or ambiguous must remain unresolved or be
excluded; they must not be silently replaced.

Even a rights-cleared subset would not yet qualify the task. AVCaps has
multi-positive, partly generated captions, only 108 shared human audiovisual
caption strings across 252 TRAIN clips, and a random clip split rather than a
source/uploader split. Independent source grouping, annotation reliability,
valid multi-positive targets, and matched audio-only/video-only/joint controls
remain separate gates. This pilot does not justify a shared Lens, modality
branches, training, or a quality claim.

Official reference pages: [Flickr photo URL and metadata guidance](https://www.flickr.com/services/api/misc.urls.html), [Flickr rights terms](https://www.flickr.com/help/terms/api), [CC BY 2.0 deed](https://creativecommons.org/licenses/by/2.0/deed.en), and [CC BY-SA 2.0 deed](https://creativecommons.org/licenses/by-sa/2.0/deed.en).

Machine-readable receipt: [manifest](../../manifests/pretrained_reuse/avcaps-flickr-rights-pilot-20261208.json).
