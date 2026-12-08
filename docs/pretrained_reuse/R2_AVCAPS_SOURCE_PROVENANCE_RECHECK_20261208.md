# AVCaps alternate provenance-route recheck — 2026-12-08

## Result

No accessible independent public route was verified that resolves the seven
generic Flickr page outcomes to item-level uploader/source and license data.
Keep AVCaps out of fitting and media acquisition. Do not repeat the Flickr page
crawl unless a different provenance source becomes available.

## Checks performed

- Rechecked the official Multimedia Commons `Getting Started` page. It points
  to `https://search.mmcommons.org/` as a public search possibility, but
  describes it as still under development.
- Sent one metadata-free HTTP `HEAD` request to that official search endpoint
  with a 15-second timeout. It timed out after 15.004 seconds (`curl` exit 28).
  No response body, identifier query, media, or dataset annotation was
  retrieved. This records current unavailability; it does not prove the
  service is permanently down.
- The official VidOR schema describes `video_id` as a YFCC100M ID and
  `video_hash` as the YFCC indexing hash. That can support identity joins if
  VidOR annotations are obtained, but the shown schema does not supply the
  Flickr uploader or original item license. No VidOR annotations were fetched
  or parsed in this recheck.
- The separately published YFCC video-feature table documents video hashes,
  duration, frame rate, and visual statistics; its listed fields do not
  include uploader or per-item license. It therefore does not resolve the
  rights question. The 219 MB table was not downloaded.
- The official Multimedia Commons instructions describe the full YFCC metadata
  and its public search/index route; the full index is tens of gigabytes and
  the core metadata route has previously been gated by Webscope terms. No
  agreement was accepted and no large metadata was retrieved.

## Decision and limits

The seven sampled records remain unresolved. The existing pilot already shows
13 distinct uploader hashes among 13 resolved pages, but that small sample is
not a source-group census. Neither the 664-item CC BY upper sensitivity bound
nor the current route recheck establishes rights for an audiovisual work,
independent group count, caption correctness, or both-modality necessity.

The next useful step for AVCaps requires a newly available, authorized source
that resolves exact media identity, uploader/source group, and per-item terms.
Otherwise, stop this candidate and prioritize a different rights-cleared
multimodal corpus with human-checked targets and group-disjoint evaluation.

No data, labels, annotations, media, models, or checkpoints were downloaded or
opened. No training, GPU use, paid compute, or sealed-audit access occurred.

## Sources

- [Official Multimedia Commons Getting Started page](https://multimediacommons.wordpress.com/getting-started/)
- [Official VidOR schema and source description](https://xdshang.github.io/docs/vidor.html)
- [YFCC100M video metadata/features table](https://mcml.yonsei.ac.kr/downloads/yfcc100mvideos)
- [Existing AVCaps Flickr rights pilot](R2_AVCAPS_FLICKR_RIGHTS_PILOT_20261208.md)
- [AVCaps rights-route yield estimate](R2_AVCAPS_RIGHTS_YIELD_ESTIMATE_20261208.md)

Machine-readable receipt: [`avcaps-source-provenance-recheck-20261208.json`](../../manifests/pretrained_reuse/avcaps-source-provenance-recheck-20261208.json).
