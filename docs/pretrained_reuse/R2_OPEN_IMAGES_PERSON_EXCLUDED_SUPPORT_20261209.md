# Open Images person-excluded label support screen

## Result

The pinned 1,000-image Open Images TRAIN rights pilot was re-counted using only
human-verified TRAIN labels. The 809 images whose Flickr pages displayed CC BY
2.0 split by uploader into 668 train and 141 validation images. Of these,
Person was explicitly verified negative for only 15 train and 5 validation
images; 409 images had an unknown Person label.

After retaining only explicit Person-negative images, target support collapsed:
House had 1 positive/0 negative train and 0/0 validation; Plant 1/3 and 0/1;
Tree 1/2 and 1/0; Vehicle 0/1 and 1/0; Clothing 4/4 and 0/1; Footwear 1/1
and 0/1; Building 1/0 and 1/0. No image had an explicit Person-negative label
and verified labels for all seven targets. This cohort is too small for fitting
or a useful validation benchmark.

This is a metadata sensitivity filter only. An absent Person label means
unknown, not no person. A negative label is not visual privacy review, legal
clearance, uploader ownership proof, or model-training permission. The source
remains unadmitted; no pixels were accessed and no model/GPU was used.

## Reproduction

Run `scripts/pretrained_reuse/audit_open_images_person_excluded_support.py`
against the exact pinned inputs listed in
`manifests/pretrained_reuse/open-images-person-excluded-support-20261209.json`.
The aggregate output is kept outside Git at
`C:/CodexArtifacts/pretrained-reuse-r2/open-images-person-excluded-support-20261209-attempt-01/result.json`.
The script rejects changed hashes and existing output paths.
