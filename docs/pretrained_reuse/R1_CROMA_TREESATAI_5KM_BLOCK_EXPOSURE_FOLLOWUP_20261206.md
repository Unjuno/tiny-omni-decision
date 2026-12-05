# CROMA / TreeSatAI 5 km Block Exposure Follow-up — 2026-12-06

## Result

A second, pinned metadata-only screen asks how many TreeSatAI TRAIN rows would remain if every 5 km source grid cell containing a possible CROMA/SSL4EO pretraining overlap were excluded. The result is a **feasibility screen**, not proof that the remaining data are independent and not admission to model fitting.

The audit used only the publisher's TreeSatAI TRAIN filename list, TRAIN point geometries, and the public SSL4EO-S12 center-coordinate list. Each TreeSatAI point was projected in EPSG:25832; each SSL4EO center was projected into UTM zone 32N. A row was marked possibly exposed if a center fell within the 1.32 km half-width on both axes of the 2.64 km pretraining patch. A whole `(source, 5 km x-cell, 5 km y-cell)` group was marked exposed if any row in it matched. All filenames and geometry inputs were hash-checked before counting.

This direct UTM-to-UTM calculation flags 4,340 rows, nine fewer than the earlier 4,349-row local-equidistant screen. The earlier and current procedures use different projection paths; no row-level reconciliation was performed. Treat the small discrepancy as unresolved and use neither count as proof of no pretraining exposure.

| Source | TRAIN rows | Possibly exposed rows | 5 km groups with any possible exposure | Rows in groups with no possible exposure |
|---|---:|---:|---:|---:|
| BI | 7,223 | 719 (9.95%) | 86 / 384 | 5,372 (74.37%) |
| WEFL | 38,114 | 3,621 (9.50%) | 237 / 899 | 26,430 (69.34%) |
| **Total** | **45,337** | **4,340 (9.57%)** | **323 / 1,283** | **31,802 (70.15%)** |

Filename-derived species/age tags were used only to describe the remaining TRAIN rows. BI rows retain 19 species labels, but five have fewer than 20 clean 5 km groups (`Pinus_nigra`: 10, `Pinus_strobus`: 12, `Populus_spec.`: 12, `Prunus_spec.`: 7, `Tilia_spec.`: 8). WEFL rows retain 20 labels including `Cleared`; `Tilia_spec.` has 18 clean groups. These are spatial-cell counts, not verified independent stands or acquisition sites.

## Interpretation and gate

Excluding whole cells reduces the number of rows flagged by a possible pretraining proximity screen and leaves a sizable candidate pool. It does **not** resolve the critical data questions:

- The 5 km cells are not verified TreeSatAI site/stand identities, and nearby cells may remain spatially correlated.
- Center-coordinate proximity cannot tell whether the pretraining used the same acquisition, date, sensor product, pixels, or processing. The screen may over- or under-estimate actual exposure.
- The underlying aerial-image rights and the exact TreeSatAI-to-SSL4EO tile/time lineage remain unresolved.
- The shared GeoJSON archive was scanned for raw split markers, but only TRAIN feature objects were decoded. No label archive, test filename list, media, model, or sealed audit was accessed; no fitting or GPU work occurred.

**Disposition: keep TreeSatAI not admitted for fitting or quality selection.** Before reconsidering it, resolve source-image rights and acquisition lineage, establish a site/stand grouping key, then preregister spatially separated train/validation groups with an adequate boundary guard and class support. Do not select rows or groups based on model scores.

## Reproducibility

- Source commit: `248f5112249fca393a3e51dbca20c7cea4adc820`.
- TreeSatAI `train_filenames.lst` SHA-256: `6c4db86a1a30498b3f59681e1fdb2a2a5c0c57e974434ff8a1bc7010ef3d1501`.
- TreeSatAI `geojson.zip` SHA-256: `c73d6143a2e635fb673924aea7015260c8ee00c5864da7a5a6702392f5c5d4d9`.
- SSL4EO center-coordinate CSV SHA-256: `e9e5e5d3d7ba977efbc19785cb5362aee412d9c66a3864ef0fae524c5d1a94f5`; source repo commit `74edfa584208e65a209c6f56e46fbc230f82ecd1`.
- CROMA checkpoint SHA-256: `0238d814b53108f3574bf1ea240e38a0a6edd46173816d9a6962070561893b63`.
- External script SHA-256: `8845960d3f6d589d129cdf85791b61b861e7eb55d89bce79e758fdeba3198aa7`.
- External result JSON SHA-256: `9d67c1972a0db7e3f2d651ce8966f0b11740d97507b75a335aaf8225d6473411`.
- Script and result remain outside the repository at `D:\CodexArtifacts\pretrained-reuse-r1-croma-20261206-attempt01\`.
