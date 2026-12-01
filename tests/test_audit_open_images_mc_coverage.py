import csv
import itertools
from pathlib import Path

from scripts.pretrained_reuse.audit_open_images_mc_coverage import TARGET_NAMES, _split, audit


def _write(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_four_choice_coverage_requires_explicit_complete_labels_and_is_deterministic(
    tmp_path: Path,
) -> None:
    names = sorted(TARGET_NAMES)
    classes = tmp_path / "classes.csv"
    _write(
        classes, ["id", "name"], [{"id": f"/c{i}", "name": name} for i, name in enumerate(names)]
    )
    by_name = {name: f"/c{i}" for i, name in enumerate(names)}
    author = next(f"author-{i}" for i in itertools.count() if _split(f"author-{i}", 17) == "train")
    train = tmp_path / "train.csv"
    _write(
        train,
        ["ImageID", "AuthorProfileURL", "OriginalMD5", "License"],
        [
            {
                "ImageID": "complete",
                "AuthorProfileURL": author,
                "OriginalMD5": "h1",
                "License": "https://creativecommons.org/licenses/by/2.0/",
            },
            {
                "ImageID": "incomplete",
                "AuthorProfileURL": author,
                "OriginalMD5": "h2",
                "License": "https://creativecommons.org/licenses/by/2.0/",
            },
            {
                "ImageID": "conflict",
                "AuthorProfileURL": author,
                "OriginalMD5": "h3",
                "License": "https://creativecommons.org/licenses/by/2.0/",
            },
        ],
    )
    official_validation = tmp_path / "official-validation.csv"
    _write(official_validation, ["ImageID", "AuthorProfileURL", "OriginalMD5"], [])
    labels = tmp_path / "labels.csv"
    rows = []
    for name in names:
        rows.append(
            {
                "ImageID": "complete",
                "Source": "verification",
                "LabelName": by_name[name],
                "Confidence": "1" if name == "apple" else "0",
            }
        )
    rows.extend(
        [
            {
                "ImageID": "incomplete",
                "Source": "verification",
                "LabelName": by_name["apple"],
                "Confidence": "1",
            },
            {
                "ImageID": "conflict",
                "Source": "verification",
                "LabelName": by_name["apple"],
                "Confidence": "0",
            },
            {
                "ImageID": "conflict",
                "Source": "crowdsource-verification",
                "LabelName": by_name["apple"],
                "Confidence": "1",
            },
        ]
    )
    _write(labels, ["ImageID", "Source", "LabelName", "Confidence"], rows)

    first = audit(train, official_validation, labels, classes)
    second = audit(train, official_validation, labels, classes)
    assert first == second
    stats = first["four_choice_coverage"]["train"]
    assert stats["images_with_all_15_explicit_nonconflicting_labels"] == 1
    assert stats["images_supporting_one_positive_plus_three_explicit_negative_choices"] == 1
    assert stats["possible_four_choice_sets_one_positive_three_verified_negatives"] == 364
    assert stats["authors_contributing_four_choice_images"] == 1
    assert first["counts"]["conflicting_image_class_pairs_excluded"] == 1
