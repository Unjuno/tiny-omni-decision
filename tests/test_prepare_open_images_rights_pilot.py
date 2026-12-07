import csv
import hashlib

import pytest

from scripts.pretrained_reuse.prepare_open_images_rights_pilot import prepare


def test_prepare_is_deterministic_and_uploader_disjoint(tmp_path):
    path = tmp_path / "metadata.csv"
    fields = [
        "ImageID",
        "Subset",
        "OriginalLandingURL",
        "License",
        "AuthorProfileURL",
        "Author",
        "Title",
    ]
    rows = [
        {
            "ImageID": f"img{i}",
            "Subset": "train",
            "OriginalLandingURL": f"https://example.invalid/{i}",
            "License": "https://creativecommons.org/licenses/by/2.0/",
            "AuthorProfileURL": f"https://example.invalid/author/{i // 2}",
            "Author": f"author{i // 2}",
            "Title": f"title{i}",
        }
        for i in range(4)
    ]
    rows.append({**rows[0], "ImageID": "val", "Subset": "validation"})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    first = prepare(path, digest, sample_size=2, seed=17)
    second = prepare(path, digest, sample_size=2, seed=17)

    assert first == second
    assert first["input"]["train_rows"] == 4
    assert first["input"]["eligible_unique_author_groups"] == 2
    assert len({row["AuthorProfileURL"] for row in first["records"]}) == 2
    assert all(row["rights_review_status"] == "UNREVIEWED" for row in first["records"])


def test_prepare_rejects_unpinned_input_hash(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text("empty", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(path, "0" * 64)
