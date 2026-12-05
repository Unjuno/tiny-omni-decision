from __future__ import annotations

from scripts.pretrained_reuse import build_nlvr_blind_label_review as review


def test_selection_uses_distinct_train_components_only(monkeypatch) -> None:
    monkeypatch.setattr(review, "SAMPLE_COMPONENTS", 2)
    rows = [
        {"identifier": "1-0"},
        {"identifier": "1-1"},
        {"identifier": "2-0"},
        {"identifier": "3-0"},
    ]
    audit = {
        "splits": {
            "sample_assignment": {
                "1-0": "train",
                "1-1": "train",
                "2-0": "development",
                "3-0": "train",
            },
            "sample_component_assignment": {
                "1-0": "1",
                "1-1": "1",
                "2-0": "2",
                "3-0": "3",
            },
        }
    }

    first = review._select_rows(rows, audit)
    second = review._select_rows(rows, audit)

    assert first == second
    assert len(first) == 2
    assert len({row["identifier"].split("-")[0] for row in first}) == 2
    assert {row["identifier"] for row in first} <= {"1-0", "1-1", "3-0"}


def test_reviewer_page_hides_source_identifiers_labels_and_position() -> None:
    page = review._page(
        [
            {
                "review_id": "case-0123456789abcdef",
                "sentence": "There is a yellow block.",
                "image_base64": "aW1hZ2U=",
            }
        ],
        "A",
        "nonce",
    ).decode("utf-8")

    assert "case-0123456789abcdef" in page
    assert "There is a yellow block." in page
    assert "publisher_final_label" not in page
    assert "original_position" not in page
    assert "train-123-2" not in page
    assert "<option value='ambiguous'>Ambiguous</option>" in page
