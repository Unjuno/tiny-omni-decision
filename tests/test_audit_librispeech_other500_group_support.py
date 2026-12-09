from scripts.pretrained_reuse.audit_librispeech_other500_group_support import (
    audit_records,
    parse_chapters,
    select_independent_groups,
)


def _row(chapter, reader, project, book, title, subset):
    return {
        "chapter_id": str(chapter),
        "reader_id": str(reader),
        "minutes": "2.0",
        "subset": subset,
        "project_id": str(project),
        "book_id": str(book),
        "chapter_title": "Chapter",
        "project_title": title,
        "normalized_project_title": " ".join(title.casefold().split()),
    }


def test_chapters_parser_normalizes_titles_and_skips_header():
    rows = parse_chapters(
        [
            "; comment",
            "1 | 10 | 2.0 | train-other-500 | 20 | 30 | Intro |  Ｔhe   Book ",
        ]
    )
    assert len(rows) == 1
    assert rows[0]["normalized_project_title"] == "the book"


def test_candidate_groups_are_disjoint_from_baseline_on_all_identity_keys():
    baseline = _row(1, 10, 20, 30, "Baseline Book", "train-clean-360")
    candidates = [
        _row(2, 10, 21, 31, "New Book", "train-other-500"),
        _row(3, 11, 22, 32, "Another Book", "train-other-500"),
        _row(4, 12, 23, 33, "Third Book", "train-other-500"),
    ]
    result = audit_records([baseline, *candidates])

    assert result["counts"]["target_chapters"] == 3
    assert result["counts"]["target_chapters_disjoint_from_baseline_on_all_keys"] == 2
    assert result["counts"]["greedy_multi_key_independent_groups"] == 2


def test_greedy_selection_never_reuses_any_identity_key_and_is_deterministic():
    candidates = [
        _row(1, "reader-a", "project-a", "book-a", "title-a", "train-other-500"),
        _row(2, "reader-a", "project-b", "book-b", "title-b", "train-other-500"),
        _row(3, "reader-c", "project-c", "book-c", "title-c", "train-other-500"),
    ]
    first = select_independent_groups(candidates, seed=17)
    second = select_independent_groups(candidates, seed=17)
    assert [row["chapter_id"] for row in first] == [row["chapter_id"] for row in second]
    for key in ("reader_id", "project_id", "book_id", "normalized_project_title"):
        assert len({row[key] for row in first}) == len(first)
