from scripts.audit_bridgedata_rss_language_lines import language_line_profile


def test_language_line_profile_separates_candidate_lines_and_confidence() -> None:
    profile = language_line_profile(
        "Move the towel to the upper left.\n"
        "Put the green cloth on top of the spoon.\n"
        "confidence: 0.8\n"
    )

    assert profile["raw_nonempty_line_count"] == 3
    assert profile["task_line_count"] == 2
    assert profile["confidence_line_count"] == 1
    assert len(profile["task_line_hashes"]) == 2
    assert profile["task_line_hashes"][0] != profile["task_line_hashes"][1]


def test_language_line_profile_handles_confidence_only_and_normalizes() -> None:
    assert language_line_profile("confidence: 0.5\n") == {
        "raw_nonempty_line_count": 1,
        "task_line_count": 0,
        "confidence_line_count": 1,
        "task_line_hashes": [],
        "combined_normalized_hash": None,
    }

    profile = language_line_profile("  MOVE   Bowl.  \n")
    assert profile["task_line_count"] == 1
    assert profile["task_line_hashes"][0] == profile["combined_normalized_hash"]
