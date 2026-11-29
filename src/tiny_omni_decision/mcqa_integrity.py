"""Eligibility checks for single-target multiple-choice decision rows."""

from __future__ import annotations

import re
import unicodedata
from typing import Any


def normalized_choice(value: str) -> str:
    """Normalize option text conservatively for duplicate-label detection."""
    return " ".join(
        re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold(), flags=re.UNICODE)
    )


def split_unique_choice_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep rows with three distinct normalized choices; report excluded rows unchanged."""
    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for row in rows:
        options = row.get("options")
        if (
            not isinstance(options, list)
            or len(options) != 3
            or any(not isinstance(option, str) for option in options)
        ):
            raise ValueError(f"invalid three-choice row: {row.get('sample_id', '<unknown>')}")
        normalized = [normalized_choice(option) for option in options]
        if any(not option for option in normalized):
            raise ValueError(f"empty normalized option: {row.get('sample_id', '<unknown>')}")
        if len(set(normalized)) != len(normalized):
            excluded.append(
                {
                    "sample_id": str(row.get("sample_id", "")),
                    "video_id": str(row.get("video_id", "")),
                    "reason": "duplicate_choices_after_nfkc_casefold_token_normalization",
                    "duplicate_option_groups": [
                        [index for index, value in enumerate(normalized) if value == duplicate]
                        for duplicate in sorted(set(normalized))
                        if normalized.count(duplicate) > 1
                    ],
                }
            )
        else:
            eligible.append(row)
    if not eligible:
        raise ValueError("no eligible rows remain after unique-choice filtering")
    return eligible, excluded
