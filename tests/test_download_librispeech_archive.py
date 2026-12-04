import pytest

from scripts.pretrained_reuse.download_librispeech_archive import (
    parse_content_range,
    validate_range_response,
)


def test_parse_content_range_returns_exact_byte_bounds_and_length():
    assert parse_content_range("bytes 8-15/32") == (8, 15, 32)


@pytest.mark.parametrize("value", ["", "bytes */32", "items 0-1/2", "bytes 4-3/8"])
def test_parse_content_range_rejects_invalid_ranges(value):
    with pytest.raises(ValueError):
        parse_content_range(value)


def test_validate_range_requires_exact_status_interval_size_and_etag():
    headers = {"Content-Range": "bytes 8-15/32", "ETag": '"pinned"'}
    validate_range_response(
        status=206,
        headers=headers,
        start=8,
        end=15,
        total=32,
        expected_etag="pinned",
    )

    with pytest.raises(ValueError, match="HTTP 206"):
        validate_range_response(
            status=200,
            headers=headers,
            start=8,
            end=15,
            total=32,
            expected_etag="pinned",
        )
    with pytest.raises(ValueError, match="Content-Range"):
        validate_range_response(
            status=206,
            headers=headers,
            start=0,
            end=7,
            total=32,
            expected_etag="pinned",
        )
    with pytest.raises(ValueError, match="ETag"):
        validate_range_response(
            status=206,
            headers=headers,
            start=8,
            end=15,
            total=32,
            expected_etag="other",
        )
