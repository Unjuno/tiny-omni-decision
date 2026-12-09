import hashlib

import pytest

from scripts.pretrained_reuse.download_librispeech_other500_archive import (
    ARCHIVE_BYTES,
    SEGMENT_COUNT,
    assemble_segments,
    segment_bounds,
    validate_content_range,
)


def test_segment_bounds_cover_archive_once():
    bounds = [segment_bounds(10, 3, index) for index in range(3)]
    assert bounds == [(0, 3), (4, 7), (8, 9)]
    assert bounds[0][0] == 0
    assert bounds[-1][1] == 9
    assert all(bounds[index][1] + 1 == bounds[index + 1][0] for index in range(2))


def test_production_archive_partition_has_exact_size():
    bounds = [segment_bounds(ARCHIVE_BYTES, SEGMENT_COUNT, index) for index in range(SEGMENT_COUNT)]
    assert bounds[0][0] == 0
    assert bounds[-1][1] == ARCHIVE_BYTES - 1
    assert sum(end - start + 1 for start, end in bounds) == ARCHIVE_BYTES


def test_content_range_must_match_exact_requested_slice():
    validate_content_range("bytes 4-7/10", 4, 7, 10)
    with pytest.raises(ValueError, match="Content-Range"):
        validate_content_range("bytes 4-8/10", 4, 7, 10)


def test_assemble_segments_publishes_only_expected_md5(tmp_path):
    data = [b"abc", b"def"]
    paths = []
    for index, part in enumerate(data):
        path = tmp_path / f"segment-{index}.part"
        path.write_bytes(part)
        paths.append(path)
    output = tmp_path / "archive.tar.gz"

    md5, sha256 = assemble_segments(
        paths,
        output,
        expected_bytes=6,
        expected_md5=hashlib.md5(b"abcdef", usedforsecurity=False).hexdigest(),
    )

    assert output.read_bytes() == b"abcdef"
    assert md5 == hashlib.md5(b"abcdef", usedforsecurity=False).hexdigest()
    assert sha256 == hashlib.sha256(b"abcdef").hexdigest()


def test_assemble_segments_keeps_unverified_partial(tmp_path):
    segment = tmp_path / "segment.part"
    segment.write_bytes(b"not-the-pinned-source")
    output = tmp_path / "archive.tar.gz"

    with pytest.raises(ValueError, match="verification failed"):
        assemble_segments([segment], output, expected_bytes=4, expected_md5="0" * 32)

    assert not output.exists()
    assert (tmp_path / "archive.tar.gz.assembled.part").exists()
