import hashlib
import urllib.error

import pytest

from scripts.download_vizwiz_train_images import ArchiveIntegrityError, download_archive


class FakeResponse:
    def __init__(self, status, headers, reads):
        self.status = status
        self.headers = headers
        self._reads = list(reads)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size):
        item = self._reads.pop(0)
        if isinstance(item, Exception):
            raise item
        if len(item) > size:
            self._reads.insert(0, item[size:])
            item = item[:size]
        return item


def test_interrupted_download_resumes_at_exact_offset(tmp_path):
    payload = b"0123456789"
    etag = '"pinned"'
    requests = []

    def open_response(request, timeout):
        requests.append((request, timeout))
        if len(requests) == 1:
            return FakeResponse(
                200,
                {"ETag": etag, "Content-Length": str(len(payload))},
                [payload[:4], urllib.error.URLError("connection reset")],
            )
        assert request.get_header("Range") == "bytes=4-9"
        return FakeResponse(
            206,
            {
                "ETag": etag,
                "Content-Range": "bytes 4-9/10",
                "Content-Length": "6",
            },
            [payload[4:], b""],
        )

    output = tmp_path / "train.zip.partial"
    result = download_archive(
        output_path=output,
        expected_bytes=len(payload),
        etag=etag,
        source_url="https://example.test/val.zip",
        reserve_bytes=0,
        chunk_bytes=4,
        opener=open_response,
        sleep=lambda _seconds: None,
    )
    assert output.read_bytes() == payload
    assert result.http_responses == 2
    assert result.sha256 == hashlib.sha256(payload).hexdigest()
    assert all(request.get_header("If-match") == etag for request, _ in requests)
    assert all(request.full_url == "https://example.test/val.zip" for request, _ in requests)


def test_download_requires_https_url(tmp_path):
    with pytest.raises(ValueError, match="HTTPS"):
        download_archive(
            output_path=tmp_path / "archive.zip.partial",
            expected_bytes=1,
            etag='"pinned"',
            source_url="http://example.test/archive.zip",
            reserve_bytes=0,
        )


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(200, {"ETag": '"wrong"', "Content-Length": "10"}, [b"0123456789"]),
        FakeResponse(
            206,
            {
                "ETag": '"pinned"',
                "Content-Range": "bytes 4-9/10",
                "Content-Length": "6",
            },
            [b"456789"],
        ),
    ],
)
def test_invalid_response_does_not_modify_partial(tmp_path, response):
    output = tmp_path / "train.zip.partial"
    output.write_bytes(b"abc")
    with pytest.raises(ArchiveIntegrityError):
        download_archive(
            output_path=output,
            expected_bytes=10,
            etag='"pinned"',
            reserve_bytes=0,
            opener=lambda *_args, **_kwargs: response,
            sleep=lambda _seconds: None,
        )
    assert output.read_bytes() == b"abc"
