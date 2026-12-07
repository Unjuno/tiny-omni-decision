import json
from urllib.error import HTTPError

from scripts.pretrained_reuse.audit_open_images_rights_pilot import audit_record, audit_sample


class _Response:
    def __init__(self, body, status=200, url="https://flickr.invalid/item"):
        self.body = body
        self.status = status
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.body


def _record():
    return {
        "ImageID": "image-1",
        "OriginalLandingURL": "https://flickr.invalid/item",
        "License": "https://creativecommons.org/licenses/by/2.0/",
    }


def test_audit_record_extracts_visible_page_license_without_media():
    result = audit_record(
        _record(),
        opener=lambda *_args, **_kwargs: _Response(
            b'<a href="https://creativecommons.org/licenses/by/2.0/">Some rights reserved</a>'
        ),
    )

    assert result["result"] == "page_shows_cc_by_2"
    assert result["http_status"] == 200
    assert result["page_cc_license_ids"] == ["by/2.0"]


def test_audit_record_marks_missing_or_different_rights_unverified():
    result = audit_record(
        _record(),
        opener=lambda *_args, **_kwargs: _Response(
            b'<a href="https://creativecommons.org/licenses/by-nc/4.0/">license</a>'
        ),
    )
    assert result["result"] == "page_shows_different_cc_license"

    def not_found(*_args, **_kwargs):
        raise HTTPError(_record()["OriginalLandingURL"], 404, "gone", {}, None)

    result = audit_record(_record(), opener=not_found)
    assert result["result"] == "unavailable_landing_page"
    assert result["http_status"] == 404


def test_audit_sample_requires_an_unreviewed_sample(tmp_path, monkeypatch):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"records": [], "media_downloaded": False}), encoding="utf-8")
    try:
        audit_sample(path, delay_seconds=0)
    except ValueError as exc:
        assert "records" in str(exc)
    else:
        raise AssertionError("expected empty sample to fail")
