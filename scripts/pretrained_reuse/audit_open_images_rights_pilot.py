"""Check visible license links on a frozen, metadata-only Flickr sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_CC_LICENSE_RE = re.compile(
    r"https?://creativecommons[.]org/licenses/([a-z0-9-]+/[0-9.]+)", re.IGNORECASE
)
_EXPECTED_LICENSE = "by/2.0"


def audit_record(record: dict[str, Any], opener=urlopen) -> dict[str, Any]:
    url = record["OriginalLandingURL"]
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; rights-audit/1.0)"})
    try:
        with opener(request, timeout=20) as response:
            status = response.status
            final_url = response.url
            # Read only the HTML page; no image/media URLs are requested.
            html = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        status = exc.code
        final_url = exc.geturl()
        html = ""
    except (TimeoutError, URLError, OSError) as exc:
        return {
            "ImageID": record["ImageID"],
            "OriginalLandingURL": url,
            "metadata_license": record["License"],
            "http_status": None,
            "final_url": None,
            "page_cc_license_ids": [],
            "result": "unverified_fetch_error",
            "error_type": type(exc).__name__,
        }

    page_licenses = sorted(set(_CC_LICENSE_RE.findall(html)))
    page_licenses = [license_id.lower() for license_id in page_licenses]
    if status != 200:
        result = "unavailable_landing_page"
    elif _EXPECTED_LICENSE in page_licenses:
        result = "page_shows_cc_by_2"
    elif page_licenses:
        result = "page_shows_different_cc_license"
    else:
        result = "no_machine_readable_cc_license_found"
    return {
        "ImageID": record["ImageID"],
        "OriginalLandingURL": url,
        "metadata_license": record["License"],
        "http_status": status,
        "final_url": final_url,
        "page_cc_license_ids": page_licenses,
        "result": result,
    }


def audit_sample(sample_path: Path, delay_seconds: float = 1.0) -> dict[str, Any]:
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    if sample.get("media_downloaded") is not False:
        raise ValueError("sample must explicitly attest that media was not downloaded")
    records = sample.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("sample has no records")
    results = []
    for index, record in enumerate(records):
        if index:
            time.sleep(delay_seconds)
        if record.get("rights_review_status") != "UNREVIEWED":
            raise ValueError("rights pilot requires frozen, unreviewed sample rows")
        results.append(audit_record(record))
    summary: dict[str, int] = {}
    for result in results:
        summary[result["result"]] = summary.get(result["result"], 0) + 1
    return {
        "schema_version": 1,
        "sample_input": {
            "path": str(sample_path),
            "sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
            "seed": sample["seed"],
            "sample_size": sample["sample_size"],
        },
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "results": results,
        "summary": summary,
        "media_downloaded": False,
        "interpretation_limit": (
            "A visible Flickr page license is only a metadata check, not a legal opinion, "
            "proof of uploader ownership, privacy/publicity clearance, or "
            "model-training permission."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delay-seconds", type=float, default=1.0)
    args = parser.parse_args()
    result = audit_sample(args.sample, args.delay_seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
