"""Build two anonymized, TRAIN-only NLVR label-review pages and a separate key."""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import html
import json
import random
import secrets
import tempfile
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse import audit_nlvr_train_quality as quality_audit

PINNED_REVISION = "18924841aa96d519cfb8584f0945350f07a6d860"
SPLIT_SEED = 17
SAMPLE_SEED = 20261205
SAMPLE_COMPONENTS = 48
RAW_BASE = f"https://raw.githubusercontent.com/lil-lab/nlvr/{PINNED_REVISION}/nlvr/train/"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_blob_oid(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("TRAIN JSONL must contain JSON objects")
    return rows


def _verify_audit(
    train_json: Path, train_tree: Path, receipt_path: Path
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    recomputed = quality_audit.audit(train_json, train_tree, seed=SPLIT_SEED)
    if receipt.get("source", {}).get("revision") != PINNED_REVISION:
        raise ValueError("audit receipt does not identify the pinned source revision")
    if (
        receipt.get("source", {}).get("train_json_sha256")
        != recomputed["source"]["train_json_sha256"]
    ):
        raise ValueError("audit receipt and TRAIN JSONL do not match")
    if (
        receipt.get("splits", {}).get("sample_assignment_sha256")
        != recomputed["splits"]["sample_assignment_sha256"]
    ):
        raise ValueError("audit receipt does not use the frozen split assignment")
    if (
        receipt.get("splits", {}).get("sample_component_assignment")
        != recomputed["splits"]["sample_component_assignment"]
    ):
        raise ValueError("audit receipt lacks or changes the frozen component assignment")
    if any(recomputed["splits"]["cross_split_overlap"].values()):
        raise ValueError("frozen TRAIN/dev split has cross-split overlap")
    tree_data = json.loads(train_tree.read_text(encoding="utf-8"))
    tree = {
        entry["path"]: entry
        for entry in tree_data["tree"]
        if entry.get("type") == "blob"
    }
    return _load_rows(train_json), tree, recomputed


def _select_rows(
    rows: list[dict[str, Any]], audit: dict[str, Any]
) -> list[dict[str, Any]]:
    split_by_id = audit["splits"]["sample_assignment"]
    component_by_id = audit["splits"]["sample_component_assignment"]
    row_by_id = {str(row["identifier"]): row for row in rows}
    if len(row_by_id) != len(rows):
        raise ValueError("duplicate sample identifiers in TRAIN")
    rows_by_component: dict[str, list[str]] = defaultdict(list)
    for sample_id in sorted(row_by_id):
        if split_by_id.get(sample_id) == "train":
            rows_by_component[component_by_id[sample_id]].append(sample_id)
    component_ids = sorted(rows_by_component)
    if len(component_ids) < SAMPLE_COMPONENTS:
        raise ValueError("not enough train components for the frozen review sample")

    rng = random.Random(SAMPLE_SEED)
    chosen_components = rng.sample(component_ids, SAMPLE_COMPONENTS)
    selected = [
        row_by_id[rng.choice(rows_by_component[component_id])]
        for component_id in chosen_components
    ]
    if len({component_by_id[str(row["identifier"])] for row in selected}) != SAMPLE_COMPONENTS:
        raise ValueError("sample contains repeated source components")
    return selected


def _opaque_id(secret: bytes, reviewer: str, sample_id: str) -> str:
    digest = hmac.new(secret, f"{reviewer}:{sample_id}".encode(), hashlib.sha256).hexdigest()
    return f"case-{digest[:16]}"


def _page(records: list[dict[str, str]], reviewer: str, page_nonce: str) -> bytes:
    cards = []
    for record in records:
        cards.append(
            "<article class='card' data-id='" + html.escape(record["review_id"], quote=True) + "'>"
            "<div class='id'>" + html.escape(record["review_id"]) + "</div>"
            "<img alt='Synthetic scene for this statement' src='data:image/png;base64,"
            + record["image_base64"]
            + "'><p>"
            + html.escape(record["sentence"])
            + "</p><label>Judgment <select class='judgment'><option value=''>Choose…</option>"
            "<option value='true'>True</option><option value='false'>False</option>"
            "<option value='ambiguous'>Ambiguous</option></select></label> "
            "<label>Confidence <select class='confidence'><option value=''>Choose…</option>"
            "<option value='high'>High</option><option value='medium'>Medium</option>"
            "<option value='low'>Low</option></select></label> "
            "<label>Note <input class='note' maxlength='300'></label></article>"
        )
    document = "\n".join(
        [
            "<!doctype html>",
            '<html lang="en"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width">',
            f"<title>NLVR independent label review — {reviewer}</title>",
            "<style>",
            "body{font:16px system-ui,sans-serif;max-width:960px;margin:2rem auto;"
            "padding:0 1rem;color:#202124}",
            ".notice{background:#fff4d6;padding:1rem;border-radius:8px}",
            ".card{border:1px solid #bbb;border-radius:8px;padding:1rem;margin:1rem 0}",
            ".id{font-size:12px;color:#666}",
            "img{display:block;max-width:100%;height:auto;margin:1rem auto}",
            "input{min-width:180px}button{padding:.6rem 1rem;margin:1rem 0}",
            "</style>",
            "<h1>Independent NLVR label review</h1>",
            '<div class="notice">',
            "<p>Judge only whether the displayed statement is true of the displayed scene. "
            "Use “Ambiguous” if the statement or scene does not support a reliable truth "
            "judgment. Do not search for dataset IDs or compare with another reviewer's "
            "answers. The source label and original presentation position are intentionally "
            "hidden.</p>",
            "<p>Review all items independently. This page saves answers in this browser only. "
            "Export your CSV and return it to the study coordinator; do not edit the item IDs.</p>",
            "</div>",
            f'<p>Reviewer form: {reviewer}. {len(cards)} items. Completed locally: '
            '<span id="progress">0</span>.</p>',
            '<button type="button" id="export">Export CSV</button>',
            f"<main>{''.join(cards)}</main>",
            "<script>",
            f'const storageKey="nlvr-review-{page_nonce}";',
            'const load=()=>{try{return JSON.parse(localStorage.getItem(storageKey)||"{}")} '
            "catch{return {}}};",
            "function save(){",
            'const a={}; document.querySelectorAll(".card").forEach(c=>{',
            'a[c.dataset.id]={judgment:c.querySelector(".judgment").value,',
            'confidence:c.querySelector(".confidence").value,',
            'note:c.querySelector(".note").value};});',
            "localStorage.setItem(storageKey,JSON.stringify(a));",
            'document.getElementById("progress").textContent=',
            'Object.values(a).filter(x=>x.judgment).length;}',
            "const prior=load();",
            'document.querySelectorAll(".card").forEach(c=>{const x=prior[c.dataset.id]||{};',
            'c.querySelector(".judgment").value=x.judgment||"";',
            'c.querySelector(".confidence").value=x.confidence||"";',
            'c.querySelector(".note").value=x.note||"";',
            'c.querySelectorAll("select,input").forEach(v=>v.addEventListener("change",save));});',
            "save();",
            'document.getElementById("export").addEventListener("click",()=>{save();',
            'const a=load(); const q=s=>\'"\'+String(s??"").replaceAll(\'"\',\'""\')+\'"\';',
            'const lines=[["review_id","judgment","confidence","note"].map(q).join(",")];',
            'for(const c of document.querySelectorAll(".card")){const x=a[c.dataset.id];',
            'lines.push([c.dataset.id,x.judgment,x.confidence,x.note].map(q).join(","));}',
            'const b=new Blob([lines.join("\\r\\n")+"\\r\\n"],{type:"text/csv"});',
            'const u=URL.createObjectURL(b); const d=document.createElement("a");',
            'd.href=u; d.download="nlvr-' + reviewer + '-responses.csv"; d.click();',
            "URL.revokeObjectURL(u);});",
            "</script></html>",
        ]
    )
    return document.encode("utf-8")


def build_package(
    train_json: Path,
    train_tree: Path,
    audit_receipt: Path,
    reviewer_dir: Path,
    restricted_key_path: Path,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    if reviewer_dir.exists() or restricted_key_path.exists():
        raise FileExistsError("review package and key must be new paths")
    if not reviewer_dir.parent.is_dir() or not restricted_key_path.parent.is_dir():
        raise FileNotFoundError("output parent directories must already exist")
    if reviewer_dir.parent.resolve() != restricted_key_path.parent.resolve():
        raise ValueError("review package and restricted key must share an output parent")
    if reviewer_dir.resolve() == restricted_key_path.resolve():
        raise ValueError("review package and restricted key paths must differ")

    rows, tree, audit = _verify_audit(train_json, train_tree, audit_receipt)
    selected = _select_rows(rows, audit)
    key_secret = secrets.token_bytes(32)
    reviewer_records: dict[str, list[dict[str, str]]] = {"A": [], "B": []}
    key_rows = []

    for row in selected:
        sample_id = str(row["identifier"])
        directory = str(row.get("directory", ""))
        if not directory.isdigit():
            raise ValueError(f"invalid TRAIN image directory for {sample_id}")
        relative_path = f"images/{directory}/train-{sample_id}-0.png"
        image_entry = tree.get(relative_path)
        if not image_entry:
            raise ValueError(f"pinned image tree is missing {relative_path}")
        request = urllib.request.Request(
            RAW_BASE + relative_path,
            headers={"User-Agent": "tiny-omni-decision-blind-label-review"},
        )
        with opener(request, timeout=30) as response:
            image_data = response.read()
        if len(image_data) != image_entry.get("size"):
            raise ValueError(f"image size mismatch for {sample_id}")
        image_oid = _git_blob_oid(image_data)
        if image_oid != image_entry.get("sha"):
            raise ValueError(f"pinned Git blob mismatch for {sample_id}")
        image_base64 = base64.b64encode(image_data).decode("ascii")
        sentence = row.get("sentence")
        if not isinstance(sentence, str) or not sentence:
            raise ValueError(f"missing sentence for {sample_id}")
        row_key: dict[str, Any] = {
            "source_sample_id": sample_id,
            "source_parent_id": sample_id.split("-", maxsplit=1)[0],
            "source_component_id": audit["splits"]["sample_component_assignment"][sample_id],
            "original_position": int(sample_id.split("-")[1]),
            "publisher_final_label": str(row["label"]).casefold(),
            "sentence": sentence,
            "image_relative_path": relative_path,
            "image_git_blob_oid": image_oid,
            "image_sha256": _sha256(image_data),
            "image_bytes": len(image_data),
            "reviewer_ids": {},
        }
        for reviewer in ("A", "B"):
            review_id = _opaque_id(key_secret, reviewer, sample_id)
            reviewer_records[reviewer].append(
                {"review_id": review_id, "sentence": sentence, "image_base64": image_base64}
            )
            row_key["reviewer_ids"][reviewer] = review_id
        key_rows.append(row_key)

    for reviewer, seed_offset in (("A", 19), ("B", 73)):
        random.Random(SAMPLE_SEED + seed_offset).shuffle(reviewer_records[reviewer])
    page_bytes = {
        reviewer: _page(
            reviewer_records[reviewer], reviewer, secrets.token_hex(12)
        )
        for reviewer in ("A", "B")
    }
    package_receipt = {
        "format": "nlvr_blind_label_review_package_v1",
        "source_revision": PINNED_REVISION,
        "train_json_sha256": audit["source"]["train_json_sha256"],
        "train_tree_response_sha256": audit["source"]["train_tree_response_sha256"],
        "split_assignment_sha256": audit["splits"]["sample_assignment_sha256"],
        "sample_seed": SAMPLE_SEED,
        "selection": (
            "48 train components sampled uniformly without replacement; one row "
            "sampled uniformly within each selected component"
        ),
        "sampled_components": SAMPLE_COMPONENTS,
        "items": SAMPLE_COMPONENTS,
        "reviewers_have_independent_item_order": True,
        "reviewer_files_sha256": {key: _sha256(value) for key, value in page_bytes.items()},
        "media_total_bytes": sum(row["image_bytes"] for row in key_rows),
        "media_access_scope": "one k=0 PNG for each sampled row from pinned publisher TRAIN only",
        "official_dev_test_or_sealed_audit_accessed": False,
        "model_or_gpu_used": False,
    }
    key_payload = {
        "format": "nlvr_blind_label_review_restricted_key_v1",
        "source_revision": PINNED_REVISION,
        "sample_seed": SAMPLE_SEED,
        "alias_secret_hex": key_secret.hex(),
        "sample_order_sha256": _sha256(
            ("\n".join(str(row["identifier"]) for row in selected) + "\n").encode()
        ),
        "rows": key_rows,
    }
    key_bytes = (json.dumps(key_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    package_receipt["restricted_key_sha256"] = _sha256(key_bytes)

    with tempfile.TemporaryDirectory(
        prefix="nlvr-review-", dir=reviewer_dir.parent
    ) as staging_name:
        staging = Path(staging_name)
        staged_package = staging / "reviewers"
        staged_package.mkdir()
        for reviewer, page in page_bytes.items():
            (staged_package / f"reviewer-{reviewer}.html").write_bytes(page)
        (staged_package / "reviewer-package-receipt.json").write_text(
            json.dumps(package_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staged_key = staging / "restricted-key.json"
        staged_key.write_bytes(key_bytes)
        key_stage = restricted_key_path.with_name(restricted_key_path.name + ".staging")
        if key_stage.exists():
            raise FileExistsError(f"refusing existing staging key: {key_stage}")
        key_stage.write_bytes(staged_key.read_bytes())
        try:
            key_stage.rename(restricted_key_path)
            staged_package.rename(reviewer_dir)
        except Exception:
            restricted_key_path.unlink(missing_ok=True)
            key_stage.unlink(missing_ok=True)
            raise
    return package_receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--train-tree", type=Path, required=True)
    parser.add_argument("--audit-receipt", type=Path, required=True)
    parser.add_argument("--reviewer-dir", type=Path, required=True)
    parser.add_argument("--restricted-key", type=Path, required=True)
    args = parser.parse_args()
    result = build_package(
        args.train_json,
        args.train_tree,
        args.audit_receipt,
        args.reviewer_dir,
        args.restricted_key,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
