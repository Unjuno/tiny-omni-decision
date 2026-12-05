"""Render an offline, staged human review page for a blinded iNaturalist packet.

The page deliberately reveals all image guesses before audio, then pairs the
two modalities only for the final correspondence judgment. It reads only the
sanitized public packet and never accesses the restricted label key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

if __package__:
    from .validate_inat_blind_pair_review_package import validate_package
else:
    from validate_inat_blind_pair_review_package import validate_package

ANIMALS = (
    "Bird",
    "Mammal",
    "Insect",
    "Amphibian",
    "Reptile",
    "Snail or slug",
    "Crustacean",
    "Other / unclear",
)
PAIR_CHOICES = ("yes", "no", "uncertain")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _script_json(value: Any) -> str:
    """Serialize data safely inside an HTML script element."""
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _review_html(*, reviewer: int, manifest_hash: str, pairs: list[dict[str, str]]) -> str:
    data = _script_json(pairs)
    labels = _script_json(ANIMALS)
    pair_choices = _script_json(PAIR_CHOICES)
    return f'''<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="referrer" content="no-referrer">
  <meta name="robots" content="noindex,nofollow">
  <title>盲検ペア確認 Reviewer {reviewer}</title>
  <style>
    :root {{ color-scheme: light; font: 16px/1.55 system-ui, sans-serif; }}
    body {{ max-width: 900px; margin: 0 auto; padding: 1.25rem; color: #17202a; }}
    header, article {{ border: 1px solid #ccd4dc; border-radius: .7rem;
      padding: 1rem; margin: 1rem 0; }}
    img {{ display: block; max-width: 100%; max-height: 28rem;
      margin: .75rem auto; object-fit: contain; }}
    audio {{ display: block; width: 100%; margin: .75rem 0; }}
    label {{ display: inline-grid; gap: .25rem; margin: .4rem .8rem .4rem 0; }}
    select, input, textarea, button {{ font: inherit; padding: .4rem; }}
    textarea {{ display: block; width: min(100%, 45rem); min-height: 3rem; }}
    button {{ cursor: pointer; margin: .5rem .5rem .5rem 0; }}
    .muted {{ color: #536273; }}
    .error {{ color: #9b1c1c; font-weight: 700; }}
    [hidden] {{ display: none !important; }}
  </style>
</head>
<body>
<header>
  <h1>画像・音声の盲検確認</h1>
  <p>Reviewer {reviewer}。このページはローカルで動き、外部送信を行いません。</p>
  <p>順序を守ってください。最初に画像だけを見て推測し、その回答を確定してから
  音声だけを聞きます。最後に両方を確認してペアの自然さを評価します。期待ラベルや
  元データの識別情報は表示されません。</p>
  <p class="muted">全 {len(pairs)} 組。途中経過はこのブラウザーのローカル保存領域にのみ
  保存されます。終了時にCSVをダウンロードし、ラベル確認者本人が安全な場所へ保管してください。</p>
  <div id="stage-title"></div>
  <div id="progress" aria-live="polite"></div>
  <div id="save-warning" class="muted" hidden>ブラウザー内の自動保存が使えません。
    ページを閉じず、最後にCSVをダウンロードしてください。</div>
  <div id="error" class="error" role="alert"></div>
  <button id="next" type="button">画像の回答を確定して音声へ進む</button>
  <button id="export" type="button" hidden>回答CSVをダウンロード</button>
  <button id="reset" type="button">最初からやり直す</button>
</header>
<main id="items"></main>
<script>
"use strict";
const pairs = {data};
const labels = {labels};
const pairChoices = {pair_choices};
const reviewer = {reviewer};
const storageKey = "inat-blind-review-{reviewer}-{manifest_hash}";
function freshState() {{
  return {{stage: 1, answers: Object.fromEntries(pairs.map(p => [p.blind_id, {{}}]))}};
}}
let state;
try {{ state = JSON.parse(localStorage.getItem(storageKey) || "null") || freshState(); }}
catch (_) {{ state = freshState(); }}
if (
  ![1, 2, 3].includes(state.stage) ||
  !state.answers ||
  pairs.some(p => !state.answers[p.blind_id])
) state = freshState();
const root = document.getElementById("items");
const next = document.getElementById("next");
const exportButton = document.getElementById("export");
const error = document.getElementById("error");

function save() {{
  try {{ localStorage.setItem(storageKey, JSON.stringify(state)); }}
  catch (_) {{ document.getElementById("save-warning").hidden = false; }}
}}
function addSelect(parent, name, values, selected, required = true) {{
  const label = document.createElement("label");
  label.textContent = name;
  const select = document.createElement("select");
  select.dataset.field = name;
  const blank = document.createElement("option");
  blank.value = ""; blank.textContent = "選択してください"; select.append(blank);
  for (const value of values) {{
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.append(option);
  }}
  select.value = selected || ""; select.required = required;
  select.addEventListener("change", () => {{
    const card = parent.closest("article");
    state.answers[card.dataset.id][name] = select.value; save();
    if (state.stage === 1 || state.stage === 2) render();
  }});
  label.append(select); parent.append(label);
  return select;
}}
function media(parent, tag, path, alt) {{
  const element = document.createElement(tag);
  element.src = path;
  if (tag === "img") element.alt = alt;
  else {{ element.controls = true; element.preload = "none"; }}
  parent.append(element);
  return element;
}}
function card(id) {{
  const article = document.createElement("article"); article.dataset.id = id;
  const heading = document.createElement("h2"); heading.textContent = id; article.append(heading);
  return article;
}}
function render() {{
  root.replaceChildren(); error.textContent = "";
  const stageTitle = document.getElementById("stage-title");
  document.getElementById("progress").textContent = `ステップ ${{state.stage}} / 3`;
  next.hidden = state.stage === 3; exportButton.hidden = state.stage !== 3;
  if (state.stage === 1) {{
    stageTitle.textContent = "ステップ1：画像だけで推測";
    next.textContent = "画像の回答を確定して音声へ進む";
    for (const pair of pairs) {{
      const a = state.answers[pair.blind_id] || {{}}; const article = card(pair.blind_id);
      media(article, "img", pair.photo_path, `${{pair.blind_id}} の画像`);
      addSelect(article, "image_guess", labels, a.image_guess); root.append(article);
    }}
  }} else if (state.stage === 2) {{
    stageTitle.textContent = "ステップ2：音声だけで推測";
    next.textContent = "音声の回答を確定してペア確認へ進む";
    for (const pair of pairs) {{
      const a = state.answers[pair.blind_id] || {{}}; const article = card(pair.blind_id);
      media(article, "audio", pair.audio_path, "");
      addSelect(article, "audio_guess", labels, a.audio_guess); root.append(article);
    }}
  }} else {{
    stageTitle.textContent = "ステップ3：両方を確認して対応を評価";
    next.hidden = true;
    for (const pair of pairs) {{
      const a = state.answers[pair.blind_id] || {{}}; const article = card(pair.blind_id);
      media(article, "img", pair.photo_path, `${{pair.blind_id}} の画像`);
      media(article, "audio", pair.audio_path, "");
      addSelect(article, "pair_plausible", pairChoices, a.pair_plausible);
      addSelect(article, "confidence_1_to_5", ["1", "2", "3", "4", "5"], a.confidence_1_to_5);
      const label = document.createElement("label"); label.textContent = "理由・気づいた点（任意）";
      const note = document.createElement("textarea");
      note.dataset.field = "notes";
      note.value = a.notes || "";
      note.addEventListener("input", () => {{
        state.answers[pair.blind_id].notes = note.value;
        save();
      }});
      label.append(note); article.append(label); root.append(article);
    }}
  }}
}}
next.addEventListener("click", () => {{
  const field = state.stage === 1 ? "image_guess" : "audio_guess";
  const missing = pairs.filter(p => !(state.answers[p.blind_id] || {{}})[field]);
  if (missing.length) {{
    error.textContent = `${{missing.length}} 組の ${{field}} が未回答です。`;
    return;
  }}
  state.stage += 1; save(); render(); window.scrollTo(0, 0);
}});
exportButton.addEventListener("click", () => {{
  const required = ["image_guess", "audio_guess", "pair_plausible", "confidence_1_to_5"];
  const missing = pairs.filter(p => required.some(k => !(state.answers[p.blind_id] || {{}})[k]));
  if (missing.length) {{
    error.textContent = `${{missing.length}} 組に未回答があります。`;
    return;
  }}
  const quote = value => `"${{String(value ?? "").replaceAll('"', '""')}}"`;
  const fields = [
    "blind_id", "image_guess", "audio_guess", "pair_plausible",
    "confidence_1_to_5", "notes"
  ];
  const rows = [fields, ...pairs.map(p => [
    p.blind_id,
    ...fields.slice(1).map(k => state.answers[p.blind_id][k] || "")
  ])];
  const csv = "\\ufeff" + rows.map(row => row.map(quote).join(",")).join("\\r\\n");
  const url = URL.createObjectURL(new Blob([csv], {{type: "text/csv;charset=utf-8"}}));
  const link = document.createElement("a");
  link.href = url;
  link.download = `reviewer-${{reviewer}}-completed.csv`;
  link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}});
document.getElementById("reset").addEventListener("click", () => {{
  if (!confirm("このレビューページの回答をすべて消して最初からやり直しますか？")) return;
  try {{ localStorage.removeItem(storageKey); }}
  catch (_) {{ document.getElementById("save-warning").hidden = false; }}
  state = freshState(); render(); window.scrollTo(0, 0);
}});
render();
</script>
</body>
</html>
'''


def render_review_pages(package_dir: Path) -> dict[str, Any]:
    package_dir = package_dir.resolve()
    report = validate_package(package_dir, decode_media=False)
    manifest_path = package_dir / "media-manifest.json"
    manifest_hash = _sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    grouped: dict[str, dict[str, str]] = {}
    for row in manifest["rows"]:
        pair = grouped.setdefault(row["blind_id"], {"blind_id": row["blind_id"]})
        key = "photo_path" if row["kind"] == "photo" else "audio_path"
        pair[key] = row["relative_path"].replace("\\", "/")
    pairs = [grouped[key] for key in sorted(grouped)]
    if any(set(pair) != {"blind_id", "photo_path", "audio_path"} for pair in pairs):
        raise ValueError("each blind ID must have exactly one photo and one audio asset")

    paths = [package_dir / f"reviewer-{reviewer}.html" for reviewer in (1, 2)]
    existing = [path.name for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing review pages: {existing}")
    for reviewer, path in enumerate(paths, start=1):
        path.write_text(
            _review_html(reviewer=reviewer, manifest_hash=manifest_hash, pairs=pairs),
            encoding="utf-8",
            newline="\n",
        )
    return {
        "status": "PASS",
        "blind_pairs": report["blind_pairs"],
        "reviewer_pages": [path.name for path in paths],
        "public_manifest_sha256": manifest_hash,
        "external_requests": 0,
        "restricted_key_accessed": False,
        "labels_or_source_ids_included": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(render_review_pages(args.package_dir), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
