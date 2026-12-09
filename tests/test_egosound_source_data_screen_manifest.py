import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_egosound_is_not_admitted_without_target_split_and_rights_gates():
    path = ROOT / "manifests/pretrained_reuse/egosound-source-data-screen-20261209.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["status"] == "REVIEW_NOT_ADMITTED"
    source = manifest["source"]
    assert source["hub_revision"] == "06a8a9e493376a5ea0c0eb99da179f248fdb78bd"
    assert source["official_repository_revision"] == "c2a928c3eaee42470b27badf96127505ed7bbb48"
    assert source["hub_split_names"] == ["train"]
    assert source["reported_total_qa"] == 7315
    assert source["reported_total_clips"] == 900
    assert source["task_format"] == "open-ended audio/video question answering"

    gates = manifest["gates"]
    assert gates["upstream_media_license_scope"] == "unresolved"
    assert gates["video_or_source_grouped_split"] == "not established"
    assert gates["supplied_option_probability_target"] == "not provided"
    assert gates["both_audio_and_video_necessity"] == "not established"

    access = manifest["access"]
    assert access["dataset_rows_accessed"] is False
    assert access["media_accessed"] is False
    assert access["sealed_evaluation_accessed"] is False
    assert access["model_or_gpu_used"] is False
