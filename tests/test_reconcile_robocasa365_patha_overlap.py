import io
import json
import tarfile

from scripts.pretrained_reuse.reconcile_robocasa365_patha_overlap import (
    _archive_media_hashes,
    reconcile,
)


def _write_archive(path, *, group, payload):
    with tarfile.open(path, "w:") as archive:
        for name, content in (
            ("lerobot/data/episode_0.parquet", b"placeholder"),
            (
                "lerobot/extras/episode_0/ep_meta.json",
                json.dumps(
                    {
                        "layout_id": int(group.split(":")[0]),
                        "style_id": int(group.split(":")[1]),
                    }
                ).encode(),
            ),
            ("lerobot/videos/observation.images.robot0_agentview_left/episode_0.mp4", payload),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))


def test_archive_media_hashes_only_frozen_groups(tmp_path):
    path = tmp_path / "source.tar"
    _write_archive(path, group="3:7", payload=b"media-a")

    selected = _archive_media_hashes(path, {"3:7"})
    excluded = _archive_media_hashes(path, {"9:9"})

    assert selected["episodes"] == {"0"}
    assert len(selected["media_sha256"]) == 1
    assert excluded["episodes"] == set()
    assert excluded["media_sha256"] == set()


def test_reconcile_reports_cross_source_media_overlap(tmp_path):
    prior = tmp_path / "prior.tar"
    candidate = tmp_path / "candidate.tar"
    _write_archive(prior, group="1:1", payload=b"same-media")
    _write_archive(candidate, group="2:2", payload=b"same-media")

    result = reconcile(
        prior_archives={"old": prior},
        candidate_archives={"new": candidate},
        prior_groups={"1:1"},
        candidate_groups={"2:2"},
    )

    assert result["all_prior_candidate_media_disjoint"] is False
    assert result["prior_to_candidate_media_overlap"]["new vs old"]
