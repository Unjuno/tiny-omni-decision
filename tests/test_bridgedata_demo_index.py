from __future__ import annotations

import mmap
import struct
import zipfile

from scripts.audit_bridgedata_demo_index import _member_fields, _zip64_values, audit_index


def test_zip64_extra_values_follow_only_sentinel_fields() -> None:
    values = struct.pack("<QQQI", 123, 45, 9876543210, 0)
    extra = struct.pack("<HH", 0x0001, len(values)) + values

    assert _zip64_values(extra, True, True, True, True) == (
        123,
        45,
        9876543210,
        0,
    )
    assert _zip64_values(extra, False, True, True, False) == (
        None,
        123,
        45,
        None,
    )


def test_archive_audit_counts_episodes_and_session_groups(tmp_path) -> None:
    archive_path = tmp_path / "bridge.zip"
    root = "raw/bridge_data_v1/berkeley/robot/put_object/00/2023-01-01_12-00-00"
    episode_1 = f"{root}/raw/traj_group0/traj1"
    episode_2 = f"{root}/raw/traj_group0/traj2"
    other_session = "raw/bridge_data_v1/berkeley/robot/put_object/01/2023-01-02_12-00-00"
    episode_3 = f"{other_session}/raw/traj_group0/traj1"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for episode in (episode_1, episode_2, episode_3):
            archive.writestr(f"{episode}/obs_dict.pkl", b"obs")
            archive.writestr(f"{episode}/policy_out.pkl", b"act")
            archive.writestr(f"{episode}/lang.txt", b"move object")
            archive.writestr(f"{episode}/images0/im_0.jpg", b"frame0")
            archive.writestr(f"{episode}/images0/im_10.jpg", b"frame10")
            archive.writestr(f"{episode}/images0/im_2.jpg", b"frame2")

    with zipfile.ZipFile(archive_path) as archive:
        start = archive.start_dir
    archive_bytes = archive_path.read_bytes()
    end = archive_bytes.find(b"PK\x05\x06", start)
    central_path = tmp_path / "central-directory.bin"
    central_path.write_bytes(archive_bytes[start:end])

    report = audit_index(central_path, expected_entries=18)

    assert report["central_directory_entries"] == 18
    assert report["episodes_with_indexed_payloads"] == 3
    assert report["unique_collection_sessions"] == 2
    assert report["required_member_presence"] == {
        "lang.txt": 3,
        "obs_dict.pkl": 3,
        "policy_out.pkl": 3,
    }
    assert sorted(row["frame_count"] for row in report["episodes"]) == [3, 3, 3]
    assert report["session_group_episode_counts"] == {"min": 1, "median": 1.5, "max": 2}


def test_member_parser_rejects_truncated_header(tmp_path) -> None:
    data_path = tmp_path / "short.bin"
    data_path.write_bytes(b"PK\x01\x02")
    with (
        data_path.open("rb") as source,
        mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        try:
            _member_fields(data, 0)
        except ValueError as error:
            assert "truncated" in str(error)
        else:
            raise AssertionError("truncated central-directory header was accepted")
