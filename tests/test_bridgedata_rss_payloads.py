from __future__ import annotations

from scripts.audit_bridgedata_rss_payloads import select_rss_samples


def _episode(env: str, session: str, instruction: str, number: int) -> dict:
    prefix = f"raw/rss/{env}/pick/00/{session}/traj{number}"
    return {
        "episode": prefix,
        "session": f"raw/rss/{env}/pick/00/{session}",
        "frame_count": 3,
        "members": {
            "lang.txt": {"name": prefix + "/lang.txt"},
            "obs_dict.pkl": {"name": prefix + "/obs_dict.pkl"},
            "policy_out.pkl": {"name": prefix + "/policy_out.pkl"},
        },
    }


def test_rss_selection_is_seeded_and_keeps_sessions_and_text_unique() -> None:
    episodes = [_episode("env-a", f"session-{i}", f"text-{i}", i) for i in range(8)]
    episodes += [_episode("env-b", f"session-{i}", f"text-{i + 10}", i) for i in range(8)]
    hashes = {
        member["name"]: {"normalized_sha256": f"hash-{index}"}
        for index, episode in enumerate(episodes)
        for member in [episode["members"]["lang.txt"]]
    }
    index = {"episodes": episodes}

    first = select_rss_samples(index, hashes, seed=17, per_environment=4)
    second = select_rss_samples(index, hashes, seed=17, per_environment=4)

    assert [row["episode"] for row in first] == [row["episode"] for row in second]
    assert len({row["session"] for row in first}) == 8
    assert len({row["instruction_hash"] for row in first}) == 8
    assert {row["environment"] for row in first} == {"env-a", "env-b"}


def test_rss_selection_rejects_insufficient_unique_records() -> None:
    episode = _episode("env-a", "same-session", "same-text", 0)
    hashes = {episode["members"]["lang.txt"]["name"]: {"normalized_sha256": "same"}}
    try:
        select_rss_samples({"episodes": [episode]}, hashes, per_environment=2)
    except ValueError as error:
        assert "not enough unique" in str(error)
    else:
        raise AssertionError("selection should fail closed when records are insufficient")
