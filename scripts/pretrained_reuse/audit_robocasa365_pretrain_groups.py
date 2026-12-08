"""Audit PRETRAIN-only RoboCasa episode groups without reading media or labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ID = "nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos"
REVISION = "522e4ffa3bb9d9729f79b241c65fc9e589f2659c"
USER_AGENT = "tiny-omni-decision-pretrain-group-audit/1"
KNOWN_USED_TASKS = frozenset(
    {
        "AddIceCubes",
        "ChooseRipeFruit",
        "CloseBlenderLid",
        "GetToastedBread",
        "LoadDishwasher",
        "MultistepSteaming",
        "NavigateKitchen",
        "OpenDrawer",
        "PickPlaceCounterToStove",
        "PickPlaceDrawerToCounter",
        "PickPlaceSinkToCounter",
        "PickPlaceToasterToCounter",
        "PortionOnSize",
        "PrepareCoffee",
        "SizeSorting",
        "SteamInMicrowave",
        "StirVegetables",
        "ToastBagel",
    }
)
KNOWN_EXPOSED_GROUPS = frozenset({"24:15"})


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def select_tasks(
    inventories: dict[str, list[dict[str, Any]]],
    *,
    seed: int = 17,
    count: int = 20,
    offset: int = 0,
    excluded: frozenset[str] = KNOWN_USED_TASKS,
) -> list[dict[str, str]]:
    """Select tasks by a fixed hash order without inspecting episode labels."""
    if count < 1:
        raise ValueError("task count must be positive")
    if offset < 0:
        raise ValueError("task offset must be non-negative")
    ranked: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for partition in ("composite", "atomic"):
        rows = inventories.get(partition)
        if not isinstance(rows, list):
            raise ValueError(f"missing PRETRAIN {partition} inventory")
        expected_prefix = f"pretrain/{partition}/"
        for row in rows:
            if row.get("type") != "directory":
                raise ValueError("task inventory contains a non-directory entry")
            path = row.get("path", "")
            if not path.startswith(expected_prefix) or "/" in path[len(expected_prefix) :]:
                raise ValueError("inventory path is outside the expected PRETRAIN task root")
            task = path[len(expected_prefix) :]
            if not task or (partition, task) in seen:
                raise ValueError("empty or duplicate PRETRAIN task path")
            seen.add((partition, task))
            if task in excluded:
                continue
            rank = hashlib.sha256(f"{seed}:{partition}:{task}".encode()).hexdigest()
            ranked.append((rank, partition, task, str(row.get("oid", ""))))
    ranked.sort()
    if len(ranked) < offset + count:
        raise ValueError(
            f"only {len(ranked)} unexcluded PRETRAIN tasks are available "
            f"for offset {offset} and count {count}"
        )
    return [
        {"partition": partition, "task": task, "tree_oid": oid, "selection_hash": rank}
        for rank, partition, task, oid in ranked[offset : offset + count]
    ]


def parse_group_metadata(raw: bytes, *, source_path: str) -> dict[str, Any]:
    """Use only layout/style identity fields from a PRETRAIN ep_meta JSON."""
    if not source_path.startswith("pretrain/") or not source_path.endswith("/ep_meta.json"):
        raise ValueError("episode metadata path must be a PRETRAIN ep_meta.json")
    payload = json.loads(raw)
    layout_id = payload.get("layout_id")
    style_id = payload.get("style_id")
    if not isinstance(layout_id, int) or isinstance(layout_id, bool):
        raise ValueError("ep_meta layout_id must be an integer")
    if not isinstance(style_id, int) or isinstance(style_id, bool):
        raise ValueError("ep_meta style_id must be an integer")
    return {
        "source_path": source_path,
        "group_id": f"{layout_id}:{style_id}",
        "metadata_sha256": sha256_bytes(raw),
    }


def group_split(
    candidate_groups: set[str],
    prior_groups: set[str],
    reserved_groups: set[str],
    *,
    seed: int = 17,
    validation_fraction: float = 0.20,
) -> dict[str, Any]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation fraction must be strictly between 0 and 1")
    seen = prior_groups | reserved_groups
    fresh = candidate_groups - seen
    ordered = sorted(
        fresh,
        key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(),
    )
    validation_count = math.ceil(len(ordered) * validation_fraction)
    validation = ordered[:validation_count]
    train = ordered[validation_count:]
    if set(train) & set(validation) or set(train) | set(validation) != fresh:
        raise ValueError("group split is incomplete or overlapping")
    return {
        "candidate_unique_groups": len(candidate_groups),
        "prior_group_overlap": len(candidate_groups & prior_groups),
        "reserved_exposed_group_overlap": len(candidate_groups & reserved_groups),
        "fresh_unique_groups": len(fresh),
        "train_groups": train,
        "validation_groups": validation,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "algorithm": "SHA256(seed:group_id) ascending; first ceil(fraction*N) validation",
    }


def _request_bytes(url: str, *, timeout: int = 20, retries: int = 2) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise ValueError(f"unexpected HTTP status {response.status}: {url}")
                raw = response.read(128 * 1024 + 1)
                if len(raw) > 128 * 1024:
                    raise ValueError(f"metadata response exceeds 128 KiB: {url}")
                return raw
        except urllib.error.HTTPError as error:
            if error.code in {401, 403, 404} or attempt == retries:
                raise RuntimeError(f"HTTP {error.code} for pinned PRETRAIN metadata URL") from error
        except (TimeoutError, urllib.error.URLError) as error:
            if attempt == retries:
                raise RuntimeError("pinned PRETRAIN metadata request failed") from error
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError("unreachable HTTP retry state")


def _task_base(task: dict[str, str]) -> str:
    partition = task["partition"]
    name = task["task"]
    if partition not in {"composite", "atomic"} or not name or "/" in name:
        raise ValueError("invalid PRETRAIN task selection")
    return f"pretrain/{partition}/{name}"


def _pinned_url(path: str) -> str:
    encoded = urllib.parse.quote(path, safe="/")
    return (
        f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/"
        f"{encoded}?download=true"
    )


def _read_prior_groups(
    prior_audit_path: Path, four_task_audit_path: Path
) -> tuple[set[str], dict[str, Any]]:
    prior_audit = json.loads(prior_audit_path.read_text(encoding="utf-8"))
    four_audit = json.loads(four_task_audit_path.read_text(encoding="utf-8"))
    prior_rows = prior_audit.get("prior_archives_scanned")
    if not isinstance(prior_rows, list) or len(prior_rows) != 14:
        raise ValueError("expected 14 previously audited RoboCasa archives")
    four_tasks = four_audit.get("task_audits", {})
    if not four_tasks:
        raise ValueError("missing prior inventory in four-task audit")
    first_audit = next(iter(four_tasks.values()))
    four_rows = first_audit.get("prior_archives_scanned")
    def normalize_inventory(rows: list[dict[str, Any]]) -> list[tuple[str, int, int, int]]:
        return sorted(
            (
                row["archive"],
                int(row["archive_bytes"]),
                int(row["episode_metadata_count"]),
                int(row["video_file_count"]),
            )
            for row in rows
        )

    norm_toast = sorted(
        (
            row["archive"],
            int(row["archive_bytes"]),
            int(row["episode_metadata_count"]),
            int(row["video_file_count"]),
        )
        for row in prior_rows
    )
    if not isinstance(four_rows, list) or normalize_inventory(four_rows) != norm_toast:
        raise ValueError("prior archive inventories disagree")

    groups: set[str] = set()
    per_archive: list[dict[str, Any]] = []
    for row in prior_rows:
        archive_path = Path(row["archive"])
        if not archive_path.is_file() or archive_path.stat().st_size != int(row["archive_bytes"]):
            raise ValueError(f"prior archive missing or size changed: {archive_path}")
        archive_groups: set[str] = set()
        metadata_count = 0
        with tarfile.open(archive_path, mode="r:") as archive:
            for member in archive.getmembers():
                if not member.isfile() or not member.name.endswith("/ep_meta.json"):
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"cannot read episode identity metadata: {member.name}")
                payload = json.loads(stream.read())
                layout_id, style_id = payload.get("layout_id"), payload.get("style_id")
                if not isinstance(layout_id, int) or not isinstance(style_id, int):
                    raise ValueError(f"invalid scene identity in {archive_path}")
                archive_groups.add(f"{layout_id}:{style_id}")
                metadata_count += 1
        if metadata_count != int(row["episode_metadata_count"]):
            raise ValueError(f"prior episode metadata count mismatch: {archive_path}")
        if len(archive_groups) != int(row["scene_group_count"]):
            raise ValueError(f"prior scene-group count mismatch: {archive_path}")
        groups.update(archive_groups)
        per_archive.append(
            {
                "archive": row["archive"],
                "episode_metadata_count": metadata_count,
                "unique_scene_groups": len(archive_groups),
                "labels_or_media_read": False,
            }
        )
    return groups, {
        "archive_count": len(per_archive),
        "unique_prior_scene_groups": len(groups),
        "archives": per_archive,
    }


def _task_metadata(task: dict[str, str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base = _task_base(task)
    api_path = urllib.parse.quote(base, safe="/")
    listing_url = (
        f"https://huggingface.co/api/datasets/{REPO_ID}/tree/{REVISION}/"
        f"{api_path}?recursive=false&expand=false"
    )
    listing_raw = _request_bytes(listing_url)
    listing = json.loads(listing_raw)
    versions = [
        item["path"]
        for item in listing
        if item.get("type") == "directory"
        and item.get("path", "").startswith(base + "/")
        and "/" not in item["path"][len(base) + 1 :]
    ]
    if len(versions) != 1:
        raise ValueError(f"expected one pinned PRETRAIN task version for {base}")
    version_path = versions[0]
    version = version_path.rsplit("/", 1)[-1]
    info_path = f"{version_path}/lerobot/meta/info.json"
    info_raw = _request_bytes(_pinned_url(info_path))
    info = json.loads(info_raw)
    total_episodes = info.get("total_episodes")
    if not isinstance(total_episodes, int) or total_episodes < 1:
        raise ValueError(f"invalid total_episodes for {base}")
    extras_path = f"{version_path}/lerobot/extras"
    extras_url = (
        f"https://huggingface.co/api/datasets/{REPO_ID}/tree/{REVISION}/"
        f"{urllib.parse.quote(extras_path, safe='/')}?recursive=false&expand=false"
    )
    extras_raw = _request_bytes(extras_url)
    extras = json.loads(extras_raw)
    episode_ids = []
    for item in extras:
        if item.get("type") != "directory":
            continue
        name = item.get("path", "").rsplit("/", 1)[-1]
        if name.startswith("episode_") and name[8:].isdigit():
            episode_ids.append(int(name[8:]))
    episode_ids.sort()
    if episode_ids != list(range(total_episodes)):
        raise ValueError(f"PRETRAIN episode directory set differs from info.json: {base}")
    summary = {
        **task,
        "version": version,
        "tree_listing_sha256": sha256_bytes(listing_raw),
        "info_sha256": sha256_bytes(info_raw),
        "extras_listing_sha256": sha256_bytes(extras_raw),
        "episodes": total_episodes,
        "fps": info.get("fps"),
        "total_frames": info.get("total_frames"),
        "media_or_label_contents_read": False,
    }
    paths = [
        f"{version_path}/lerobot/extras/episode_{idx:06d}/ep_meta.json"
        for idx in episode_ids
    ]
    jobs = [
        {"task": task["task"], "episode_index": idx, "path": path}
        for idx, path in enumerate(paths)
    ]
    return summary, jobs


def run_audit(
    *,
    composite_inventory_path: Path,
    atomic_inventory_path: Path,
    prior_audit_path: Path,
    four_task_audit_path: Path,
    output_dir: Path,
    task_count: int = 20,
    task_offset: int = 0,
    seed: int = 17,
    validation_fraction: float = 0.20,
    workers: int = 4,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing attempt: {output_dir}")
    if workers < 1 or workers > 8:
        raise ValueError("workers must be between 1 and 8")
    output_dir.mkdir(parents=True)
    inventories = {
        "composite": json.loads(composite_inventory_path.read_text(encoding="utf-8")),
        "atomic": json.loads(atomic_inventory_path.read_text(encoding="utf-8")),
    }
    tasks = select_tasks(inventories, seed=seed, count=task_count, offset=task_offset)
    selection = {
        "status": "TASK_SELECTION_FROZEN_BEFORE_GROUP_METADATA",
        "source_revision": REVISION,
        "seed": seed,
        "task_count": task_count,
        "task_offset": task_offset,
        "selection_algorithm": (
            "SHA256(seed:pretrain_partition:task_name) ascending; take the "
            "configured offset/count after "
            "fixed used-task exclusions"
        ),
        "excluded_task_names": sorted(KNOWN_USED_TASKS),
        "known_exposed_groups_reserved": sorted(KNOWN_EXPOSED_GROUPS),
        "selected_tasks": tasks,
        "inventories_sha256": {
            "composite": sha256_bytes(composite_inventory_path.read_bytes()),
            "atomic": sha256_bytes(atomic_inventory_path.read_bytes()),
        },
    }
    (output_dir / "selection.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    progress = output_dir / "group-rows.jsonl"
    progress.touch(exist_ok=False)
    try:
        prior_groups, prior_summary = _read_prior_groups(prior_audit_path, four_task_audit_path)
        summaries: list[dict[str, Any]] = []
        episode_jobs: list[dict[str, Any]] = []
        for task in tasks:
            summary, jobs = _task_metadata(task)
            summaries.append(summary)
            episode_jobs.extend(jobs)
        groups_by_task: dict[str, set[str]] = {task["task"]: set() for task in tasks}
        with progress.open("a", encoding="utf-8", newline="\n") as stream:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_job = {
                    pool.submit(_request_bytes, _pinned_url(job["path"])): job
                    for job in episode_jobs
                }
                for completed, future in enumerate(as_completed(future_to_job), start=1):
                    job = future_to_job[future]
                    raw = future.result()
                    parsed = parse_group_metadata(raw, source_path=job["path"])
                    row = {
                        "task": job["task"],
                        "episode_index": job["episode_index"],
                        **parsed,
                    }
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    if completed % 100 == 0:
                        stream.flush()
                        print(
                            f"fetched {completed}/{len(episode_jobs)} PRETRAIN ep_meta files",
                            flush=True,
                        )
                    groups_by_task[job["task"]].add(parsed["group_id"])
        candidate_groups = set().union(*groups_by_task.values()) if groups_by_task else set()
        split = group_split(
            candidate_groups,
            prior_groups,
            set(KNOWN_EXPOSED_GROUPS),
            seed=seed,
            validation_fraction=validation_fraction,
        )
        result = {
            "status": "PASS_PRETRAIN_GROUP_METADATA_AUDIT_NOT_MODEL_QUALITY",
            "source": {"repo_id": REPO_ID, "revision": REVISION},
            "selection_sha256": sha256_bytes((output_dir / "selection.json").read_bytes()),
            "scope": {
                "target_paths_requested": False,
                "pretrain_info_files_read": len(summaries),
                "pretrain_episode_identity_files_read": len(episode_jobs),
                "labels_or_parquet_read": False,
                "video_or_media_read": False,
                "model_fit_or_evaluation": False,
                "gpu_used": False,
            },
            "prior_archive_identity_audit": prior_summary,
            "tasks": summaries,
            "task_group_counts": {
                task: len(groups) for task, groups in sorted(groups_by_task.items())
            },
            "split": split,
            "group_rows_sha256": sha256_bytes(progress.read_bytes()),
            "group_rows_path": str(progress),
        }
        (output_dir / "result.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        return result
    except Exception as error:
        failure = {
            "status": "FAILED_CLOSED",
            "source_revision": REVISION,
            "error_type": type(error).__name__,
            "error": str(error),
            "selection_sha256": sha256_bytes((output_dir / "selection.json").read_bytes()),
            "partial_group_rows_sha256": sha256_bytes(progress.read_bytes()),
        }
        (output_dir / "failure.json").write_text(
            json.dumps(failure, indent=2) + "\n", encoding="utf-8"
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composite-inventory", type=Path, required=True)
    parser.add_argument("--atomic-inventory", type=Path, required=True)
    parser.add_argument("--prior-audit", type=Path, required=True)
    parser.add_argument("--four-task-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-count", type=int, default=20)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = run_audit(
        composite_inventory_path=args.composite_inventory,
        atomic_inventory_path=args.atomic_inventory,
        prior_audit_path=args.prior_audit,
        four_task_audit_path=args.four_task_audit,
        output_dir=args.output_dir,
        task_count=args.task_count,
        task_offset=args.task_offset,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        workers=args.workers,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "episode_identity_files": result["scope"]["pretrain_episode_identity_files_read"],
                "prior_groups": result["prior_archive_identity_audit"]["unique_prior_scene_groups"],
                "fresh_groups": result["split"]["fresh_unique_groups"],
                "validation_groups": len(result["split"]["validation_groups"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
