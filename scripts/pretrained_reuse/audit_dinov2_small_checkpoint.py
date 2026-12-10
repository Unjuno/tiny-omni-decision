"""Audit a locally cached, pinned DINOv2-S checkpoint with a CPU-only forward."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Any

MODEL_ID = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
WEIGHTS_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
PARAMETERS = 22_056_576


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_checkpoint(model_dir: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint audit: {output_path}")
    try:
        import torch
        import transformers
        from transformers import AutoModel
    except ImportError as error:  # pragma: no cover - runtime-specific
        raise RuntimeError("Install pinned torch, transformers and huggingface_hub") from error

    weights_path = model_dir / "model.safetensors"
    revision_marker = model_dir / ".cache" / "huggingface" / "trees" / f"{REVISION}.json"
    if not revision_marker.is_file():
        raise ValueError(f"Local snapshot lacks the pinned revision marker: {revision_marker}")
    marker = json.loads(revision_marker.read_text(encoding="utf-8"))
    expected_weight = marker.get("files", {}).get("model.safetensors", {})
    if expected_weight.get("lfs_sha256") != WEIGHTS_SHA256:
        raise ValueError("Local snapshot metadata does not bind the expected checkpoint SHA")
    weights_hash = sha256_file(weights_path)
    if weights_hash != WEIGHTS_SHA256:
        raise ValueError(f"Pinned checkpoint SHA-256 mismatch: {weights_hash}")

    model = AutoModel.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    ).to("cpu").eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != PARAMETERS:
        raise ValueError(f"Unexpected parameter count: {parameter_count}")
    with torch.inference_mode():
        output = model(pixel_values=torch.zeros(1, 3, 224, 224, dtype=torch.float32))
    hidden = output.last_hidden_state
    if hidden.shape != (1, 257, 384) or not torch.isfinite(hidden).all():
        raise ValueError(f"Unexpected or non-finite output: shape={tuple(hidden.shape)}")

    report = {
        "status": "PASS_PINNED_CPU_CHECKPOINT_FORWARD",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "weights_sha256": weights_hash,
        "weights_bytes": weights_path.stat().st_size,
        "local_snapshot_marker_sha256": sha256_file(revision_marker),
        "local_model_dir": str(model_dir),
        "parameters": parameter_count,
        "license": "Apache-2.0",
        "license_sources": [
            "https://huggingface.co/facebook/dinov2-small",
            "https://github.com/facebookresearch/dinov2",
        ],
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "dtype": str(next(model.parameters()).dtype),
        },
        "smoke": {
            "input_shape": [1, 3, 224, 224],
            "input_kind": "zero-valued plumbing tensor; not a task example",
            "output_shape": list(hidden.shape),
            "finite": bool(torch.isfinite(hidden).all()),
            "training_or_gradients": False,
        },
        "task_quality_claim": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_checkpoint(args.model_dir, args.output), indent=2))


if __name__ == "__main__":
    main()
