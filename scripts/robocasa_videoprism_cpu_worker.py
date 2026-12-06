"""Private binary-protocol worker for frozen VideoPrism CPU inference."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SOURCE_COMMIT = "c6eba0ece3dd49a24ffc44582966997a4a59f1d8"
CHECKPOINT_SHA256 = "61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29"
FRAME_SIZE = 288
VIDEO_FRAMES = 8
FEATURE_CHANNELS = 768


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_exact(stream: Any, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = stream.read(size - len(chunks))
        if not chunk:
            raise EOFError(f"received {len(chunks)}/{size} input bytes")
        chunks.extend(chunk)
    return bytes(chunks)


def main() -> None:
    args = _args()
    checkpoint = args.checkpoint.resolve(strict=True)
    source_root = args.source_root.resolve(strict=True)
    commit = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != SOURCE_COMMIT:
        raise ValueError(f"unexpected VideoPrism source commit: {commit}")
    checkpoint_hash = _sha256_file(checkpoint)
    if checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError("VideoPrism checkpoint SHA-256 mismatch")

    import jax
    import tensorflow as tf

    if jax.default_backend() != "cpu":
        raise RuntimeError(f"CPU worker received backend {jax.default_backend()}")
    sys.path.insert(0, str(source_root))
    from videoprism import models as vp

    with contextlib.redirect_stdout(sys.stderr):
        model = vp.get_model("videoprism_public_v1_base")
        variables = vp.load_pretrained_weights(
            "videoprism_public_v1_base", checkpoint_path=str(checkpoint)
        )
    parameter_count = sum(int(value.size) for value in jax.tree_util.tree_leaves(variables))
    if parameter_count != 114_365_184:
        raise ValueError(f"unexpected VideoPrism parameter count: {parameter_count}")
    encode = jax.jit(lambda video: model.apply(variables, video, train=False))
    sys.stdout.buffer.write(
        json.dumps(
            {
                "status": "ready",
                "backend": jax.default_backend(),
                "jax": jax.__version__,
                "tensorflow": tf.__version__,
                "checkpoint_sha256": checkpoint_hash,
                "parameter_count": parameter_count,
            }
        ).encode("utf-8")
        + b"\n"
    )
    sys.stdout.buffer.flush()

    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            break
        request = json.loads(line)
        if request.get("command") == "shutdown":
            sys.stdout.buffer.write(b'{"status":"stopped"}\n')
            sys.stdout.buffer.flush()
            break
        if request.get("command") != "encode":
            raise ValueError(f"unsupported command: {request.get('command')}")
        shape = tuple(int(value) for value in request["shape"])
        if len(shape) != 5 or shape[1] != VIDEO_FRAMES or shape[-1] != 3:
            raise ValueError(f"unexpected video window shape: {shape}")
        raw = _read_exact(sys.stdin.buffer, int(request["nbytes"]))
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        batch, time_steps, height, width, _ = shape
        scale = max(FRAME_SIZE / height, FRAME_SIZE / width)
        resized_shape = (round(height * scale), round(width * scale))
        flattened = frames.reshape(batch * time_steps, height, width, 3)
        resized = tf.image.resize(flattened, resized_shape, method="bilinear")
        cropped = tf.image.resize_with_crop_or_pad(resized, FRAME_SIZE, FRAME_SIZE)
        processed = (
            np.asarray(cropped, dtype=np.float32).reshape(
                batch, time_steps, FRAME_SIZE, FRAME_SIZE, 3
            )
            / 255.0
        )
        started = time.perf_counter()
        output = encode(jax.numpy.asarray(processed))
        jax.tree_util.tree_map(
            lambda value: (
                value.block_until_ready() if hasattr(value, "block_until_ready") else value
            ),
            output,
        )
        tokens = output[0] if isinstance(output, tuple) else output
        token_array = np.asarray(tokens)
        if token_array.shape != (batch, time_steps * 256, FEATURE_CHANNELS):
            raise ValueError(f"unexpected token shape: {token_array.shape}")
        if not np.isfinite(token_array).all():
            raise ValueError("VideoPrism produced non-finite token features")
        features = token_array.reshape(batch, time_steps, 256, FEATURE_CHANNELS).mean(axis=2)
        features = np.asarray(features, dtype=np.float32, order="C")
        response = {
            "status": "ok",
            "shape": list(features.shape),
            "nbytes": features.nbytes,
            "forward_seconds": time.perf_counter() - started,
        }
        sys.stdout.buffer.write(json.dumps(response).encode("utf-8") + b"\n")
        sys.stdout.buffer.write(features.tobytes(order="C"))
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
