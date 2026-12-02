"""Durable result storage and environment evidence."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def atomic_json(path: str | Path, value: object) -> None:
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def atomic_yaml(path: str | Path, value: object) -> None:
    import yaml

    atomic_text(path, yaml.safe_dump(value, sort_keys=False))


def atomic_text(path: str | Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def command(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            args, stderr=subprocess.STDOUT, text=True, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"


def execution_settings() -> dict:
    """Effective precision/dispatch controls, including scoped SDPA overrides."""
    import torch

    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "sdpa_enabled": {
            name: getattr(torch.backends.cuda, f"{name}_sdp_enabled")()
            for name in ("flash", "math", "mem_efficient", "cudnn")
        },
    }


def environment() -> dict:
    import torch

    versions = {}
    for name in ("torch", "transformers", "datasets", "numpy", "trainfit"):
        versions[name] = importlib.metadata.version(name)
    source = Path(__file__).parent
    source_hash = hashlib.sha256()
    for path in sorted(source.glob("*.py")):
        source_hash.update(path.name.encode())
        source_hash.update(path.read_bytes())
    result = {
        "timestamp_utc": utc_now(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "cwd": str(Path.cwd()),
        "git_sha": command(["git", "rev-parse", "HEAD"]),
        "git_status": command(["git", "status", "--short"]),
        "source_sha256": source_hash.hexdigest(),
        "software": versions,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "execution_settings": execution_settings(),
        "slurm": {
            key: os.environ.get(key)
            for key in (
                "SLURM_JOB_ID",
                "SLURM_JOB_ACCOUNT",
                "SLURM_JOB_PARTITION",
                "SLURM_JOB_GPUS",
            )
        },
        "cuda_environment": {
            key: os.environ.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "PYTORCH_CUDA_ALLOC_CONF",
                "PYTORCH_ALLOC_CONF",
                "CUBLAS_WORKSPACE_CONFIG",
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                "CUDA_LAUNCH_BLOCKING",
                "CUDA_MODULE_LOADING",
            )
        },
        "nvidia_smi": command(["nvidia-smi"]),
        "nvidia_smi_details": command(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total,memory.free,clocks.current.sm,clocks.current.memory,power.limit",
                "--format=csv",
            ]
        ),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        result.update(
            gpu_name=p.name,
            gpu_total_bytes=p.total_memory,
            bf16_supported=torch.cuda.is_bf16_supported(),
            gpu_capability=list(torch.cuda.get_device_capability(0)),
        )
    return result
