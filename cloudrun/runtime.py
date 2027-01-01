"""Pinned job runtime and the facts a job records about the machine it runs on.

The image digest was read from the ghcr.io registry API (OCI image index of the tag) at
``IMAGE_OBSERVED_UTC``. The lock SHA-256 values are pinned here; a test recomputes them from the
committed lock files. ``launch`` passes ``JOB_LOCK_SHA256`` to the job as ``CLOUDRUN_LOCK_SHA256``,
and the bootstrap lock content with ``BOOTSTRAP_LOCK_SHA256``, so the bootstrap never takes an
expected lock or lock hash from the fetched tree.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

IMAGE_REPOSITORY = "ghcr.io/astral-sh/uv"
IMAGE_TAG = "python3.11-bookworm"
IMAGE_DIGEST = "sha256:58683a39536f1f4ed2e1dd79cf155edccfb47731aba8964bd0312aac942126cf"
IMAGE = IMAGE_REPOSITORY + "@" + IMAGE_DIGEST
IMAGE_LINUX_AMD64_DIGEST = "sha256:85c9f4d46ac360c73a4372ab8a4987b7ebf39d9b3fd833152b9625f5780e76b5"
IMAGE_UV_VERSION = "0.9.30"
IMAGE_PYTHON_VERSION = "3.11.14"
IMAGE_OBSERVED_UTC = "2026-10-23T00:59:14Z"

JOB_LOCK = "cloudrun/requirements-job.lock"
JOB_LOCK_SHA256 = "d242c8518dd91166e5e4dcc493971be4fefaa833dba61859607e73159a3396d1"
LAUNCHER_LOCK = "cloudrun/requirements-launcher.lock"
LAUNCHER_LOCK_SHA256 = "7c9587e8c89e7c92b663d08b685767126105389077a080b0d7ab290b027b9eb2"
BOOTSTRAP_LOCK = "cloudrun/requirements-bootstrap.lock"
BOOTSTRAP_LOCK_SHA256 = "20c657a708202ca4b6986604c2fb2f81ea3ee46643ffc1d4c1741d05c05e0a25"
LOCK_INDEX_STRATEGY = "unsafe-best-match"
JOB_HUB_VERSION = "0.34.4"

# The vendored HQQ runtime (decision log "Vendor export"): ``hqq-deps.json`` lists every file of
# the committed export as ``{path, nbytes, sha256}`` in ``verify_dependencies`` order. Its own
# SHA-256 is pinned here, so a job never trusts records it fetched without this check.
HQQ_DEPS = "cloudrun/hqq-deps.json"
HQQ_DEPS_SHA256 = "1634e2559446c3703a7deff9e4c8f0a5a81082f4e0ab084f6cf5ff4b0044725e"
VENDOR_DIR = "vendor/hqq-0.2.8.post1"
MAX_HQQ_DEPS_BYTES = 1024 * 1024

EXPECTED_PYTHON = "3.11"
EXPECTED_TORCH = "2.8.0+cu128"
EXPECTED_CUDA = "12.8"

BOOTSTRAP_RECORD_KEYS = frozenset(
    {
        "format",
        "source",
        "repo_id",
        "private",
        "hub_commit_sha",
        "source_sha",
        "archive_sha256",
        "lock_sha256",
        "files",
        "unlisted",
        "entry",
        "python",
        "bootstrap_prefix",
        "uv",
        "image",
        "image_digest",
    }
)


def read_bootstrap_record(path: Path) -> dict[str, object]:
    """Read ``bootstrap.json`` as written by the job bootstrap and check its key set."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise TypeError("bootstrap record is not a JSON object")
    keys = frozenset(record)
    if keys != BOOTSTRAP_RECORD_KEYS:
        missing = sorted(BOOTSTRAP_RECORD_KEYS - keys)
        extra = sorted(keys - BOOTSTRAP_RECORD_KEYS)
        raise KeyError(f"bootstrap record keys differ: missing {missing}, extra {extra}")
    return record


class DependencyPinMismatch(Exception):
    """``hqq-deps.json`` is not the pinned file."""


def read_hqq_deps(path: Path, sha256: str = HQQ_DEPS_SHA256) -> list[dict[str, object]]:
    """The vendor records, after their bytes are checked against the pinned SHA-256."""
    with path.open("rb") as handle:
        raw = handle.read(MAX_HQQ_DEPS_BYTES + 1)
    if len(raw) > MAX_HQQ_DEPS_BYTES or hashlib.sha256(raw).hexdigest() != sha256:
        raise DependencyPinMismatch(f"{path.name}: SHA-256 differs from the pinned value")
    rows = json.loads(raw)
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and set(row) == {"path", "nbytes", "sha256"} for row in rows
    ):
        raise DependencyPinMismatch(f"{path.name}: not a list of path, nbytes, sha256 records")
    return rows


def environment_facts(workdir: Path, cgroup_root: Path | None = None) -> dict[str, object]:
    """Python, torch, CUDA, GPU, driver, CPU count, RAM, and the work directory's filesystem.

    The work directory enters by argument. Nothing here reads the environment.
    """
    from dataclasses import asdict

    import psutil  # type: ignore[import-untyped]  # Pinned job runtime has no psutil stubs.

    from cloudrun.watchdog import memory_budget, memory_sample

    usage = shutil.disk_usage(workdir)
    host, effective, source, usage_path = memory_budget(cgroup_root)
    facts: dict[str, object] = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity_count": len(psutil.Process().cpu_affinity()),
        "ram_bytes": int(psutil.virtual_memory().total),
        "host_ram_bytes": host,
        "effective_ram_bytes": effective,
        "source": source,
        **asdict(memory_sample(usage_path, None)),
        "workdir_filesystem": _filesystem(workdir, psutil.disk_partitions(all=True)),
        "workdir_free_bytes": usage.free,
        "workdir_total_bytes": usage.total,
        "driver": _driver_version(),
    }
    facts.update(_torch_facts())
    return facts


def _filesystem(workdir: Path, partitions: Sequence[Any]) -> dict[str, str | None]:
    """The mount that holds ``workdir`` (longest matching mount point) and its filesystem type."""
    resolved = workdir.resolve()
    best_mount: Path | None = None
    best_type: str | None = None
    for partition in partitions:
        mount = Path(str(partition.mountpoint))
        if (mount == resolved or mount in resolved.parents) and (
            best_mount is None or len(mount.parts) > len(best_mount.parts)
        ):
            best_mount = mount
            best_type = str(partition.fstype)
    return {
        "mountpoint": None if best_mount is None else best_mount.as_posix(),
        "fstype": best_type,
    }


def _driver_version() -> str | None:
    """NVIDIA driver version from ``nvidia-smi``, or ``None`` on a machine without it."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    output = subprocess.run(
        [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[0] if lines else None


def _torch_facts() -> dict[str, object]:
    if importlib.util.find_spec("torch") is None:
        return {
            "torch": None,
            "cuda": None,
            "cudnn": None,
            "cuda_available": False,
            "gpu": None,
        }
    import torch

    available = bool(torch.cuda.is_available())
    gpu: dict[str, object] | None = None
    if available:
        properties = torch.cuda.get_device_properties(0)
        gpu = {
            "count": torch.cuda.device_count(),
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "capability": f"{properties.major}.{properties.minor}",
        }
    return {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),  # type: ignore[no-untyped-call]  # torch stub gap
        "cuda_available": available,
        "gpu": gpu,
    }
