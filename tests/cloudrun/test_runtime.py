"""Pinned runtime values, lock files and ``environment_facts()``."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import platform
import re
from pathlib import Path

import pytest

from cloudrun import runtime
from tests.cloudrun.support import REPO_ROOT

JOB_VERSIONS = {
    "torch": "2.8.0+cu128",
    "transformers": "4.55.2",
    "tokenizers": "0.21.4",
    "safetensors": "0.6.2",
    "numpy": "2.2.6",
    "scipy": "1.15.3",
    "datasets": "4.0.0",
    "accelerate": "1.10.1",
    "psutil": "7.0.0",
    "huggingface-hub": "0.34.4",
    "pyarrow": "26.0.0",
}
SCORING_STACK = set(JOB_VERSIONS) - {"huggingface-hub"} | {"hqq", "termcolor", "einops"}


def _locked(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9._-]+)==([^ ;\\]+)", line)
        if match:
            pins[match.group(1).lower().replace("_", "-")] = match.group(2)
    return pins


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_lock_hash_constants_match_committed_locks() -> None:
    assert _sha256(REPO_ROOT / runtime.JOB_LOCK) == runtime.JOB_LOCK_SHA256
    assert _sha256(REPO_ROOT / runtime.LAUNCHER_LOCK) == runtime.LAUNCHER_LOCK_SHA256
    assert _sha256(REPO_ROOT / runtime.BOOTSTRAP_LOCK) == runtime.BOOTSTRAP_LOCK_SHA256


def test_bootstrap_lock_is_the_hashed_hub_closure() -> None:
    lock = REPO_ROOT / runtime.BOOTSTRAP_LOCK
    text = lock.read_text(encoding="utf-8")
    pins = _locked(lock)
    assert pins["huggingface-hub"] == runtime.JOB_HUB_VERSION
    assert {"requests", "filelock", "fsspec", "packaging", "pyyaml", "tqdm"} <= set(pins)
    assert not SCORING_STACK & set(pins)
    hashes = _hashes_per_requirement(text)
    assert set(hashes) == set(pins)
    assert all(hashes.values())
    assert "--generate-hashes" in text and "--python-platform x86_64-manylinux_2_28" in text
    requirement_lines = [
        line for line in text.splitlines() if line and not line.startswith((" ", "#", "--"))
    ]
    assert all(re.match(r"^[A-Za-z0-9._-]+==[^ ]+ \\$", line) for line in requirement_lines)
    inputs = (REPO_ROOT / "cloudrun/requirements-bootstrap.in").read_text(encoding="utf-8")
    assert [line for line in inputs.splitlines() if line and not line.startswith("#")] == [
        "huggingface_hub==" + runtime.JOB_HUB_VERSION
    ]


def test_job_lock_pins_the_job_versions_with_hashes_and_the_cu128_index() -> None:
    lock = REPO_ROOT / runtime.JOB_LOCK
    pins = _locked(lock)
    for name, version in JOB_VERSIONS.items():
        assert pins[name] == version, name
    assert not {"hqq", "termcolor", "einops"} & set(pins)
    text = lock.read_text(encoding="utf-8")
    assert "--extra-index-url https://download.pytorch.org/whl/cu128" in text
    assert "--generate-hashes" in text and "--python-platform x86_64-manylinux_2_28" in text
    assert f"--index-strategy {runtime.LOCK_INDEX_STRATEGY}" in text
    assert all(hashes for hashes in _hashes_per_requirement(text).values())
    assert set(_hashes_per_requirement(text)) == set(pins)


def _hashes_per_requirement(text: str) -> dict[str, list[str]]:
    entries: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        requirement = re.match(r"^([A-Za-z0-9._-]+)==", line)
        if requirement:
            current = requirement.group(1).lower().replace("_", "-")
            entries[current] = []
        elif current is not None and line.strip().startswith("--hash=sha256:"):
            entries[current].append(line.strip().split(":", 1)[1].rstrip(" \\"))
    return entries


def test_job_in_lists_exactly_the_job_versions() -> None:
    pins = _locked(REPO_ROOT / "cloudrun/requirements-job.in")
    assert pins == JOB_VERSIONS


def test_launcher_lock_holds_hub_at_least_1_8_and_no_scoring_stack() -> None:
    pins = _locked(REPO_ROOT / runtime.LAUNCHER_LOCK)
    major, minor = (int(part) for part in pins["huggingface-hub"].split(".")[:2])
    assert (major, minor) >= (1, 8)
    assert not SCORING_STACK & set(pins)
    assert "--generate-hashes" in (REPO_ROOT / runtime.LAUNCHER_LOCK).read_text(encoding="utf-8")
    launcher_in = (REPO_ROOT / "cloudrun/requirements-launcher.in").read_text(encoding="utf-8")
    requirements = [
        line.strip() for line in launcher_in.splitlines() if line.strip() and not line.startswith("#")
    ]
    assert requirements == ["huggingface_hub>=1.8"]


def test_image_is_pinned_by_digest() -> None:
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", runtime.IMAGE_DIGEST)
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", runtime.IMAGE_LINUX_AMD64_DIGEST)
    assert runtime.IMAGE == "ghcr.io/astral-sh/uv@" + runtime.IMAGE_DIGEST
    assert runtime.IMAGE_PYTHON_VERSION.startswith(runtime.EXPECTED_PYTHON + ".")
    assert runtime.EXPECTED_TORCH.endswith("+cu" + runtime.EXPECTED_CUDA.replace(".", ""))


def test_environment_facts(tmp_path: Path) -> None:
    facts = runtime.environment_facts(tmp_path)
    assert facts["python"] == platform.python_version()
    assert isinstance(facts["cpu_count"], int) and facts["cpu_count"] >= 1
    assert isinstance(facts["cpu_affinity_count"], int) and facts["cpu_affinity_count"] >= 1
    assert isinstance(facts["ram_bytes"], int) and facts["ram_bytes"] > 0
    assert isinstance(facts["workdir_free_bytes"], int) and facts["workdir_free_bytes"] > 0
    filesystem = facts["workdir_filesystem"]
    assert isinstance(filesystem, dict)
    assert isinstance(filesystem["fstype"], str) and filesystem["fstype"]
    assert isinstance(filesystem["mountpoint"], str)
    json.dumps(facts)
    if importlib.util.find_spec("torch") is None:
        assert facts["torch"] is None
        return
    assert facts["torch"] == runtime.EXPECTED_TORCH
    assert facts["cuda"] == runtime.EXPECTED_CUDA
    if facts["cuda_available"]:
        gpu = facts["gpu"]
        assert isinstance(gpu, dict) and isinstance(gpu["name"], str)
        assert isinstance(facts["driver"], str)


def test_environment_facts_records_effective_cgroup_memory(tmp_path: Path) -> None:
    (tmp_path / "memory.max").write_text("1048576")
    (tmp_path / "memory.current").write_text("1234")
    (tmp_path / "memory.stat").write_text("file 1000\nshmem 100\nfile_dirty 20\nfile_writeback 30\n")
    facts = runtime.environment_facts(tmp_path, tmp_path)
    assert facts["ram_bytes"] == facts["host_ram_bytes"]
    assert facts["effective_ram_bytes"] == 1048576
    assert facts["source"] == "cgroup-v2"
    assert facts.get("raw_usage_bytes") == 1234, "environment raw usage"
    assert facts.get("compared_memory_bytes") == 384, "environment uses shared clean-cache rule"
    assert facts.get("dirty_writeback_bytes") == 50, "environment dirty/writeback"
    assert facts["memory_stat"] == {"file": 1000, "shmem": 100, "file_dirty": 20, "file_writeback": 30}
    host = runtime.environment_facts(tmp_path)
    assert host["source"] == "host" and host["effective_ram_bytes"] == host["host_ram_bytes"]


def test_runtime_module_never_reads_the_environment() -> None:
    tree = ast.parse((REPO_ROOT / "cloudrun/runtime.py").read_text(encoding="utf-8"))
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"environ", "getenv", "environb"}


def test_filesystem_picks_the_longest_mount(tmp_path: Path) -> None:
    class Partition:
        def __init__(self, mountpoint: str, fstype: str) -> None:
            self.mountpoint = mountpoint
            self.fstype = fstype

    work = tmp_path.resolve()
    parts: list[object] = [
        Partition(work.anchor, "rootfs"),
        Partition(str(work.parent), "scratchfs"),
        Partition(str(work / "elsewhere"), "otherfs"),
    ]
    found = runtime._filesystem(work, parts)
    assert found == {"mountpoint": work.parent.as_posix(), "fstype": "scratchfs"}


def test_read_bootstrap_record(tmp_path: Path) -> None:
    record = {key: None for key in runtime.BOOTSTRAP_RECORD_KEYS}
    path = tmp_path / "bootstrap.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert runtime.read_bootstrap_record(path) == record
    path.write_text(json.dumps({**record, "extra": 1}), encoding="utf-8")
    with pytest.raises(KeyError, match=r"missing \[\], extra \['extra'\]"):
        runtime.read_bootstrap_record(path)
