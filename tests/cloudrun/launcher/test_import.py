"""Launcher environment smoke test and SDK signature checks (huggingface_hub >= 1.8).

These tests skip in the job environment and the Windows .venv (huggingface_hub 0.34.4). They run
in the launcher environment built from ``cloudrun/requirements-launcher.lock``.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect

import pytest

hub = pytest.importorskip("huggingface_hub", minversion="1.8")

# Keywords P1c/P8a's launch.py passes to run_job (PLAN.md P1c, P8a).
RUN_JOB_KEYWORDS = (
    "image",
    "command",
    "env",
    "secrets",
    "flavor",
    "timeout",
    "attempts",
    "labels",
    "volumes",
    "ssh",
    "namespace",
    "token",
)
# Fields launch.py sets on each Volume: model and datasets read-only, the own prefix read-write.
VOLUME_FIELDS = ("type", "source", "mount_path", "revision", "read_only", "path")


def test_launcher_package_imports() -> None:
    module = importlib.import_module("cloudrun.launcher")
    assert module.__name__ == "cloudrun.launcher"


@pytest.mark.parametrize("function", ["module", "method"])
def test_run_job_accepts_the_launcher_keywords(function: str) -> None:
    target = hub.run_job if function == "module" else hub.HfApi.run_job
    parameters = inspect.signature(target).parameters
    missing = [name for name in RUN_JOB_KEYWORDS if name not in parameters]
    assert missing == []
    assert all(
        parameters[name].kind is inspect.Parameter.KEYWORD_ONLY for name in RUN_JOB_KEYWORDS
    )


def test_volume_fields_and_construction() -> None:
    fields = {field.name for field in dataclasses.fields(hub.Volume)}
    assert set(VOLUME_FIELDS) <= fields
    volume = hub.Volume(
        type="bucket",
        source="owner/runs-bucket",
        mount_path="/out",
        read_only=False,
        path="cloud32-v2/RUN",
    )
    assert (volume.type, volume.read_only, volume.path) == ("bucket", False, "cloud32-v2/RUN")
    model = hub.Volume(type="model", source="owner/model", mount_path="/model", revision="abc")
    assert model.revision == "abc"


def test_repo_and_bucket_calls_exist() -> None:
    for name in ("create_commit", "create_repo", "model_info", "inspect_job", "fetch_job_logs"):
        assert callable(getattr(hub, name)), name
    assert "private" in inspect.signature(hub.create_repo).parameters
    assert "parent_commit" in inspect.signature(hub.create_commit).parameters


def test_pinned_bucket_download_and_log_receipt_keywords() -> None:
    bucket_file = importlib.import_module("huggingface_hub._buckets").BucketFile

    assert {"path", "size", "xet_hash", "type"} <= set(bucket_file.__annotations__)
    assert {"bucket_id", "files", "raise_on_missing_files"} <= set(
        inspect.signature(hub.download_bucket_files).parameters)
    assert {"job_id", "namespace", "follow", "tail"} <= set(
        inspect.signature(hub.fetch_job_logs).parameters)
