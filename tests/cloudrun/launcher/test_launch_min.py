"""Minimal launcher (PLAN.md P1c): spend bound, run ledger, submission lifecycle and the secret.

Every hub call goes to a fake. The spend-bound fixtures follow the decision log ("Spend bound"):
a fractional-cent charge whose floor fits and whose ceiling does not is refused; on each branch of
the min, exactly at the bound is accepted and one cent more is refused; spending past the
confirmed credit and launching with no credit confirmation are refused. The failure-output tests
run the launcher in a child process, because only a real process exercises ``sys.excepthook``.
The tests that build real ``huggingface_hub.Volume`` objects need the launcher environment and
skip elsewhere.
"""

from __future__ import annotations

import errno
import inspect
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cloudrun import bootstrap, load_checker, runtime
from cloudrun.launcher import launch
from tests.cloudrun.support import REPO_ROOT, run_python

TOKEN_VALUE = "h" + "f_LauncherFixtureTokenNeverEmitted0004"
HUB_COMMIT = "1" * 40
SOURCE_SHA = "2" * 40
ARCHIVE_SHA = "3" * 64
UTC = "2026-10-23T00:00:00Z"
CENT_PER_SECOND = 600_000  # micro-USD per minute that cost exactly one cent per second
HALF_CENT_PER_SECOND = 300_000
JOB_ID = "6719c0ffee0000000000abcd"
JOB_URL = "https://huggingface.co/jobs/owner/" + JOB_ID
SETTINGS, SPECS = launch.load_jobs()
RUNS = "gtm-k/cloud32-v2-runs"
RUNS_RO = "cloud32-v2/_plumbing-ro"
# The launcher's process identity uses the Windows API. Elsewhere (the WSL job env) these tests
# stand in a fixed start time for this process, and a process is "running" only if it is this one.
WINDOWS = sys.platform == "win32"
STAND_IN_START = 12345
REAL_PROCESS_RUNNING = launch.process_running


def _stand_in_identity() -> dict[str, object]:
    return {"pid": os.getpid(), "host": launch.host_name(), "start": STAND_IN_START}


def _stand_in_running(pid: int, start: int) -> bool:
    return (pid, start) == (os.getpid(), STAND_IN_START)


@pytest.fixture(autouse=True)
def _process_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    if not WINDOWS:
        monkeypatch.setattr(launch, "current_identity", _stand_in_identity)
        monkeypatch.setattr(launch, "process_running", _stand_in_running)


@dataclass(frozen=True)
class FakeVolume:
    type: str
    source: str
    mount_path: str
    revision: str | None = None
    read_only: bool | None = None
    path: str | None = None


class FakeHub:
    """Stands in for huggingface_hub: records every call in order, contacts nothing.

    ``files`` maps a bucket to the paths it holds; ``list_bucket_tree`` filters them by string
    prefix, as the server does. With ``ledger`` set, each call also notes the states of the
    ledger's job records at that moment.
    """

    def __init__(
        self,
        volume_type: Any = FakeVolume,
        *,
        files: dict[str, list[str]] | None = None,
        ledger: Path | None = None,
        job: Any = None,
        run_job: Callable[..., Any] | None = None,
        on_first_list: Callable[[], None] | None = None,
    ) -> None:
        self.Volume = volume_type
        self.calls: list[dict[str, Any]] = []
        self.events: list[tuple[object, ...]] = []
        self.states: list[list[object]] = []
        self.added: list[tuple[str, list[tuple[bytes, str]]]] = []
        self.files = {bucket: list(paths) for bucket, paths in (files or {}).items()}
        self.ledger = ledger
        self.job = job if job is not None else SimpleNamespace(id=JOB_ID, url=JOB_URL)
        self.run_job_body = run_job
        self.on_first_list = on_first_list

    def _note(self, *event: object) -> None:
        self.events.append(event)
        if self.ledger is not None:
            self.states.append([record.get("state") for record in _records(self.ledger)])

    def list_bucket_tree(
        self, bucket_id: str, prefix: str | None = None, *, recursive: bool | None = None
    ) -> Any:
        self._note("list_bucket_tree", bucket_id, prefix, recursive)
        if self.on_first_list is not None:
            pause, self.on_first_list = self.on_first_list, None
            pause()
        paths = [p for p in self.files.get(bucket_id, []) if prefix is None or p.startswith(prefix)]
        return iter([SimpleNamespace(type="file", path=path) for path in paths])

    def batch_bucket_files(self, bucket_id: str, *, add: list[tuple[bytes, str]]) -> None:
        self._note("batch_bucket_files", bucket_id, tuple(dest for _, dest in add))
        self.added.append((bucket_id, list(add)))
        self.files.setdefault(bucket_id, []).extend(dest for _, dest in add)

    def list_jobs_hardware(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=name, unit_label="minute", unit_cost_micro_usd=rate)
                for name, rate in launch.PRICES.items()]

    def run_job(self, **kwargs: Any) -> Any:
        self._note("run_job")
        self.calls.append(kwargs)
        if self.run_job_body is not None:
            return self.run_job_body(**kwargs)
        return self.job


def _records(ledger: Path) -> list[dict[str, Any]]:
    jobs = ledger / launch.JOBS_DIR
    paths = sorted(jobs.glob("*.json")) if jobs.is_dir() else []
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def _append(path: Path, record: dict[str, object]) -> None:
    launch.append_jsonl(path, record)


def _spend(
    run_id: str, *, rate: int, duration: int, charge: int, latency: int | None = 0
) -> dict[str, object]:
    return {
        "utc": UTC,
        "run_id": run_id,
        "hf_job_id": "job-" + run_id[-8:],
        "flavor": "cpu-basic",
        "rate_microusd_per_minute": rate,
        "duration_seconds": duration,
        "queue_latency_seconds": latency,
        "charge_cents": charge,
    }


def _ledger(
    tmp_path: Path,
    *,
    credit: tuple[int, int] | None = None,
    spends: tuple[dict[str, object], ...] = (),
    upload: bool = True,
) -> Path:
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    if upload:
        _append(
            ledger / launch.UPLOADS,
            {
                "utc": UTC,
                "repo_id": SETTINGS.code_repo,
                "hub_commit_sha": HUB_COMMIT,
                "source_sha": SOURCE_SHA,
                "archive_sha256": ARCHIVE_SHA,
                "parent_commit": "0" * 40,
                "files": [*load_checker(REPO_ROOT / "quantlab" / "protected.py").checked_files(), "quantlab/protected.py"],
            },
        )
    for spend in spends:
        _append(ledger / launch.SPEND, spend)
    if credit is not None:
        credit_cents, watermark = credit
        _append(
            ledger / launch.CREDIT,
            {"utc": UTC, "credit_cents": credit_cents, "spend_watermark_cents": watermark},
        )
    return ledger


def _check(ledger: Path, *, timeout: int, rate: int) -> launch.SpendBound:
    spends = launch.read_spends(ledger)
    bound = launch.spend_bound(
        spends,
        launch.latest_credit(ledger),
        timeout_seconds=timeout,
        rate_microusd_per_minute=rate,
    )
    launch.check_spend(bound)
    return bound


def _refused(ledger: Path, *, timeout: int, rate: int, charge: int, bound: int) -> None:
    message = f"maximum charge {charge} cents exceeds the remaining {bound} cents"
    with pytest.raises(launch.LaunchRefused, match=re.escape(message)):
        _check(ledger, timeout=timeout, rate=rate)


# --- arithmetic --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "rate", "cents"),
    [
        (0, 167, 0),
        (1, 1, 1),
        (2400, 167, 1),
        (600, CENT_PER_SECOND, 600),
        (3, HALF_CENT_PER_SECOND, 2),
        (3001, HALF_CENT_PER_SECOND, 1501),
    ],
)
def test_charge_is_rounded_up_to_the_next_cent(seconds: int, rate: int, cents: int) -> None:
    assert launch.charge_cents(seconds, rate) == cents


def test_plumbing_spec_maximum_charge_is_one_cent() -> None:
    spec = SPECS["plumbing"]
    seconds = spec.timeout_seconds + launch.DEFAULT_QUEUE_LATENCY_SECONDS
    assert launch.charge_cents(seconds, spec.rate_microusd_per_minute) == 1


# --- spend bound: both branches of the min -----------------------------------------------------

def _credit_binding(tmp_path: Path) -> Path:
    """Spent 1000, credit 2000 at watermark 500: credit room 1500, ceiling room 4500."""
    spend = _spend("20261023T000001Z-0000000a", rate=CENT_PER_SECOND, duration=1000, charge=1000)
    return _ledger(tmp_path, credit=(2000, 500), spends=(spend,))


def _ceiling_binding(tmp_path: Path) -> Path:
    """Spent 5000, credit 10000 at watermark 5000: credit room 10000, ceiling room 500."""
    spend = _spend("20261023T000001Z-0000000b", rate=CENT_PER_SECOND, duration=5000, charge=5000)
    return _ledger(tmp_path, credit=(10000, 5000), spends=(spend,))


def test_credit_branch_exactly_at_the_bound_is_accepted(tmp_path: Path) -> None:
    bound = _check(_credit_binding(tmp_path), timeout=1500, rate=CENT_PER_SECOND)
    assert (bound.max_charge_cents, bound.bound_cents) == (1500, 1500)
    assert (bound.queue_latency_seconds, bound.queue_latency_recorded) == (0, True)


def test_credit_branch_one_cent_above_the_bound_is_refused(tmp_path: Path) -> None:
    ledger = _credit_binding(tmp_path)
    _refused(ledger, timeout=1501, rate=CENT_PER_SECOND, charge=1501, bound=1500)


def test_ceiling_branch_exactly_at_the_bound_is_accepted(tmp_path: Path) -> None:
    bound = _check(_ceiling_binding(tmp_path), timeout=500, rate=CENT_PER_SECOND)
    assert (bound.max_charge_cents, bound.bound_cents) == (500, 500)


def test_ceiling_branch_one_cent_above_the_bound_is_refused(tmp_path: Path) -> None:
    ledger = _ceiling_binding(tmp_path)
    _refused(ledger, timeout=501, rate=CENT_PER_SECOND, charge=501, bound=500)


def test_fractional_charge_whose_floor_fits_is_refused(tmp_path: Path) -> None:
    """1500.5 cents: the floor (1500) fits the bound of 1500, the ceiling (1501) does not."""
    ledger = _credit_binding(tmp_path)
    _refused(ledger, timeout=3001, rate=HALF_CENT_PER_SECOND, charge=1501, bound=1500)
    bound = _check(ledger, timeout=3000, rate=HALF_CENT_PER_SECOND)
    assert bound.max_charge_cents == 1500


def test_recorded_fractional_spend_counts_as_the_next_cent(tmp_path: Path) -> None:
    """2001 s at half a cent per second is 1000.5 cents, recorded and counted as 1001."""
    spend = _spend("20261023T000001Z-0000000c", rate=HALF_CENT_PER_SECOND, duration=2001, charge=1001)
    ledger = _ledger(tmp_path, credit=(2000, 0), spends=(spend,))
    bound = _check(ledger, timeout=999, rate=CENT_PER_SECOND)
    assert (bound.spend_so_far_cents, bound.bound_cents) == (1001, 999)
    _refused(ledger, timeout=1000, rate=CENT_PER_SECOND, charge=1000, bound=999)


def test_spend_past_the_confirmed_credit_is_refused(tmp_path: Path) -> None:
    spend = _spend("20261023T000001Z-0000000d", rate=CENT_PER_SECOND, duration=150, charge=150)
    ledger = _ledger(tmp_path, credit=(100, 0), spends=(spend,))
    _refused(ledger, timeout=1, rate=CENT_PER_SECOND, charge=1, bound=-50)


def test_no_credit_confirmation_is_refused(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    with pytest.raises(launch.LaunchRefused, match="^no owner credit confirmation in credit.jsonl$"):
        _check(ledger, timeout=1, rate=1)


def test_latest_credit_confirmation_is_used(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(5, 0))
    _append(ledger / launch.CREDIT, {"utc": UTC, "credit_cents": 700, "spend_watermark_cents": 0})
    assert launch.latest_credit(ledger).credit_cents == 700


def test_watermark_above_the_recorded_spend_is_refused(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(1000, 1))
    with pytest.raises(launch.LaunchRefused, match="watermark is above the spend"):
        _check(ledger, timeout=1, rate=1)


def test_queue_latency_defaults_to_ten_minutes(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(10000, 0))
    bound = _check(ledger, timeout=4900, rate=CENT_PER_SECOND)
    assert (bound.queue_latency_seconds, bound.queue_latency_recorded) == (600, False)
    assert (bound.max_charge_cents, bound.bound_cents) == (5500, 5500)
    _refused(ledger, timeout=4901, rate=CENT_PER_SECOND, charge=5501, bound=5500)


def test_largest_recorded_queue_latency_is_used(tmp_path: Path) -> None:
    spends = (
        _spend("20261023T000001Z-0000000e", rate=1, duration=1, charge=1, latency=90),
        _spend("20261023T000002Z-0000000f", rate=1, duration=1, charge=1, latency=None),
        _spend("20261023T000003Z-00000010", rate=1, duration=1, charge=1, latency=30),
    )
    bound = _check(_ledger(tmp_path, credit=(1000, 0), spends=spends), timeout=10, rate=1)
    assert (bound.queue_latency_seconds, bound.queue_latency_recorded) == (90, True)


def test_spend_line_rounded_down_is_refused(tmp_path: Path) -> None:
    spend = _spend("20261023T000001Z-00000011", rate=HALF_CENT_PER_SECOND, duration=3, charge=1)
    ledger = _ledger(tmp_path, credit=(1000, 0), spends=(spend,))
    with pytest.raises(launch.LaunchRefused, match="not duration x rate rounded up"):
        launch.read_spends(ledger)


def test_spend_line_recorded_twice_is_refused(tmp_path: Path) -> None:
    spend = _spend("20261023T000001Z-00000012", rate=1, duration=1, charge=1)
    ledger = _ledger(tmp_path, credit=(1000, 0), spends=(spend, spend))
    with pytest.raises(launch.LaunchRefused, match="more than once"):
        launch.read_spends(ledger)


# --- jobs.toml ---------------------------------------------------------------------------------


def test_plumbing_spec() -> None:
    assert (SETTINGS.code_repo, SETTINGS.runs_bucket, SETTINGS.runs_prefix) == (
        "gtm-k/quantization-cloudrun",
        "gtm-k/cloud32-v2-runs",
        "cloud32-v2",
    )
    assert "plumbing" in SPECS
    spec = SPECS["plumbing"]
    assert (spec.kind, spec.entry, spec.args) == (
        "plumbing",
        "cloudrun",
        ("plumbing", "--check", "basic"),
    )
    assert (spec.flavor, spec.timeout_seconds, spec.rate_microusd_per_minute) == (
        "cpu-basic",
        900,
        167,
    )
    model = next(m for m in spec.mounts if m.name == "model")
    runs = next(m for m in spec.mounts if m.name == "runs-ro")
    assert (model.type, model.source, model.revision, model.path) == (
        "model",
        "Qwen/Qwen3-0.6B",
        "c1899de289a04d12100db370d81485cdf75e47ca",
        None,
    )
    assert (runs.type, runs.source, runs.path, runs.revision) == (
        "bucket",
        "gtm-k/cloud32-v2-runs",
        "cloud32-v2/_plumbing-ro",
        None,
    )


def _jobs_file(tmp_path: Path, old: str, new: str) -> Path:
    text = launch.JOBS_FILE.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "jobs.toml"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return path


RUNS_RO_READ_ONLY = 'mount_path = "/inputs/runs-ro"\nread_only = true'
RUNS_RO_SOURCE = 'source = "gtm-k/cloud32-v2-runs"'
MODEL_REVISION_LINE = 'revision = "c1899de289a04d12100db370d81485cdf75e47ca"'


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (RUNS_RO_READ_ONLY, RUNS_RO_READ_ONLY.replace("true", "false"), "must be read_only = true"),
        (RUNS_RO_SOURCE, RUNS_RO_SOURCE.replace("gtm-k/cloud32-v2-runs", "owner/other"), "runs bucket"),
        ('mount_path = "/inputs/model"', 'mount_path = "/outputs/run/model"', "must not overlap"),
        (MODEL_REVISION_LINE, 'revision = "main"', "40-hex revision"),
        ('kind = "plumbing"', 'kind = "unknown"', "kind must be one of"),
        ('workdir = "/tmp/cloudrun"', 'workdir = "tmp/cloudrun"', "absolute container path"),
        ('name = "runs-ro"', 'name = "model"', "mount names must be unique"),
    ],
)
def test_jobs_file_refusals(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(launch.LaunchRefused, match=message):
        launch.load_jobs(_jobs_file(tmp_path, old, new))


# --- launch: lookups, dry run and refusals -----------------------------------------------------


def _launch(ledger: Path, token_file: Path | None, **kwargs: Any) -> dict[str, object]:
    return launch.launch(
        "plumbing", revision=HUB_COMMIT, ledger_dir=ledger, token_file=token_file, **kwargs
    )


def _ledger_files(ledger: Path) -> dict[str, bytes]:
    return {
        path.relative_to(ledger).as_posix(): path.read_bytes()
        for path in sorted(ledger.rglob("*"))
        if path.is_file()
    }


def _token_file(tmp_path: Path, text: str = TOKEN_VALUE + "\n") -> Path:
    path = tmp_path / "secrets" / "job_token"
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_dry_run_prints_the_spec_and_makes_no_hub_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = _ledger(tmp_path, credit=(1, 0))
    before = _ledger_files(ledger)
    hub = FakeHub()
    resolved = _launch(ledger, tmp_path / "no-such-token-file", dry_run=True, hub=hub)
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(json.dumps(resolved))
    assert hub.events == [] and _ledger_files(ledger) == before
    assert printed["hf_job_id"] is None and printed["spec"] == "plumbing"
    assert printed["state"] is None
    assert (printed["source_sha"], printed["archive_sha256"]) == (SOURCE_SHA, ARCHIVE_SHA)
    assert printed["spend_bound"]["max_charge_cents"] == 1
    assert printed["spend_bound"]["bound_cents"] == 1
    assert printed["secret_names"] == ["HF_TOKEN"]
    assert launch.SECRET_NAME not in printed["env"]
    run_id = printed["run_id"]
    assert printed["prefixes"] == [
        {
            "bucket": RUNS,
            "prefix": prefix,
            "keep": prefix + "/.keep",
            "had_file": None,
            "created": None,
            "action": "check; create the .keep file if the prefix holds no file",
        }
        for prefix in (RUNS_RO, f"cloud32-v2/{run_id}")
    ]


def test_main_dry_run_needs_no_hub_and_no_token_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = _ledger(tmp_path, credit=(1, 0))
    argv = ["plumbing", "--revision", HUB_COMMIT, "--ledger-dir", str(ledger), "--dry-run"]
    assert launch.main(argv, install_hooks=False) == 0
    assert json.loads(capsys.readouterr().out)["timeout_overridden"] is False


def test_timeout_override_enters_the_bound_and_the_spec(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(1, 0))
    resolved = _launch(ledger, None, dry_run=True, timeout_seconds=600)
    assert (resolved["timeout_seconds"], resolved["timeout_overridden"]) == (600, True)
    with pytest.raises(launch.LaunchRefused, match="positive number of seconds"):
        _launch(ledger, None, dry_run=True, timeout_seconds=0)


def test_launch_refused_when_the_bound_refuses(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(0, 0))
    hub = FakeHub()
    with pytest.raises(launch.LaunchRefused, match="maximum charge 1 cents exceeds the remaining 0"):
        _launch(ledger, tmp_path / "no-such-token-file", hub=hub)
    assert hub.events == [] and _records(ledger) == []


def test_launch_without_credit_is_refused_before_the_token_file_is_read(tmp_path: Path) -> None:
    hub = FakeHub()
    with pytest.raises(launch.LaunchRefused, match="no owner credit confirmation"):
        _launch(_ledger(tmp_path), tmp_path / "no-such-token-file", hub=hub)
    assert hub.events == []


def test_unknown_revision_is_refused(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    with pytest.raises(launch.LaunchRefused, match="not a Hub commit recorded in uploads.jsonl"):
        launch.launch("plumbing", revision="4" * 40, ledger_dir=ledger, token_file=None, dry_run=True)
    with pytest.raises(launch.LaunchRefused, match="40-character lowercase hex"):
        launch.launch("plumbing", revision="HEAD", ledger_dir=ledger, token_file=None, dry_run=True)


def test_conflicting_upload_records_are_refused(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    _append(
        ledger / launch.UPLOADS,
        {
            "utc": UTC,
            "repo_id": SETTINGS.code_repo,
            "hub_commit_sha": HUB_COMMIT,
            "source_sha": "5" * 40,
            "archive_sha256": ARCHIVE_SHA,
        },
    )
    with pytest.raises(launch.LaunchRefused, match="conflicting records"):
        _launch(ledger, None, dry_run=True)


def test_upload_to_another_repo_is_refused(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0), upload=False)
    _append(
        ledger / launch.UPLOADS,
        {
            "utc": UTC,
            "repo_id": "owner/other-repo",
            "hub_commit_sha": HUB_COMMIT,
            "source_sha": SOURCE_SHA,
            "archive_sha256": ARCHIVE_SHA,
        },
    )
    with pytest.raises(launch.LaunchRefused, match="another repo"):
        _launch(ledger, None, dry_run=True)


def test_unknown_spec_is_refused(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    with pytest.raises(launch.LaunchRefused, match="unknown spec; jobs.toml holds:"):
        launch.launch("encode", revision=HUB_COMMIT, ledger_dir=ledger, token_file=None, dry_run=True)


def test_run_ids_are_utc_time_plus_eight_hex() -> None:
    first, second = launch.new_run_id(), launch.new_run_id()
    assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}", first)
    assert first != second


# --- launch: submission and the secret ---------------------------------------------------------


def test_launch_submits_one_attempt_with_the_only_secret(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    hub = FakeHub()
    record = _launch(ledger, _token_file(tmp_path), hub=hub)
    (call,) = hub.calls
    assert call["secrets"] == {"HF_TOKEN": TOKEN_VALUE}
    assert call["attempts"] == 1
    assert "token" not in call
    assert call["image"] == runtime.IMAGE
    assert (call["flavor"], call["timeout"]) == ("cpu-basic", 900)
    run_id = record["run_id"]
    assert isinstance(run_id, str)
    expected_env = bootstrap.job_environment(
        launch.REPO_ROOT, revision=HUB_COMMIT, archive_sha256=ARCHIVE_SHA, source_sha=SOURCE_SHA
    )
    assert call["env"] == expected_env and "HF_TOKEN" not in call["env"]
    args = record["args"]
    assert isinstance(args, list)
    expected_command = bootstrap.job_command(
        SETTINGS.code_repo, workdir=SPECS["plumbing"].workdir, entry="cloudrun", args=args
    )
    assert call["command"][:3] == expected_command[:3]
    assert call["command"][4:] == expected_command[4:]
    assert repr(expected_command[3]) in call["command"][3]
    assert "os.environ.pop('HF_ENDPOINT', None)" in call["command"][3]
    assert args[:3] == ["plumbing", "--check", "basic"]
    assert args[args.index("--run-id") + 1] == run_id
    assert args[args.index("--hub-commit-sha") + 1] == HUB_COMMIT
    writable = [volume for volume in call["volumes"] if volume.read_only is False]
    assert len(writable) == 1
    (own,) = writable
    assert (own.type, own.source, own.path, own.mount_path) == (
        "bucket",
        RUNS,
        f"cloud32-v2/{run_id}",
        "/outputs/run",
    )
    assert all(volume.read_only is True for volume in call["volumes"] if volume is not own)
    assert len(call["volumes"]) == len(SPECS["plumbing"].mounts) + 1
    assert capsys.readouterr().out.splitlines() == [JOB_ID, JOB_URL]


def test_token_value_never_appears(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    hub = FakeHub()
    record = _launch(ledger, _token_file(tmp_path), hub=hub)
    captured = capsys.readouterr()
    assert TOKEN_VALUE not in captured.out and TOKEN_VALUE not in captured.err
    files = _ledger_files(ledger)
    assert f"jobs/{record['run_id']}.json" in files
    for name, data in files.items():
        assert TOKEN_VALUE.encode() not in data, name
    assert TOKEN_VALUE not in json.dumps(record)
    (call,) = hub.calls
    assert TOKEN_VALUE not in json.dumps(call["command"]) + json.dumps(call["env"])
    assert list(call["secrets"]) == ["HF_TOKEN"]


def test_submitted_record_holds_the_job_mapping(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    record = _launch(ledger, _token_file(tmp_path), hub=FakeHub())
    (saved,) = _records(ledger)
    assert saved == json.loads(json.dumps(record))
    assert saved["state"] == launch.SUBMITTED
    assert (saved["hf_job_id"], saved["job_url"]) == (JOB_ID, JOB_URL)
    assert (saved["hub_commit_sha"], saved["source_sha"], saved["archive_sha256"]) == (
        HUB_COMMIT,
        SOURCE_SHA,
        ARCHIVE_SHA,
    )
    assert saved["lock_sha256"] == runtime.JOB_LOCK_SHA256
    assert saved["image_digest"] == runtime.IMAGE_DIGEST
    assert not [p for p in (ledger / launch.JOBS_DIR).iterdir() if not p.name.endswith(".json")]


def test_next_launch_waits_for_the_spend_record(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    token = _token_file(tmp_path)
    first = _launch(ledger, token, hub=FakeHub())
    hub = FakeHub()
    with pytest.raises(launch.LaunchRefused, match="no spend record yet"):
        _launch(ledger, token, hub=hub)
    assert hub.events == []
    run_id = first["run_id"]
    assert isinstance(run_id, str)
    spend = launch.record_spend(ledger, run_id, duration_seconds=301, queue_latency_seconds=42, outcome="completed")
    assert spend["charge_cents"] == 1 and spend["hf_job_id"] == JOB_ID
    assert spend["rate_microusd_per_minute"] == 167
    _launch(ledger, token, hub=hub)
    assert len(hub.calls) == 1
    with pytest.raises(launch.LaunchRefused, match="already recorded"):
        launch.record_spend(ledger, run_id, duration_seconds=1, queue_latency_seconds=None, outcome="completed")


def test_record_spend_requires_an_outcome(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    first = _launch(ledger, _token_file(tmp_path), hub=FakeHub())
    run_id = str(first["run_id"])
    with pytest.raises(TypeError, match="required keyword-only argument: 'outcome'"):
        launch.record_spend(  # type: ignore[call-arg]  # Prove the required keyword at runtime.
            ledger, run_id, duration_seconds=60, queue_latency_seconds=0)
    assert launch.read_spends(ledger) == [], "missing outcome must not clear outstanding spend"
    assert launch.read_jsonl(ledger / "outcomes.jsonl") == []


@pytest.mark.parametrize("outcome", [None, "unknown", "running"])
def test_record_spend_refuses_an_unknown_outcome(tmp_path: Path, outcome: Any) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    first = _launch(ledger, _token_file(tmp_path), hub=FakeHub())
    with pytest.raises(launch.LaunchRefused, match="unknown job outcome"):
        launch.record_spend(ledger, str(first["run_id"]), duration_seconds=60,
                            queue_latency_seconds=0, outcome=outcome)
    assert launch.read_spends(ledger) == []
    assert launch.read_jsonl(ledger / "outcomes.jsonl") == []


def test_no_receipt_failure_requires_one_ssh_relaunch(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    token = _token_file(tmp_path)
    first = _launch(ledger, token, hub=FakeHub())
    run_id = str(first["run_id"])
    assert launch.read_jsonl(ledger / "outcomes.jsonl") == []
    launch.record_spend(ledger, run_id, duration_seconds=60, queue_latency_seconds=0, outcome="failed")
    outcomes = launch.read_jsonl(ledger / "outcomes.jsonl")
    assert len(outcomes) == 1 and outcomes[0]["outcome"] == "failed", \
        "spend settlement must persist the failed outcome without a receipt"
    assert not (ledger / "pulls.jsonl").exists(), "failure is settled without a receipt or pull"
    with pytest.raises(launch.LaunchRefused, match="failed stages require"):
        _launch(ledger, token, hub=FakeHub())
    with pytest.raises(launch.LaunchRefused, match="--ssh"):
        _launch(ledger, token, hub=FakeHub(), relaunch_of=run_id)
    retry = _launch(ledger, token, hub=FakeHub(), relaunch_of=run_id, ssh=True)
    assert retry["relaunch_of"] == run_id and retry["ssh"] is True
    launch.record_spend(ledger, str(retry["run_id"]), duration_seconds=60,
                        queue_latency_seconds=0, outcome="failed")
    with pytest.raises(launch.LaunchRefused, match="relaunch only once"):
        _launch(ledger, token, hub=FakeHub(), relaunch_of=run_id, ssh=True)


def test_completed_run_can_launch_its_spec_again(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    token = _token_file(tmp_path)
    first = _launch(ledger, token, hub=FakeHub())
    launch.record_spend(ledger, str(first["run_id"]), duration_seconds=60,
                        queue_latency_seconds=0, outcome="completed")
    second = _launch(ledger, token, hub=FakeHub())
    assert second["run_id"] != first["run_id"] and second["relaunch_of"] is None


def _failed_then_relaunched(ledger: Path, token: Path, relaunch_outcome: str) -> tuple[str, str]:
    first = str(_launch(ledger, token, hub=FakeHub())["run_id"])
    launch.record_spend(ledger, first, duration_seconds=60, queue_latency_seconds=0, outcome="failed")
    retry = str(_launch(ledger, token, hub=FakeHub(), relaunch_of=first, ssh=True)["run_id"])
    launch.record_spend(ledger, retry, duration_seconds=60, queue_latency_seconds=0, outcome=relaunch_outcome)
    return first, retry


@pytest.mark.parametrize("outcome", ["completed", "probe-result"])
def test_a_completed_relaunch_lets_the_spec_launch_again(tmp_path: Path, outcome: str) -> None:
    # The real ledger shape: plumbing failed in install, its relaunch completed, and P8b must recheck it.
    ledger = _ledger(tmp_path, credit=(100, 0))
    token = _token_file(tmp_path)
    first, _ = _failed_then_relaunched(ledger, token, outcome)
    again = _launch(ledger, token, hub=FakeHub())
    assert again["relaunch_of"] is None and again["ssh"] is False
    assert launch.read_job_record(launch.job_record_path(ledger, str(again["run_id"])))["state"] == launch.SUBMITTED
    launch.record_spend(ledger, str(again["run_id"]), duration_seconds=60, queue_latency_seconds=0, outcome="completed")
    with pytest.raises(launch.LaunchRefused, match="relaunch only once"):
        _launch(ledger, token, hub=FakeHub(), relaunch_of=first, ssh=True)


@pytest.mark.parametrize("outcome", ["failed", "timeout", "cancelled"])
def test_a_failed_relaunch_still_stops_the_spec(tmp_path: Path, outcome: str) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    token = _token_file(tmp_path)
    first, retry = _failed_then_relaunched(ledger, token, outcome)
    with pytest.raises(launch.LaunchRefused, match="failed stages require"):
        _launch(ledger, token, hub=FakeHub())
    for run in (first, retry):
        with pytest.raises(launch.LaunchRefused, match="relaunch"):
            _launch(ledger, token, hub=FakeHub(), relaunch_of=run, ssh=True)


def test_a_new_failure_after_a_resolved_one_needs_its_own_relaunch(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    token = _token_file(tmp_path)
    _failed_then_relaunched(ledger, token, "completed")
    later = str(_launch(ledger, token, hub=FakeHub())["run_id"])
    launch.record_spend(ledger, later, duration_seconds=60, queue_latency_seconds=0, outcome="failed")
    with pytest.raises(launch.LaunchRefused, match="failed stages require"):
        _launch(ledger, token, hub=FakeHub())
    retry = str(_launch(ledger, token, hub=FakeHub(), relaunch_of=later, ssh=True)["run_id"])
    launch.record_spend(ledger, retry, duration_seconds=60, queue_latency_seconds=0, outcome="completed")
    assert _launch(ledger, token, hub=FakeHub())["relaunch_of"] is None


def _failed_record(ledger: Path, run_id: str, spec: str, **fields: Any) -> None:
    launch._create_record(launch.job_record_path(ledger, run_id), {
        "run_id": run_id, "spec": spec, "state": launch.SUBMITTED, "outcome": "failed", **fields})


def test_only_a_relaunch_of_that_run_on_that_spec_resolves_a_failure(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    first, other = "20261031T000000Z-12345678", "20261031T000001Z-87654321"
    _failed_record(ledger, first, "plumbing")
    _failed_record(ledger, other, "plumbing-gpu")
    done = {"state": launch.SUBMITTED, "outcome": "completed"}
    launch._create_record(launch.job_record_path(ledger, "20261031T000002Z-11111111"), {
        "run_id": "20261031T000002Z-11111111", "spec": "plumbing", "relaunch_of": other, **done})
    launch._create_record(launch.job_record_path(ledger, "20261031T000003Z-22222222"), {
        "run_id": "20261031T000003Z-22222222", "spec": "plumbing-gpu", "relaunch_of": first, **done})
    assert launch.ordinary_launch_refusal(ledger, "plumbing") == "failed stages require --relaunch-of and --ssh"


def test_a_failed_relaunch_never_resolves_its_parent(tmp_path: Path) -> None:
    # check_relaunch refuses this chain at launch; the ledger reader must still not accept it.
    ledger = _ledger(tmp_path)
    first, second, third = "20261031T000000Z-12345678", "20261031T000001Z-87654321", "20261031T000002Z-11111111"
    _failed_record(ledger, first, "plumbing")
    _failed_record(ledger, second, "plumbing", relaunch_of=first)
    launch._create_record(launch.job_record_path(ledger, third), {
        "run_id": third, "spec": "plumbing", "relaunch_of": second, "state": launch.SUBMITTED, "outcome": "completed"})
    assert launch.ordinary_launch_refusal(ledger, "plumbing") == "failed stages require --relaunch-of and --ssh"


def test_an_outcome_row_outranks_the_outcome_in_the_job_record(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    run_id = "20261031T000000Z-12345678"
    _failed_record(ledger, run_id, "plumbing")
    assert launch.ordinary_launch_refusal(ledger, "plumbing") == "failed stages require --relaunch-of and --ssh"
    launch.append_jsonl(ledger / "outcomes.jsonl", {"run_id": run_id, "outcome": "completed"})
    assert launch.ordinary_launch_refusal(ledger, "plumbing") is None


def test_an_ordinary_completed_run_does_not_resolve_a_failure(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    launch._create_record(launch.job_record_path(ledger, "20261031T000000Z-12345678"), {
        "spec": "plumbing", "state": launch.SUBMITTED, "outcome": "failed"})
    launch._create_record(launch.job_record_path(ledger, "20261031T000001Z-87654321"), {
        "run_id": "20261031T000001Z-87654321", "spec": "plumbing", "state": launch.SUBMITTED, "outcome": "completed"})
    assert launch.ordinary_launch_refusal(ledger, "plumbing") == "failed stages require --relaunch-of and --ssh"


def test_an_unsubmitted_or_unsettled_relaunch_does_not_resolve_a_failure(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    first = "20261031T000000Z-12345678"
    _failed_record(ledger, first, "plumbing")
    unsubmitted = "20261031T000001Z-87654321"
    launch._create_record(launch.job_record_path(ledger, unsubmitted), {
        "run_id": unsubmitted, "spec": "plumbing", "relaunch_of": first,
        "state": launch.NOT_SUBMITTED, "outcome": "completed"})
    assert launch.ordinary_launch_refusal(ledger, "plumbing") == "failed stages require --relaunch-of and --ssh"
    unsettled = "20261031T000002Z-11111111"
    launch._create_record(launch.job_record_path(ledger, unsettled), {
        "run_id": unsettled, "spec": "plumbing", "relaunch_of": first, "state": launch.SUBMITTED})
    reason = launch.ordinary_launch_refusal(ledger, "plumbing")
    assert reason is not None and "no known outcome" in reason


def test_the_latest_outcome_row_of_a_relaunch_decides(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    token = _token_file(tmp_path)
    _, retry = _failed_then_relaunched(ledger, token, "completed")
    assert launch.ordinary_launch_refusal(ledger, "plumbing") is None
    launch.append_jsonl(ledger / "outcomes.jsonl", {"run_id": retry, "outcome": "failed"})
    assert launch.ordinary_launch_refusal(ledger, "plumbing") == "failed stages require --relaunch-of and --ssh"


def test_record_credit_takes_the_spend_so_far_as_watermark(tmp_path: Path) -> None:
    spend = _spend("20261023T000001Z-00000013", rate=CENT_PER_SECOND, duration=7, charge=7)
    ledger = _ledger(tmp_path, spends=(spend,))
    line = launch.record_credit(ledger, 4200, utc=UTC)
    assert line == {"utc": UTC, "credit_cents": 4200, "spend_watermark_cents": 7}
    assert launch.latest_credit(ledger) == launch.Credit(UTC, 4200, 7)
    with pytest.raises(launch.LaunchRefused, match="credit_cents is not a non-negative integer"):
        launch.record_credit(ledger, -1)


@pytest.mark.parametrize("text", ["", "\n", TOKEN_VALUE + " " + TOKEN_VALUE])
def test_malformed_token_file_is_refused_before_any_record(tmp_path: Path, text: str) -> None:
    hub = FakeHub()
    ledger = _ledger(tmp_path, credit=(100, 0))
    with pytest.raises(launch.LaunchRefused, match="^token file must hold exactly one token$"):
        _launch(ledger, _token_file(tmp_path, text), hub=hub)
    assert hub.events == [] and _records(ledger) == []


def test_main_needs_a_token_file_for_a_real_launch(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    with pytest.raises(SystemExit) as stop:
        argv = ["plumbing", "--revision", HUB_COMMIT, "--ledger-dir", str(ledger)]
        launch.main(argv, install_hooks=False)
    assert stop.value.code == 2


def test_main_launches_with_an_injected_hub(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    hub = FakeHub()
    argv = [
        "plumbing",
        "--revision",
        HUB_COMMIT,
        "--ledger-dir",
        str(ledger),
        "--token-file",
        str(_token_file(tmp_path)),
    ]
    assert launch.main(argv, hub=hub, install_hooks=False) == 0
    assert len(hub.calls) == 1
    assert capsys.readouterr().out.splitlines() == [JOB_ID, JOB_URL]


def test_code_directory_matches_the_bootstrap() -> None:
    source = inspect.getsource(bootstrap._bootstrap_main)
    assert f'code = workdir / "{launch.CODE_DIR}"' in source


# --- C1, R1, R3: failure output never shows the token (real child process, real hooks) ---------

# The child runs launch.main with an injected fake hub whose run_job fails in the given mode. Off
# Windows it stands in the launcher's process identity (the real one uses the Windows API).
_CHILD = r'''
import os
import sys
import threading
import time
from types import SimpleNamespace

from cloudrun.launcher import launch

ledger, token_file, mode = sys.argv[1:4]
job = SimpleNamespace(id="job-0001", url="https://huggingface.co/jobs/owner/job-0001")
if sys.platform != "win32":
    launch.current_identity = lambda: {"pid": os.getpid(), "host": launch.host_name(), "start": 12345}


class Volume:
    def __init__(self, **fields):
        self.__dict__.update(fields)


def run_job(**kwargs):
    secret = repr(kwargs["secrets"])
    token = kwargs["secrets"]["HF_TOKEN"]
    half = len(token) // 2
    if mode == "message":
        raise RuntimeError(secret)
    if mode == "accept-fail":
        raise RuntimeError("connection reset after the job was accepted")
    if mode == "cause":
        raise RuntimeError("submission failed") from ValueError(secret)
    if mode == "context":
        try:
            raise ValueError(secret)
        except ValueError:
            raise RuntimeError("submission failed")
    if mode == "suffix":
        raise RuntimeError("tail " + token[-12:])
    if mode == "prefix":
        raise RuntimeError("head " + token[:12])
    if mode == "middle":
        raise RuntimeError("mid " + token[14:22])
    if mode == "split":
        raise RuntimeError("second half " + token[half:]) from ValueError("first half " + token[:half])
    if mode == "thread":
        def fail():
            raise RuntimeError(secret)
        worker = threading.Thread(target=fail, name="hub-worker")
        worker.start()
        worker.join()
        return job
    if mode.startswith("late-"):
        def fail_late():
            # Fails only once the main thread has finished: Python is then waiting for this thread.
            while threading.main_thread().is_alive():
                time.sleep(0.01)
            raise RuntimeError("late worker " + secret)
        threading.Thread(target=fail_late, name="late-worker").start()
    if mode == "late-thread":
        return job
    if mode == "late-exit42":
        raise SystemExit(42)
    if mode == "late-error":
        raise RuntimeError("main failed " + secret)
    if mode in ("late-interrupt", "interrupt"):
        raise KeyboardInterrupt
    if mode == "pattern":
        raise RuntimeError("Authorization: Bearer " + "h" + "f_" + "OtherCredential" * 2)
    if mode == "warning":
        import warnings

        warnings.warn("client warning " + secret, UserWarning, stacklevel=1)
    return job


if mode == "order":
    original = launch.read_token

    def read_token(path):
        installed = (
            sys.excepthook == launch.REDACTOR.excepthook
            and threading.excepthook == launch.REDACTOR.thread_excepthook
        )
        print("HOOKS-INSTALLED " + str(installed), flush=True)
        return original(path)

    launch.read_token = read_token

hub = SimpleNamespace(
    Volume=Volume,
    run_job=run_job,
    list_jobs_hardware=lambda: [SimpleNamespace(name="cpu-basic", unit_label="minute", unit_cost_micro_usd=167)],
    list_bucket_tree=lambda bucket_id, prefix=None, recursive=None: iter(()),
    batch_bucket_files=lambda bucket_id, add=None: None,
)
argv = ["plumbing", "--revision", "1" * 40, "--ledger-dir", ledger, "--token-file", token_file]
sys.exit(launch.main(argv, hub=hub))
'''


def _child(tmp_path: Path, mode: str) -> tuple[int, str, str, Path]:
    ledger = _ledger(tmp_path, credit=(100, 0))
    result = run_python("-B", "-c", _CHILD, str(ledger), str(_token_file(tmp_path)), mode)
    return result.returncode, result.stdout, result.stderr, ledger


@pytest.mark.parametrize(
    ("mode", "marker"),
    [
        ("message", "RuntimeError: {'HF_TOKEN': '[REDACTED]'}"),
        ("cause", "The above exception was the direct cause of the following exception"),
        ("context", "During handling of the above exception, another exception occurred"),
    ],
)
def test_client_exception_output_never_shows_the_token(
    tmp_path: Path, mode: str, marker: str
) -> None:
    code, stdout, stderr, ledger = _child(tmp_path, mode)
    assert code == 1
    assert TOKEN_VALUE not in stdout + stderr
    assert "Traceback (most recent call last)" in stderr and marker in stderr
    assert launch.REDACTED in stderr
    (record,) = _records(ledger)
    assert record["state"] == launch.SUBMITTING


HALF = len(TOKEN_VALUE) // 2
FRAGMENTS = {
    "suffix": [TOKEN_VALUE[-12:]],
    "prefix": [TOKEN_VALUE[:12]],
    "middle": [TOKEN_VALUE[14:22]],
    "split": [TOKEN_VALUE[:HALF], TOKEN_VALUE[HALF:]],
}


@pytest.mark.parametrize("mode", sorted(FRAGMENTS))
def test_token_fragments_never_show(tmp_path: Path, mode: str) -> None:
    """R1: the last 12, the first 12, a middle 8 characters, and a token split over two lines."""
    code, stdout, stderr, _ = _child(tmp_path, mode)
    assert code == 1
    assert "Traceback (most recent call last)" in stderr and launch.REDACTED in stderr
    for fragment in FRAGMENTS[mode]:
        assert fragment not in stdout + stderr
    if mode == "split":
        assert "first half [REDACTED]" in stderr and "second half [REDACTED]" in stderr


def test_fragment_exception_is_unchanged_in_process(tmp_path: Path) -> None:
    def raise_fragment(**kwargs: Any) -> Any:
        raise RuntimeError(kwargs["secrets"]["HF_TOKEN"][-12:])

    with pytest.raises(RuntimeError) as raised:
        _launch(
            _ledger(tmp_path, credit=(100, 0)),
            _token_file(tmp_path),
            hub=FakeHub(run_job=raise_fragment),
        )
    assert str(raised.value) == TOKEN_VALUE[-12:]


def test_redactor_replaces_every_fragment_of_six_or_more_characters() -> None:
    redactor = launch.Redactor()
    redactor.add(TOKEN_VALUE)
    for start in range(len(TOKEN_VALUE) - launch.FRAGMENT_MIN + 1):
        fragment = TOKEN_VALUE[start : start + launch.FRAGMENT_MIN]
        assert redactor.redact(f"<{fragment}>") == f"<{launch.REDACTED}>"
    assert redactor.redact(TOKEN_VALUE[:5]) == TOKEN_VALUE[:5]
    assert redactor.redact(f"x{TOKEN_VALUE}y") == f"x{launch.REDACTED}y"


def test_thread_exception_output_never_shows_the_token(tmp_path: Path) -> None:
    code, stdout, stderr, ledger = _child(tmp_path, "thread")
    assert code == 1
    assert TOKEN_VALUE not in stdout + stderr
    assert "Exception in thread hub-worker" in stderr and launch.REDACTED in stderr
    assert stdout.splitlines() == ["job-0001", "https://huggingface.co/jobs/owner/job-0001"]
    (record,) = _records(ledger)
    assert record["state"] == launch.SUBMITTED


def test_thread_failing_after_main_returned_exits_non_zero(tmp_path: Path) -> None:
    """R3: the worker fails only after the main thread finished; the process still exits 1."""
    code, stdout, stderr, ledger = _child(tmp_path, "late-thread")
    assert code == 1, stderr
    assert TOKEN_VALUE not in stdout + stderr
    assert "Exception in thread late-worker" in stderr and launch.REDACTED in stderr
    assert stdout.splitlines() == ["job-0001", "https://huggingface.co/jobs/owner/job-0001"]
    (record,) = _records(ledger)
    assert record["state"] == launch.SUBMITTED


def test_success_alone_exits_zero(tmp_path: Path) -> None:
    code, stdout, stderr, _ = _child(tmp_path, "success")
    assert code == 0, stderr
    assert stdout.splitlines() == ["job-0001", "https://huggingface.co/jobs/owner/job-0001"]


def test_late_thread_failure_keeps_a_system_exit_status(tmp_path: Path) -> None:
    """V2: SystemExit(42) stays 42 although a worker fails after the main thread ended."""
    code, stdout, stderr, _ = _child(tmp_path, "late-exit42")
    assert code == 42, stderr
    assert "Exception in thread late-worker" in stderr
    assert TOKEN_VALUE not in stdout + stderr


def test_late_thread_failure_keeps_an_uncaught_exception_status(tmp_path: Path) -> None:
    code, stdout, stderr, _ = _child(tmp_path, "late-error")
    assert code == 1, stderr
    assert "RuntimeError: main failed {'HF_TOKEN': '[REDACTED]'}" in stderr
    assert "Exception in thread late-worker" in stderr
    assert TOKEN_VALUE not in stdout + stderr


def test_late_thread_failure_keeps_the_keyboard_interrupt_status(tmp_path: Path) -> None:
    (tmp_path / "control").mkdir()
    (tmp_path / "late").mkdir()
    control, _, control_stderr, _ = _child(tmp_path / "control", "interrupt")
    code, stdout, stderr, _ = _child(tmp_path / "late", "late-interrupt")
    assert control not in (0, 1), control_stderr
    assert code == control, stderr
    assert "Exception in thread late-worker" in stderr
    assert TOKEN_VALUE not in stdout + stderr


def test_token_patterns_are_redacted_in_failure_output(tmp_path: Path) -> None:
    code, stdout, stderr, _ = _child(tmp_path, "pattern")
    assert code == 1
    assert "OtherCredentialOtherCredential" not in stdout + stderr
    assert "Authorization:" not in stderr and "Bearer " not in stderr


def test_warning_output_never_shows_the_token(tmp_path: Path) -> None:
    code, stdout, stderr, ledger = _child(tmp_path, "warning")
    assert code == 0, stderr
    assert TOKEN_VALUE not in stdout + stderr
    assert "UserWarning: client warning {'HF_TOKEN': '[REDACTED]'}" in stderr
    (record,) = _records(ledger)
    assert record["state"] == launch.SUBMITTED


def test_hooks_are_installed_before_the_token_file_is_read(tmp_path: Path) -> None:
    code, stdout, stderr, _ = _child(tmp_path, "order")
    assert code == 0, stderr
    assert "HOOKS-INSTALLED True" in stdout.splitlines()


def test_redactor_replaces_values_and_token_patterns() -> None:
    redactor = launch.Redactor()
    redactor.add(TOKEN_VALUE)
    text = f"a {TOKEN_VALUE} b " + "Bear" + "er xyz " + "tok" + "en='abc'"
    redacted = redactor.redact(text)
    assert TOKEN_VALUE not in redacted
    assert redacted.count(launch.REDACTED) == 3


# --- C2, R2: submission lifecycle and reconciliation ---------------------------------------------


def _fail_after_accepting(**kwargs: Any) -> Any:
    raise RuntimeError("connection reset after the job was accepted")


def _failed_launch_here(tmp_path: Path) -> tuple[Path, Path, str]:
    """A launch that failed in this process, which therefore still runs as its launcher."""
    ledger = _ledger(tmp_path, credit=(100, 0))
    token = _token_file(tmp_path)
    with pytest.raises(RuntimeError, match="^connection reset after the job was accepted$"):
        _launch(ledger, token, hub=FakeHub(run_job=_fail_after_accepting))
    (record,) = _records(ledger)
    return ledger, token, str(record["run_id"])


def _failed_launch(tmp_path: Path) -> tuple[Path, Path, str]:
    """A launch that failed in a child process that has ended (its claim can be reconciled)."""
    code, _, stderr, ledger = _child(tmp_path, "accept-fail")
    assert code == 1 and "connection reset after the job was accepted" in stderr
    (record,) = _records(ledger)
    assert record["state"] == launch.SUBMITTING
    return ledger, tmp_path / "secrets" / "job_token", str(record["run_id"])


def test_client_exception_after_acceptance_blocks_until_reconciled(tmp_path: Path) -> None:
    ledger, token, run_id = _failed_launch_here(tmp_path)
    (record,) = _records(ledger)
    assert (record["state"], record["hf_job_id"], record["job_url"]) == (
        launch.SUBMITTING,
        None,
        None,
    )
    hub = FakeHub()
    with pytest.raises(launch.LaunchRefused, match=f"no spend record yet: {run_id}$"):
        _launch(ledger, token, hub=hub)
    assert hub.events == []
    with pytest.raises(launch.LaunchRefused, match="only a submitted launch takes spend"):
        launch.record_spend(ledger, run_id, duration_seconds=60, queue_latency_seconds=None, outcome="failed")


def test_submitting_record_names_the_launcher_process(tmp_path: Path) -> None:
    ledger, _, _ = _failed_launch_here(tmp_path)
    (record,) = _records(ledger)
    owner = record["launcher"]
    assert (owner["pid"], owner["host"]) == (os.getpid(), launch.host_name())
    assert isinstance(owner["start"], int) and owner["start"] > 0


@pytest.mark.parametrize(
    "job",
    [SimpleNamespace(id=None, url=JOB_URL), SimpleNamespace(id=JOB_ID, url=""), SimpleNamespace()],
    ids=["no-id", "empty-url", "no-fields"],
)
def test_missing_job_id_or_url_keeps_the_record_blocking(tmp_path: Path, job: Any) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    token = _token_file(tmp_path)
    with pytest.raises(launch.LaunchRefused, match="run_job returned no job id or URL"):
        _launch(ledger, token, hub=FakeHub(job=job))
    (record,) = _records(ledger)
    assert record["state"] == launch.SUBMITTING
    with pytest.raises(launch.LaunchRefused, match="no spend record yet"):
        _launch(ledger, token, hub=FakeHub())


def test_failed_final_record_write_leaves_the_submitting_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    original = launch._replace_record

    def failing(path: Path, record: dict[str, object]) -> None:
        if record.get("state") == launch.SUBMITTED:
            raise OSError(errno.ENOSPC, "No space left on device")
        original(path, record)

    monkeypatch.setattr(launch, "_replace_record", failing)
    ledger = _ledger(tmp_path, credit=(100, 0))
    token = _token_file(tmp_path)
    with pytest.raises(OSError, match="No space left on device"):
        _launch(ledger, token, hub=FakeHub())
    assert capsys.readouterr().out.splitlines() == [JOB_ID, JOB_URL]
    (record,) = _records(ledger)
    assert record["state"] == launch.SUBMITTING
    hub = FakeHub()
    with pytest.raises(launch.LaunchRefused, match="no spend record yet"):
        _launch(ledger, token, hub=hub)
    assert hub.events == []


def test_reconcile_attaches_the_job(tmp_path: Path) -> None:
    ledger, token, run_id = _failed_launch(tmp_path)
    record = launch.reconcile_submission(ledger, run_id, hf_job_id=JOB_ID, job_url=JOB_URL)
    assert (record["state"], record["hf_job_id"], record["job_url"]) == (
        launch.SUBMITTED,
        JOB_ID,
        JOB_URL,
    )
    assert _records(ledger) == [json.loads(json.dumps(record))]
    with pytest.raises(launch.LaunchRefused, match="no spend record yet"):
        _launch(ledger, token, hub=FakeHub())
    spend = launch.record_spend(ledger, run_id, duration_seconds=60, queue_latency_seconds=5, outcome="completed")
    assert spend["hf_job_id"] == JOB_ID
    hub = FakeHub()
    _launch(ledger, token, hub=hub)
    assert len(hub.calls) == 1


def test_reconcile_as_not_submitted_unblocks_without_spend(tmp_path: Path) -> None:
    ledger, token, run_id = _failed_launch(tmp_path)
    record = launch.reconcile_submission(ledger, run_id)
    assert (record["state"], record["hf_job_id"]) == (launch.NOT_SUBMITTED, None)
    with pytest.raises(launch.LaunchRefused, match="only a submitted launch takes spend"):
        launch.record_spend(ledger, run_id, duration_seconds=60, queue_latency_seconds=None, outcome="completed")
    hub = FakeHub()
    _launch(ledger, token, hub=hub)
    assert len(hub.calls) == 1
    assert launch.read_spends(ledger) == []


def test_reconcile_refusals(tmp_path: Path) -> None:
    ledger, _, run_id = _failed_launch(tmp_path)
    with pytest.raises(launch.LaunchRefused, match="both the job id and the URL, or neither"):
        launch.reconcile_submission(ledger, run_id, hf_job_id=JOB_ID)
    with pytest.raises(launch.LaunchRefused, match="no job record in the ledger"):
        launch.reconcile_submission(ledger, "20261023T000000Z-00000000")
    launch.reconcile_submission(ledger, run_id, hf_job_id=JOB_ID, job_url=JOB_URL)
    with pytest.raises(launch.LaunchRefused, match="only a submitting record can be reconciled"):
        launch.reconcile_submission(ledger, run_id)


def test_reconcile_refused_while_the_launcher_runs(tmp_path: Path) -> None:
    ledger, _, run_id = _failed_launch_here(tmp_path)
    for job in ({}, {"hf_job_id": JOB_ID, "job_url": JOB_URL}):
        with pytest.raises(launch.LaunchRefused, match="launcher process of this record is still"):
            launch.reconcile_submission(ledger, run_id, **job)
    (record,) = _records(ledger)
    assert record["state"] == launch.SUBMITTING


def test_reconcile_refused_on_another_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger, _, run_id = _failed_launch(tmp_path)
    monkeypatch.setattr(launch, "host_name", lambda: "another-host")
    with pytest.raises(launch.LaunchRefused, match="this record is from another host"):
        launch.reconcile_submission(ledger, run_id)


def test_reconcile_refuses_a_job_id_held_by_another_record(tmp_path: Path) -> None:
    ledger, _, run_id = _failed_launch(tmp_path)
    other = "20261023T000000Z-0000cafe"
    (ledger / launch.JOBS_DIR / f"{other}.json").write_text(
        json.dumps({"run_id": other, "state": launch.SUBMITTED, "hf_job_id": JOB_ID}),
        encoding="utf-8",
    )
    with pytest.raises(launch.LaunchRefused, match=f"already held by {other}$"):
        launch.reconcile_submission(ledger, run_id, hf_job_id=JOB_ID, job_url=JOB_URL)
    record = launch.reconcile_submission(ledger, run_id, hf_job_id="other-job", job_url=JOB_URL)
    assert record["hf_job_id"] == "other-job"


def test_reconcile_refuses_a_record_without_a_launcher(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    run_id = "20261023T000000Z-0000dddd"
    jobs = ledger / launch.JOBS_DIR
    jobs.mkdir()
    (jobs / f"{run_id}.json").write_text(
        json.dumps({"run_id": run_id, "state": launch.SUBMITTING}), encoding="utf-8"
    )
    with pytest.raises(launch.LaunchRefused, match="names no launcher process"):
        launch.reconcile_submission(ledger, run_id)


def test_reconcile_during_prefix_preparation_is_refused_and_one_job_runs(tmp_path: Path) -> None:
    """R2 fixture: A pauses in prefix preparation; reconcile is refused while A lives, B is
    refused because A's claim blocks; A resumes and submits once."""
    ledger = _ledger(tmp_path, credit=(1, 0))
    token = _token_file(tmp_path)
    second = FakeHub()
    seen: list[object] = []

    def during_prefixes() -> None:
        (record,) = _records(ledger)
        with pytest.raises(launch.LaunchRefused, match="still running"):
            launch.reconcile_submission(ledger, str(record["run_id"]))
        with pytest.raises(launch.LaunchRefused, match="no spend record yet"):
            _launch(ledger, token, hub=second)
        seen.append(record["state"])

    hub = FakeHub(on_first_list=during_prefixes)
    _launch(ledger, token, hub=hub)
    assert seen == [launch.SUBMITTING]
    assert len(hub.calls) == 1 and second.calls == []


def test_released_claim_never_submits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R2 fixture with a blind liveness check: reconcile releases A while it prepares prefixes and
    B submits; A re-reads its record before run_job and refuses. One job in all."""
    monkeypatch.setattr(launch, "process_running", lambda pid, start: False)
    ledger = _ledger(tmp_path, credit=(1, 0))
    token = _token_file(tmp_path)
    second = FakeHub()

    def during_prefixes() -> None:
        (record,) = _records(ledger)
        launch.reconcile_submission(ledger, str(record["run_id"]))
        _launch(ledger, token, hub=second)

    hub = FakeHub(on_first_list=during_prefixes)
    with pytest.raises(launch.LaunchRefused, match="no longer this launcher's submitting claim"):
        _launch(ledger, token, hub=hub)
    assert hub.calls == [] and len(second.calls) == 1
    states = sorted(str(record["state"]) for record in _records(ledger))
    assert states == [launch.NOT_SUBMITTED, launch.SUBMITTED]


# --- V1: liveness is "not running" only on positive evidence ------------------------------------


class FakeKernel32:
    """Stands in for kernel32 in process_running: scripted results and last errors."""

    def __init__(
        self,
        *,
        open_error: int = 0,
        start: int = STAND_IN_START,
        exit_code: int = launch.STILL_ACTIVE,
        times_error: int = 0,
        exit_error: int = 0,
    ) -> None:
        self.open_error, self.start, self.exit_code = open_error, start, exit_code
        self.times_error, self.exit_error = times_error, exit_error
        self.last_error = 0
        self.closed = 0

    def OpenProcess(self, access: int, inherit: int, pid: int) -> int:
        self.last_error = self.open_error
        return 0 if self.open_error else 4321

    def GetCurrentProcess(self) -> int:
        return -1

    def GetProcessTimes(self, handle: int, created: Any, *times: Any) -> int:
        self.last_error = self.times_error
        if self.times_error:
            return 0
        created._obj.value = self.start
        return 1

    def GetExitCodeProcess(self, handle: int, code: Any) -> int:
        self.last_error = self.exit_error
        if self.exit_error:
            return 0
        code._obj.value = self.exit_code
        return 1

    def CloseHandle(self, handle: int) -> int:
        self.closed += 1
        return 1


def _use_kernel(monkeypatch: pytest.MonkeyPatch, kernel: FakeKernel32) -> None:
    monkeypatch.setattr(launch, "_kernel32", lambda: kernel)
    monkeypatch.setattr(launch, "_last_error", lambda: kernel.last_error)
    monkeypatch.setattr(launch, "process_running", REAL_PROCESS_RUNNING)


@pytest.mark.parametrize(
    ("kernel", "running"),
    [
        (FakeKernel32(open_error=launch.ERROR_INVALID_PARAMETER), False),
        (FakeKernel32(exit_code=0), False),
        (FakeKernel32(start=STAND_IN_START + 1), False),
        (FakeKernel32(), True),
    ],
    ids=["no-such-process-87", "exited", "other-start", "running"],
)
def test_process_running_on_positive_evidence(
    monkeypatch: pytest.MonkeyPatch, kernel: FakeKernel32, running: bool
) -> None:
    _use_kernel(monkeypatch, kernel)
    assert launch.process_running(os.getpid(), STAND_IN_START) is running


@pytest.mark.parametrize(
    ("kernel", "message"),
    [
        (FakeKernel32(open_error=5), "OpenProcess failed with Windows error 5;"),
        (FakeKernel32(open_error=8), "OpenProcess failed with Windows error 8;"),
        (FakeKernel32(open_error=1450), "OpenProcess failed with Windows error 1450;"),
        (FakeKernel32(times_error=6), "GetProcessTimes failed with Windows error 6;"),
        (FakeKernel32(exit_error=31), "GetExitCodeProcess failed with Windows error 31;"),
    ],
    ids=["access-denied-5", "no-memory-8", "no-resources-1450", "times-6", "exit-code-31"],
)
def test_unknown_liveness_refuses_and_names_the_error(
    monkeypatch: pytest.MonkeyPatch, kernel: FakeKernel32, message: str
) -> None:
    _use_kernel(monkeypatch, kernel)
    with pytest.raises(launch.LaunchRefused, match=re.escape(message)):
        launch.process_running(os.getpid(), STAND_IN_START)
    assert kernel.closed == (0 if kernel.open_error else 1)


@pytest.mark.parametrize("error", [8, 1450])
def test_reconcile_after_confirmation_with_an_os_error_keeps_the_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: int
) -> None:
    """V1 fixture: A pauses after confirm_claim (building volumes); reconcile meets an OpenProcess
    error and refuses; B is refused because A's claim blocks; A resumes; run_job runs once."""
    ledger = _ledger(tmp_path, credit=(1, 0))
    token = _token_file(tmp_path)
    second = FakeHub()
    seen: list[object] = []

    def pausing_volume(**fields: Any) -> FakeVolume:
        if not seen:
            (record,) = _records(ledger)
            seen.append(record["state"])
            _use_kernel(monkeypatch, FakeKernel32(open_error=error))
            with pytest.raises(launch.LaunchRefused, match=f"Windows error {error}; the claim"):
                launch.reconcile_submission(ledger, str(record["run_id"]))
            with pytest.raises(launch.LaunchRefused, match="no spend record yet"):
                _launch(ledger, token, hub=second)
        return FakeVolume(**fields)

    hub = FakeHub(volume_type=pausing_volume)
    _launch(ledger, token, hub=hub)
    assert seen == [launch.SUBMITTING]
    assert len(hub.calls) == 1 and second.calls == []
    (record,) = _records(ledger)
    assert record["state"] == launch.SUBMITTED


@pytest.mark.skipif(not WINDOWS, reason="the launcher's process identity uses the Windows API")
def test_real_process_identity_and_liveness() -> None:
    me = launch.current_identity()
    assert (me["pid"], me["host"]) == (os.getpid(), launch.host_name())
    start = me["start"]
    assert isinstance(start, int) and start > 0
    assert launch.process_running(os.getpid(), start) is True
    assert launch.process_running(os.getpid(), start + 1) is False
    # The child reports its identity and runs until its stdin closes. In a Windows venv,
    # Popen.pid is the venv's redirector, so the test uses the pid the interpreter reports.
    program = (
        "import json, sys\n"
        "from cloudrun.launcher import launch\n"
        "print(json.dumps(launch.current_identity()), flush=True)\n"
        "sys.stdin.read()\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-B", "-c", program],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdin is not None and child.stdout is not None
    other = json.loads(child.stdout.readline())
    assert other["pid"] != os.getpid() and other["start"] != start
    assert other["host"] == launch.host_name()
    assert launch.process_running(other["pid"], other["start"]) is True
    assert launch.process_running(other["pid"], other["start"] + 1) is False
    child.stdin.close()
    assert child.wait(timeout=120) == 0
    child.stdout.close()
    assert launch.process_running(other["pid"], other["start"]) is False


def test_record_without_a_state_blocks(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    jobs = ledger / launch.JOBS_DIR
    jobs.mkdir()
    (jobs / "20261023T000000Z-0000aaaa.json").write_text('{"run_id": "x"}\n', encoding="utf-8")
    with pytest.raises(launch.LaunchRefused, match="no spend record yet: 20261023T000000Z-0000aaaa"):
        _launch(ledger, None, dry_run=True)


# --- C3: two launches cannot both reach run_job --------------------------------------------------


def test_interleaved_launches_submit_once_with_one_cent_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Launch B runs whole between launch A's checks and A's record (deterministic, no timing)."""
    ledger = _ledger(tmp_path, credit=(1, 0))
    token = _token_file(tmp_path)
    hub = FakeHub()
    original = launch.new_run_id
    nested: list[dict[str, object]] = []

    def interleave(now: Any = None) -> str:
        run_id = original(now)
        if not nested:
            nested.append({})
            nested[0] = _launch(ledger, token, hub=hub)
        return run_id

    monkeypatch.setattr(launch, "new_run_id", interleave)
    with pytest.raises(launch.LaunchRefused, match="no spend record yet"):
        _launch(ledger, token, hub=hub)
    assert len(hub.calls) == 1
    states = sorted(str(record["state"]) for record in _records(ledger))
    assert states == [launch.NOT_SUBMITTED, launch.SUBMITTED]


def test_claim_refuses_when_another_launch_created_its_record(tmp_path: Path) -> None:
    """Both records exist before either re-lists: the claimant refuses and marks itself."""
    ledger = _ledger(tmp_path, credit=(100, 0))
    plan = launch.plan_job(
        launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None)
    )
    other = "20261023T000000Z-0000beef"
    jobs = ledger / launch.JOBS_DIR
    jobs.mkdir()
    (jobs / f"{other}.json").write_text(
        json.dumps({"run_id": other, "state": launch.SUBMITTING}), encoding="utf-8"
    )
    with pytest.raises(launch.LaunchRefused, match=f"no spend record yet: {other}$"):
        launch.claim(ledger, plan)
    mine = json.loads((jobs / f"{plan.run_id}.json").read_text(encoding="utf-8"))
    assert mine["state"] == launch.NOT_SUBMITTED
    assert launch.blocking_launches(ledger, []) == [other]


def test_claim_applies_the_spend_bound_again(tmp_path: Path) -> None:
    """A credit confirmation appended after the preflight counts at the claim."""
    ledger = _ledger(tmp_path, credit=(100, 0))
    plan = launch.plan_job(
        launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None)
    )
    _append(ledger / launch.CREDIT, {"utc": UTC, "credit_cents": 0, "spend_watermark_cents": 0})
    message = "spend bound at claim: maximum charge 1 cents exceeds the remaining 0 cents"
    with pytest.raises(launch.LaunchRefused, match=f"^{message}$"):
        launch.claim(ledger, plan)
    (record,) = _records(ledger)
    assert (record["state"], record["not_submitted_reason"]) == (launch.NOT_SUBMITTED, message)
    assert launch.blocking_launches(ledger, []) == []


def test_claim_never_overwrites_an_existing_record(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    plan = launch.plan_job(
        launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None)
    )
    launch.claim(ledger, plan)
    with pytest.raises(FileExistsError):
        launch.claim(ledger, plan)


# --- O1: bucket prefixes exist before submission ----------------------------------------------


def test_empty_prefixes_get_a_keep_file_after_the_record_and_before_run_job(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    hub = FakeHub(ledger=ledger, files={RUNS: ["cloud32-v2/_plumbing-rox/decoy.bin"]})
    record = _launch(ledger, _token_file(tmp_path), hub=hub)
    own = f"cloud32-v2/{record['run_id']}"
    assert hub.events == [
        ("list_bucket_tree", RUNS, RUNS_RO, True),
        ("batch_bucket_files", RUNS, (RUNS_RO + "/.keep",)),
        ("list_bucket_tree", RUNS, own, True),
        ("batch_bucket_files", RUNS, (own + "/.keep",)),
        ("run_job",),
    ]
    assert hub.added == [(RUNS, [(b"", RUNS_RO + "/.keep")]), (RUNS, [(b"", own + "/.keep")])]
    assert hub.states == [[launch.SUBMITTING]] * 5
    assert record["prefixes"] == [
        {
            "bucket": RUNS,
            "prefix": prefix,
            "keep": prefix + "/.keep",
            "had_file": False,
            "created": True,
            "action": "check; create the .keep file if the prefix holds no file",
        }
        for prefix in (RUNS_RO, own)
    ]


def test_prefix_that_holds_a_file_is_left_alone(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100, 0))
    hub = FakeHub(files={RUNS: [RUNS_RO + "/nested/input.json"]})
    record = _launch(ledger, _token_file(tmp_path), hub=hub)
    own = f"cloud32-v2/{record['run_id']}"
    assert hub.added == [(RUNS, [(b"", own + "/.keep")])]
    prefixes = record["prefixes"]
    assert isinstance(prefixes, list)
    assert [(p["had_file"], p["created"]) for p in prefixes] == [(True, False), (False, True)]


# --- launcher environment only: real hub signatures ----------------------------------------------


def test_real_volumes_and_hub_keywords(tmp_path: Path) -> None:
    hub = pytest.importorskip("huggingface_hub", minversion="1.8")
    fake = FakeHub(volume_type=hub.Volume)
    record = _launch(_ledger(tmp_path, credit=(100, 0)), _token_file(tmp_path), hub=fake)
    (call,) = fake.calls
    assert all(isinstance(volume, hub.Volume) for volume in call["volumes"])
    model = next(volume for volume in call["volumes"] if volume.type == "model")
    runs = next(volume for volume in call["volumes"] if volume.path == RUNS_RO)
    own = next(volume for volume in call["volumes"] if not volume.read_only)
    assert (model.type, model.revision, model.read_only, model.mount_path) == (
        "model",
        "c1899de289a04d12100db370d81485cdf75e47ca",
        True,
        "/inputs/model",
    )
    assert (runs.type, runs.path, runs.read_only) == ("bucket", RUNS_RO, True)
    assert (own.path, own.read_only) == (f"cloud32-v2/{record['run_id']}", False)
    assert set(call) <= set(inspect.signature(hub.run_job).parameters)
    tree = inspect.signature(hub.list_bucket_tree).parameters
    assert {"bucket_id", "prefix", "recursive"} <= set(tree)
    assert tree["recursive"].kind is inspect.Parameter.KEYWORD_ONLY
    batch = inspect.signature(hub.batch_bucket_files).parameters
    assert "bucket_id" in batch and batch["add"].kind is inspect.Parameter.KEYWORD_ONLY
