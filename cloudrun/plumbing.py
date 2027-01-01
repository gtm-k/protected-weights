"""Cloud plumbing checks, job side: ``python -m cloudrun plumbing --check <check>`` (P1c, P6).

``basic`` (P1c) and ``gpu`` (P6: CUDA init, then every basic step) check the bootstrap facts and
the mounts; ``large-object`` (P6) streams ``--size-gb`` GB of synthetic data to the own prefix,
reads it back, re-hashes it, records write and read throughput, and deletes it. Every path enters
by argument; ``launch`` builds the arguments from ``jobs.toml`` (argument set: ``arms.py``). The stage status starts first, with the identities the
launcher sent; everything else, the bootstrap record included, is read inside it, so any failure
still gives an end line with ``ok: false`` and a non-zero exit. The check rewrites
``<out>/plumbing.json`` before the first step and after every step, and prints one
``CLOUDRUN-PLUMBING`` line per step (name and outcome only). Steps, in order:

1. ``bootstrap``: the verified bootstrap record names the Hub source, a private repo, the expected
   repo, Hub commit, source SHA and archive hash, the pinned job lock and image, and the entry;
   the code tree the job runs from still matches ``ARCHIVE.json``, and its job lock the pin.
2. ``own_prefix``: a file written to the job's own read-write prefix reads back byte for byte.
3. ``negative_writes``: creating a file in each read-only mount must fail with ``EROFS``,
   ``EACCES`` or ``EPERM`` (``refused``). A write that succeeds is ``unexpectedly_allowed``; any
   other outcome (another error, a signal, no report) is ``probe_error``. Both fail the step, and a
   created file is removed if possible. Each attempt runs in a child process whose excepthook
   prints one ``CLOUDRUN-PROBE`` line (outcome, exception type, errno), because cloudrun catches
   no exception.
4. ``mounts``: a listing (path and size) of every mount, with its revision. A repo mount must not
   be empty. The launcher's ``.keep`` files are listed like any other file.
5. ``environment``: :func:`cloudrun.runtime.environment_facts` for the work directory.
6. ``reference_hashes``: ``quantlab.evaluate._references`` over ``<code>/artifacts/reference``.
   A mismatch raises ``PilotError``, which fails the stage with that error.

``gpu`` runs a ``gpu`` step first: CUDA is available, ``cuda:0`` takes an allocation and an exact
small integer kernel (no cuBLAS), and its name, capability and memory are recorded.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from cloudrun import archive, arms, bootstrap, runtime, status

CHECKS = ("basic", "gpu", "large-object")
RESULT_NAME = "plumbing.json"
RESULT_FORMAT = "cloudrun-plumbing-v1"
SUMMARY_PREFIX = "CLOUDRUN-PLUMBING "
PROBE_PREFIX = "CLOUDRUN-PROBE "
NO_REVISION = "-"
OWN_PREFIX_NAME = "own-prefix"
WRITE_PROBE_BYTES = 65_536
LISTING_CAP = 1_000
LARGE_OBJECT_FILE_BYTES = 2 * 10**9
LARGE_OBJECT_CHUNK_BYTES = 64 * 1024 * 1024
ERROR_CHARS = 300
REFUSED = "refused"
UNEXPECTEDLY_ALLOWED = "unexpectedly_allowed"
PROBE_ERROR = "probe_error"
# The errors a read-only or permission-denied mount gives; any other error proves nothing.
REFUSING_ERRNOS = frozenset({errno.EROFS, errno.EACCES, errno.EPERM})

# Child program header. Nothing is caught: an uncaught exception reaches the excepthook, which
# prints one CLOUDRUN-PROBE line (type, OSError or not, errno) and then the usual traceback, and
# the child exits 1. A successful action prints its own line. A signal or a silent exit prints none.
_PROBE_HEADER = (
    "import json\n"
    "import sys\n"
    "def _report(kind, value, trace):\n"
    "    code = getattr(value, 'errno', None)\n"
    "    line = {'outcome': 'error', 'type': kind.__name__, 'oserror': isinstance(value, OSError),\n"
    "            'errno': code if type(code) is int else None}\n"
    "    print('" + PROBE_PREFIX + "' + json.dumps(line, sort_keys=True), flush=True)\n"
    "    sys.__excepthook__(kind, value, trace)\n"
    "sys.excepthook = _report\n"
)
_CREATE_ACTION = (
    "with open(sys.argv[1], 'xb') as handle:\n"
    "    handle.write(b'cloudrun negative-write probe\\n')\n"
    "print('" + PROBE_PREFIX + "' + json.dumps({'outcome': 'created'}), flush=True)\n"
)
_REMOVE_ACTION = (
    "import os\n"
    "os.remove(sys.argv[1])\n"
    "print('" + PROBE_PREFIX + "' + json.dumps({'outcome': 'removed'}), flush=True)\n"
)


class PlumbingFailed(Exception):
    """One or more plumbing steps failed; ``plumbing.json`` holds each step's record."""

    refusal_id = "plumbing-failed"


class PlumbingRefused(Exception):
    """The command line lacks an argument this check needs."""

    refusal_id = "plumbing-refused"

    def __init__(self, message: str, *, refusal_id: str | None = None) -> None:
        super().__init__(message)
        if refusal_id is not None:
            self.refusal_id = refusal_id


@dataclass(frozen=True)
class Mount:
    name: str
    path: Path
    revision: str | None


@dataclass(frozen=True)
class Expected:
    """Identities the launcher sent; the bootstrap record must name the same ones."""

    code_repo: str
    hub_commit_sha: str
    archive_sha256: str
    source_sha: str


Step = Callable[[], dict[str, object]]


def check_output(out: Path, own_prefix: Path) -> None:
    """The new journal may live inside the own prefix; it cannot contain that prefix."""
    output, own = out.resolve(), own_prefix.resolve()
    if output == own or output in own.parents:
        raise PlumbingRefused("--out must not equal or contain --own-prefix",
                              refusal_id="plumbing-output-overlap")


def run_command(args: argparse.Namespace) -> int:
    """``python -m cloudrun plumbing``: dispatch one check from the parsed arguments."""
    check_output(args.out, args.own_prefix)
    if os.path.lexists(args.out):
        raise PlumbingRefused("--out already exists", refusal_id="plumbing-output-exists")
    identity = status.StageIdentity("plumbing", None, None, None, args.run_id)
    provenance = status.Provenance(None, None, None, None, None, None, None, args.flavor)
    with status.stage_status(args.out, identity, provenance):
        return _dispatch(args)


def _dispatch(args: argparse.Namespace) -> int:
    if args.check == "large-object":
        if args.size_gb is None:
            raise PlumbingRefused("--check large-object needs --size-gb")
        run_large_object(
            out=args.out,
            run_id=args.run_id,
            flavor=args.flavor,
            own_prefix=args.own_prefix,
            size_gb=args.size_gb,
        )
        return 0
    missing = [name for name in arms.PLUMBING_BOOTSTRAP_ARGUMENTS if getattr(args, name) is None]
    if missing:
        raise PlumbingRefused(
            f"--check {args.check} needs " + ", ".join("--" + n.replace("_", "-") for n in missing)
        )
    run_basic(
        out=args.out,
        run_id=args.run_id,
        flavor=args.flavor,
        own_prefix=args.own_prefix,
        code=args.code,
        bootstrap_record=args.bootstrap_record,
        workdir=args.workdir,
        expected=Expected(
            code_repo=args.code_repo,
            hub_commit_sha=args.hub_commit_sha,
            archive_sha256=args.archive_sha256,
            source_sha=args.source_sha,
        ),
        model_revision=args.model_revision,
        readonly_mounts=[
            Mount(name, Path(path), None if revision == NO_REVISION else revision)
            for name, path, revision in args.readonly_mount or []
        ],
        check=args.check,
        cgroup_root=args.cgroup_root,
        no_inputs=args.no_inputs,
    )
    return 0


def run_basic(
    *,
    out: Path,
    run_id: str,
    flavor: str,
    own_prefix: Path,
    code: Path,
    bootstrap_record: Path,
    workdir: Path,
    expected: Expected,
    model_revision: str,
    readonly_mounts: Sequence[Mount],
    check: str = "basic",
    cgroup_root: Path | None = None,
    no_inputs: bool = False,
) -> dict[str, object]:
    """Run the basic steps (``gpu``: the GPU step first) in one stage status; raise
    :class:`PlumbingFailed` if any fails.

    The status starts with the identities the launcher sent (and the pinned lock and image);
    the bootstrap record is read inside it.
    """
    check_output(out, own_prefix)
    identity = status.StageIdentity(
        stage="plumbing", arm=None, profile=None, mode=None, run_id=run_id
    )
    provenance = status.Provenance(
        source_sha=expected.source_sha,
        archive_sha256=expected.archive_sha256,
        hub_commit_sha=expected.hub_commit_sha,
        lock_sha256=runtime.JOB_LOCK_SHA256,
        image_digest=runtime.IMAGE_DIGEST,
        model_revision=model_revision,
        device="cuda:0" if check == "gpu" else "cpu",
        flavor=flavor,
    )
    checks: dict[str, dict[str, object]] = {}
    result: dict[str, object] = {
        "format": RESULT_FORMAT,
        "check": check,
        "run_id": run_id,
        "complete": False,
        "ok": None,
        "checks": checks,
    }
    with status.stage_status(out, identity, provenance):
        if check not in ("basic", "gpu"):
            raise PlumbingRefused(f"run_basic runs basic or gpu, not {check}")
        _save(out, result)
        record = runtime.read_bootstrap_record(bootstrap_record)
        listed = [*readonly_mounts, Mount(OWN_PREFIX_NAME, own_prefix, None)]
        gpu: tuple[tuple[str, Step], ...] = (("gpu", gpu_check),) if check == "gpu" else ()
        steps: tuple[tuple[str, Step], ...] = (
            *gpu,
            ("bootstrap", lambda: bootstrap_check(record, code, expected)),
            ("own_prefix", lambda: own_prefix_check(own_prefix, run_id)),
            ("negative_writes", lambda: negative_writes(readonly_mounts, run_id)),
            ("mounts", lambda: mount_listings(listed)),
            ("inputs", lambda: input_mount_check(readonly_mounts, model_revision, no_inputs=no_inputs)),
            ("environment", lambda: environment_check(workdir, refuse_tmpfs=check == "gpu", cgroup_root=cgroup_root)),
            ("reference_hashes", lambda: reference_check(code)),
        )
        for name, step in steps:
            checks[name] = step()
            _save(out, result)
            summary = {"step": name, "ok": checks[name]["ok"]}
            print(SUMMARY_PREFIX + json.dumps(summary, sort_keys=True), flush=True)
        failed = [name for name, check in checks.items() if check["ok"] is not True]
        result["complete"] = True
        result["ok"] = not failed
        _save(out, result)
        if failed:
            raise PlumbingFailed("plumbing steps failed: " + ", ".join(failed))
    return result


def _save(out: Path, result: dict[str, object]) -> None:
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    (out / RESULT_NAME).write_text(text, encoding="utf-8", newline="\n")


def _same(value: object, wanted: object) -> bool:
    return type(value) is type(wanted) and value == wanted


def bootstrap_check(record: dict[str, object], code: Path, expected: Expected) -> dict[str, object]:
    wanted: dict[str, object] = {
        "source": "hub",
        "private": True,
        "repo_id": expected.code_repo,
        "hub_commit_sha": expected.hub_commit_sha,
        "source_sha": expected.source_sha,
        "archive_sha256": expected.archive_sha256,
        "lock_sha256": runtime.JOB_LOCK_SHA256,
        "image_digest": runtime.IMAGE_DIGEST,
        "entry": bootstrap.ENTRIES[0],
    }
    mismatched = [name for name, value in wanted.items() if not _same(record[name], value)]
    unlisted = record["unlisted"]
    if not isinstance(unlisted, list) or any(p not in bootstrap.UNLISTED_ALLOWED for p in unlisted):
        mismatched.append("unlisted")
    tree = code_tree_check(code, expected)
    return {
        "ok": not mismatched and all(tree.values()),
        "mismatched": mismatched,
        "code_tree": tree,
        "record": {name: record[name] for name in sorted(record)},
    }


def code_tree_check(code: Path, expected: Expected) -> dict[str, bool]:
    """The tree the job runs from against ``ARCHIVE.json`` and the launcher's identities."""
    manifest = json.loads((code / archive.ARCHIVE_JSON).read_text(encoding="utf-8"))
    listed = manifest["files"]
    actual = [
        record
        for record in archive.tree_records(code)
        if record["path"] not in bootstrap.UNLISTED_ALLOWED
    ]
    lock = code / runtime.JOB_LOCK
    return {
        "archive_hash": archive.file_list_sha256(listed) == expected.archive_sha256
        and manifest["archive_sha256"] == expected.archive_sha256,
        "archive_source_sha": manifest["source_sha"] == expected.source_sha,
        "files_match_archive": actual == listed,
        "job_lock": lock.is_file()
        and hashlib.sha256(lock.read_bytes()).hexdigest() == runtime.JOB_LOCK_SHA256,
    }


def _read_back(path: Path) -> bytes:
    return path.read_bytes()


def own_prefix_check(own_prefix: Path, run_id: str) -> dict[str, object]:
    """Write a fresh random file to the own prefix, sync it, and read it back."""
    probe = own_prefix / f"cloudrun-write-probe-{run_id}.bin"
    data = os.urandom(WRITE_PROBE_BYTES)
    with probe.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    back = _read_back(probe)
    written = hashlib.sha256(data).hexdigest()
    read = hashlib.sha256(back).hexdigest()
    return {
        "ok": len(back) == len(data) and read == written,
        "file": probe.name,
        "nbytes_written": len(data),
        "nbytes_read": len(back),
        "sha256_written": written,
        "sha256_read": read,
    }


def _probe(action: str, target: Path) -> tuple[int, dict[str, object] | None, str | None]:
    """Run one probe child: (exit code, its single CLOUDRUN-PROBE report or None, last stderr)."""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", _PROBE_HEADER + action, str(target)],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    lines = [
        line[len(PROBE_PREFIX) :]
        for line in completed.stdout.splitlines()
        if line.startswith(PROBE_PREFIX)
    ]
    report = json.loads(lines[0]) if len(lines) == 1 else None
    return (
        completed.returncode,
        report if isinstance(report, dict) else None,
        _last_line(completed.stderr),
    )


def _last_line(text: str) -> str | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:ERROR_CHARS] if lines else None


def classify(returncode: int, report: dict[str, object] | None) -> str:
    """``refused`` only for an OSError with EROFS, EACCES or EPERM that ended the child (exit 1)."""
    if report is None:
        return PROBE_ERROR
    if report.get("outcome") == "created" and returncode == 0:
        return UNEXPECTEDLY_ALLOWED
    code = report.get("errno")
    if (
        report.get("outcome") == "error"
        and report.get("oserror") is True
        and type(code) is int
        and code in REFUSING_ERRNOS
        and returncode == 1
    ):
        return REFUSED
    return PROBE_ERROR


def negative_write(mount: Mount, run_id: str) -> dict[str, object]:
    """Try to create a file in a read-only mount; passing means a proven read-only refusal."""
    target = mount.path / f"cloudrun-negative-write-{run_id}"
    returncode, report, error = _probe(_CREATE_ACTION, target)
    outcome = classify(returncode, report)
    removed: bool | None = None
    if os.path.lexists(target):
        removal_code, removal_report, _ = _probe(_REMOVE_ACTION, target)
        removed = removal_code == 0 and removal_report == {"outcome": "removed"}
    exists_after = os.path.lexists(target)
    return {
        "ok": outcome == REFUSED and not exists_after,
        "negative_write": outcome,
        "returncode": returncode,
        "report": report,
        "error": error,
        "removed": removed,
        "exists_after": exists_after,
    }


def negative_writes(mounts: Sequence[Mount], run_id: str) -> dict[str, object]:
    attempts = {mount.name: negative_write(mount, run_id) for mount in mounts}
    return {
        "ok": bool(attempts) and all(attempt["ok"] is True for attempt in attempts.values()),
        "attempts": attempts,
    }


def listing(mount: Mount) -> dict[str, object]:
    """Files under a mount (sorted walk, symlinks not followed), capped at ``LISTING_CAP``."""
    entries: list[dict[str, object]] = []
    count = 0
    total = 0
    is_dir = mount.path.is_dir()
    regular = not mount.path.is_symlink()
    if is_dir:
        for directory, dirnames, filenames in os.walk(mount.path):
            dirnames.sort()
            regular = regular and all(not (Path(directory) / name).is_symlink()
                                      for name in dirnames)
            for name in sorted(filenames):
                path = Path(directory) / name
                info = path.lstat()
                regular = regular and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                count += 1
                total += info.st_size
                if len(entries) < LISTING_CAP:
                    entries.append(
                        {
                            "path": path.relative_to(mount.path).as_posix(),
                            "nbytes": info.st_size,
                            "symlink": stat.S_ISLNK(info.st_mode),
                        }
                    )
    return {
        "ok": is_dir and regular and (mount.revision is None or count > 0),
        "revision": mount.revision,
        "is_dir": is_dir,
        "files": count,
        "total_bytes": total,
        "truncated": count > len(entries),
        "entries": entries,
    }


def mount_listings(mounts: Sequence[Mount]) -> dict[str, object]:
    listings = {mount.name: listing(mount) for mount in mounts}
    return {
        "ok": all(entry["ok"] is True for entry in listings.values()),
        "listings": listings,
    }


def input_mount_check(
    mounts: Sequence[Mount], model_revision: str, *,
    profile: object = None, model_pins: Path | None = None,
    dataset_pins: Mapping[str, object] | None = None,
    no_inputs: bool = False,
) -> dict[str, object]:
    """Exercise the read-only consumers. Sealed test data is checked by stat only."""
    from cloudrun import inputs
    from quantlab.hf32_contract import PROFILES, Profile
    from quantlab.hf32_source import checked_regular_file

    named = {mount.name: mount for mount in mounts}
    assets: str | None = None
    if "model" in named:
        selected = (next((p for p in PROFILES.values() if p.revision == model_revision), None)
                    if profile is None else cast(Profile, profile))
        if selected is None or selected.revision != model_revision:
            raise PlumbingRefused("model mount names no registered revision", refusal_id="plumbing-model-revision")
        assets = inputs.verify_model_assets(named["model"].path, selected, model_pins)
    datasets: dict[str, object] = {}
    if set(named).intersection(inputs.DATASETS):
        if not set(inputs.DATASETS) <= set(named):
            raise PlumbingRefused("dataset mounts must name wikitext and arc", refusal_id="plumbing-input-counts")
        pins = inputs.load_dataset_pins() if dataset_pins is None else dataset_pins
        roots = {name: named[name].path for name in inputs.DATASETS}
        validation = inputs.dataset_files(pins, roots, "hub", "validation")
        sealed = inputs.dataset_files(pins, roots, "hub", "test")
        for name in inputs.DATASETS:
            inputs.verify_dataset_file(validation[name])
            info = checked_regular_file(sealed[name].path)
            if info.st_size != sealed[name].nbytes:
                raise inputs.InputRefused(f"{name} test: size differs from the pin", refusal_id="input-dataset-hash")
            datasets[name] = {"validation_sha256": validation[name].sha256,
                              "test_stat_bytes": info.st_size}
    return {"ok": no_inputs or assets is not None or bool(datasets),
            "config_sha256": assets, "datasets": datasets}


def environment_check(workdir: Path, *, refuse_tmpfs: bool = False,
                      cgroup_root: Path | None = None) -> dict[str, object]:
    facts = runtime.environment_facts(workdir, cgroup_root)
    filesystem = cast(Mapping[str, object], facts["workdir_filesystem"])
    kind, free = filesystem.get("fstype"), facts.get("workdir_free_bytes")
    ok = (isinstance(kind, str) and bool(kind.strip()) and type(free) is int
          and not (refuse_tmpfs and kind == "tmpfs"))
    return {"ok": ok, "facts": facts}


def reference_check(code: Path) -> dict[str, object]:
    """Verify the archive's reference files with the frozen ``_references`` (raises on mismatch)."""
    from quantlab import evaluate

    hashes = evaluate._references(reference_root=code / "artifacts" / "reference")
    return {"ok": hashes == evaluate.REFERENCE_HASHES, "reference_hashes": hashes}


def gpu_check() -> dict[str, object]:
    """CUDA init on ``cuda:0``: an allocation and an exact small integer kernel, compared with
    the CPU. No matmul: a cuBLAS handle made before ``deterministic_settings`` sets
    ``CUBLAS_WORKSPACE_CONFIG`` breaks later deterministic scoring in the same process (seen on
    the Windows host), so the check stays off cuBLAS."""
    import torch

    if not torch.cuda.is_available():
        return {"ok": False, "cuda_available": False}
    device = torch.device("cuda:0")
    values = torch.arange(64, dtype=torch.float32)  # every partial sum stays below 2**24
    expected = (values * values + 1).sum()
    product = ((values.to(device) * values.to(device) + 1).sum()).cpu()
    torch.cuda.synchronize(device)
    properties = torch.cuda.get_device_properties(device)
    exact = bool(torch.equal(product, expected))
    return {
        "ok": exact,
        "cuda_available": True,
        "device_count": torch.cuda.device_count(),
        "name": properties.name,
        "capability": f"{properties.major}.{properties.minor}",
        "total_memory_bytes": int(properties.total_memory),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "kernel_exact": exact,
    }


def run_large_object(
    *, out: Path, run_id: str, flavor: str, own_prefix: Path, size_gb: float
) -> dict[str, object]:
    """``--check large-object`` in one stage status; raise :class:`PlumbingFailed` on failure."""
    check_output(out, own_prefix)
    identity = status.StageIdentity(
        stage="plumbing", arm=None, profile=None, mode=None, run_id=run_id
    )
    provenance = status.Provenance(
        source_sha=None,
        archive_sha256=None,
        hub_commit_sha=None,
        lock_sha256=runtime.JOB_LOCK_SHA256,
        image_digest=runtime.IMAGE_DIGEST,
        model_revision=None,
        device="cpu",
        flavor=flavor,
    )
    checks: dict[str, dict[str, object]] = {}
    result: dict[str, object] = {
        "format": RESULT_FORMAT,
        "check": "large-object",
        "run_id": run_id,
        "complete": False,
        "ok": None,
        "checks": checks,
    }
    with status.stage_status(out, identity, provenance):
        _save(out, result)
        checks["large_object"] = large_object_check(own_prefix, run_id, size_bytes(size_gb))
        result["complete"] = True
        result["ok"] = checks["large_object"]["ok"] is True
        _save(out, result)
        print(
            SUMMARY_PREFIX + json.dumps({"step": "large_object", "ok": result["ok"]}),
            flush=True,
        )
        if result["ok"] is not True:
            raise PlumbingFailed("plumbing steps failed: large_object")
    return result


def size_bytes(size_gb: object) -> int:
    """GB (10^9 bytes) as a whole positive byte count."""
    if (
        not isinstance(size_gb, int | float)
        or isinstance(size_gb, bool)
        or not math.isfinite(size_gb)
        or size_gb <= 0
    ):
        raise PlumbingRefused("--size-gb must be a positive number")
    nbytes = round(float(size_gb) * 10**9)
    if nbytes < 1:
        raise PlumbingRefused("--size-gb must give at least one byte")
    return nbytes


def _drop_cache(handle_fd: int, nbytes: int) -> bool:
    """Advise the kernel to drop the file's cached pages, where the call exists."""
    advise = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advise is None or flag is None:
        return False
    advise(handle_fd, 0, nbytes, flag)
    return True


def large_object_check(
    own_prefix: Path,
    run_id: str,
    nbytes: int,
    *,
    file_bytes: int = LARGE_OBJECT_FILE_BYTES,
    chunk_bytes: int = LARGE_OBJECT_CHUNK_BYTES,
) -> dict[str, object]:
    """Write ``nbytes`` of random data as files of at most ``file_bytes`` under the own prefix,
    read every file back and re-hash it, then delete them; record throughput both ways."""
    folder = own_prefix / f"cloudrun-large-object-{run_id}"
    folder.mkdir(exist_ok=False)
    written: list[tuple[Path, int, str]] = []
    cache_dropped = True
    begin = time.perf_counter()
    remaining, index = nbytes, 0
    while remaining:
        size = min(remaining, file_bytes)
        path = folder / f"part-{index:05d}.bin"
        checksum = hashlib.sha256()
        with path.open("xb") as handle:
            left = size
            while left:
                block = os.urandom(min(left, chunk_bytes))
                handle.write(block)
                checksum.update(block)
                left -= len(block)
            handle.flush()
            os.fsync(handle.fileno())
            cache_dropped = _drop_cache(handle.fileno(), size) and cache_dropped
        written.append((path, size, checksum.hexdigest()))
        remaining -= size
        index += 1
    write_seconds = time.perf_counter() - begin
    begin = time.perf_counter()
    matched = True
    for path, size, digest in written:
        checksum = hashlib.sha256()
        count = 0
        with path.open("rb") as handle:
            while block := handle.read(chunk_bytes):
                checksum.update(block)
                count += len(block)
        matched = matched and count == size and checksum.hexdigest() == digest
    read_seconds = time.perf_counter() - begin
    for path, _, _ in written:
        path.unlink()
    folder.rmdir()
    deleted = not os.path.lexists(folder)
    return {
        "ok": matched and deleted,
        "nbytes": nbytes,
        "files": len(written),
        "sha256_match": matched,
        "deleted": deleted,
        "write_seconds": write_seconds,
        "read_seconds": read_seconds,
        "write_bytes_per_second": nbytes / write_seconds if write_seconds > 0 else None,
        "read_bytes_per_second": nbytes / read_seconds if read_seconds > 0 else None,
        "read_cache_dropped": cache_dropped,
    }
