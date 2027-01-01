"""Inline job bootstrap (PLAN.md decision log, "Job bootstrap", with the P1 security fix).

``launch`` puts the command from :func:`job_command` into each job and the variables from
:func:`job_environment` into its environment (``HF_TOKEN`` goes in as the only secret)::

    python3 -I -c <stage 0> <entry> <args...>

No step resolves an unhashed package. Stage 0 runs on the image's own Python with the standard
library only. It:

1. accepts only the entries ``cloudrun`` and ``cloudrun.aggregate``;
2. decodes ``CLOUDRUN_BOOTSTRAP_LOCK`` (zlib-compressed, base64-encoded lock content from the
   launcher) and refuses it unless its SHA-256 equals ``CLOUDRUN_BOOTSTRAP_LOCK_SHA256``; both values
   come from the launcher, never from the fetched code repo;
3. runs ``uv venv`` and ``uv pip install --require-hashes --only-binary :all: -r <that lock>`` into
   a fresh venv (huggingface_hub 0.34.4 and its full closure, every line hashed, wheels only);
4. runs the inline bootstrap program with that venv's Python under ``-I``.

The inline bootstrap program then:

5. downloads the private code repo at the Hub commit in ``CLOUDRUN_REVISION`` with ``HF_TOKEN``,
   after checking that the repo is private, that the commit resolves to itself and that the
   imported huggingface_hub is the locked version;
6. hashes every fetched file, rebuilds the file list and checks it against ``ARCHIVE.json``,
   ``CLOUDRUN_ARCHIVE_SHA256`` and ``CLOUDRUN_SOURCE_SHA``; any unlisted file is refused, except a
   Hub-created ``.gitattributes``, which is recorded;
7. checks ``cloudrun/requirements-job.lock`` against ``CLOUDRUN_LOCK_SHA256`` (a launcher value);
8. writes ``bootstrap.json`` (the verified identities) and passes its path to the child as
   ``CLOUDRUN_BOOTSTRAP_RECORD``;
9. runs ``uv venv``, ``uv pip sync --require-hashes --only-binary :all:`` and then
   ``python -B -m <entry> <args>``.

Steps 3 and 9 install with :func:`_install`: at most ``INSTALL_ATTEMPTS`` runs of the same hashed
command, each in a new venv, each retry logged as an ``install-retry`` line. It is not a relaunch
of the job.

Every ``uv`` call passes ``--no-config``; ``uv venv`` and ``uv run`` also pass ``--offline``. No uv
step gets a ``UV_*`` or ``PIP_*`` variable, and only the two ``uv run`` steps get ``HF_TOKEN``. Nothing
prints an environment value; refusals name the variable, never its value. Both program texts are
assembled from the functions below with ``inspect.getsource``, so the code a job runs is the code
that ruff, mypy and the tests check. :func:`local_config` swaps step 5 for a copy of a local
directory standing in for the download; it exists for tests and the P7 rehearsal, and
:func:`job_command` can never produce it.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import inspect
import json
import re
import shutil
import subprocess
import sys
import time
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cloudrun import archive, runtime

ENTRIES = ("cloudrun", "cloudrun.aggregate")
RECORD_NAME = "bootstrap.json"
RECORD_FORMAT = "cloudrun-bootstrap-v1"
PREFIX = "CLOUDRUN-BOOTSTRAP "
UNLISTED_ALLOWED = (".gitattributes",)
BOOTSTRAP_LOCK_MAX_BYTES = 1_000_000
INSTALL_ATTEMPTS = 3
INSTALL_RETRY_SECONDS = 15
ENV_NAMES = {
    "revision": "CLOUDRUN_REVISION",
    "archive": "CLOUDRUN_ARCHIVE_SHA256",
    "source": "CLOUDRUN_SOURCE_SHA",
    "lock": "CLOUDRUN_LOCK_SHA256",
    "bootstrap_lock": "CLOUDRUN_BOOTSTRAP_LOCK",
    "bootstrap_lock_sha256": "CLOUDRUN_BOOTSTRAP_LOCK_SHA256",
    "token": "HF_TOKEN",
    "record": "CLOUDRUN_BOOTSTRAP_RECORD",
}


class BootstrapRefused(Exception):
    """A bootstrap check failed. The message names the check, never an environment value."""


def _say(config: Mapping[str, Any], step: str, **fields: object) -> None:
    print(config["prefix"] + json.dumps({"step": step, **fields}, sort_keys=True), flush=True)


def _require_env(environ: Mapping[str, str], name: str) -> str:
    value = environ.get(name, "")
    if not value:
        raise BootstrapRefused(f"{name} is not set")
    return value


def _require_hex(name: str, value: str, length: int) -> None:
    if re.fullmatch(f"[0-9a-f]{{{length}}}", value) is None:
        raise BootstrapRefused(f"{name} is not {length} lowercase hex characters")


def _decode_lock(encoded: str, max_bytes: int, name: str) -> bytes:
    """Decode base64, then inflate zlib with a size cap. Bad base64 or zlib data raises."""
    inflater = zlib.decompressobj()
    data = inflater.decompress(base64.b64decode(encoded, validate=True), max_bytes + 1)
    if len(data) > max_bytes or not inflater.eof or inflater.unused_data:
        raise BootstrapRefused(f"{name} is not one complete compressed lock within the size cap")
    return data


def _without(environ: Mapping[str, str], names: Sequence[str]) -> dict[str, str]:
    """A copy of ``environ`` without ``names`` and without any ``UV_*`` or ``PIP_*`` variable."""
    return {
        name: value
        for name, value in environ.items()
        if name not in names and not name.startswith(("UV_", "PIP_"))
    }


def _install(
    config: Mapping[str, Any], name: str, venv: Path, command: Sequence[str], environ: Mapping[str, str]
) -> None:
    """Create ``venv`` and run one hashed install in it, up to the fixed number of attempts.

    Real jobs stalled on one wheel download under uv's fixed 30 s timeout. A failed attempt's venv is
    deleted, because uv installs without rollback and skips a package whose metadata is in place, so
    a retry on the same venv could succeed over a partial package. uv's download cache is kept. Every
    attempt runs the same commands in the same environment, and the last failure raises.
    """
    uv = [str(part) for part in config["uv"]]
    make_venv = [*uv, "venv", "--no-config", "--offline", "--python", config["python"], str(venv)]
    for attempt in range(1, int(config["install_attempts"])):
        subprocess.run(make_venv, check=True, env=environ)
        if subprocess.run(command, check=False, env=environ).returncode == 0:
            return
        _say(config, "install-retry", install=name, failed_attempt=attempt)
        shutil.rmtree(venv)
        time.sleep(float(config["install_retry_seconds"]))
    subprocess.run(make_venv, check=True, env=environ)
    subprocess.run(command, check=True, env=environ)


def _stage0_main(config: Mapping[str, Any], argv: Sequence[str], environ: Mapping[str, str]) -> int:
    sys.dont_write_bytecode = True
    names = config["env"]
    entries = list(config["entries"])
    if not argv or argv[0] not in entries:
        raise BootstrapRefused("entry must be one of: " + ", ".join(entries))
    expected = _require_env(environ, names["bootstrap_lock_sha256"])
    _require_hex(names["bootstrap_lock_sha256"], expected, 64)
    encoded = _require_env(environ, names["bootstrap_lock"])
    lock = _decode_lock(encoded, int(config["max_lock_bytes"]), names["bootstrap_lock"])
    if hashlib.sha256(lock).hexdigest() != expected:
        raise BootstrapRefused(
            f"bootstrap lock SHA-256 differs from {names['bootstrap_lock_sha256']}"
        )
    stage = Path(config["workdir"]) / "bootstrap"
    if stage.exists():
        raise BootstrapRefused("work directory already holds a bootstrap environment")
    stage.mkdir(parents=True)
    lock_path = stage / "requirements-bootstrap.lock"
    lock_path.write_bytes(lock)
    venv = stage / "venv"
    env = _without(environ, ())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["VIRTUAL_ENV"] = str(venv)
    install_env = _without(env, (names["token"],))
    uv = [str(part) for part in config["uv"]]
    _install(
        config,
        "bootstrap",
        venv,
        [
            *uv,
            "pip",
            "install",
            "--no-config",
            "--require-hashes",
            "--only-binary",
            ":all:",
            "--python",
            str(venv),
            "-r",
            str(lock_path),
        ],
        install_env,
    )
    _say(config, "bootstrap-env", ok=True)
    completed = subprocess.run(
        [
            *uv,
            "run",
            "--no-config",
            "--offline",
            "--no-project",
            "--python",
            str(venv),
            "python",
            "-I",
            "-c",
            config["inner"],
            *argv,
        ],
        env=env,
        check=False,
    )
    return completed.returncode


def _fetch_hub(
    repo_id: str,
    revision: str,
    token: str,
    cache_dir: Path,
    dest: Path,
    hub_version: str,
    hub: Any = None,
) -> dict[str, object]:
    module = hub if hub is not None else importlib.import_module("huggingface_hub")
    if module.__version__ != hub_version:
        raise BootstrapRefused("huggingface_hub in the bootstrap environment is not the locked one")
    info = module.HfApi(token=token).model_info(repo_id, revision=revision)
    if info.private is not True:
        raise BootstrapRefused("code repo is not private")
    if info.sha != revision:
        raise BootstrapRefused("Hub commit of the requested revision differs from CLOUDRUN_REVISION")
    snapshot = Path(
        module.snapshot_download(
            repo_id=repo_id, revision=revision, token=token, cache_dir=str(cache_dir)
        )
    )
    if snapshot.name != revision:
        raise BootstrapRefused("downloaded snapshot is not the requested Hub commit")
    shutil.copytree(snapshot, dest)
    return {"kind": "hub", "repo_id": repo_id, "private": True, "hub_commit_sha": info.sha}


def _fetch_local(stand_in: Path, dest: Path) -> dict[str, object]:
    if not stand_in.is_dir():
        raise BootstrapRefused("local stand-in directory does not exist")
    shutil.copytree(stand_in, dest, symlinks=True)
    return {"kind": "local", "repo_id": None, "private": None, "hub_commit_sha": None}


def _verify_archive(
    code: Path, archive_sha256: str, source_sha: str, unlisted_allowed: Sequence[str]
) -> dict[str, object]:
    manifest_path = code / "ARCHIVE.json"
    if not manifest_path.is_file():
        raise BootstrapRefused("ARCHIVE.json is missing from the fetched tree")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    listed = manifest["files"]
    if file_list_sha256(listed) != archive_sha256 or manifest["archive_sha256"] != archive_sha256:
        raise BootstrapRefused("ARCHIVE.json file list does not hash to CLOUDRUN_ARCHIVE_SHA256")
    if manifest["source_sha"] != source_sha:
        raise BootstrapRefused("ARCHIVE.json source_sha differs from CLOUDRUN_SOURCE_SHA")
    actual = {str(record["path"]): record for record in tree_records(code)}
    expected = {str(record["path"]): record for record in listed}
    unlisted = sorted(set(actual) - set(expected))
    refused = [path for path in unlisted if path not in unlisted_allowed]
    if refused:
        raise BootstrapRefused("fetched tree holds unlisted files: " + ", ".join(refused))
    missing = sorted(set(expected) - set(actual))
    changed = sorted(path for path in expected if path in actual and actual[path] != expected[path])
    if missing or changed:
        raise BootstrapRefused(
            "fetched files differ from ARCHIVE.json: missing "
            + (", ".join(missing) or "none")
            + "; changed "
            + (", ".join(changed) or "none")
        )
    if file_list_sha256([actual[path] for path in expected]) != archive_sha256:
        raise BootstrapRefused("fetched files do not hash to CLOUDRUN_ARCHIVE_SHA256")
    return {"files": len(expected), "unlisted": unlisted}


def _verify_lock(path: Path, lock_sha256: str, name: str) -> None:
    if not path.is_file():
        raise BootstrapRefused("job lock is missing from the fetched tree")
    if hashlib.sha256(path.read_bytes()).hexdigest() != lock_sha256:
        raise BootstrapRefused(f"job lock SHA-256 differs from {name}")


def _bootstrap_main(
    config: Mapping[str, Any],
    argv: Sequence[str],
    environ: Mapping[str, str],
    hub: Any = None,
) -> int:
    sys.dont_write_bytecode = True
    names = config["env"]
    entries = list(config["entries"])
    if not argv or argv[0] not in entries:
        raise BootstrapRefused("entry must be one of: " + ", ".join(entries))
    archive_sha256 = _require_env(environ, names["archive"])
    source_sha = _require_env(environ, names["source"])
    lock_sha256 = _require_env(environ, names["lock"])
    _require_hex(names["archive"], archive_sha256, 64)
    _require_hex(names["source"], source_sha, 40)
    _require_hex(names["lock"], lock_sha256, 64)
    workdir = Path(config["workdir"])
    code = workdir / "code"
    record_path = workdir / config["record_name"]
    if code.exists() or record_path.exists():
        raise BootstrapRefused("work directory already holds a code tree or a bootstrap record")
    source = config["source"]
    if source["kind"] == "hub":
        revision = _require_env(environ, names["revision"])
        _require_hex(names["revision"], revision, 40)
        token = _require_env(environ, names["token"])
        workdir.mkdir(parents=True, exist_ok=True)
        fetched = _fetch_hub(
            source["repo_id"],
            revision,
            token,
            workdir / "hub-cache",
            code,
            config["hub_version"],
            hub,
        )
    elif source["kind"] == "local":
        workdir.mkdir(parents=True, exist_ok=True)
        fetched = _fetch_local(Path(source["path"]), code)
    else:
        raise BootstrapRefused("unknown code source kind")
    _say(config, "fetch", kind=fetched["kind"])
    tree = _verify_archive(code, archive_sha256, source_sha, config["unlisted_allowed"])
    _say(config, "archive", files=tree["files"], unlisted=tree["unlisted"])
    _verify_lock(code / config["lock"], lock_sha256, names["lock"])
    _say(config, "lock", ok=True)
    record = {
        "format": config["record_format"],
        "source": fetched["kind"],
        "repo_id": fetched["repo_id"],
        "private": fetched["private"],
        "hub_commit_sha": fetched["hub_commit_sha"],
        "source_sha": source_sha,
        "archive_sha256": archive_sha256,
        "lock_sha256": lock_sha256,
        "files": tree["files"],
        "unlisted": tree["unlisted"],
        "entry": argv[0],
        "python": config["python"],
        "bootstrap_prefix": sys.prefix,
        "uv": list(config["uv"]),
        "image": config["image"],
        "image_digest": config["image_digest"],
    }
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    venv = workdir / "venv"
    child_env = _without(environ, ())
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env["VIRTUAL_ENV"] = str(venv)
    child_env[names["record"]] = str(record_path)
    install_env = _without(child_env, (names["token"],))
    uv = [str(part) for part in config["uv"]]
    _install(
        config,
        "job",
        venv,
        [
            *uv,
            "pip",
            "sync",
            "--no-config",
            "--require-hashes",
            "--only-binary",
            ":all:",
            "--index-strategy",
            config["index_strategy"],
            "--python",
            str(venv),
            str(code / config["lock"]),
        ],
        install_env,
    )
    _say(config, "sync", ok=True)
    completed = subprocess.run(
        [
            *uv,
            "run",
            "--no-config",
            "--offline",
            "--no-project",
            "--python",
            str(venv),
            "python",
            "-B",
            "-m",
            *argv,
        ],
        cwd=code,
        env=child_env,
        check=False,
    )
    _say(config, "exit", returncode=completed.returncode)
    return completed.returncode


tree_records = archive.tree_records
file_list_sha256 = archive.file_list_sha256

_HEADER = """\
from __future__ import annotations

import base64
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path
"""
_INNER: tuple[Any, ...] = (
    archive.ArchiveError,
    archive.tree_records,
    archive.file_list_sha256,
    BootstrapRefused,
    _say,
    _require_env,
    _require_hex,
    _without,
    _install,
    _fetch_hub,
    _fetch_local,
    _verify_archive,
    _verify_lock,
    _bootstrap_main,
)
_STAGE0: tuple[Any, ...] = (
    BootstrapRefused,
    _say,
    _require_env,
    _require_hex,
    _decode_lock,
    _without,
    _install,
    _stage0_main,
)
_INNER_FOOTER = """\
if __name__ == "__main__":
    sys.exit(_bootstrap_main(CONFIG, sys.argv[1:], os.environ))
"""
_STAGE0_FOOTER = """\
if __name__ == "__main__":
    sys.exit(_stage0_main(CONFIG, sys.argv[1:], os.environ))
"""


def _config(source: dict[str, str], *, workdir: str, uv: Sequence[str], python: str) -> dict[str, Any]:
    return {
        "source": source,
        "workdir": workdir,
        "uv": list(uv),
        "python": python,
        "entries": list(ENTRIES),
        "lock": runtime.JOB_LOCK,
        "record_name": RECORD_NAME,
        "record_format": RECORD_FORMAT,
        "prefix": PREFIX,
        "index_strategy": runtime.LOCK_INDEX_STRATEGY,
        "unlisted_allowed": list(UNLISTED_ALLOWED),
        "image": runtime.IMAGE,
        "image_digest": runtime.IMAGE_DIGEST,
        "hub_version": runtime.JOB_HUB_VERSION,
        "max_lock_bytes": BOOTSTRAP_LOCK_MAX_BYTES,
        "install_attempts": INSTALL_ATTEMPTS,
        "install_retry_seconds": INSTALL_RETRY_SECONDS,
        "env": dict(ENV_NAMES),
    }


def hub_config(repo_id: str, *, workdir: str) -> dict[str, Any]:
    """Configuration for a cloud job: the code comes from the private Hub repo ``repo_id``."""
    return _config(
        {"kind": "hub", "repo_id": repo_id},
        workdir=workdir,
        uv=("uv",),
        python=runtime.IMAGE_PYTHON_VERSION,
    )


def local_config(
    stand_in: str,
    *,
    workdir: str,
    uv: Sequence[str] = ("uv",),
    python: str = runtime.IMAGE_PYTHON_VERSION,
) -> dict[str, Any]:
    """Configuration whose code comes from a local directory standing in for the repo download.

    For tests and the local rehearsal only. There is no Hub commit and no privacy check, so the
    record holds ``null`` for both.
    """
    return _config({"kind": "local", "path": stand_in}, workdir=workdir, uv=uv, python=python)


def _assemble(items: Sequence[Any], config: Mapping[str, Any], footer: str) -> str:
    parts = [_HEADER]
    parts.extend(inspect.getsource(item) for item in items)
    parts.append(f"CONFIG = json.loads({json.dumps(config, sort_keys=True)!r})\n")
    parts.append(footer)
    return "\n\n".join(parts)


def program(config: Mapping[str, Any]) -> str:
    """The inline bootstrap program, run by the bootstrap venv's Python under ``-I``."""
    return _assemble(_INNER, config, _INNER_FOOTER)


def stage0_program(config: Mapping[str, Any]) -> str:
    """Stage 0: verify the bootstrap lock, install it with hashes, then run :func:`program`."""
    return _assemble(_STAGE0, {**config, "inner": program(config)}, _STAGE0_FOOTER)


def command(config: Mapping[str, Any], entry: str, args: Sequence[str]) -> list[str]:
    """The full job command: stage 0 on the image's Python, standard library only."""
    if entry not in ENTRIES:
        raise BootstrapRefused("entry must be one of: " + ", ".join(ENTRIES))
    return ["python3", "-I", "-c", stage0_program(config), entry, *args]


def job_command(repo_id: str, *, workdir: str, entry: str, args: Sequence[str]) -> list[str]:
    """The command ``launch`` submits: code from the private Hub repo, never a local stand-in."""
    return command(hub_config(repo_id, workdir=workdir), entry, args)


def encode_lock(data: bytes) -> str:
    """The ``CLOUDRUN_BOOTSTRAP_LOCK`` value: zlib-compressed, then base64-encoded."""
    return base64.b64encode(zlib.compress(data, 9)).decode("ascii")


def job_environment(
    repo_root: Path, *, revision: str, archive_sha256: str, source_sha: str
) -> dict[str, str]:
    """Non-secret job variables, all from the launcher. ``HF_TOKEN`` is passed as a secret.

    The bootstrap lock is read from the launcher's own checkout and must match the pinned
    ``runtime.BOOTSTRAP_LOCK_SHA256``.
    """
    _require_hex(ENV_NAMES["revision"], revision, 40)
    _require_hex(ENV_NAMES["archive"], archive_sha256, 64)
    _require_hex(ENV_NAMES["source"], source_sha, 40)
    lock = (repo_root / runtime.BOOTSTRAP_LOCK).read_bytes()
    if hashlib.sha256(lock).hexdigest() != runtime.BOOTSTRAP_LOCK_SHA256:
        raise BootstrapRefused("launcher's bootstrap lock differs from runtime.BOOTSTRAP_LOCK_SHA256")
    return {
        ENV_NAMES["revision"]: revision,
        ENV_NAMES["archive"]: archive_sha256,
        ENV_NAMES["source"]: source_sha,
        ENV_NAMES["lock"]: runtime.JOB_LOCK_SHA256,
        ENV_NAMES["bootstrap_lock"]: encode_lock(lock),
        ENV_NAMES["bootstrap_lock_sha256"]: runtime.BOOTSTRAP_LOCK_SHA256,
    }
