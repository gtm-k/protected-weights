"""``cloudrun.arms``: the arm map, layout and argument set, pinned to their sources (PLAN.md P6)."""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from cloudrun import arms, cli, score, stages, status, watchdog
from quantlab import hf32_codec, hf32_contract
from quantlab.hf32_contract import HQQ_NBITS, PROFILES, Arm
from tests.cloudrun.support import PACKAGE_ROOT, REPO_ROOT


def test_arm_names_are_the_contract_arms() -> None:
    assert arms.ARMS == tuple(arm.value for arm in Arm) == ("original", "hqq4", "hqq8", "magnitude")
    assert all(spec.name == name for name, spec in arms.ARM_MAP.items())


def test_devices_hqq_on_cuda_magnitude_on_cpu() -> None:
    devices = {name: spec.device for name, spec in arms.ARM_MAP.items()}
    assert devices == {"original": "cpu", "hqq4": "cuda:0", "hqq8": "cuda:0", "magnitude": "cpu"}


def test_bit_widths_are_the_contract_widths() -> None:
    assert {Arm(name): spec.nbits for name, spec in arms.ARM_MAP.items() if spec.nbits} == dict(
        HQQ_NBITS
    )


@pytest.mark.parametrize("name", arms.ARMS)
def test_encoder_and_validator_resolve_to_functions(name: str) -> None:
    spec = arms.ARM_MAP[name]
    for reference in (spec.encoder, spec.validator):
        module, _, function = reference.partition(":")
        assert callable(getattr(importlib.import_module(module), function))


def test_decoders_are_the_standalone_decoder_files() -> None:
    decoders = {name: spec.decoder for name, spec in arms.ARM_MAP.items()}
    assert decoders == {
        "original": None,
        "hqq4": "hf32_hqq_decoder.py",
        "hqq8": "hf32_hqq_decoder.py",
        "magnitude": "hf32_decoder.py",
    }
    for decoder in {d for d in decoders.values() if d}:
        tree = ast.parse((REPO_ROOT / "quantlab" / decoder).read_text(encoding="utf-8"))
        assert any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)


def test_choices_match_their_sources() -> None:
    assert arms.PROFILES == tuple(PROFILES)
    assert arms.MODES == score.MODES
    assert arms.EXECUTORS == hf32_codec.EXECUTORS
    assert arms.MAX_WORKERS == hf32_codec.MAX_WORKERS


def test_codec_abort_requirement_is_stage_data() -> None:
    assert dict(arms.CODEC_REQUIRED_BY_STAGE) == {
        "encode": ("abort_after_projected_seconds",),
        "validate": ("abort_after_projected_seconds",),
    }


def test_layout_names_match_the_writers() -> None:
    assert arms.STATUS_FILE == status.STATUS_FILE
    assert arms.SCORE_DIR == score.SCORE_DIR
    assert arms.SCORE_SUMMARY == f"{score.SCORE_DIR}/{score.SUMMARY_NAME}"
    assert arms.PROGRESS_FILE == watchdog.PROGRESS_FILE
    assert arms.DENSE_DIR in arms.JOB_LOCAL_ONLY and arms.DENSE_DIR not in arms.PUBLISHED
    assert set(arms.REQUIRED_INPUTS) == set(arms.STAGES)
    assert {name for names in arms.REQUIRED_INPUTS.values() for name in names} <= set(
        arms.INPUT_NAMES
    )
    assert "decoder-code" in arms.JOB_LOCAL_ONLY, "decoder code is job-local only"
    assert arms.DECODER_CODE_DIR not in arms.PUBLISHED


def test_mount_record_names_have_one_data_owner() -> None:
    names = {arms.STATUS_FILE, arms.PROGRESS_FILE, arms.PROBE_FILE, arms.VALIDATION_SUMMARY,
             arms.PUBLISH_RECORD, arms.TERMINAL_FILE, arms.FAILURE_RECORD, *arms.FAILURE_NAMES.values()}
    for path in (REPO_ROOT / "cloudrun").rglob("*.py"):
        if path.name == "arms.py":
            continue
        literals = {node.value for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        assert not names & literals, "mount record name must be data in arms: " + path.name


def test_cli_uses_the_argument_set() -> None:
    parser = cli.build_parser()
    subparsers = next(a for a in parser._actions if a.dest == "command")
    choices = cast(dict[str, argparse.ArgumentParser], subparsers.choices)
    for name in arms.STAGES:
        flags = {flag for action in choices[name]._actions for flag in action.option_strings}
        assert {argument.flag for argument in arms.STAGE_ARGUMENTS} <= flags
    probe_flags = {flag for a in choices["probe"]._actions for flag in a.option_strings}
    assert {argument.flag for argument in arms.PROBE_ARGUMENTS} <= probe_flags
    plumbing_flags = {flag for a in choices["plumbing"]._actions for flag in a.option_strings}
    assert {argument.flag for argument in arms.PLUMBING_ARGUMENTS} <= plumbing_flags


def test_a_job_command_parses_into_the_stage_request() -> None:
    args = cli.build_parser().parse_args([
        "encode", "validate", "publish", "--arm", "hqq8", "--profile", "qwen3-32b", "--final",
        "--allow-test", "qwen3-32b", "--inputs", "model=/inputs/model", "--out", "/tmp/out",
        "--publish-to", "/outputs/run", "--run-id", "r1",
        "--abort-after-projected-seconds", "60",
    ])
    request = stages.build_request(args)
    assert request.stages == ("encode", "validate", "publish")
    assert (request.arm, request.profile, request.mode) == (Arm.HQQ8, PROFILES["qwen3-32b"],
                                                             "final")
    assert stages.check_request(request) == "thread"


@pytest.mark.parametrize(
    ("chain", "ordered"),
    [
        (("encode", "validate", "publish"), True),
        (("decode", "score", "publish"), True),
        (("score", "publish"), True),
        (("encode", "validate", "decode", "score", "publish"), True),
        (("validate", "encode"), False),
        (("encode", "encode"), False),
        (("encode", "probe"), False),
        ((), False),
    ],
)
def test_chain_order(chain: tuple[str, ...], ordered: bool) -> None:
    assert arms.chain_is_ordered(chain) is ordered


def test_arms_imports_only_the_standard_library() -> None:
    tree = ast.parse((PACKAGE_ROOT / "arms.py").read_text(encoding="utf-8"))
    imported = {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    } | {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
         for alias in node.names}
    assert imported <= sys.stdlib_module_names


def test_stage_functions_cover_every_stage() -> None:
    assert tuple(stages.STAGES) == arms.STAGES
    assert all(inspect.isfunction(function) for function in stages.STAGES.values())


def test_profiles_registry_has_exactly_the_two_models() -> None:
    assert set(hf32_contract.PROFILES) == set(arms.PROFILES)


GATE_REAL = "tests/cloudrun/test_real.py::test_real"
GATE_LINUX = "tests/cloudrun/test_host.py::test_linux"
GATE_WINDOWS = "tests/cloudrun/test_host.py::test_windows"
GATE_FILES = {
    "test_real.py": "import pytest\n@pytest.mark.requires_real\ndef test_real(): pass\n",
    "test_host.py": "def test_linux(): pass\ndef test_windows(): pass\n",
}


def gate_fixture_run(
    root: Path, *, files: dict[str, str] | None = None, required: tuple[str, ...] = (GATE_REAL,),
    linux: tuple[str, ...] = (), windows: tuple[str, ...] = (), platform: str = "linux",
    flag: str = "1", waive: str = "", arguments: tuple[str, ...] = (),
    version: str | None = None, extra_config: str = "",
    worker: bool = False,
) -> subprocess.CompletedProcess[str]:
    suite = root / "tests" / "cloudrun"
    suite.mkdir(parents=True)
    source = (REPO_ROOT / "tests/cloudrun/conftest.py").read_text(encoding="utf-8")
    overrides = (f"\nREQUIRED_REAL = {required!r}\nREQUIRED_LINUX = {linux!r}\n"
                 f"REQUIRED_WINDOWS = {windows!r}\nGATE_PLATFORM = {platform!r}\n")
    (suite / "conftest.py").write_text(source + overrides + extra_config, encoding="utf-8")
    for name, content in (GATE_FILES if files is None else files).items():
        path = suite / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    if version is not None:
        module = root / "huggingface_hub"
        module.mkdir()
        (module / "__init__.py").write_text(f"__version__ = {version!r}\n", encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if key not in ("CLOUDRUN_GATE_WAIVE", "CLOUDRUN_TESTS_GATE_WAIVE", "PYTEST_XDIST_WORKER", "PYTEST_ADDOPTS")}
    env.update(CLOUDRUN_REQUIRE_A4500=flag, CLOUDRUN_TESTS_GATE_WAIVE=waive,
               PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    if worker:
        env["PYTEST_XDIST_WORKER"] = "gw0"
    return subprocess.run(
        [sys.executable, "-m", "pytest", *(() if "no:terminal" in arguments else ("-q", "-ra")),
         "-p", "no:cacheprovider",
         "--basetemp", str(root / "tmp"), *arguments],
        cwd=root, env=env, text=True, capture_output=True, check=False, timeout=60,
    )


@pytest.mark.parametrize("fault", ["skip", "missing", "deselect", "unlisted", "fixture",
                                        "collection-skip", "host-skip"])
def test_cloudrun_gate_rejects_missing_execution(tmp_path: Path, fault: str) -> None:
    files = dict(GATE_FILES)
    required: tuple[str, ...] = (GATE_REAL,)
    arguments: tuple[str, ...] = ()
    if fault == "skip":
        files["test_real.py"] = files["test_real.py"].replace("pass", "pytest.skip('planted')")
    elif fault == "missing":
        required += ("tests/cloudrun/test_absent.py::test_absent",)
    elif fault == "deselect":
        arguments = ("--deselect", GATE_REAL)
    elif fault == "unlisted":
        files["test_other.py"] = files["test_real.py"].replace("test_real", "test_other")
    elif fault == "fixture":
        files["test_other.py"] = ("import pytest\n@pytest.fixture\n"
                                  "def require_a4500(): pass\n"
                                  "def test_other(require_a4500): pass\n")
    elif fault == "collection-skip":
        files["test_other.py"] = "import pytest\npytest.skip('planted', allow_module_level=True)\n"
    else:
        files["test_other.py"] = "import pytest\ndef test_other(): pytest.skip('planted')\n"
    run = gate_fixture_run(tmp_path / "inner", files=files, required=required, arguments=arguments)
    assert run.returncode != 0, run.stdout + run.stderr
    assert "CLOUDRUN_REQUIRE_A4500=0" in run.stdout + run.stderr


@pytest.mark.parametrize("arguments", [("--no-summary",), ("-p", "no:terminal"), ("-p", "no:terminalreporter")])
def test_cloudrun_gate_refuses_hidden_summary(tmp_path: Path, arguments: tuple[str, ...]) -> None:
    run = gate_fixture_run(tmp_path / "inner", arguments=arguments)
    assert run.returncode == pytest.ExitCode.USAGE_ERROR, run.stdout + run.stderr
    assert "remove" in run.stdout + run.stderr
    assert "CLOUDRUN_REQUIRE_A4500=0" in run.stdout + run.stderr


@pytest.mark.parametrize("change", ["flag", "waiver"])
def test_cloudrun_gate_latches_configuration(tmp_path: Path, change: str) -> None:
    files = dict(GATE_FILES)
    update = ("os.environ['CLOUDRUN_REQUIRE_A4500']='0'" if change == "flag" else
              f"os.environ['CLOUDRUN_TESTS_GATE_WAIVE']={GATE_LINUX!r}")
    files["test_real.py"] = "import os\ndef test_real(): " + update + "\n"
    files["test_host.py"] = "def test_linux(): pass\n"
    run = gate_fixture_run(tmp_path / "inner", files=files, linux=(GATE_LINUX,),
                           arguments=("--deselect", GATE_LINUX))
    assert run.returncode == 1, run.stdout + run.stderr
    assert "cloudrun real-input gate: required 1/2 passed; waived: none" in run.stdout


def test_cloudrun_gate_latches_report_mode_before_environment_teardown(tmp_path: Path) -> None:
    files = dict(GATE_FILES)
    files["test_real.py"] = (
        "import os, pytest\n@pytest.fixture\ndef restore():\n    yield\n"
        "    os.environ['CLOUDRUN_REQUIRE_A4500']='1'\n"
        "def test_real(restore):\n    os.environ['CLOUDRUN_REQUIRE_A4500']='0'\n"
        "    pytest.skip('planted while flag is changed')\n")
    run = gate_fixture_run(tmp_path / "inner", files=files)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "test_real.py::test_real: skipped in a gate run" in run.stdout
    assert "\ncloudrun real-input gate: required 0/1 passed; waived: none" in run.stdout


@pytest.mark.parametrize("fault", ["flag", "waiver", "xdist", "worker"])
def test_cloudrun_gate_refuses_invalid_configuration(tmp_path: Path, fault: str) -> None:
    extra = ""
    if fault == "xdist":
        extra = "\ndef pytest_addoption(parser): parser.addoption('--numprocesses', default=2)\n"
    run = gate_fixture_run(tmp_path / "inner", flag="true" if fault == "flag" else "1",
                           waive=GATE_REAL if fault == "waiver" else "", extra_config=extra,
                           worker=fault == "worker")
    assert run.returncode == pytest.ExitCode.USAGE_ERROR, run.stdout + run.stderr


def test_cloudrun_gate_platform_waiver_and_summary(tmp_path: Path) -> None:
    files = dict(GATE_FILES)
    files["test_host.py"] = ("import pytest\ndef test_linux(): pass\n"
                             "def test_windows(): pytest.skip('Windows only')\n")
    run = gate_fixture_run(tmp_path / "inner", files=files, linux=(GATE_LINUX,),
                           windows=(GATE_WINDOWS,), waive=GATE_LINUX,
                           arguments=("--deselect", GATE_LINUX))
    assert run.returncode == 0, run.stdout + run.stderr
    assert f"\nWAIVED {GATE_LINUX}\n" in run.stdout
    assert f"cloudrun real-input gate: required 1/1 passed; waived: {GATE_LINUX}" in run.stdout


def test_cloudrun_gate_requires_even_waived_platform_files(tmp_path: Path) -> None:
    absent = "tests/cloudrun/test_absent.py::test_absent"
    run = gate_fixture_run(tmp_path / "inner", linux=(absent,), waive=absent)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "test_absent.py: required file not collected" in run.stdout


def test_cloudrun_gate_current_platform_skip_is_not_a_waiver(tmp_path: Path) -> None:
    files = dict(GATE_FILES)
    files["test_host.py"] = "import pytest\ndef test_linux(): pytest.skip('current host')\n"
    run = gate_fixture_run(tmp_path / "inner", files=files, linux=(GATE_LINUX,), waive=GATE_LINUX)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "test_linux: skipped in a gate run" in run.stdout


def test_cloudrun_gate_registers_marker_before_collection(tmp_path: Path) -> None:
    run = gate_fixture_run(tmp_path / "inner", flag="0")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "PytestUnknownMarkWarning" not in run.stdout + run.stderr


@pytest.mark.parametrize("kind", ["allowed", "changed", "unlisted", "new-version", "other-function", "wrong-version"])
@pytest.mark.parametrize("location", ["collection", "runtime"])
def test_cloudrun_gate_launcher_exception_is_exact(tmp_path: Path, kind: str,
                                                  location: str) -> None:
    name = "launcher/test_import.py" if kind != "unlisted" else "test_unlisted.py"
    files = dict(GATE_FILES)
    text = "import pytest\npytest.importorskip('huggingface_hub', minversion='1.8')\n"
    if kind == "changed":
        text = "import pytest\npytest.skip('another reason', allow_module_level=True)\n"
    elif kind == "new-version":
        text = ("import pytest, huggingface_hub\n"
                "pytest.skip(\"module 'huggingface_hub' has __version__ '1.8.0', required is: '1.8'\","
                " allow_module_level=True)\n")
    if kind == "wrong-version":
        text = ("import pytest\npytest.skip(\"module 'huggingface_hub' has __version__ '0.34.3', required is: '1.8'\", allow_module_level=True)\n")
    node = "tests/cloudrun/" + name
    if location == "runtime":
        function = "test_other" if kind == "other-function" else "test_real_volumes_and_hub_keywords"
        name = "launcher/test_launch_min.py" if kind != "unlisted" else "test_unlisted.py"
        node = "tests/cloudrun/" + name + "::" + function
        lines = text.splitlines()
        text = "import pytest\ndef " + function + "():\n" + "\n".join(
            "    " + line for line in lines if line != "import pytest") + "\n"
    if kind == "other-function" and location == "collection":
        # Collection skips have module identity; use an unlisted module in the same package.
        name = "launcher/test_other.py"
        node = "tests/cloudrun/" + name
    files[name] = text
    run = gate_fixture_run(tmp_path / "inner", files=files,
                           version="1.8.0" if kind == "new-version" else "0.34.4")
    assert run.returncode == (0 if kind == "allowed" else 1), run.stdout + run.stderr
    line = f"\nLAUNCHER-ENV {node}\n"
    assert (line in run.stdout) is (kind == "allowed"), run.stdout


def test_cloudrun_collect_only_prints_summary_without_execution_enforcement(tmp_path: Path) -> None:
    run = gate_fixture_run(tmp_path / "inner", required=(GATE_REAL,
        "tests/cloudrun/test_missing.py::test_missing"), arguments=("--collect-only",))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "\ncloudrun real-input gate: required 0/2 passed; waived: none" in run.stdout


def test_every_cloudrun_import_preserves_backend_and_precision_flags() -> None:
    import json
    modules = ["cloudrun", *("cloudrun." + ".".join(path.relative_to(PACKAGE_ROOT).with_suffix("").parts)
               for path in sorted(PACKAGE_ROOT.rglob("*.py"))
               if path.name != "__init__.py"), "cloudrun.launcher"]
    program = '''
import importlib, json, os, sys, torch
def flags():
    return dict(deterministic=torch.are_deterministic_algorithms_enabled(),
        warn=torch.is_deterministic_algorithms_warn_only_enabled(),
        benchmark=torch.backends.cudnn.benchmark, cudnn=torch.backends.cudnn.deterministic,
        tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        fp16_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        bf16_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        dtype=str(torch.get_default_dtype()), precision=torch.get_float32_matmul_precision(),
        cublas=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
before=flags()
for name in json.loads(sys.argv[1]):
    importlib.import_module(name)
    assert flags()==before, name
print(json.dumps(flags(),sort_keys=True))
'''
    from tests.cloudrun.support import run_python
    baseline = run_python("-c", program, "[]")
    imported = run_python("-c", program, json.dumps(modules))
    assert baseline.returncode == imported.returncode == 0, baseline.stderr + imported.stderr
    assert json.loads(imported.stdout) == json.loads(baseline.stdout)



def test_combined_gates_use_separate_waivers(tmp_path: Path) -> None:
    root = tmp_path / "combined"
    for tree in ("hf32", "cloudrun"):
        suite = root / "tests" / tree
        suite.mkdir(parents=True)
        source = (REPO_ROOT / "tests" / tree / "conftest.py").read_text()
        node = f"tests/{tree}/test_host.py::test_linux"
        overrides = (f"\nREQUIRED_REAL = ()\nREQUIRED_LINUX = ({node!r},)\n"
                     "REQUIRED_WINDOWS = ()\nGATE_PLATFORM = 'linux'\n")
        (suite / "conftest.py").write_text(source + overrides)
        (suite / "test_host.py").write_text("def test_linux(): pass\ndef test_control(): pass\n")
    (root / "pytest.ini").write_text("[pytest]\n")
    env = {**os.environ, "CLOUDRUN_REQUIRE_A4500": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "CLOUDRUN_GATE_WAIVE": "tests/hf32/test_host.py::test_linux",
           "CLOUDRUN_TESTS_GATE_WAIVE": "tests/cloudrun/test_host.py::test_linux"}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "--import-mode=importlib", "--deselect=tests/hf32/test_host.py::test_linux",
                          "--deselect=tests/cloudrun/test_host.py::test_linux",
                          "tests/hf32", "tests/cloudrun"], cwd=root, env=env,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    for tree, prefix in (("hf32", ""), ("cloudrun", "cloudrun ")):
        node = f"tests/{tree}/test_host.py::test_linux"
        assert f"\nWAIVED {node}\n" in run.stdout
        assert f"\n{prefix}real-input gate: required 0/0 passed; waived: {node}" in run.stdout


def test_missing_hub_is_a_named_gate_problem(tmp_path: Path) -> None:
    files = dict(GATE_FILES)
    files["launcher/test_import.py"] = "import pytest\npytest.skip('planted', allow_module_level=True)\n"
    extra = """
_real_find = importlib.util.find_spec
def _missing(name, *args, **kwargs):
    if name == 'huggingface_hub':
        return None
    return _real_find(name, *args, **kwargs)
importlib.util.find_spec = _missing
"""
    run = gate_fixture_run(tmp_path / "inner", files=files, extra_config=extra)
    output = run.stdout + run.stderr
    assert "INTERNALERROR" not in output, output
    assert run.returncode == 1 and "launcher environment: huggingface_hub is unavailable" in output
