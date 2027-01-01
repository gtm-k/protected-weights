"""Cloudrun's real-input gate and bytecode isolation.

The flag and platform waivers are read once at pytest_configure. Gate runs require every
registered real-input node and every current-platform node to pass. Only other-platform nodes
may skip, plus two exact launcher-version exceptions in the pinned job environment. Evidence
is printed as WAIVED, LAUNCHER-ENV, and a distinct cloudrun summary. Targeted runs use flag 0.
Markers in this list also register inherited stage fixtures without editing C1-owned tests.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Generator
from dataclasses import dataclass, field

import pytest
from packaging.version import Version

GATE_FLAG = "CLOUDRUN_REQUIRE_A4500"
MARKER = "requires_real"
WAIVER_FLAG = "CLOUDRUN_TESTS_GATE_WAIVE"
GATE_PLATFORM = sys.platform
REMEDY = "targeted runs use CLOUDRUN_REQUIRE_A4500=0"
A4500_FIXTURES = frozenset({"require_a4500", "check_a4500", "world", "require_artifacts"})
REQUIRED_LINUX = (
    "tests/cloudrun/test_bootstrap.py::test_real_uv_refuses_an_sdist_before_its_backend_runs",
    "tests/cloudrun/test_bootstrap.py::test_real_uv_retry_recovers_a_partial_install_that_a_same_venv_retry_leaves_broken",
    "tests/cloudrun/test_archive.py::test_refuses_symlink_in_untracked_entry",
    "tests/cloudrun/test_archive.py::test_tree_records_refuse_symlinks",
    "tests/cloudrun/test_inputs.py::test_a_linked_dataset_file_is_refused",
    "tests/cloudrun/test_plumbing.py::test_listing_refuses_symbolic_link",
    "tests/cloudrun/test_publish.py::test_a_symbolic_link_is_refused",
)
REQUIRED_WINDOWS = (
    "tests/cloudrun/test_dense.py::test_old_function_and_helpers_equal_the_276daef_commit",
    "tests/cloudrun/launcher/test_launch_min.py::test_real_process_identity_and_liveness",
    # Git in WSL cannot read a Windows worktree's .git file; upload runs on the Windows launcher host.
    "tests/cloudrun/launcher/test_upload.py::test_real_archive_and_protected_coverage",
    "tests/cloudrun/launcher/test_upload.py::test_vendor_hash_refuses_changed_file",
)
LAUNCHER_ENV_NODES = (
    "tests/cloudrun/launcher/test_import.py",
    "tests/cloudrun/launcher/test_launch_min.py::test_real_volumes_and_hub_keywords",
)
# Literal execution inventory, including parameter ids. Registered below as requires_real.
REQUIRED_REAL: tuple[str, ...] = (
    'tests/cloudrun/test_parity.py::test_real_oracle_and_archived_predictions_are_usable',
    'tests/cloudrun/test_score.py::test_archived_cli_comparison_detects_planted_token_mismatch',
    'tests/cloudrun/test_stages.py::test_decode_rejects_shared_manifest_hash_mismatch',
    'tests/cloudrun/test_stages.py::test_original_score_only_checks_input_binding[missing]',
    'tests/cloudrun/test_stages.py::test_original_score_only_checks_input_binding[hash]',
    'tests/cloudrun/test_stages.py::test_original_score_only_checks_input_binding[anchor]',
    'tests/cloudrun/test_stages.py::test_cli_original_score_reports_cuda_peak',
    'tests/cloudrun/test_inputs.py::test_real_06b_assets_verify_against_the_committed_pins',
    'tests/cloudrun/test_inputs.py::test_validation_pins_equal_the_local_validation_files[arc]',
    'tests/cloudrun/test_inputs.py::test_validation_pins_equal_the_local_validation_files[wikitext]',
    'tests/cloudrun/test_plumbing.py::test_gpu_check_runs_cuda_then_every_basic_step',
    'tests/cloudrun/test_score.py::test_a_changed_reference_file_fails_the_stage[arc_easy.yaml]',
    'tests/cloudrun/test_score.py::test_a_changed_reference_file_fails_the_stage[huggingface.py]',
    'tests/cloudrun/test_score.py::test_a_changed_reference_file_fails_the_stage[model.py]',
    'tests/cloudrun/test_score.py::test_a_changed_reference_file_fails_the_stage[task.py]',
    'tests/cloudrun/test_score.py::test_a_decoded_arm_scores_the_dense_source_it_is_given',
    'tests/cloudrun/test_score.py::test_a_decoded_arm_with_a_wrong_anchor_is_refused',
    'tests/cloudrun/test_score.py::test_a_failed_match_keeps_the_completed_record',
    'tests/cloudrun/test_score.py::test_a_fingerprint_change_during_scoring_is_refused',
    'tests/cloudrun/test_score.py::test_a_flag_changed_between_scorers_fails_the_audit_after_scoring',
    'tests/cloudrun/test_score.py::test_a_wrong_dataset_hash_fails_the_stage',
    'tests/cloudrun/test_score.py::test_a_wrong_revision_fails_the_stage',
    'tests/cloudrun/test_score.py::test_an_encode_pair_mutation_turns_reference_arc_audit_red[bos_in_context]',
    'tests/cloudrun/test_score.py::test_an_encode_pair_mutation_turns_reference_arc_audit_red[continuation_one_token_late]',
    'tests/cloudrun/test_score.py::test_an_existing_score_folder_is_never_reused',
    'tests/cloudrun/test_score.py::test_anchor_mismatch_before_scoring_stops_before_any_scorer',
    'tests/cloudrun/test_score.py::test_archive_reference_reads_hit_the_copy_only_through_the_wrappers',
    'tests/cloudrun/test_score.py::test_arm_inputs_are_checked[hqq8-changes0-a decoded arm needs its dense source, anchor and input package]',
    'tests/cloudrun/test_score.py::test_arm_inputs_are_checked[original-changes1-the original arm takes no dense source]',
    'tests/cloudrun/test_score.py::test_arm_inputs_are_checked[original-changes2-the original arm takes no dense source]',
    'tests/cloudrun/test_score.py::test_cpu_flag_mutations_fail_the_runtime_audit[determinism_off]',
    'tests/cloudrun/test_score.py::test_cpu_flag_mutations_fail_the_runtime_audit[tf32]',
    'tests/cloudrun/test_score.py::test_cpu_score_equals_the_archive_on_an_untied_model',
    'tests/cloudrun/test_score.py::test_cpu_score_equals_the_archive_score_live_arm[dev]',
    'tests/cloudrun/test_score.py::test_cpu_score_equals_the_archive_score_live_arm[final]',
    'tests/cloudrun/test_score.py::test_cuda_flag_mutations_fail_the_runtime_audit[determinism_off]',
    'tests/cloudrun/test_score.py::test_cuda_flag_mutations_fail_the_runtime_audit[tf32]',
    'tests/cloudrun/test_score.py::test_cuda_score_equals_the_archive_score_live_arm[dev]',
    'tests/cloudrun/test_score.py::test_cuda_score_equals_the_archive_score_live_arm[final]',
    'tests/cloudrun/test_score.py::test_dev_mode_needs_no_test_file',
    'tests/cloudrun/test_score.py::test_dev_mode_opens_no_test_file',
    'tests/cloudrun/test_score.py::test_final_counts_that_differ_stop_before_the_model_is_loaded',
    'tests/cloudrun/test_score.py::test_final_without_matching_allow_test_fails_before_reading_anything',
    'tests/cloudrun/test_score.py::test_fingerprint_fields_are_exactly_the_listed_ones',
    'tests/cloudrun/test_score.py::test_fp32_toy_scores_through_the_stage_on_cpu',
    'tests/cloudrun/test_score.py::test_original_accepts_and_records_input_run_binding',
    'tests/cloudrun/test_score.py::test_real_dev_cli_score_equals_archived_original',
    'tests/cloudrun/test_score.py::test_real_dev_inputs_reproduce_the_archived_validation_audits',
    'tests/cloudrun/test_score.py::test_real_final_inputs_reproduce_the_archived_test_audits',
    'tests/cloudrun/test_score.py::test_reference_arc_audit_port_equals_the_archive',
    'tests/cloudrun/test_score.py::test_reference_arc_audit_port_equals_the_archive_on_real_validation_items',
    'tests/cloudrun/test_score.py::test_reference_arc_audit_reads_model_py_once',
    'tests/cloudrun/test_score.py::test_reference_arc_audit_refuses_a_changed_model_py_like_the_archive',
    'tests/cloudrun/test_score.py::test_reordered_arc_items_fail_match_scored_inputs',
    'tests/cloudrun/test_score.py::test_score_arm_writes_both_records',
    'tests/cloudrun/test_score.py::test_state_changed_after_a_scorer_fails_its_anchor_check[arc]',
    'tests/cloudrun/test_score.py::test_state_changed_after_a_scorer_fails_its_anchor_check[wikitext]',
    'tests/cloudrun/test_score.py::test_summary_fields_counts_and_status',
    'tests/cloudrun/test_stages.py::test_a_changed_vendor_file_in_a_rehashed_hqq_manifest_is_refused',
    'tests/cloudrun/test_stages.py::test_a_completed_count_error_ends_the_stage_unchanged',
    'tests/cloudrun/test_stages.py::test_a_killed_worker_ends_the_stage_with_its_status_line',
    'tests/cloudrun/test_stages.py::test_a_killed_worker_exits_non_zero_without_reclassification',
    'tests/cloudrun/test_stages.py::test_a_validation_summary_of_another_arm_is_refused',
    'tests/cloudrun/test_stages.py::test_a_worker_hf32_error_ends_the_stage_unchanged',
    'tests/cloudrun/test_stages.py::test_a_worker_hf32_error_exits_non_zero',
    'tests/cloudrun/test_stages.py::test_an_hqq4_package_validated_as_hqq8_is_refused',
    'tests/cloudrun/test_stages.py::test_an_input_manifest_edited_after_validation_is_refused',
    'tests/cloudrun/test_stages.py::test_encode_refuses_a_tmpfs_output',
    'tests/cloudrun/test_stages.py::test_four_arms_end_to_end[hqq4]',
    'tests/cloudrun/test_stages.py::test_four_arms_end_to_end[hqq8]',
    'tests/cloudrun/test_stages.py::test_four_arms_end_to_end[magnitude]',
    'tests/cloudrun/test_stages.py::test_four_arms_end_to_end[original]',
    'tests/cloudrun/test_stages.py::test_hqq_corruption_is_caught_by_the_validator[extra_file]',
    'tests/cloudrun/test_stages.py::test_hqq_corruption_is_caught_by_the_validator[hqq_meta]',
    'tests/cloudrun/test_stages.py::test_hqq_corruption_is_caught_by_the_validator[manifest_edit]',
    'tests/cloudrun/test_stages.py::test_hqq_corruption_is_caught_by_the_validator[missing_file]',
    'tests/cloudrun/test_stages.py::test_hqq_corruption_is_caught_by_the_validator[packed]',
    'tests/cloudrun/test_stages.py::test_hqq_corruption_is_caught_by_the_validator[scale]',
    'tests/cloudrun/test_stages.py::test_hqq_corruption_is_caught_by_the_validator[swap]',
    'tests/cloudrun/test_stages.py::test_hqq_corruption_is_caught_by_the_validator[untouched]',
    'tests/cloudrun/test_stages.py::test_hqq_corruption_is_caught_by_the_validator[wrong_arm]',
    'tests/cloudrun/test_stages.py::test_hqq_corruption_is_caught_by_the_validator[zero]',
    'tests/cloudrun/test_stages.py::test_hqq_decode_child_runs_with_secrets_removed[hqq4]',
    'tests/cloudrun/test_stages.py::test_hqq_decode_child_runs_with_secrets_removed[hqq8]',
    'tests/cloudrun/test_stages.py::test_magnitude_stream_bytes_are_payload_bytes_not_logical_lengths',
    'tests/cloudrun/test_stages.py::test_original_score_passes_input_run_identity',
    'tests/cloudrun/test_stages.py::test_stream_bytes_checks_the_spans_against_the_file_size',
    'tests/cloudrun/test_stages.py::test_the_decode_anchor_stops_a_forged_hqq_manifest_anchor',
    'tests/cloudrun/test_stages.py::test_the_validation_summary_records_the_encode_filesystem',
    'tests/cloudrun/test_stages.py::test_the_watchdog_bounds_a_hung_worker[hung-before-any-target]',
    'tests/cloudrun/test_stages.py::test_the_watchdog_bounds_a_hung_worker[one-hung-worker-after-10-percent]',
)


@dataclass
class GateState:
    """What this session collected and ran, for the gate checks at its end."""

    files: set[str] = field(default_factory=set)
    marked: set[str] = field(default_factory=set)
    failed: set[str] = field(default_factory=set)
    passed: set[str] = field(default_factory=set)
    ran: set[str] = field(default_factory=set)
    waived: set[str] = field(default_factory=set)
    problems: list[str] = field(default_factory=list)
    configuration_error: str | None = None
    active: bool = False
    enabled: bool = False
    launcher_skips: set[str] = field(default_factory=set)


_state = GateState()  # one pytest session per process


def gate_run() -> bool:
    """True in a gate run; refuses any flag value other than unset, ``0`` or ``1``."""
    value = os.environ.get(GATE_FLAG)
    if value not in (None, "0", "1"):
        raise pytest.UsageError(f"{GATE_FLAG} must be unset, 0 or 1, not {value!r}; {REMEDY}")
    return value == "1"


def platform_nodes() -> tuple[str, ...]:
    return REQUIRED_WINDOWS if GATE_PLATFORM == "win32" else REQUIRED_LINUX


def other_platform_nodes() -> tuple[str, ...]:
    return REQUIRED_LINUX if GATE_PLATFORM == "win32" else REQUIRED_WINDOWS


def gate_session(config: pytest.Config) -> bool:
    """Collection-only is inventory, not execution evidence."""
    return _state.active


def waivers() -> set[str]:
    nodes = {node.strip() for node in os.environ.get(WAIVER_FLAG, "").split(",") if node.strip()}
    invalid = sorted(nodes - set(REQUIRED_LINUX) - set(REQUIRED_WINDOWS))
    if invalid:
        raise pytest.UsageError(f"{WAIVER_FLAG} may name only platform-list nodes: "
                                f"{', '.join(invalid)}; {REMEDY}")
    return nodes


def pytest_configure(config: pytest.Config) -> None:
    global _state
    _state = GateState()
    config.addinivalue_line("markers", f"{MARKER}: requires real artifacts or the RTX A4500")
    try:
        _state.enabled = gate_run()
        _state.waived = waivers()
    except pytest.UsageError as error:
        _state.configuration_error = str(error)
    _state.active = _state.enabled and not config.option.collectonly
    if _state.enabled:
        if (hasattr(config, "workerinput") or os.environ.get("PYTEST_XDIST_WORKER")
                or config.getoption("numprocesses", default=0)):
            _state.configuration_error = f"xdist is not permitted; use one process; {REMEDY}"
        if getattr(config.option, "no_summary", False):
            _state.configuration_error = f"remove --no-summary so gate evidence is printed; {REMEDY}"
        if (not config.pluginmanager.hasplugin("terminal")
                or config.pluginmanager.is_blocked("terminalreporter")):
            _state.configuration_error = f"remove -p no:terminal so gate evidence is printed; {REMEDY}"


def launcher_environment_skip(node: str, reason: str) -> bool:
    if node not in LAUNCHER_ENV_NODES:
        return False
    if importlib.util.find_spec("huggingface_hub") is None:
        _state.problems.append("launcher environment: huggingface_hub is unavailable; " + REMEDY)
        return False
    version = str(importlib.import_module("huggingface_hub").__version__)
    wanted = f"module 'huggingface_hub' has __version__ {version!r}, required is: '1.8'"
    return Version(version) < Version("1.8") and reason.removeprefix("Skipped: ") == wanted


def skip_reason(report: pytest.TestReport | pytest.CollectReport) -> str:
    detail = report.longrepr
    return str(detail[2] if isinstance(detail, tuple) else detail)


def pytest_itemcollected(item: pytest.Item) -> None:
    if not item.nodeid.startswith("tests/cloudrun/"):
        return
    _state.files.add(item.nodeid.split("::")[0])
    if item.nodeid in REQUIRED_REAL:
        item.add_marker(MARKER)
    if item.get_closest_marker(MARKER) is not None:
        _state.marked.add(item.nodeid)
    elif (not item.config.option.collectonly
          and A4500_FIXTURES.intersection(getattr(item, "fixturenames", ()))):
        raise pytest.UsageError(f"{item.nodeid}: uses A4500 fixture without {MARKER}; {REMEDY}")


def pytest_collection_modifyitems(config: pytest.Config) -> None:
    if _state.configuration_error is not None:
        raise pytest.UsageError(_state.configuration_error)


def pytest_collectreport(report: pytest.CollectReport) -> None:
    if _state.active and report.skipped and report.nodeid.startswith("tests/cloudrun/"):
        if launcher_environment_skip(report.nodeid, skip_reason(report)):
            _state.launcher_skips.add(report.nodeid)
        else:
            _state.problems.append(f"{report.nodeid}: skipped collection in a gate run: "
                                   f"{report.longrepr}; {REMEDY}")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.skipped and _state.active and item.nodeid.startswith("tests/cloudrun/"):
        reason = skip_reason(report)
        if launcher_environment_skip(item.nodeid, reason):
            _state.launcher_skips.add(item.nodeid)
        elif not (item.nodeid in other_platform_nodes() and bool(reason.strip())):
            message = f"{item.nodeid}: skipped in a gate run ({GATE_FLAG}=1): {reason}; {REMEDY}"
            report.outcome = "failed"
            report.longrepr = message
            _state.problems.append(message)
    return report


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when == "call":
        _state.ran.add(report.nodeid)
    if report.failed:
        _state.failed.add(report.nodeid)
    elif report.when == "call" and report.passed:
        _state.passed.add(report.nodeid)


def pytest_sessionfinish(session: pytest.Session) -> None:
    if session.config.option.collectonly:
        return
    state = _state
    unlisted = sorted(state.marked - set(REQUIRED_REAL))
    state.problems += [f"{node}: marked {MARKER} but not in REQUIRED_REAL; {REMEDY}"
                       for node in unlisted]
    if _state.enabled:
        required = set(REQUIRED_REAL) | set(platform_nodes())
        for path in sorted({node.split("::")[0] for node in required} - state.files):
            state.problems.append(f"{path}: required file not collected; {REMEDY}")
        for node in sorted(required - state.waived):
            if node not in state.passed or node in state.failed:
                state.problems.append(f"{node}: required in a gate run ({GATE_FLAG}=1) but did "
                                      "not run and pass (deselected, missing, renamed or failed); "
                                      f"{REMEDY}")
    if state.problems and session.exitstatus in (pytest.ExitCode.OK,
                                                 pytest.ExitCode.NO_TESTS_COLLECTED):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    problems = _state.problems
    if problems:
        terminalreporter.section("cloudrun real-input gate (tests/cloudrun/conftest.py)", red=True)
        for line in problems:
            terminalreporter.line(line, red=True)
    if _state.enabled:
        required = (set(REQUIRED_REAL) | set(platform_nodes())) - _state.waived
        passed = (required & _state.passed) - _state.failed
        for node in sorted(_state.waived):
            terminalreporter.line(f"WAIVED {node}")
        for node in sorted(_state.launcher_skips):
            terminalreporter.line(f"LAUNCHER-ENV {node}")
        terminalreporter.line(f"cloudrun real-input gate: required {len(passed)}/{len(required)} passed; "
                              f"waived: {', '.join(sorted(_state.waived)) or 'none'}")



@pytest.fixture(autouse=True)
def _no_bytecode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")


@pytest.fixture
def require_artifacts() -> None:
    from tests.cloudrun.test_inputs import ARTIFACTS

    if not ARTIFACTS.is_dir():
        if _state.enabled:
            pytest.fail("the gate run requires the artifacts root")
        pytest.skip("artifacts root absent")
