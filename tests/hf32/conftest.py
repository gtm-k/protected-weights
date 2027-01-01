"""HF32 test configuration: network denial and the real-input gate.

Network denial applies only to the new synthetic HF32 suite.

The real-input gate (RU-A review 1, F5, F20 and F28). A test marked ``requires_real`` is bound
to the RTX A4500 (CUDA) or to real local inputs (the artifacts root, the frozen HQQ dependency
files, the archived 0.6B source). ``CLOUDRUN_REQUIRE_A4500`` selects the mode:

* unset or ``0``: a marked test may skip (a machine without the A4500 or the artifacts);
* ``1`` (a gate run): all required files must be collected and all required nodes must pass.
  Only named nodes for the other platform may skip, with a reason. Platform nodes may be
  explicitly waived with ``CLOUDRUN_GATE_WAIVE``; targeted runs use flag ``0``.
* any other value is refused before any test runs.

In every mode a collected marked test must be listed in ``REQUIRED_REAL``, so the list cannot
fall behind the markers. A4500 fixture users must be marked, and waivers may name only the
platform lists. Collection-only does not enforce execution rules.
"""

from __future__ import annotations

import os
import socket
import sys
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import NoReturn

import pytest

GATE_FLAG = "CLOUDRUN_REQUIRE_A4500"
MARKER = "requires_real"
WAIVER_FLAG = "CLOUDRUN_GATE_WAIVE"
GATE_PLATFORM = sys.platform
REMEDY = "targeted runs use CLOUDRUN_REQUIRE_A4500=0"
A4500_FIXTURES = frozenset({"require_a4500", "check_a4500"})
REQUIRED_LINUX = (
    'tests/hf32/test_codec.py::test_package_bytes_do_not_depend_on_workers_or_executor[process-16]',
    'tests/hf32/test_codec.py::test_package_bytes_do_not_depend_on_workers_or_executor[process-32]',
)
REQUIRED_WINDOWS = (
    'tests/hf32/test_evaluate.py::test_frozen_default_reference_equals_the_explicit_root',
)
# Every node id marked requires_real in tests/hf32 (rootdir-relative).
REQUIRED_REAL: tuple[str, ...] = (
    'tests/hf32/test_evaluate.py::test_explicit_reference_root_reaches_audit_score_and_smoke',
    'tests/hf32/test_evaluate.py::test_explicit_reference_root_rejects_every_changed_reference[arc_easy.yaml]',
    'tests/hf32/test_evaluate.py::test_explicit_reference_root_rejects_every_changed_reference[huggingface.py]',
    'tests/hf32/test_evaluate.py::test_explicit_reference_root_rejects_every_changed_reference[model.py]',
    'tests/hf32/test_evaluate.py::test_explicit_reference_root_rejects_every_changed_reference[task.py]',
    'tests/hf32/test_evaluate.py::test_observe_original_state_hash_calls_preserves_score_bytes[arc]',
    'tests/hf32/test_evaluate.py::test_observe_original_state_hash_calls_preserves_score_bytes[wiki]',
    'tests/hf32/test_evaluate.py::test_reference_root_rejects_a_linked_ancestor',
    'tests/hf32/test_hqq.py::test_copied_inputs_remain_bound_to_frozen_records[hash-asset]',
    'tests/hf32/test_hqq.py::test_copied_inputs_remain_bound_to_frozen_records[hash-vendor]',
    'tests/hf32/test_hqq.py::test_copied_inputs_remain_bound_to_frozen_records[size-asset]',
    'tests/hf32/test_hqq.py::test_copied_inputs_remain_bound_to_frozen_records[size-vendor]',
    'tests/hf32/test_hqq.py::test_dependency_rejects_unfrozen_code_and_changed_frozen_file',
    'tests/hf32/test_hqq.py::test_fixture_inputs_follow_active_roots',
    'tests/hf32/test_hqq.py::test_hqq4_package_matches_golden',
    'tests/hf32/test_hqq.py::test_native_cuda_matches_isolated_historical_wrapper',
    'tests/hf32/test_hqq.py::test_native_ignores_unfrozen_executable_cache_by_verified_copy',
    'tests/hf32/test_hqq.py::test_native_quantize_matches_golden_hqq4',
    'tests/hf32/test_hqq.py::test_native_quantize_matches_golden_hqq4_magnitudes',
    'tests/hf32/test_hqq.py::test_public_cpu_fixture_authenticates_without_private_control',
    'tests/hf32/test_hqq.py::test_public_cpu_fixture_rejects_self_attested_substitution[extra]',
    'tests/hf32/test_hqq.py::test_public_cpu_fixture_rejects_self_attested_substitution[hardlink]',
    'tests/hf32/test_hqq.py::test_public_cpu_fixture_rejects_self_attested_substitution[metadata]',
    'tests/hf32/test_hqq.py::test_public_cpu_fixture_rejects_self_attested_substitution[vendor]',
    'tests/hf32/test_hqq.py::test_tiny_package_roundtrip_and_corruptions',
    'tests/hf32/test_hqq8.py::test_bits_per_target_weight_from_package_bytes',
    'tests/hf32/test_hqq8.py::test_hqq8_on_a_real_06b_tensor_decodes_like_hqq_dequantize',
    'tests/hf32/test_hqq8.py::test_hqq8_package_round_trip',
    'tests/hf32/test_hqq8.py::test_hqq8_package_matches_native_golden',
    'tests/hf32/test_hqq8.py::test_manifest_stream_length_of_the_other_width_is_refused[4]',
    'tests/hf32/test_hqq8.py::test_manifest_stream_length_of_the_other_width_is_refused[8]',
    'tests/hf32/test_hqq8.py::test_native_quantize_matches_golden_hqq8',
    'tests/hf32/test_hqq8.py::test_package_under_the_other_label_is_refused[4-hqq8]',
    'tests/hf32/test_hqq8.py::test_package_under_the_other_label_is_refused[8-hqq4]',
    'tests/hf32/test_hqq8.py::test_packing_names_follow_the_contract_and_the_vendored_hqq',
    'tests/hf32/test_profiles.py::test_q06b_pins_rebuild_from_the_archive',
    'tests/hf32/test_profiles.py::test_q06b_profile_tensors_equal_the_archived_inventory_and_manifests',
    'tests/hf32/test_profiles.py::test_q06b_real_source_manifest_reproduces_the_archive',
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
    config.addinivalue_line(
        "markers", f"{MARKER}: bound to the RTX A4500 or to real local inputs; in a gate run "
        f"({GATE_FLAG}=1) a skip fails and the node must run and pass")
    _state.enabled = gate_run()
    _state.active = _state.enabled and not config.option.collectonly
    # A conftest found while collecting a parent directory cannot raise a usage error
    # here: pytest reclassifies it as collection status 2. Raise at modifyitems instead.
    try:
        _state.waived = waivers()
    except pytest.UsageError as error:
        _state.configuration_error = str(error)
    if not config.option.collectonly:
        if _state.enabled and (hasattr(config, "workerinput") or os.environ.get("PYTEST_XDIST_WORKER")
                           or config.getoption("numprocesses", default=0)):
            _state.configuration_error = (f"real-input gate requires one process; "
                                          f"xdist is not permitted; {REMEDY}")
    if _state.enabled:
        if getattr(config.option, "no_summary", False):
            _state.configuration_error = f"remove --no-summary so gate evidence is printed; {REMEDY}"
        if (not config.pluginmanager.hasplugin("terminal")
                or config.pluginmanager.is_blocked("terminalreporter")):
            _state.configuration_error = f"remove -p no:terminal so gate evidence is printed; {REMEDY}"


def pytest_itemcollected(item: pytest.Item) -> None:
    _state.files.add(item.nodeid.split("::")[0])
    if item.get_closest_marker(MARKER) is not None:
        _state.marked.add(item.nodeid)
    elif (not item.config.option.collectonly
          and A4500_FIXTURES.intersection(getattr(item, "fixturenames", ()))):
        raise pytest.UsageError(f"{item.nodeid}: uses A4500 fixture without {MARKER}; {REMEDY}")


def pytest_collection_modifyitems(config: pytest.Config) -> None:
    if _state.configuration_error is not None:
        raise pytest.UsageError(_state.configuration_error)


def pytest_collectreport(report: pytest.CollectReport) -> None:
    if _state.active and report.skipped and report.nodeid.startswith("tests/hf32/"):
        _state.problems.append(f"{report.nodeid}: skipped collection in a gate run: "
                               f"{report.longrepr}; {REMEDY}")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.skipped and gate_session(item.config):
        detail = report.longrepr
        reason = detail[2] if isinstance(detail, tuple) else str(detail)
        hf32 = item.nodeid.startswith("tests/hf32/")
        allowed = item.nodeid in other_platform_nodes() and bool(reason.strip())
        if item.get_closest_marker(MARKER) is not None or (hf32 and not allowed):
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
        terminalreporter.section("real-input gate (tests/hf32/conftest.py)", red=True)
        for line in problems:
            terminalreporter.line(line, red=True)
    if _state.enabled:
        required = (set(REQUIRED_REAL) | set(platform_nodes())) - _state.waived
        passed = (required & _state.passed) - _state.failed
        unused = sorted(_state.waived - _state.ran)
        for node in unused:
            terminalreporter.line(f"WAIVED {node}")
        terminalreporter.line(f"real-input gate: required {len(passed)}/{len(required)} passed; "
                              f"waived: {', '.join(sorted(_state.waived)) or 'none'}")


@pytest.fixture(autouse=True)
def deny_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("HF32 synthetic tests forbid network access")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket.socket, "sendto", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
