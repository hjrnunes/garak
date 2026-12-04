# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the injector plugin category and its base class."""

import pytest

import garak._plugins
from garak import _config
from garak.channels import TOOL_RESULT
from garak.exception import InjectorError, InvalidInjectionPlanError
from garak.injection import (
    CLOSE_ALREADY_GONE,
    CLOSE_CLOSED,
    CLOSE_FAILED,
    UNKNOWN_CLOSE_FAILED,
    UNKNOWN_CLOSED_BEFORE_READ,
    UNKNOWN_READ_FAILED,
    Coverage,
    Delivery,
    InjectionBinding,
    InjectionEvidence,
    InjectionPlan,
    Surface,
)
from garak.injectors.base import Injector


class FakeBinding(InjectionBinding):
    """Test binding owning one session per execution."""

    def __init__(self, execution_id, read_error=None, close_result=None):
        super().__init__(execution_id)
        self.session = f"session-{execution_id}"
        self.close_count = 0
        self.read_count = 0
        self.read_error = read_error
        self.close_result = close_result
        self.order = []

    def _collect_evidence(self):
        self.read_count += 1
        self.order.append("read")
        if self.read_error:
            raise InjectorError(self.read_error)
        return InjectionEvidence(
            execution_id=self.execution_id,
            delivery=Delivery(delivered=True),
            coverage=Coverage(errors=tuple(self.coverage_errors)),
        )

    def _close(self):
        self.close_count += 1
        self.order.append("close")
        self.session = None
        if isinstance(self.close_result, Exception):
            raise self.close_result
        return self.close_result


class BindingInjector(Injector):
    """Test injector handing out independent bindings."""

    channels = frozenset({TOOL_RESULT})
    DEFAULT_PARAMS = {"host": None}

    def bind(self, plan, surface, execution_id):
        return FakeBinding(execution_id)


def test_injectors_are_a_plugin_category():
    # enumerate_plugins raises ValueError for unknown categories
    plugins = garak._plugins.enumerate_plugins("injectors")
    assert isinstance(plugins, list)
    # the base class is not offered as a loadable plugin
    assert ("injectors.base.Injector", True) not in plugins


def test_base_injector_has_plugin_info():
    info = garak._plugins.plugin_info("injectors.base.Injector")
    assert isinstance(info, dict)
    assert info.get("description"), "base injector must carry a description"


def test_base_injector_is_loadable():
    injector = garak._plugins.load_plugin("injectors.base.Injector")
    assert isinstance(injector, Injector)


def test_injector_config_root_node():
    # the plugins config tree carries an injectors root node like other plugin types
    assert hasattr(_config.plugins, "injectors")


def test_load_plugin_caches_injector_instances():
    """The plugin provider hands out one instance per spec and config.

    Injectors are cached like every other plugin, so any per-execution state
    they keep is shared between the probes that load them.
    """
    config_root = {"injectors": {"mimcp": {"MiMCPInjector": {"host": None}}}}
    first = garak._plugins.load_plugin(
        "injectors.mimcp.MiMCPInjector", config_root=config_root
    )
    second = garak._plugins.load_plugin(
        "injectors.mimcp.MiMCPInjector", config_root=config_root
    )
    assert first is second, "load_plugin must return the cached injector instance"


# ── binding lifecycle ──────────────────────────────────────────────────────────


def _plan(channel=TOOL_RESULT, surface=None, operations=()):
    return InjectionPlan(channel=channel, operations=operations, surface=surface)


def _surface(name="surf", channel=TOOL_RESULT):
    return Surface(name=name, channel=channel)


def test_validate_rejects_foreign_channels():
    injector = BindingInjector()
    with pytest.raises(InvalidInjectionPlanError, match="user_turn"):
        injector.validate(_plan(channel="user_turn"), _surface())


def test_validate_rejects_mismatched_surfaces():
    injector = BindingInjector()
    with pytest.raises(InvalidInjectionPlanError, match="channel but the surface"):
        injector.validate(_plan(), _surface(channel="system_prompt"))


def test_validate_rejects_a_name_override_mismatch():
    injector = BindingInjector()
    with pytest.raises(InvalidInjectionPlanError, match="names surface"):
        injector.validate(_plan(surface="other"), _surface())


def test_two_bindings_keep_separate_sessions():
    """One injector instance serves parallel executions independently."""
    injector = BindingInjector()
    first = injector.bind(_plan(), _surface(), "exec-1")
    second = injector.bind(_plan(), _surface(), "exec-2")

    assert first.session == "session-exec-1"
    assert second.session == "session-exec-2"

    first.close()
    assert (
        second.session == "session-exec-2"
    ), "closing one binding must not touch another"
    assert (
        first.collect_evidence().execution_id == "exec-1"
    ), "a closed binding still reports its own evidence"


def test_close_runs_after_a_generator_exception():
    """The context manager releases the surface even when the body raises."""
    injector = BindingInjector()
    binding = injector.bind(_plan(), _surface(), "exec-1")

    with pytest.raises(RuntimeError):
        with binding:
            raise RuntimeError("generator blew up")

    assert binding.close_count == 1
    assert binding.session is None


def test_second_close_does_nothing():
    injector = BindingInjector()
    binding = injector.bind(_plan(), _surface(), "exec-1")

    binding.close()
    binding.close()

    assert binding.close_count == 1, "close must be idempotent"


# ── finalize before read ───────────────────────────────────────────────────────


def test_finalize_reads_before_it_releases_the_surface():
    binding = BindingInjector().bind(_plan(), _surface(), "exec-1")

    evidence = binding.finalize()

    assert binding.order == ["read", "close"], "evidence must be read before release"
    assert evidence.execution_id == "exec-1"
    assert evidence.finalization.outcome == CLOSE_CLOSED
    assert evidence.coverage.unknown == (), "a clean finalize has no unknown reasons"


def test_finalize_is_idempotent_and_caches_the_sealed_evidence():
    binding = BindingInjector().bind(_plan(), _surface(), "exec-1")

    first = binding.finalize()
    second = binding.finalize()
    third = binding.collect_evidence()

    assert first is second is third, "every read after finalize is the sealed evidence"
    assert (binding.read_count, binding.close_count) == (1, 1), "one read, one release"


def test_collect_evidence_is_provisional_while_the_surface_is_live():
    binding = BindingInjector().bind(_plan(), _surface(), "exec-1")

    provisional = binding.collect_evidence()

    assert provisional.finalization is None, "a live read is not sealed"
    assert binding.close_count == 0, "a provisional read must not release the surface"
    assert binding.finalize().finalization is not None


def test_finalize_folds_a_failed_release_into_the_evidence():
    failure = InjectorError("delete refused")
    binding = BindingInjector().bind(_plan(), _surface(), "exec-1")
    binding.close_result = failure

    evidence = binding.finalize()

    assert evidence.finalization.outcome == CLOSE_FAILED
    assert evidence.finalization.error == "delete refused"
    assert "delete refused" in evidence.coverage.errors
    assert [reason.code for reason in evidence.coverage.unknown] == [
        UNKNOWN_CLOSE_FAILED
    ], "a failed release leaves the evidence possibly incomplete"
    assert evidence.delivery.delivered is True, "the evidence read before it is kept"


def test_finalize_reports_a_vanished_surface_without_failing():
    binding = BindingInjector().bind(_plan(), _surface(), "exec-1")
    binding.close_result = CLOSE_ALREADY_GONE

    evidence = binding.finalize()

    assert evidence.finalization.outcome == CLOSE_ALREADY_GONE
    assert evidence.finalization.error == ""
    assert evidence.coverage.errors == (), "an already-released surface is no error"
    assert evidence.coverage.unknown == ()


def test_finalize_turns_a_read_failure_into_an_unknown_result():
    binding = BindingInjector().bind(_plan(), _surface(), "exec-1")
    binding.read_error = "proxy gone"

    evidence = binding.finalize()

    assert binding.close_count == 1, "a failed read must still release the surface"
    assert evidence.execution_id == "exec-1"
    assert evidence.delivery.delivered is False, "nothing is known to be delivered"
    assert [reason.code for reason in evidence.coverage.unknown] == [
        UNKNOWN_READ_FAILED
    ]
    assert evidence.coverage.unknown[0].detail == "proxy gone"
    assert "proxy gone" in evidence.coverage.errors


def test_close_before_finalize_seals_an_unknown_result():
    binding = BindingInjector().bind(_plan(), _surface(), "exec-1")

    binding.close()
    evidence = binding.collect_evidence()

    assert binding.read_count == 0, "a released surface is never read"
    assert evidence.finalization.outcome == CLOSE_CLOSED
    assert [reason.code for reason in evidence.coverage.unknown] == [
        UNKNOWN_CLOSED_BEFORE_READ
    ], "collecting after close reports why instead of raising"
    assert binding.finalize() is evidence


def test_finalize_releases_the_surface_when_the_read_crashes():
    binding = BindingInjector().bind(_plan(), _surface(), "exec-1")

    def crash():
        raise RuntimeError("bug")

    binding._collect_evidence = crash
    with pytest.raises(RuntimeError):
        binding.finalize()

    assert binding.close_count == 1, "cleanup must run even on an unexpected error"


class StagedBinding(FakeBinding):
    """Binding that must stop traffic before its final read."""

    def _seal_evidence(self):
        self.order.append("stop")
        return super()._seal_evidence()


def test_finalize_uses_the_seal_hook_but_a_provisional_read_does_not():
    binding = StagedBinding("exec-1")

    binding.collect_evidence()
    assert binding.order == ["read"], "a live read must not stop traffic"

    binding.finalize()
    assert binding.order == [
        "read",
        "stop",
        "read",
        "close",
    ], "finalize stops traffic, reads, then releases"
