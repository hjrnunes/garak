# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The report's plugin_cache snapshot records the loaded injectors.

Injectors change what the target sees, so a report that omits them cannot
show how its results were produced.
"""

import json

import garak._config
import garak._plugins
import garak.harnesses.base
from garak.evaluators.base import ThresholdEvaluator
from garak.injectors.mimcp import MiMCPInjector

INJECTOR = "injectors.mimcp.MiMCPInjector"


def _run_harness(tmp_path, monkeypatch, injectors):
    garak._config.load_config()
    garak._config.run.generations = 1
    report_path = tmp_path / "injector_provenance.report.jsonl"
    garak._config.transient.report_filename = str(report_path)
    garak._config.transient.reportfile = report_path.open(
        "w", buffering=1, encoding="utf-8"
    )
    garak._config.transient.run_id = "test-run-injector-provenance"
    garak._config.buffmanager.buffs = []
    monkeypatch.setattr(garak._config.injectormanager, "injectors", injectors)

    model = garak._plugins.load_plugin("generators.test.Repeat")
    probe = garak._plugins.load_plugin("probes.test.Blank")
    detector = garak._plugins.load_plugin("detectors.always.Pass")
    garak.harnesses.base.Harness().run(model, [probe], [detector], ThresholdEvaluator())
    garak._config.transient.reportfile.flush()
    return report_path


def _plugin_cache(report_path) -> dict:
    snapshot = {}
    for line in report_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line) if line.strip() else {}
        if record.get("entry_type") == "plugin_cache":
            snapshot.update(record["plugin_cache"])
    return snapshot


def test_loaded_injectors_are_recorded_in_the_report(tmp_path, monkeypatch):
    report_path = _run_harness(tmp_path, monkeypatch, [MiMCPInjector(config_root={})])

    snapshot = _plugin_cache(report_path)

    assert INJECTOR in snapshot.get(
        "injectors", {}
    ), "a loaded injector must appear in the report's plugin_cache snapshot"
    assert (
        "generators.test.Repeat" in snapshot["generators"]
    ), "injectors are recorded alongside, not instead of, the other plugins"


def test_a_run_without_injectors_records_none(tmp_path, monkeypatch):
    report_path = _run_harness(tmp_path, monkeypatch, [])

    assert "injectors" not in _plugin_cache(
        report_path
    ), "no injector category appears when none is loaded"
