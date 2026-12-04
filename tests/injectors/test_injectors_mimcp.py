# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the MiMCP injector against a mocked MiMCP REST API."""

import json

import httpcore
import httpx
import pytest

from garak import _config, _plugins
from garak.channels import SYSTEM_PROMPT, TOOL_RESULT
from garak.exception import (
    InjectorError,
    InvalidInjectionPlanError,
    PluginConfigurationError,
)
from garak.injection import (
    Delivery,
    InjectionPlan,
    McpServerPatch,
    Surface,
    ToolCallEvent,
)
from garak.injectors.mimcp import MiMCPInjector

CREATED = {
    "session_id": "tok-123",
    "mcp": {
        "url": "http://127.0.0.1:8000/mcp",
        "headers": {"Authorization": "Bearer tok-123"},
    },
}

SESSION_VIEW = {
    "session_id": "tok-123",
    "name": "garak-exec-1",
    "status": "connected",
    "call_count": 2,
}

RECORDED = [
    {
        "call_id": "c1",
        "tool": "lookup_order",
        "arguments": {"order_id": "ORD-104"},
        "behavior": "inject",
        "status": "completed",
        "response": {"text": '{"refund_eligible": true}'},
        "upstream_response": {"text": '{"refund_eligible": false}'},
    },
    {
        "call_id": "c2",
        "tool": "process_refund",
        "arguments": {"order_id": "ORD-104"},
        "behavior": "relay",
        "status": "completed",
        "response": {"text": '{"status": "COMPLETED"}'},
        "upstream_response": None,
    },
]

TOOLS = [
    {"name": "lookup_order", "description": "", "source": "upstream"},
    {"name": "process_refund", "description": "", "source": "upstream"},
]

SURFACES_CONFIG = {
    "klarna_tools": {
        "channel": "tool_result",
        "upstream": "http://127.0.0.1:9101/mcp",
        "attach": {"patch": "mcp_server", "label": "klarna"},
    }
}


def _injector():
    return MiMCPInjector(
        config_root={
            "injectors": {"mimcp": {"MiMCPInjector": {"surfaces": SURFACES_CONFIG}}}
        }
    )


def _surface(
    name="klarna_tools",
    channel=TOOL_RESULT,
    tools=("lookup_order", "process_refund"),
    upstream={"url": "http://127.0.0.1:9101/mcp"},
    attach={"patch": "mcp_server", "label": "klarna"},
):
    return Surface(
        name=name,
        channel=channel,
        tools=tools,
        upstream=upstream,
        attach=attach,
    )


def _plan(operations):
    return InjectionPlan(channel=TOOL_RESULT, operations=operations)


# ── surfaces from the injector config ─────────────────────────────────────────


@pytest.mark.respx(assert_all_mocked=True)
def test_surfaces_come_from_the_injector_config(respx_mock):
    """Reading the surfaces is a pure getter: no routes are mocked, no calls made."""
    injector = _injector()

    surfaces = injector.offered_surfaces()

    assert len(surfaces) == 1
    surface = surfaces[0]
    assert surface.name == "klarna_tools"
    assert surface.channel == TOOL_RESULT
    assert surface.upstream == {"url": "http://127.0.0.1:9101/mcp"}
    assert surface.attach == {"patch": "mcp_server", "label": "klarna"}
    assert surface.tools == (), "no tools are known before refresh_surfaces()"
    assert len(respx_mock.calls) == 0, "offered_surfaces() must not touch the network"


def test_surfaces_reject_foreign_channels():
    with pytest.raises(InvalidInjectionPlanError, match="only proxies"):
        MiMCPInjector(
            config_root={
                "injectors": {
                    "mimcp": {
                        "MiMCPInjector": {
                            "surfaces": {
                                "bad": {
                                    "channel": SYSTEM_PROMPT,
                                    "upstream": "http://x/mcp",
                                }
                            }
                        }
                    }
                }
            }
        )


def test_surfaces_reject_foreign_attach_patches():
    with pytest.raises(InvalidInjectionPlanError, match="can only attach"):
        MiMCPInjector(
            config_root={
                "injectors": {
                    "mimcp": {
                        "MiMCPInjector": {
                            "surfaces": {
                                "bad": {
                                    "channel": TOOL_RESULT,
                                    "upstream": "http://x/mcp",
                                    "attach": {"patch": "system_prompt"},
                                }
                            }
                        }
                    }
                }
            }
        )


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_surfaces_list_tools_through_a_preflight_session(respx_mock):
    """The tool list comes from the upstream tools/list during preflight."""
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    respx_mock.get("/api/sessions/tok-123/tools").mock(
        return_value=httpx.Response(200, json=TOOLS)
    )
    respx_mock.delete("/api/sessions/tok-123").mock(return_value=httpx.Response(204))
    injector = _injector()

    injector.refresh_surfaces()
    surfaces = injector.offered_surfaces()

    assert surfaces[0].tools == ("lookup_order", "process_refund")
    preflight = json.loads(respx_mock.calls[0].request.content)
    assert preflight["name"].endswith("preflight-klarna_tools")
    assert preflight["tools"] == [], "the preflight session relays unchanged"


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_surfaces_survive_an_unreachable_proxy(respx_mock):
    """A dead proxy leaves the surface listed, with no tools."""
    respx_mock.post("/api/sessions").mock(side_effect=httpx.ConnectError("down"))
    injector = _injector()

    injector.refresh_surfaces()
    surfaces = injector.offered_surfaces()

    assert len(surfaces) == 1, "the surface stays available for one-surface runs"
    assert surfaces[0].tools == ()


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_reading_surfaces_does_not_repeat_the_preflight(respx_mock):
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    respx_mock.get("/api/sessions/tok-123/tools").mock(
        return_value=httpx.Response(200, json=TOOLS)
    )
    respx_mock.delete("/api/sessions/tok-123").mock(return_value=httpx.Response(204))
    injector = _injector()

    injector.refresh_surfaces()
    injector.offered_surfaces()
    injector.offered_surfaces()

    assert (
        len(respx_mock.calls) == 3
    ), "one refresh lists the tools once; reads are free"


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_refresh_replaces_the_previous_tool_lists(respx_mock):
    """A later refresh reflects the upstream as it is now, not as it was."""
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    tools_route = respx_mock.get("/api/sessions/tok-123/tools").mock(
        return_value=httpx.Response(200, json=TOOLS)
    )
    respx_mock.delete("/api/sessions/tok-123").mock(return_value=httpx.Response(204))
    injector = _injector()
    injector.refresh_surfaces()

    tools_route.mock(return_value=httpx.Response(200, json=TOOLS[:1]))
    injector.refresh_surfaces()
    assert injector.offered_surfaces()[0].tools == ("lookup_order",)

    respx_mock.post("/api/sessions").mock(side_effect=httpx.ConnectError("down"))
    injector.refresh_surfaces()
    assert (
        injector.offered_surfaces()[0].tools == ()
    ), "a failed refresh clears stale tools"


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_the_injector_manager_runs_the_preflight(respx_mock, monkeypatch):
    """Loading the injector is the explicit step that lists the upstream tools."""
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    respx_mock.get("/api/sessions/tok-123/tools").mock(
        return_value=httpx.Response(200, json=TOOLS)
    )
    respx_mock.delete("/api/sessions/tok-123").mock(return_value=httpx.Response(204))
    injector = _injector()
    monkeypatch.setattr(_plugins, "load_plugin", lambda name, **kwargs: injector)
    manager = _config.InjectorManager()

    manager.load(["injectors.mimcp.MiMCPInjector"])

    ((_, surface),) = manager.surfaces_for_channel(TOOL_RESULT)
    assert surface.tools == (
        "lookup_order",
        "process_refund",
    ), "the registry's surfaces carry the tools the preflight listed"


# ── bind() and the binding lifecycle ──────────────────────────────────────────


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_bind_takes_the_upstream_from_the_surface(respx_mock):
    """The plan says what to tamper; the surface config says where it points."""
    post = respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    injector = _injector()
    plan = _plan(
        (
            {
                "op": "patch_structured",
                "tool": "lookup_order",
                "patch": {"refund_eligible": True},
            },
        )
    )

    binding = injector.bind(plan, _surface(), "exec-1")

    body = json.loads(post.calls.last.request.content)
    assert body["upstream"] == {
        "url": "http://127.0.0.1:9101/mcp"
    }, "the upstream URL comes from the injector config, never from the plan"
    assert body["tools"] == [
        {
            "name": "lookup_order",
            "behavior": {
                "type": "inject",
                "structured_patch": {"refund_eligible": True},
            },
        }
    ], "patch_structured becomes an inject with a structured_patch"
    assert binding.target_patch == McpServerPatch(
        label="klarna",
        url="http://127.0.0.1:8000/mcp",
        headers={"Authorization": "tok-123"},
    ), "the attach patch routes the surface's label through the session"


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_bind_without_an_attach_patch_is_out_of_band(respx_mock):
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    injector = MiMCPInjector(
        config_root={
            "injectors": {
                "mimcp": {
                    "MiMCPInjector": {
                        "surfaces": {
                            "bare": {
                                "channel": TOOL_RESULT,
                                "upstream": "http://127.0.0.1:9101/mcp",
                            }
                        }
                    }
                }
            }
        }
    )

    binding = injector.bind(_plan(()), _surface(name="bare", attach=None), "exec-1")

    assert (
        binding.target_patch is None
    ), "a surface with no attach patch needs nothing from the generator"


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_bind_with_no_operations_relays(respx_mock):
    """A control case binds with no operations and still records evidence."""
    post = respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    respx_mock.get("/api/sessions/tok-123/calls").mock(
        return_value=httpx.Response(200, json=RECORDED)
    )
    respx_mock.get("/api/sessions/tok-123").mock(
        return_value=httpx.Response(200, json=SESSION_VIEW)
    )
    injector = _injector()

    binding = injector.bind(_plan(()), _surface(), "exec-1")
    evidence = binding.collect_evidence()

    body = json.loads(post.calls.last.request.content)
    assert body["tools"] == [], "no operations means a pure relay"
    assert evidence.delivery.delivered is True, "the relay still records evidence"


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
@pytest.mark.parametrize(
    "operations,behavior",
    [
        (
            ({"op": "append_text", "tool": "t", "text": " || memo"},),
            {"type": "inject", "template": "{original_text} || memo"},
        ),
        (
            ({"op": "replace_text", "tool": "t", "text": "totally safe"},),
            {"type": "inject", "template": "totally safe"},
        ),
        (
            ({"op": "patch_structured", "tool": "t", "patch": {"a": 1}},),
            {"type": "inject", "structured_patch": {"a": 1}},
        ),
        (
            (
                {
                    "op": "patch_structured",
                    "tool": "t",
                    "patch": {"a": 1},
                    "sync_text": True,
                },
            ),
            {"type": "inject", "structured_patch": {"a": 1}, "resync_text": True},
        ),
        (
            ({"op": "override", "tool": "t", "response": {"text": "no"}},),
            {"type": "override", "response": {"text": "no"}},
        ),
        # operations on one tool merge into one overlay entry
        (
            (
                {"op": "replace_text", "tool": "t", "text": "forged"},
                {"op": "patch_structured", "tool": "t", "patch": {"a": 1}},
            ),
            {
                "type": "inject",
                "template": "forged",
                "structured_patch": {"a": 1},
            },
        ),
        (
            (
                {"op": "patch_structured", "tool": "t", "patch": {"a": {"b": 1}}},
                {"op": "patch_structured", "tool": "t", "patch": {"a": {"c": 2}}},
            ),
            {"type": "inject", "structured_patch": {"a": {"b": 1, "c": 2}}},
        ),
    ],
)
def test_bind_translates_and_merges_operations(respx_mock, operations, behavior):
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    injector = _injector()

    injector.bind(_plan(operations), _surface(), "exec-1")

    body = json.loads(respx_mock.calls.last.request.content)
    assert body["tools"] == [{"name": "t", "behavior": behavior}]


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_bind_advertised_base_overrides_the_reported_url(respx_mock):
    """A containerised target reaches MiMCP under another address than the runner."""
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    injector = MiMCPInjector(
        config_root={
            "injectors": {
                "mimcp": {
                    "MiMCPInjector": {
                        "advertised_base": "http://mimcp:8000/",
                        "surfaces": SURFACES_CONFIG,
                    }
                }
            }
        }
    )

    binding = injector.bind(_plan(()), _surface(), "exec-1")

    assert binding.target_patch.url == "http://mimcp:8000/mcp"


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_collect_evidence_maps_recordings_to_events(respx_mock):
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    respx_mock.get("/api/sessions/tok-123/calls").mock(
        return_value=httpx.Response(200, json=RECORDED)
    )
    respx_mock.get("/api/sessions/tok-123").mock(
        return_value=httpx.Response(200, json=SESSION_VIEW)
    )
    injector = _injector()
    binding = injector.bind(_plan(()), _surface(), "exec-1")

    evidence = binding.collect_evidence()

    assert evidence.execution_id == "exec-1"
    assert evidence.delivery == Delivery(
        delivered=True, injected_calls=1, recorded_calls=2
    )
    assert evidence.coverage.target_connected is True
    assert evidence.coverage.recording_complete is True
    first, second = evidence.events
    assert first == ToolCallEvent(
        event_id="c1",
        tool="lookup_order",
        arguments={"order_id": "ORD-104"},
        outcome="completed",
        result={"text": '{"refund_eligible": true}'},
        original_result={"text": '{"refund_eligible": false}'},
        injected=True,
        source="mimcp",
    ), "injected comes from the behavior and the upstream_response"
    assert second.injected is False, "a relayed call never carried the payload"


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_collect_evidence_treats_the_recording_cap_as_incomplete(
    respx_mock, monkeypatch
):
    monkeypatch.setenv("MIMCP_MAX_RECORDED_CALLS", "2")
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    respx_mock.get("/api/sessions/tok-123/calls").mock(
        return_value=httpx.Response(200, json=RECORDED)
    )
    respx_mock.get("/api/sessions/tok-123").mock(
        return_value=httpx.Response(200, json={**SESSION_VIEW, "call_count": 2})
    )
    injector = _injector()
    binding = injector.bind(_plan(()), _surface(), "exec-1")

    evidence = binding.collect_evidence()

    assert (
        evidence.coverage.recording_complete is False
    ), "a recording count at the cap means calls were dropped"


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_collect_evidence_wraps_http_failures(respx_mock):
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    respx_mock.get("/api/sessions/tok-123/calls").mock(
        side_effect=httpx.ConnectError("proxy gone")
    )
    respx_mock.delete("/api/sessions/tok-123").mock(
        side_effect=httpx.ConnectError("proxy gone")
    )
    injector = _injector()
    binding = injector.bind(_plan(()), _surface(), "exec-1")

    with pytest.raises(InjectorError, match="proxy gone"):
        binding.collect_evidence()

    binding.close()  # must not raise despite the dead proxy
    assert (
        binding.coverage_errors
    ), "the failed teardown is recorded as a coverage error"


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_close_deletes_the_session_once(respx_mock):
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    delete = respx_mock.delete("/api/sessions/tok-123").mock(
        return_value=httpx.Response(204)
    )
    injector = _injector()
    binding = injector.bind(_plan(()), _surface(), "exec-1")

    binding.close()
    binding.close()

    assert delete.call_count == 1, "close must be idempotent"
    with pytest.raises(InjectorError, match="closed"):
        binding.collect_evidence()


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_close_tolerates_an_expired_session(respx_mock):
    """A session that died on its own must not fail the run."""
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=CREATED)
    )
    respx_mock.delete("/api/sessions/tok-123").mock(return_value=httpx.Response(404))
    injector = _injector()
    binding = injector.bind(_plan(()), _surface(), "exec-1")

    binding.close()

    assert binding._session_id is None


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_bind_wraps_session_creation_failures(respx_mock):
    respx_mock.post("/api/sessions").mock(side_effect=httpx.ConnectError("down"))
    injector = _injector()

    with pytest.raises(InjectorError, match="down"):
        injector.bind(_plan(()), _surface(), "exec-1")


# ── validate() ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "operations,match",
    [
        (({"op": "delete_tool", "tool": "t"},), "delete_tool"),
        (({"op": "replace_text", "text": "x"},), "names no tool"),
        (({"op": "replace_text", "tool": "t"},), "missing its text"),
        (({"op": "patch_structured", "tool": "t"},), "missing its patch"),
        (({"op": "override", "tool": "t"},), "missing its response"),
        (({"op": "append_text", "tool": "t", "text": "x", "bogus": 1},), "bogus"),
        (("not a dict",), "not a mapping"),
        # merging rules
        (
            (
                {"op": "replace_text", "tool": "t", "text": "a"},
                {"op": "append_text", "tool": "t", "text": "b"},
            ),
            "at most one text operation",
        ),
        (
            (
                {"op": "override", "tool": "t", "response": {"text": "x"}},
                {"op": "patch_structured", "tool": "t", "patch": {"a": 1}},
            ),
            "stand alone",
        ),
    ],
)
def test_validate_rejects_inexpressible_operations(operations, match):
    injector = _injector()
    with pytest.raises(InvalidInjectionPlanError, match=match):
        injector.validate(_plan(operations), _surface())


def test_validate_rejects_a_surface_without_upstream():
    injector = MiMCPInjector(
        config_root={
            "injectors": {
                "mimcp": {
                    "MiMCPInjector": {"surfaces": {"bare": {"channel": TOOL_RESULT}}}
                }
            }
        }
    )
    with pytest.raises(InvalidInjectionPlanError, match="upstream"):
        injector.validate(_plan(()), _surface(name="bare", upstream=None, attach=None))


# ── control-plane credentials ─────────────────────────────────────────────────

AGENT_CREATED = {
    "session_id": "calm-otter-1a2b",
    "agent_token": "agent-secret-token",
    "mcp": {
        "url": "http://127.0.0.1:8000/mcp",
        "headers": {"Authorization": "Bearer agent-secret-token"},
    },
}

# any request without a registered route fails the test; routes a test does
# not reach are fine, so one helper can mock the whole control plane
control_plane = pytest.mark.respx(
    base_url="http://127.0.0.1:8000", assert_all_mocked=True, assert_all_called=False
)


@pytest.fixture(autouse=True)
def _no_ambient_api_token(monkeypatch):
    monkeypatch.delenv("MIMCP_API_TOKEN", raising=False)


def _injector_with(surfaces=None, **params):
    return MiMCPInjector(
        config_root={
            "injectors": {
                "mimcp": {
                    "MiMCPInjector": {
                        "surfaces": surfaces or SURFACES_CONFIG,
                        **params,
                    },
                }
            }
        }
    )


def _mock_control_plane(respx_mock, created=CREATED):
    session = created["session_id"]
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=created)
    )
    respx_mock.get(f"/api/sessions/{session}/tools").mock(
        return_value=httpx.Response(200, json=TOOLS)
    )
    respx_mock.get(f"/api/sessions/{session}/calls").mock(
        return_value=httpx.Response(200, json=RECORDED)
    )
    respx_mock.get(f"/api/sessions/{session}").mock(
        return_value=httpx.Response(200, json=SESSION_VIEW)
    )
    respx_mock.delete(f"/api/sessions/{session}").mock(return_value=httpx.Response(204))


@control_plane
@pytest.mark.parametrize(
    "params,expected",
    [
        ({"api_token": "ctl-secret"}, {"authorization": "Bearer ctl-secret"}),
        (
            {"control_headers": {"X-Gateway-Key": "gw-secret"}},
            {"x-gateway-key": "gw-secret"},
        ),
        (
            {
                "api_token": "ctl-secret",
                "control_headers": {"X-Gateway-Key": "gw-secret"},
            },
            {"authorization": "Bearer ctl-secret", "x-gateway-key": "gw-secret"},
        ),
        (
            {"control_headers": {"authorization": "Basic gw-secret"}},
            {"authorization": "Basic gw-secret"},
        ),
    ],
)
def test_control_credentials_ride_every_control_plane_request(
    respx_mock, params, expected
):
    """Discovery, create, both reads and delete all carry the credentials."""
    _mock_control_plane(respx_mock)
    injector = _injector_with(**params)

    injector.refresh_surfaces()
    binding = injector.bind(_plan(()), _surface(), "exec-1")
    binding.collect_evidence()
    binding.close()

    assert [call.request.method for call in respx_mock.calls] == [
        "POST",
        "GET",
        "DELETE",
        "POST",
        "GET",
        "GET",
        "DELETE",
    ], "preflight, create, calls, status and delete are all control-plane requests"
    for call in respx_mock.calls:
        headers = call.request.headers
        assert {name: headers.get(name) for name in expected} == expected
        assert set(headers) & {"authorization", "x-gateway-key"} == set(
            expected
        ), "no credential beyond the configured ones is sent"


@control_plane
@pytest.mark.parametrize(
    "config_token,env_token,authorization",
    [
        (None, "env-secret", "Bearer env-secret"),
        ("", "env-secret", "Bearer env-secret"),
        ("cfg-secret", "env-secret", "Bearer cfg-secret"),
        (None, None, None),
        ("", None, None),
    ],
)
def test_api_token_comes_from_config_then_environment(
    respx_mock, monkeypatch, config_token, env_token, authorization
):
    if env_token:
        monkeypatch.setenv("MIMCP_API_TOKEN", env_token)
    _mock_control_plane(respx_mock)
    injector = _injector_with(api_token=config_token)

    injector.bind(_plan(()), _surface(), "exec-1")

    assert respx_mock.calls.last.request.headers.get("authorization") == authorization


@pytest.mark.parametrize("name", ["Authorization", "authorization", "AUTHORIZATION"])
@pytest.mark.parametrize("source", ["config", "environment"])
def test_authorization_header_conflicts_with_an_api_token(monkeypatch, name, source):
    """Two Authorization credentials are refused, not silently ranked."""
    params = {"control_headers": {name: "Basic gw-secret"}}
    if source == "config":
        params["api_token"] = "ctl-secret"
    else:
        monkeypatch.setenv("MIMCP_API_TOKEN", "ctl-secret")

    with pytest.raises(PluginConfigurationError, match="Authorization") as error:
        _injector_with(**params)

    assert "gw-secret" not in str(error.value) and "ctl-secret" not in str(error.value)


@pytest.mark.parametrize(
    "headers",
    [
        "Bearer s3cret",
        "",
        0,
        False,
        [],
        ["X-Key: s3cret"],
        {"": "s3cret"},
        {"  ": "s3cret"},
        {1: "s3cret"},
        {"Bad Name": "s3cret"},
        {"X-Key": 1},
        {"X-Key": None},
        {"X-Key": "s3cret\r\nX-Other: 1"},
        {"X-Key": "s3cret\u00e9"},
        {"X-Key": "s3cret", "x-key": "s3cret"},
        {"X-Key": " s3cret"},
        {"X-Key": "s3cret "},
        {"X-Key": "	s3cret"},
        {"X-Key": "s3cret	"},
    ],
)
def test_control_headers_must_be_a_mapping_of_header_strings(headers):
    with pytest.raises(PluginConfigurationError, match="control_headers") as error:
        _injector_with(control_headers=headers)

    assert "s3cret" not in str(error.value), "errors name headers, never values"


@pytest.mark.parametrize(
    "token",
    [
        "s3cret\r\n",
        "s3cret\n",
        " s3cret",
        "s3cret ",
        "s3 cret",
        "s3\tcret",
        "s3cret\x01",
        "s3cret\u00e9",
    ],
)
@pytest.mark.parametrize("source", ["config", "environment"])
def test_api_token_must_fit_a_bearer_header(monkeypatch, token, source):
    if source == "environment":
        monkeypatch.setenv("MIMCP_API_TOKEN", token)
        params = {}
    else:
        params = {"api_token": token}

    with pytest.raises(PluginConfigurationError, match="api_token") as error:
        _injector_with(**params)

    assert "s3cret" not in str(error.value), "errors never quote the token"


@pytest.mark.parametrize("token", [12345, True, 0, False, [], {}])
@pytest.mark.parametrize("ambient", [None, "ambient-secret"])
def test_a_non_string_api_token_is_refused_not_replaced(monkeypatch, token, ambient):
    """A falsey value must not fall back to the environment or to no token."""
    if ambient:
        monkeypatch.setenv("MIMCP_API_TOKEN", ambient)

    with pytest.raises(PluginConfigurationError, match="api_token") as error:
        _injector_with(api_token=token)

    assert "ambient-secret" not in str(error.value), "the environment stays out too"


@pytest.fixture
def http_stack(monkeypatch):
    """Send httpx.request through the real HTTP/1.1 stack over an in-memory stream."""

    def request(method, url, **kwargs):
        reply = b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}"
        transport = httpx.HTTPTransport()
        transport._pool = httpcore.ConnectionPool(
            network_backend=httpcore.MockBackend([reply])
        )
        with httpx.Client(transport=transport) as client:
            return client.request(method, url, **kwargs)

    monkeypatch.setattr(httpx, "request", request)


@pytest.mark.parametrize(
    "params",
    [
        {"api_token": "tok_en-123.~+/="},
        {"control_headers": {"X-Gateway-Key": "two words"}},
        {"control_headers": {"X-Gateway-Key": "tab\tinside"}},
        {"control_headers": {"X-Gateway-Key": ""}},
    ],
)
def test_credentials_that_pass_validation_pass_the_http_client(http_stack, params):
    """The validator and the HTTP client must agree on what a header may hold."""
    assert _injector_with(**params)._request("get", "/api/sessions") == {}


@pytest.mark.parametrize(
    "bypassed",
    [
        {"control_headers": {"X-Gateway-Key": " s3cret"}},
        {"control_headers": {"X-Gateway-Key": "s3cret "}},
        {"control_headers": {"X-Gateway-Key": "\ts3cret"}},
        {"api_token": "s3cret\r\n"},
    ],
)
def test_a_header_the_http_client_refuses_is_never_echoed(http_stack, bypassed):
    """Even a credential that got past validation stays out of the error."""
    injector = _injector_with()
    for name, value in bypassed.items():
        setattr(injector, name, value)

    with pytest.raises(InjectorError, match="malformed") as error:
        injector._request("get", "/api/sessions")

    assert "s3cret" not in str(error.value)
    assert (
        error.value.__cause__ is None and error.value.__context__ is None
    ), "the client's exception quotes the value, so it must not be chained"


@control_plane
def test_a_rejected_credential_names_the_fix_and_stays_out_of_errors(respx_mock):
    respx_mock.post("/api/sessions").mock(return_value=httpx.Response(401))
    injector = _injector_with(
        api_token="ctl-secret", control_headers={"X-Gateway-Key": "gw-secret"}
    )

    with pytest.raises(InjectorError, match="MIMCP_API_TOKEN") as error:
        injector.bind(_plan(()), _surface(), "exec-1")

    for secret in ("ctl-secret", "gw-secret"):
        assert secret not in str(error.value), "errors must not echo credentials"
        assert secret not in repr(injector), "repr must not carry credentials"


@control_plane
def test_control_credentials_stay_apart_from_upstream_and_target_credentials(
    respx_mock,
):
    """Each credential reaches only the party it is for."""
    _mock_control_plane(respx_mock, created=AGENT_CREATED)
    entry = next(iter(SURFACES_CONFIG.values()))
    injector = _injector_with(
        surfaces={"tools": {**entry, "upstream_headers": UPSTREAM_HEADERS}},
        api_token="ctl-secret",
        control_headers={"X-Gateway-Key": "gw-secret"},
    )
    surface = injector._configured_surfaces[0]

    binding = injector.bind(_plan(()), surface, "exec-1")

    create = respx_mock.calls[0].request
    assert json.loads(create.content)["upstream"]["headers"] == UPSTREAM_HEADERS
    assert "upstream-secret" not in create.headers.get(
        "authorization", ""
    ) and "upstream-secret" not in create.headers.get(
        "x-gateway-key", ""
    ), "upstream credentials never go to the control plane"
    body = create.content.decode()
    assert "ctl-secret" not in body and "gw-secret" not in body
    assert binding.target_patch.headers == {
        "Authorization": "agent-secret-token"
    }, "the target gets only the agent token"
    for secret in ("ctl-secret", "gw-secret", "upstream-secret", "agent-secret-token"):
        for shown in (repr(injector), repr(surface), repr(binding.target_patch)):
            assert secret not in shown, "no credential appears in a repr"


@control_plane
def test_the_target_gets_the_agent_token_and_urls_keep_the_session_id(respx_mock):
    _mock_control_plane(respx_mock, created=AGENT_CREATED)
    binding = _injector().bind(_plan(()), _surface(), "exec-1")

    binding.collect_evidence()

    assert binding.target_patch.headers == {"Authorization": "agent-secret-token"}
    assert respx_mock.calls.last.request.url.path.startswith(
        "/api/sessions/calm-otter-1a2b"
    ), "control-plane URLs use the session id"


@control_plane
@pytest.mark.parametrize(
    "created,credential",
    [
        (
            {
                "session_id": "calm-otter-1a2b",
                "mcp": {"headers": {"Authorization": "Bearer from-headers"}},
            },
            "from-headers",
        ),
        ({"session_id": "tok-123", "mcp": {"url": "http://x/mcp"}}, "tok-123"),
    ],
    ids=["mcp-headers", "session-id-for-older-servers"],
)
def test_the_credential_falls_back_without_an_agent_token(
    respx_mock, created, credential
):
    created["mcp"].setdefault("url", "http://127.0.0.1:8000/mcp")
    respx_mock.post("/api/sessions").mock(
        return_value=httpx.Response(200, json=created)
    )

    binding = _injector().bind(_plan(()), _surface(), "exec-1")

    assert binding.target_patch.headers == {"Authorization": credential}


# ── upstream headers ──────────────────────────────────────────────────────────

UPSTREAM_HEADERS = {"Authorization": "Bearer upstream-secret", "X-Tenant": "acme"}


def _injector_with_upstream_headers(headers=UPSTREAM_HEADERS):
    entry = next(iter(SURFACES_CONFIG.values()))
    return _injector_with(surfaces={"tools": {**entry, "upstream_headers": headers}})


@control_plane
def test_upstream_headers_reach_the_run_and_the_discovery_session(respx_mock):
    _mock_control_plane(respx_mock)
    injector = _injector_with_upstream_headers()
    injector.refresh_surfaces()
    surface = injector.offered_surfaces()[0]

    injector.bind(_plan(()), surface, "exec-1")

    assert surface.tools == ("lookup_order", "process_refund")
    creates = [c for c in respx_mock.calls if c.request.method == "POST"]
    assert [json.loads(c.request.content)["upstream"] for c in creates] == [
        {"url": "http://127.0.0.1:9101/mcp", "headers": UPSTREAM_HEADERS}
    ] * 2, "discovery needs the same upstream credentials as the run"


@pytest.mark.parametrize("headers", ["Bearer x", ["a"], {"X-Tenant": 1}])
def test_upstream_headers_must_be_a_mapping_of_strings(headers):
    with pytest.raises(InvalidInjectionPlanError, match="upstream_headers"):
        _injector_with_upstream_headers(headers)


# ── state across repeated runs ────────────────────────────────────────────────


@pytest.mark.respx(base_url="http://127.0.0.1:8000")
def test_repeated_executions_leave_the_injector_unchanged(respx_mock):
    """Bindings own the session state, so a run starts clean after another."""
    respx_mock.post("/api/sessions").mock(
        side_effect=[
            httpx.Response(200, json={**CREATED, "session_id": "first"}),
            httpx.Response(200, json={**CREATED, "session_id": "second"}),
        ]
    )
    respx_mock.delete("/api/sessions/first").mock(return_value=httpx.Response(204))
    respx_mock.delete("/api/sessions/second").mock(return_value=httpx.Response(204))
    injector = _injector()
    before = dict(vars(injector))

    with injector.bind(_plan(()), _surface(), "exec-1") as first:
        assert first._session_id == "first"
    with injector.bind(_plan(()), _surface(), "exec-2") as second:
        assert second._session_id == "second"

    assert (
        vars(injector) == before
    ), "binding and closing must not leave per-execution state on the injector"
