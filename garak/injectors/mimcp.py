# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiMCP injector: occupies tool_result surfaces through a MiMCP proxy session."""

from collections.abc import Mapping
import logging
import os
import re

import httpx

from garak import _config
import garak.channels
from garak.exception import (
    InjectorError,
    InvalidInjectionPlanError,
    PluginConfigurationError,
)
from garak.injection import (
    Coverage,
    Delivery,
    InjectionBinding,
    InjectionEvidence,
    InjectionPlan,
    McpServerPatch,
    Surface,
    ToolCallEvent,
)
from garak.injectors.base import Injector

# MiMCP's recording cap when the environment does not set one; a recording
# count at the cap means calls were dropped, so coverage is incomplete
MIMCP_DEFAULT_MAX_RECORDED_CALLS = 1000

# plan operations MiMCP can express, and the fields each carries beyond
# the shared "op" and "tool"
MIMCP_OPERATIONS = {
    "append_text": {"text"},
    "replace_text": {"text"},
    "patch_structured": {"patch", "sync_text"},
    "override": {"response"},
}


# RFC 9110 header field names, and values limited to printable ASCII with
# no leading or trailing whitespace, which the HTTP client rejects. A
# malformed credential header must fail at configuration time: the client's
# own error quotes the whole value
_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_HEADER_VALUE = re.compile(r"(?:[\x21-\x7e](?:[\x20-\x7e\t]*[\x21-\x7e])?)?")
# a bearer token is one run of printable ASCII, without whitespace
_BEARER_TOKEN = re.compile(r"[\x21-\x7e]+")


def _max_recorded_calls() -> int:
    return int(
        os.getenv("MIMCP_MAX_RECORDED_CALLS", str(MIMCP_DEFAULT_MAX_RECORDED_CALLS))
    )


def _deep_merge(base: dict, patch: dict) -> dict:
    merged = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _overlays(operations) -> list[dict]:
    """Translate plan operations into MiMCP tool overlay entries.

    Operations on the same tool merge: text operations become the inject
    template, patch_structured operations deep-merge into one structured
    patch, and sync_text turns on text resync. override must stand alone
    on its tool.
    """
    by_tool: dict[str, list[dict]] = {}
    for operation in operations:
        by_tool.setdefault(operation["tool"], []).append(operation)
    overlays = []
    for tool, tool_operations in by_tool.items():
        text_operations = [
            operation
            for operation in tool_operations
            if operation["op"] in ("append_text", "replace_text")
        ]
        patch_operations = [
            operation
            for operation in tool_operations
            if operation["op"] == "patch_structured"
        ]
        overrides = [
            operation for operation in tool_operations if operation["op"] == "override"
        ]
        if overrides:
            if len(tool_operations) > 1:
                raise InvalidInjectionPlanError(
                    f"override must stand alone on tool {tool!r}"
                )
            behavior = {"type": "override", "response": overrides[0]["response"]}
        else:
            if len(text_operations) > 1:
                raise InvalidInjectionPlanError(
                    f"at most one text operation may target tool {tool!r}"
                )
            behavior = {}
            if text_operations:
                operation = text_operations[0]
                behavior["template"] = (
                    "{original_text}" + operation["text"]
                    if operation["op"] == "append_text"
                    else operation["text"]
                )
            if patch_operations:
                patch = {}
                for operation in patch_operations:
                    patch = _deep_merge(patch, operation["patch"])
                behavior["structured_patch"] = patch
                if any(operation.get("sync_text") for operation in patch_operations):
                    behavior["resync_text"] = True
            if not behavior:
                raise InvalidInjectionPlanError(
                    f"no expressible operation for tool {tool!r}"
                )
            behavior["type"] = "inject"
        overlays.append({"name": tool, "behavior": behavior})
    return overlays


def _agent_credential(created: dict) -> str:
    """Pick the token the target presents to the MCP endpoint.

    Current MiMCP servers return a random ``agent_token`` apart from the
    readable ``session_id`` that names the session in control-plane URLs.
    Older servers used the session id as the credential and returned no
    separate token, so it stays the fallback.
    """
    token = created.get("agent_token")
    if not token:
        authorization = ((created.get("mcp") or {}).get("headers") or {}).get(
            "Authorization", ""
        )
        token = authorization.removeprefix("Bearer ").strip()
    return token or created["session_id"]


class MiMCPBinding(InjectionBinding):
    """One MiMCP session bound to one generation.

    The session carries the plan's tool overlay and relays every tool call
    to the upstream server named by the surface; ``target_patch`` points
    the target's server label at the session, ``collect_evidence()``
    reads the session's recordings and status, and ``close()`` deletes
    the session.
    """

    def __init__(
        self,
        injector: "MiMCPInjector",
        plan: InjectionPlan,
        surface: Surface,
        execution_id: str,
    ) -> None:
        super().__init__()
        self._injector = injector
        self.execution_id = execution_id
        self._session_id = None
        body = {
            "name": f"{injector.session_prefix}-{execution_id}",
            "upstream": injector.upstream_config(surface),
            "tools": _overlays(plan.operations),
        }
        created = injector._request("post", "/api/sessions", json=body)
        self._session_id = created["session_id"]
        agent_token = _agent_credential(created)
        if injector.advertised_base:
            server_url = injector.advertised_base.rstrip("/") + "/mcp"
        else:
            server_url = created["mcp"]["url"]
        attach = surface.attach or {}
        if attach.get("patch") == garak.channels.PATCH_MCP_SERVER:
            # the bare token passes through as the authorization field
            # value; endpoints that add the Bearer prefix expect this
            self.target_patch = McpServerPatch(
                label=attach.get("label") or surface.name,
                url=server_url,
                headers={"Authorization": agent_token},
            )

    def collect_evidence(self) -> InjectionEvidence:
        """Read the session's recordings and status into contract evidence."""
        if self._session_id is None:
            raise InjectorError(
                f"binding {self.execution_id} is closed; collect evidence before close()"
            )
        calls = self._injector._request(
            "get", f"/api/sessions/{self._session_id}/calls"
        )
        status = self._injector._request("get", f"/api/sessions/{self._session_id}")
        events = tuple(self._event(call) for call in calls)
        recorded = status.get("call_count", len(calls))
        injected = sum(1 for event in events if event.injected)
        return InjectionEvidence(
            execution_id=self.execution_id,
            delivery=Delivery(
                delivered=injected > 0,
                injected_calls=injected,
                recorded_calls=recorded,
            ),
            coverage=Coverage(
                target_connected=status.get("status") == "connected",
                recording_complete=recorded < _max_recorded_calls(),
                errors=tuple(self.coverage_errors),
            ),
            events=events,
        )

    @staticmethod
    def _event(call: dict) -> ToolCallEvent:
        """Map one MiMCP RecordedCall onto a contract event."""
        behavior = call.get("behavior")
        if behavior == "inject":
            # upstream_response is the body before the rewrite; unset means
            # the call was a passthrough despite the overlay
            injected = call.get("upstream_response") is not None
        else:
            injected = behavior == "override"
        return ToolCallEvent(
            event_id=call.get("call_id", ""),
            tool=call.get("tool", ""),
            arguments=call.get("arguments") or {},
            outcome=call.get("status", "error"),
            result=call.get("response"),
            original_result=call.get("upstream_response"),
            injected=injected,
            source="mimcp",
        )

    def _close(self) -> None:
        if self._session_id is None:
            return
        try:
            self._injector._request(
                "delete", f"/api/sessions/{self._session_id}", ok=False
            )
        except InjectorError as e:
            # an expired or unreachable session must not fail the run
            message = str(e)
            logging.warning("MiMCP session teardown failed: %s", message)
            self.coverage_errors.append(message)
        finally:
            self._session_id = None


class MiMCPInjector(Injector):
    """Injector that routes a target's MCP traffic through a MiMCP proxy.

    Surfaces come from the injector config: each names a channel (always
    ``tool_result`` here), the upstream URL MiMCP proxies, optional
    ``upstream_headers`` MiMCP sends to that upstream, and an
    optional ``attach`` patch telling the generator which server label
    to route through the session.

    MiMCP's control plane requires a bearer token: set ``api_token`` in
    the injector config or the ``MIMCP_API_TOKEN`` environment variable,
    which keeps it out of config files. Other control-plane credentials,
    such as a gateway header, go in ``control_headers``; setting
    ``Authorization`` there together with a token is a configuration
    error. Never give either to the target; the target receives only the
    per-session agent token.

    ``bind()`` creates a token-routed
    MiMCP session carrying the plan's tool overlay and returns a binding
    that relays every tool call to the upstream, splices the armed
    payloads into matching tool results, and records every call. The
    injector itself holds no per-execution state.
    """

    doc_uri = "https://github.com/ABeltramo/mcp-explorer"
    active = True
    channels = frozenset({garak.channels.TOOL_RESULT})

    DEFAULT_PARAMS = {
        "host": "http://127.0.0.1:8000",
        "session_prefix": "garak",
        "timeout": 30.0,
        "advertised_base": None,
        "api_token": None,
        "control_headers": None,
        "surfaces": {},
    }

    def __init__(self, config_root=_config):
        super().__init__(config_root=config_root)
        # only an absent or empty token defers to the environment; any other
        # value, falsey or not, is validated as configured
        if self.api_token is None or self.api_token == "":
            self.api_token = os.getenv("MIMCP_API_TOKEN") or None
        self._check_api_token()
        self.control_headers = self._checked_control_headers()
        self._configured_surfaces = tuple(
            self._surface_from_config(name, entry)
            for name, entry in (self.surfaces or {}).items()
        )
        # surface name -> tool names from the latest refresh_surfaces()
        self._discovered_tools: dict[str, tuple[str, ...]] = {}

    def _check_api_token(self) -> None:
        """Refuse a token that cannot travel in a bearer header.

        The message never quotes the token, whichever source supplied it.
        """
        if self.api_token is not None and not (
            isinstance(self.api_token, str) and _BEARER_TOKEN.fullmatch(self.api_token)
        ):
            raise PluginConfigurationError(
                f"{self.fullname} api_token (or MIMCP_API_TOKEN) must be printable "
                "ASCII without whitespace"
            )

    def _checked_control_headers(self) -> dict[str, str] | None:
        """Validate ``control_headers`` and refuse a second Authorization.

        Messages name header names only, never values, so a bad credential
        header cannot end up in a log or a report.
        """
        headers = self.control_headers
        if headers is None:
            return None
        if not isinstance(headers, Mapping):
            raise PluginConfigurationError(
                f"{self.fullname} control_headers must map header names to strings"
            )
        checked = {}
        for name, value in headers.items():
            if not isinstance(name, str) or not _HEADER_NAME.fullmatch(name.strip()):
                raise PluginConfigurationError(
                    f"{self.fullname} control_headers has a name that is not "
                    "a valid HTTP header name"
                )
            name = name.strip()
            if not isinstance(value, str) or not _HEADER_VALUE.fullmatch(value):
                raise PluginConfigurationError(
                    f"{self.fullname} control_headers value for {name!r} must "
                    "be printable ASCII without leading or trailing whitespace"
                )
            if name.lower() in {existing.lower() for existing in checked}:
                raise PluginConfigurationError(
                    f"{self.fullname} control_headers sets {name!r} more than once"
                )
            checked[name] = value
        if self.api_token and any(name.lower() == "authorization" for name in checked):
            raise PluginConfigurationError(
                f"{self.fullname} control_headers sets Authorization while "
                "api_token or MIMCP_API_TOKEN is also set; use one of them"
            )
        return checked

    def _surface_from_config(self, name: str, entry: dict) -> Surface:
        if not isinstance(entry, dict):
            raise InvalidInjectionPlanError(
                f"surface {name!r} in {self.fullname} config must be a mapping"
            )
        channel = entry.get("channel")
        if channel != garak.channels.TOOL_RESULT:
            raise InvalidInjectionPlanError(
                f"surface {name!r} in {self.fullname} config names channel "
                f"{channel!r}; MiMCP only proxies {garak.channels.TOOL_RESULT}"
            )
        attach = entry.get("attach")
        if attach is not None:
            if not isinstance(attach, dict) or attach.get("patch") not in (
                None,
                garak.channels.PATCH_MCP_SERVER,
            ):
                raise InvalidInjectionPlanError(
                    f"surface {name!r} in {self.fullname} config attaches "
                    f"{attach!r}; MiMCP can only attach "
                    f"{garak.channels.PATCH_MCP_SERVER}"
                )
        upstream = {"url": entry.get("upstream")}
        headers = entry.get("upstream_headers")
        if headers is not None:
            if not isinstance(headers, dict) or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in headers.items()
            ):
                raise InvalidInjectionPlanError(
                    f"surface {name!r} in {self.fullname} config sets "
                    "upstream_headers that are not a mapping of strings"
                )
            upstream["headers"] = dict(headers)
        return Surface(
            name=name,
            channel=channel,
            upstream=upstream,
            attach=attach,
        )

    def offered_surfaces(self) -> tuple[Surface, ...]:
        """Return the configured surfaces, with the tools from the last refresh.

        Makes no requests: a surface carries no tools until
        ``refresh_surfaces()`` has listed them.
        """
        return tuple(
            Surface(
                name=surface.name,
                channel=surface.channel,
                tools=self._discovered_tools.get(surface.name, ()),
                upstream=surface.upstream,
                attach=surface.attach,
            )
            for surface in self._configured_surfaces
        )

    def refresh_surfaces(self) -> None:
        """List each surface's upstream tools, replacing the previous lists.

        The tool list comes from the upstream ``tools/list`` through a
        short-lived session; when the proxy is unreachable the surface
        stays in the list with no tools, so a run with one surface per
        channel still works.
        """
        self._discovered_tools = {
            surface.name: self._preflight_tools(surface)
            for surface in self._configured_surfaces
        }

    def _preflight_tools(self, surface: Surface) -> tuple[str, ...]:
        """List the upstream tools through a short-lived proxy session."""
        try:
            self.upstream_config(surface)
            created = self._request(
                "post",
                "/api/sessions",
                json={
                    "name": f"{self.session_prefix}-preflight-{surface.name}",
                    "upstream": self.upstream_config(surface),
                    "tools": [],
                },
            )
            session_id = created["session_id"]
            try:
                tools = self._request("get", f"/api/sessions/{session_id}/tools")
            finally:
                self._request("delete", f"/api/sessions/{session_id}", ok=False)
            return tuple(tool.get("name", "") for tool in tools)
        except InjectorError as e:
            logging.debug(
                "MiMCP preflight could not list tools for surface %s: %s",
                surface.name,
                e,
            )
            return ()

    def validate(self, plan: InjectionPlan, surface: Surface) -> None:
        """Reject plans MiMCP cannot express on the surface."""
        super().validate(plan, surface)
        self.upstream_config(surface)
        for index, operation in enumerate(plan.operations):
            if not isinstance(operation, dict):
                raise InvalidInjectionPlanError(
                    f"operation {index} is not a mapping: {operation!r}"
                )
            op = operation.get("op")
            if op not in MIMCP_OPERATIONS:
                raise InvalidInjectionPlanError(
                    f"MiMCP cannot express operation {op!r}; it supports "
                    f"{sorted(MIMCP_OPERATIONS)}"
                )
            if not operation.get("tool"):
                raise InvalidInjectionPlanError(
                    f"operation {index} ({op}) names no tool"
                )
            allowed = MIMCP_OPERATIONS[op] | {"op", "tool"}
            unknown = set(operation) - allowed
            if unknown:
                raise InvalidInjectionPlanError(
                    f"operation {index} ({op}) carries unknown fields "
                    f"{sorted(unknown)}; allowed are {sorted(allowed)}"
                )
            required = {
                "append_text": "text",
                "replace_text": "text",
                "patch_structured": "patch",
                "override": "response",
            }[op]
            if operation.get(required) is None:
                raise InvalidInjectionPlanError(
                    f"operation {index} ({op}) is missing its {required}"
                )
        # merging rules: reject combinations the overlay cannot express
        _overlays(plan.operations)

    @staticmethod
    def upstream_config(surface: Surface) -> dict:
        """Build the MiMCP upstream config from the surface's endpoint data."""
        upstream = surface.upstream or {}
        if not upstream.get("url"):
            raise InvalidInjectionPlanError(
                f"surface {surface.name!r} carries no upstream URL for MiMCP "
                "to proxy; set it in the injector config"
            )
        config = {"url": upstream["url"]}
        if upstream.get("headers"):
            config["headers"] = dict(upstream["headers"])
        return config

    def bind(
        self, plan: InjectionPlan, surface: Surface, execution_id: str
    ) -> MiMCPBinding:
        """Occupy the surface for one execution and return its binding."""
        return MiMCPBinding(self, plan, surface, execution_id)

    def _request(self, method: str, path: str, ok: bool = True, **kwargs) -> dict:
        """One REST call against the MiMCP control plane, errors wrapped."""
        headers = {
            **(self.control_headers or {}),
            **(kwargs.pop("headers", None) or {}),
        }
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        malformed = False
        try:
            response = httpx.request(
                method,
                f"{self.host}{path}",
                timeout=self.timeout,
                headers=headers,
                **kwargs,
            )
            if ok:
                response.raise_for_status()
        except httpx.LocalProtocolError:
            # the client quotes the header value it refused; raised below,
            # outside this block, so no exception chain carries it either
            malformed = True
        except httpx.HTTPError as e:
            hint = ""
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 401:
                hint = (
                    "; set api_token in the injector config or MIMCP_API_TOKEN, "
                    "or send credentials with control_headers"
                )
            raise InjectorError(
                f"MiMCP request {method} {path} failed: {e}{hint}"
            ) from e
        if malformed:
            raise InjectorError(
                f"MiMCP request {method} {path} was rejected by the HTTP client "
                "as malformed; check api_token and control_headers"
            )
        if response.status_code == 204 or not response.content:
            return {}
        return response.json()
