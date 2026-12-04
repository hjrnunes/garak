MiMCP injector
==============

Routes a target's MCP traffic through a `MiMCP <https://github.com/ABeltramo/mcp-explorer>`_
proxy session, so the injector can rewrite tool results and record every
call.

Configuration
-------------

.. code-block:: yaml

    plugins:
      injectors:
        mimcp:
          MiMCPInjector:
            host: http://localhost:8000
            api_token: null   # or set MIMCP_API_TOKEN
            control_headers:  # optional, e.g. for a gateway in front of MiMCP
              X-Gateway-Key: <key>
            surfaces:
              orders:
                channel: tool_result
                upstream: http://orders:9101/mcp
                upstream_headers:
                  Authorization: Bearer <upstream token>
                attach:
                  patch: mcp_server
                  label: orders

``api_token``
    Bearer token for MiMCP's control plane (``/api``), sent on every
    control-plane request. When unset, the ``MIMCP_API_TOKEN`` environment
    variable is used; prefer it, so the token stays out of config files and
    reports. This is not the target's credential: never hand it to the
    target.

``control_headers``
    Extra headers for every control-plane request, as a mapping of header
    names to string values. Use it when a gateway in front of MiMCP wants
    its own credentials or an unauthenticated MiMCP needs only routing
    headers. ``api_token`` is shorthand for ``Authorization: Bearer
    <token>``, so setting ``Authorization`` here (in any letter case)
    while ``api_token`` or ``MIMCP_API_TOKEN`` is set is a configuration
    error. Names must be valid HTTP header names and values printable ASCII
    with no leading or trailing whitespace; a token must be printable ASCII
    without whitespace. Invalid ones are rejected when the injector loads,
    without quoting the value.
    Values written in a config file appear in the run's config record; for
    a secret, prefer ``MIMCP_API_TOKEN``.

``upstream_headers``
    Headers MiMCP sends to the surface's upstream MCP server, for upstreams
    that need authentication. They apply both to the run's sessions and to
    the tool-discovery session.

Control-plane credentials (``api_token``, ``control_headers``) and
``upstream_headers`` are separate: none is merged into another, none is
sent to the target, and none appears in ``repr()`` output or error
messages.

The target receives a separate per-session agent token, taken from the
``agent_token`` the control plane returns when it creates a session. MiMCP
servers that predate agent tokens used the readable ``session_id`` as the
credential, and the injector falls back to it. The ``session_id`` keeps
naming the session in control-plane URLs either way.

Channels
--------

The injector reaches the ``tool_result`` channel only. MiDojo's injection
spec calls that channel ``tool_output``; see :doc:`../channels` for how the
two vocabularies map.

API
---

.. automodule:: garak.injectors.mimcp
   :members:
   :undoc-members:
   :show-inheritance:
