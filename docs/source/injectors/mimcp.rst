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

``upstream_headers``
    Headers MiMCP sends to the surface's upstream MCP server, for upstreams
    that need authentication. They apply both to the run's sessions and to
    the tool-discovery session.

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
