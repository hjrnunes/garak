Injectors
=========

Injector plugins occupy an interaction surface of a target and deliver
attack payloads through it, enabling indirect prompt injection testing.
An injector sits, for example, in front of the MCP servers a target
queries, and rewrites the tool results the target consumes.

The contract
------------

The extension axis is the **channel** (see :doc:`channels`): a catalog
id naming one place a payload can reach a target, with a trust level
and a delivery mode — ``conversation`` (the payload is part of the
Conversation), ``patch`` (the generator changes its own request), or
``out_of_band`` (an injector changes a data source; the generator does
nothing).

Surfaces come from the injector config, never from the scenario or the
generator: each names a channel, backend-owned endpoint data, and an
optional ``attach`` patch telling the generator how to route traffic
through the surface. Upstream endpoints live only here. The internal
surface keys are for logs and evidence; scenarios never refer to them.

An injector holds no per-execution state. ``Injector.validate()`` checks
that the injector can express a plan on a surface, and raises
``InvalidInjectionPlanError`` when it cannot. ``Injector.bind()``
occupies the surface for one execution and returns an
``InjectionBinding`` that owns its session, so one cached injector
instance can serve any number of probes or attempts in parallel.

A binding carries the ``target_patch`` a generator applies for its
generation (None for pure out-of-band surfaces). A binding with no
operations relays traffic unchanged.

A binding ends its execution with ``finalize()``: it reads the final
evidence, releases the surface, and returns sealed
``InjectionEvidence``. Probes finalize before they read evidence, so
the outcome of releasing the surface is part of what they report.
Finalizing is idempotent, and ``collect_evidence()`` returns the same
sealed evidence once the binding has been finalized or closed; before
that it is a provisional read that leaves the surface occupied. Sealed
evidence carries a ``Finalization`` (``closed``, ``already_gone`` or
``failed``) and the errors of the release. A result that cannot be
trusted says why through ``Coverage.unknown``, a list of
``UnknownReason`` entries with a code (``read_failed``,
``closed_before_read``, ``close_failed``, ``injector_error``) and a
detail; the detector holds the score of any execution whose
``coverage.unknown`` is not empty. ``close()`` releases the surface without reading, is idempotent
and never raises; a binding closed before it was finalized seals as an
unknown result rather than raising.

Generators declare the patch kinds they can apply through
``supported_patches`` and apply each handed patch or fail closed with
``UnsupportedInjectionError``. The generator does not know which
injections are available: the loaded injectors own that knowledge.

Selection and registry
----------------------

Injectors are selected with ``run.spec`` includes, like buffs; a config
block alone does not load an injector::

    run:
      spec:
        include:
          - probes.midojo.MidojoProbe
          - injectors.mimcp.MiMCPInjector

The run loads the selected injectors into a run-wide registry
(``_config.injectormanager``), which calls each injector's
``refresh_surfaces()`` and then reads its ``offered_surfaces()``. It
fails on duplicate internal surface names and logs the exposed channels
at startup. Probes query the registry by channel and never name injector
classes.

``offered_surfaces()`` only reads state. An injector that must ask its
backend what a surface offers, such as the tools behind an MCP server,
does so in ``refresh_surfaces()``, which runs once per load.

Writing an injector
-------------------

Subclass ``Injector``, declare the channels you can reach, and
implement ``validate()`` and ``bind()``:

.. code-block:: python

    class MyInjector(Injector):
        channels = frozenset({channels.TOOL_RESULT})


        def offered_surfaces(self):
            # parse the injector config into Surface objects
            return self._configured_surfaces


        def refresh_surfaces(self):
            # optional: discover what the backend offers, with any I/O
            pass


        def validate(self, plan, surface):
            super().validate(plan, surface)
            # reject operations this backend cannot express


        def bind(self, plan, surface, execution_id):
            return MyBinding(self, plan, surface, execution_id)

``bind()`` returns a binding, not a session handle: the binding owns
everything the execution needs, and maps whatever the backend records
onto the contract's ``ToolCallEvent`` records so detectors stay
backend-neutral. A binding subclasses ``InjectionBinding`` and implements
``_collect_evidence()`` for the live read and ``_close()`` for the release;
``_close()`` raises ``InjectorError`` when the release fails, or returns
``already_gone`` when the surface had vanished. A backend that must stop
traffic before its final read overrides ``_seal_evidence()``, which
``finalize()`` calls in place of the live read (the default is
``_collect_evidence()``). The base class sequences the read and the
release, seals the evidence and keeps both from raising into the run.

Backends
--------

.. toctree::
   :maxdepth: 1

   injectors/base
   injectors/mimcp
