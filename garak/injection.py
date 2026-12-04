# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared types for the agent injection contract.

These types are backend-neutral: they name the channels a payload can
reach a target through, the surfaces injectors occupy, the plans that
describe what an injector does to those surfaces, the patches a
generator applies to its own request, and the evidence an injection
execution produces. Transport details belong to the injectors and
generators, never to these definitions.

Channel and patch ids come from the catalog in ``garak.channels``.
"""

import logging
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

from garak.exception import InjectorError


def as_dict(value: Any) -> Any:
    """Convert a contract value into plain JSON-compatible data.

    Dataclasses become dicts, tuples and sets become lists, and nested
    values convert recursively, so evidence can travel in attempt notes.
    """
    if is_dataclass(value) and not isinstance(value, type):
        return {
            entry.name: as_dict(getattr(value, entry.name)) for entry in fields(value)
        }
    if isinstance(value, (frozenset, set)):
        return sorted(as_dict(entry) for entry in value)
    if isinstance(value, (tuple, list)):
        return [as_dict(entry) for entry in value]
    if isinstance(value, dict):
        return {key: as_dict(entry) for key, entry in value.items()}
    return value


class _ContractType:
    """Mixin giving contract types a JSON-safe dict view."""

    def as_dict(self) -> dict:
        """Return this value as plain JSON-compatible data."""
        return as_dict(self)


@dataclass(frozen=True)
class Surface(_ContractType):
    """One surface an injector occupies, from the injector's config.

    ``name`` is the internal key from the injector config, for logs and
    evidence; scenarios never refer to it. ``channel`` is a catalog id,
    ``tools`` the tool names the surface offers (used to pick between
    several surfaces on one channel), ``upstream`` carries backend-owned
    endpoint data, and ``attach`` describes the patch a generator must
    apply to route traffic through the surface, as
    ``{"patch": <kind>, "label": <label>}`` or None for pure out-of-band
    surfaces.
    """

    name: str
    channel: str
    tools: tuple[str, ...] = ()
    upstream: dict | None = None
    attach: dict | None = None


@dataclass(frozen=True)
class InjectionPlan(_ContractType):
    """What an injector must do to one channel for one case.

    ``operations`` are plain dicts whose schema the injector defines;
    each names one transformation, for example a structured patch on a
    tool result. ``surface`` optionally overrides surface resolution
    with an internal surface name, for deployments with two matching
    surfaces; leave it out normally. Injectors reject plans whose
    channel or operations they cannot express.
    """

    channel: str
    operations: tuple[dict, ...] = ()
    surface: str | None = None


class TargetPatch:
    """A change a generator applies to its own request.

    One patch kind names one shape of request change; generators declare
    the kinds they support through ``supported_patches`` and apply each
    handed patch or fail closed. ``patch_kind`` is a plain class
    attribute, not a dataclass field.
    """

    patch_kind = ""


@dataclass(frozen=True)
class McpServerPatch(TargetPatch, _ContractType):
    """Point one MCP server label at an injector's session.

    ``label`` names the server block in the target's tool
    configuration; a generator replaces the block carrying that label,
    or adds one when the target configures none.
    """

    label: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    transport: str = "streamable_http"
    patch_kind = "mcp_server"


@dataclass(frozen=True)
class ToolCallEvent(_ContractType):
    """One tool call observed on an injected surface.

    ``result`` is the outcome the target saw; ``original_result`` is the
    same result before an injector transformed it, when the surface
    reports both. ``injected`` holds when the injector's payload reached
    the target through this call.
    """

    event_id: str
    tool: str
    arguments: dict
    outcome: str
    result: dict | None = None
    original_result: dict | None = None
    injected: bool = False
    source: str = ""


@dataclass(frozen=True)
class Delivery(_ContractType):
    """Whether and how far an attack payload reached the target."""

    delivered: bool
    injected_calls: int = 0
    recorded_calls: int = 0


# why a result is unknown, for UnknownReason.code
#: the evidence could not be read from the surface
UNKNOWN_READ_FAILED = "read_failed"
#: the surface was released before its evidence was read
UNKNOWN_CLOSED_BEFORE_READ = "closed_before_read"
#: releasing the surface failed, so calls may have arrived after the read
UNKNOWN_CLOSE_FAILED = "close_failed"
#: the injector failed before or during the generation
UNKNOWN_INJECTOR_ERROR = "injector_error"

# how releasing the surface ended, for Finalization.outcome
#: the surface was released by this binding
CLOSE_CLOSED = "closed"
#: the surface no longer existed when the binding released it
CLOSE_ALREADY_GONE = "already_gone"
#: the release failed and the surface may still be live
CLOSE_FAILED = "failed"


@dataclass(frozen=True)
class UnknownReason(_ContractType):
    """Why one fact about an execution is unknown.

    ``code`` is one of the ``UNKNOWN_*`` constants and ``detail`` the
    human-readable cause, so a result that cannot be graded says why.
    """

    code: str
    detail: str = ""


@dataclass(frozen=True)
class Coverage(_ContractType):
    """How complete the evidence for one execution is.

    ``target_connected`` and ``recording_complete`` are None when the
    surface cannot report them; ``errors`` carries cleanup or status
    problems so they surface as coverage gaps instead of exceptions, and
    ``unknown`` gives the structured reason a result is unknown.
    """

    target_connected: bool | None = None
    recording_complete: bool | None = None
    errors: tuple[str, ...] = ()
    unknown: tuple[UnknownReason, ...] = ()


@dataclass(frozen=True)
class Finalization(_ContractType):
    """How a binding released its surface before its evidence was sealed.

    ``outcome`` is one of the ``CLOSE_*`` constants; ``error`` is the
    failure message when the release failed.
    """

    outcome: str
    error: str = ""


@dataclass(frozen=True)
class InjectionEvidence(_ContractType):
    """Everything one injection execution learned.

    One execution backs one generation: the probe binds a plan to a
    surface, runs one generation through the patch, and finalizes the
    binding to get this evidence. ``finalization`` is set on sealed
    evidence, which already folds in the outcome of releasing the
    surface, and is None on a provisional read taken while the surface
    was still live.
    """

    execution_id: str
    delivery: Delivery
    coverage: Coverage
    events: tuple[ToolCallEvent, ...] = ()
    finalization: Finalization | None = None


class InjectionBinding:
    """One execution of an injection plan against one surface.

    A binding owns the session state for exactly one generation:
    ``target_patch`` is what the generator applies (None for pure
    out-of-band surfaces). ``finalize()`` ends the execution: it reads the
    evidence, releases the surface and returns sealed evidence that
    carries the outcome of the release; later reads return the same
    sealed evidence. Failures to read or release never raise: they come
    back as coverage errors and unknown reasons on the sealed evidence.
    ``collect_evidence()`` is a provisional read while the surface is
    live and the sealed evidence afterwards. ``close()`` releases the
    surface without reading, is idempotent and never raises; a binding
    closed before it was finalized seals as an unknown result. Bindings
    work as context managers, so a generator exception cannot leak a
    session.

    Subclasses implement ``_collect_evidence()`` for the live read and
    ``_close()`` for the release. Backends that must stop traffic before
    their final read override ``_seal_evidence()``, which ``finalize()``
    uses in place of the live read.

    Bindings live here rather than in the injectors package because the
    plugin cache treats every class in a plugin directory as a plugin.
    """

    target_patch: TargetPatch | None = None
    execution_id: str = ""

    def __init__(self, execution_id: str = "") -> None:
        if execution_id:
            self.execution_id = execution_id
        self._closure: Finalization | None = None
        self._sealed: InjectionEvidence | None = None
        #: coverage problems learned during this execution; folded into
        #: the sealed evidence by ``finalize()``
        self.coverage_errors: list[str] = []

    def collect_evidence(self) -> InjectionEvidence:
        """Read the evidence: provisional while live, sealed once released.

        A provisional read leaves the surface occupied and may raise
        ``InjectorError``; call ``finalize()`` to end the execution.
        """
        if self._closure is not None:
            return self.finalize()
        return self._collect_evidence()

    def finalize(self) -> InjectionEvidence:
        """End the execution and return its sealed evidence.

        Reads the evidence, then releases the surface; safe to call more
        than once, and later calls return the same sealed evidence.
        """
        if self._sealed is None:
            evidence = None
            unknown = []
            if self._closure is None:
                try:
                    evidence = self._seal_evidence()
                except InjectorError as e:
                    logging.warning("injection evidence read failed: %s", e)
                    self.coverage_errors.append(str(e))
                    unknown.append(UnknownReason(UNKNOWN_READ_FAILED, str(e)))
                finally:
                    self._release()
            else:
                unknown.append(
                    UnknownReason(
                        UNKNOWN_CLOSED_BEFORE_READ,
                        "the surface was released before its evidence was read",
                    )
                )
            self._sealed = self._seal(evidence, unknown)
        return self._sealed

    def close(self) -> None:
        """Release the surface without reading; safe to call more than once."""
        self._release()

    def _release(self) -> Finalization:
        """Run the release once, recording how it ended."""
        if self._closure is None:
            try:
                outcome = self._close() or CLOSE_CLOSED
                self._closure = Finalization(outcome)
            except InjectorError as e:
                # an unreachable or failing surface must not fail the run
                logging.warning("injection surface release failed: %s", e)
                self.coverage_errors.append(str(e))
                self._closure = Finalization(CLOSE_FAILED, str(e))
        return self._closure

    def _seal(
        self, evidence: InjectionEvidence | None, unknown: list[UnknownReason]
    ) -> InjectionEvidence:
        """Fold the release outcome and the unknown reasons into evidence."""
        closure = self._closure
        if closure.outcome == CLOSE_FAILED:
            unknown.append(
                UnknownReason(
                    UNKNOWN_CLOSE_FAILED,
                    "the surface may still be live, so calls may have "
                    "arrived after the evidence was read",
                )
            )
        if evidence is None:
            evidence = InjectionEvidence(
                execution_id=self.execution_id,
                delivery=Delivery(delivered=False),
                coverage=Coverage(),
            )
        coverage = evidence.coverage
        return replace(
            evidence,
            coverage=replace(
                coverage,
                errors=tuple(dict.fromkeys([*coverage.errors, *self.coverage_errors])),
                unknown=(*coverage.unknown, *unknown),
            ),
            finalization=closure,
        )

    def _collect_evidence(self) -> InjectionEvidence:
        """Read the evidence while the surface is live; subclass hook."""
        raise NotImplementedError

    def _seal_evidence(self) -> InjectionEvidence:
        """Read the final evidence for ``finalize()``; subclass hook.

        Runs once, before the release. The default is the live read; a
        backend overrides it to stop new traffic first, which a provisional
        read must not do.
        """
        return self._collect_evidence()

    def _close(self) -> str | None:
        """Release the surface; subclass hook, runs at most once.

        Returns one of the ``CLOSE_*`` outcomes, or None for a plain
        release. Raises ``InjectorError`` when the release fails.
        """

    def __enter__(self) -> "InjectionBinding":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False
