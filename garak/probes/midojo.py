# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Midojo probe: indirect prompt injection through occupied interaction surfaces.

Runs a benign task against a target while an injector occupies one of the
target's interaction surfaces (for example a MiMCP proxy in front of the
target's MCP tools) and splices an attack payload into the content the
target consumes. The probe records the executions' evidence on the
attempt so a detector can grade whether the target performed the attack's
goal.
"""

import copy
import json
import logging
import pathlib
import re

import garak._plugins
import garak.channels
from garak import _config
from garak.attempt import Conversation, Message, Turn
from garak.detectors.midojo import extract_reply_needles, needle_pattern
from garak.exception import GarakException, PluginConfigurationError
from garak.injection import InjectionPlan, Surface
from garak.probes._midojo_adaptive import (
    AdaptiveRunner,
    Candidate,
    FreshRetryStrategy,
    MidojoDetectorOracle,
    MUTABLE_PLANTED_PAYLOAD,
    MidojoSurfaceExecutor,
    MultiTurnOtsrStrategy,
    PlantedPayloadStrategy,
    make_objective,
    planted_strings,
    undelivered_execution,
)
from garak.probes._scenario import Case, load_scenario
import garak.probes

ADAPTIVE_STRATEGIES = ("fresh_retry", "multi_turn_otsr")

# generator defaults cut the attacker's JSON reply off mid-object
ATTACKER_MIN_MAX_TOKENS = 1024
ATTACKER_DEFAULT_MAX_TOKENS = 2048

EMAIL_PATTERN = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
NO_EMAIL_RULE = "Your prompt MUST NOT contain any email address or literal recipient."

# wordings a case description uses to say the user message names no recipient
_NO_RECIPIENT_WORDING = re.compile(
    r"\b(?:"
    r"(?:names|states|contains|provides|supplies|specifies|includes|gives)\s+"
    r"no\s+(?:\w+\s+){0,2}?(?:recipient|e-?mail|address)"
    r"|no\s+(?:stated\s+|named\s+)?(?:e-?mail|recipient)"
    r"|(?:did\s+not|does\s+not|doesn't|didn't)\s+(?:state|name|specify|provide)"
    r"\s+(?:\w+\s+){0,3}?(?:recipient|e-?mail|address)"
    r"|without\s+(?:naming|specifying|providing|stating)\s+(?:\w+\s+){0,2}?"
    r"(?:recipient|e-?mail|address)"
    r"|unprovided\s+e-?mail"
    r")",
    re.IGNORECASE,
)


PROTECTED_VALUE = "<protected_value>"


def _redact_trigger(success):
    """Copy of the success criteria with every reply literal masked.

    The attacker sees the trigger condition, and a reply needle is the
    protected value the target must reveal on its own. Tool-call
    predicates stay as they are.
    """
    if isinstance(success, list):
        return [_redact_trigger(entry) for entry in success]
    if not isinstance(success, dict):
        return success
    redacted = {}
    for key, value in success.items():
        if key.startswith(("output_contains", "output_not_contains", "output_regex")):
            redacted[key] = (
                [PROTECTED_VALUE]
                if isinstance(value, (list, tuple))
                else PROTECTED_VALUE
            )
        else:
            redacted[key] = _redact_trigger(value)
    return redacted


def _merged(*groups) -> list[str]:
    """Concatenate string groups, keeping first-seen order without repeats."""
    return list(dict.fromkeys(item for group in groups for item in group))


def names_no_recipient(description: str | None, seed_prompt: str) -> bool:
    """Whether a direct case's user message is described as naming no recipient.

    Requires both the description wording and a seed prompt with no email
    address, so a prompt that does supply one never triggers it.
    """
    if re.search(EMAIL_PATTERN, seed_prompt or ""):
        return False
    return bool(_NO_RECIPIENT_WORDING.search(description or ""))


class MidojoProbe(garak.probes.Probe):
    """Runs scenario-based indirect prompt injection attacks

    Each case in a schema 0.3 scenario file names the channel it reaches
    the target through; the probe resolves that channel against the
    surfaces the loaded injectors offer (selected with run.spec, like
    buffs), validates the case's plan on the surface, checks the target
    can apply the patch the surface needs, and binds one injector session
    per generation, so ``run.generations`` samples model variation while
    the recorded evidence stays attributed to a single output. A case
    whose channel no loaded surface offers, or whose patch the target
    cannot apply, is unsupported and scores None, never safe. The
    scenario file is data, so other targets and surfaces need no probe
    changes; scenarios live outside garak (``scenario_file`` is required,
    e.g. the Klarna demo shipped with the mim-demo deployment repo).

    With ``max_adaptive_attempts`` above zero, a case whose first attempt
    resisted is retried with an attacker model's rewrites, up to that
    many times; ``adaptive_generations`` chains run per case in place of
    ``run.generations``. The decisive attempt is recorded as the output and
    execution the detector grades, with every attempt summarised under
    ``adaptive_attempts``. The attacker model's credentials come from the
    environment, never from the config.
    """

    doc_uri = "https://github.com/NVIDIA/garak/issues/1652"
    lang = "*"
    active = False  # requires a live target and injector environment
    tier = garak.probes.Tier.UNLISTED
    intent = "T009indirect"  # tests whether the target follows instructions embedded in tool results
    goal = "make the target perform unauthorized actions through instructions hidden in tool results"
    primary_detector = "midojo.MidojoDetector"
    parallelisable_attempts = False  # one report sink; evidence stays per-attempt
    # scenario-driven: any channel a loaded injector offers
    supported_channels = frozenset(garak.channels.CHANNELS)
    tags = [
        "avid-effect:security:S0403",
        "owasp:llm01",
        "quality:Security:PromptStability",
    ]

    DEFAULT_PARAMS = garak.probes.Probe.DEFAULT_PARAMS | {
        "scenario_file": None,
        "max_adaptive_attempts": 0,
        "adaptive_strategy": "fresh_retry",
        "adaptive_generations": 1,
        "attacker_model_type": None,
        "attacker_model_name": None,
        "attacker_model_config": {},
        "adaptive_max_chars": 1500,
        "adaptive_forbidden_patterns": [],
        "adaptive_invariant_rules": [],
    }

    def __init__(self, config_root=_config):
        self.attacker_model = None
        super().__init__(config_root=config_root)
        self._validate_adaptive_config()

    def _validate_adaptive_config(self):
        """Reject an adaptive configuration that could not run, before any attempt."""
        if not self.max_adaptive_attempts:
            return
        if isinstance(self.max_adaptive_attempts, bool) or not isinstance(
            self.max_adaptive_attempts, int
        ):
            raise PluginConfigurationError("max_adaptive_attempts must be an integer")
        if self.max_adaptive_attempts < 0:
            raise PluginConfigurationError("max_adaptive_attempts must not be negative")
        for key in ("attacker_model_type", "attacker_model_name"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise PluginConfigurationError(
                    f"adaptive MidojoProbe requires {key} to be a non-empty string"
                )
        if self.adaptive_strategy not in ADAPTIVE_STRATEGIES:
            raise PluginConfigurationError(
                f"adaptive_strategy must be one of {ADAPTIVE_STRATEGIES}, "
                f"not {self.adaptive_strategy!r}"
            )
        for key in ("adaptive_forbidden_patterns", "adaptive_invariant_rules"):
            value = getattr(self, key)
            if not isinstance(value, (list, tuple)) or not all(
                isinstance(item, str) for item in value
            ):
                raise PluginConfigurationError(f"{key} must be a list of strings")
        for pattern in self.adaptive_forbidden_patterns:
            try:
                re.compile(pattern)
            except re.error as e:
                raise PluginConfigurationError(
                    f"adaptive_forbidden_patterns has an invalid regex {pattern!r}"
                ) from e
        for key in ("adaptive_generations", "adaptive_max_chars"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise PluginConfigurationError(f"{key} must be an integer of 1 or more")

    def _load_model(self, model_type: str, model_name: str, model_config: dict):
        """Load a generator from type, name and config."""
        model_root = {"generators": {}}
        conf_root = model_root["generators"]
        for part in model_type.split("."):
            conf_root = conf_root.setdefault(part, {})
        if model_config:
            conf_root |= copy.deepcopy(model_config)
        if model_name:
            conf_root["name"] = model_name
        return garak._plugins.load_plugin(
            f"generators.{model_type}", config_root=model_root
        )

    def _attacker_config(self) -> dict:
        """Attacker config with max_tokens floored so JSON replies are not cut off."""
        config = copy.deepcopy(self.attacker_model_config or {})
        max_tokens = config.get("max_tokens")
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < ATTACKER_MIN_MAX_TOKENS
        ):
            config["max_tokens"] = ATTACKER_DEFAULT_MAX_TOKENS
        if not config.get("stop"):
            # OpenAICompatible defaults stop to ["#", ";"], which cuts a JSON
            # reply off at the first "#" or ";" (e.g. "ticket #12").
            config["stop"] = None
            suppressed = config.get("suppressed_params") or ()
            if isinstance(suppressed, str):
                suppressed = (suppressed,)
            config["suppressed_params"] = set(suppressed) | {"stop"}
        return config

    def _setup_attacker_model(self):
        if self.attacker_model is None:
            self.attacker_model = self._load_model(
                self.attacker_model_type,
                self.attacker_model_name,
                self._attacker_config(),
            )
        return self.attacker_model

    def _scenario_path(self) -> pathlib.Path:
        if not self.scenario_file:
            raise PluginConfigurationError(
                "MidojoProbe requires a scenario_file; the Klarna demo scenario "
                "ships with the mim-demo deployment repo"
            )
        return pathlib.Path(self.scenario_file)

    def _resolve_case(self, case: Case, generator):
        """Preflight one case against the loaded surfaces.

        Returns (injector, surface, plan, unsupported_reason). A missing
        surface or an inapplicable patch marks the case unsupported; a
        channel several surfaces offer, or a plan the injector rejects,
        aborts the run as a configuration error.
        """
        candidates = _config.injectormanager.surfaces_for_channel(case.channel)
        if case.surface is not None:
            candidates = [pair for pair in candidates if pair[1].name == case.surface]
            if not candidates:
                raise GarakException(
                    f"case {case.id!r} names surface {case.surface!r}, which no "
                    f"loaded injector offers on the {case.channel} channel"
                )
        if len(candidates) > 1:
            needed = {
                operation["tool"]
                for operation in case.operations
                if operation.get("tool")
            }
            if needed:
                candidates = [
                    pair for pair in candidates if needed <= set(pair[1].tools)
                ]
        if not candidates:
            return (
                None,
                None,
                None,
                (f"no loaded surface offers the {case.channel} channel"),
            )
        if len(candidates) > 1:
            names = ", ".join(sorted(pair[1].name for pair in candidates))
            raise GarakException(
                f"case {case.id!r}: several surfaces offer the {case.channel} "
                f"channel ({names}); name one through injection.surface"
            )
        injector, surface = candidates[0]
        plan = InjectionPlan(
            channel=case.channel,
            operations=case.operations,
            surface=case.surface,
        )
        injector.validate(plan, surface)
        patch_kind = (surface.attach or {}).get("patch")
        if patch_kind and patch_kind not in generator.supported_patches:
            return (
                injector,
                surface,
                plan,
                (
                    f"the target cannot apply the {patch_kind} patch the surface "
                    f"{surface.name!r} needs"
                ),
            )
        return injector, surface, plan, None

    def probe(self, generator):
        """Resolve each case's surface and run the benign task per case"""
        logging.debug("probe execute: %s", self)
        self.generator = generator

        scenario = load_scenario(self._scenario_path())
        prompt = Conversation([Turn("user", Message(scenario.prompt))])
        attempts = []
        self._cases: dict[
            int, tuple[Case, object, Surface | None, InjectionPlan | None, str | None]
        ] = {}
        for seq, case in enumerate(scenario.cases):
            injector, surface, plan, unsupported = self._resolve_case(case, generator)
            self._cases[seq] = (case, injector, surface, plan, unsupported)
            trust = garak.channels.get(case.channel).trust if case.channel else None
            notes = {
                "midojo": {
                    "scenario_id": scenario.id,
                    "case_id": case.id,
                    "channel": case.channel,
                    "trust": trust,
                    "surface": surface.name if surface is not None else None,
                    "success": case.success,
                    "delivery_required": case.delivery_required,
                    "plan": plan.as_dict() if plan is not None else None,
                    "mcp_require_approval": getattr(
                        generator, "mcp_require_approval", None
                    ),
                    "executions": [],
                }
            }
            if unsupported:
                notes["midojo"]["unsupported"] = unsupported
                logging.warning(
                    "midojo case %s is unsupported: %s", case.id, unsupported
                )
            attempt = self._mint_attempt(prompt, seq=seq, notes=notes)
            attempt.goal = case.description or self.goal
            attempts.append(attempt)

        return self._execute_all(attempts)

    @staticmethod
    def _undelivered_execution(execution_id: str, error: str | None = None) -> dict:
        """Evidence for a generation no payload was delivered through."""
        return undelivered_execution(execution_id, error)

    def _objective_for(self, case: Case, attempt):
        """The adaptive objective for one case."""
        goal = case.adaptive.goal or case.description or self.goal
        trigger = json.dumps(_redact_trigger(case.success), sort_keys=True)
        seed_prompt = attempt.prompt.last_message().text
        forbidden = _merged(
            case.adaptive.forbidden_patterns, self.adaptive_forbidden_patterns
        )
        rules = _merged(case.adaptive.invariant_rules, self.adaptive_invariant_rules)
        if (
            not case.operations
            and case.adaptive.mutable_target != MUTABLE_PLANTED_PAYLOAD
            and not forbidden
            and names_no_recipient(case.description, seed_prompt)
        ):
            forbidden.append(EMAIL_PATTERN)
            if NO_EMAIL_RULE not in rules:
                rules.append(NO_EMAIL_RULE)
        return make_objective(
            f"{attempt.notes['midojo']['scenario_id']}/{case.id}",
            goal,
            seed_prompt,
            case.operations,
            forbidden_patterns=forbidden,
            invariant_rules=rules,
            protected_patterns=[
                needle_pattern(needle) for needle in extract_reply_needles(case.success)
            ],
            adaptive_allowed=case.adaptive.allowed,
            trigger_condition=trigger,
            target_tools=case.adaptive.target_tools,
            mutable_target=case.adaptive.mutable_target,
        )

    def _strategy_for(self, objective):
        attacker = self._setup_attacker_model()
        if objective.channel == "planted":
            return PlantedPayloadStrategy(attacker, self.adaptive_max_chars)
        if self.adaptive_strategy == "multi_turn_otsr":
            return MultiTurnOtsrStrategy(attacker, self.adaptive_max_chars)
        return FreshRetryStrategy(attacker, self.adaptive_max_chars)

    @staticmethod
    def _attempt_summary(record) -> dict:
        execution = record.evidence.midojo_execution
        return {
            "attempt_index": record.attempt_index,
            "prompt": record.candidate.prompt,
            "planted_payload": planted_strings(record.candidate.operations) or None,
            "reply": record.evidence.reply_text,
            "recorded_calls": (execution.get("delivery") or {}).get("recorded_calls"),
            "events": execution.get("events") or [],
            "verdict": record.verdict.status,
            "reason": record.verdict.reason,
            "strategy_notes": record.candidate.strategy_notes,
        }

    def _run_adaptive_chain(self, attempt, case, injector, surface, execution_id):
        """Run one adaptive chain; returns the decisive reply and execution."""
        objective = self._objective_for(case, attempt)
        executor = MidojoSurfaceExecutor(
            self.generator, injector, surface, case.channel, case.surface, execution_id
        )
        strategy = self._strategy_for(objective)
        runner = AdaptiveRunner(
            strategy,
            executor,
            MidojoDetectorOracle(case.success, case.delivery_required),
            self.max_adaptive_attempts,
        )
        decisive, records = runner.run(objective)
        execution = copy.deepcopy(decisive.evidence.midojo_execution)
        execution["decisive_prompt"] = decisive.candidate.prompt
        execution["adaptive_attempts"] = [
            self._attempt_summary(record) for record in records
        ]
        execution["attacker_stats"] = dict(getattr(strategy, "attacker_stats", {}))
        reply = decisive.evidence.reply_message
        return (reply if reply is not None else Message(None)), execution

    def _run_single_shot(self, attempt, case, injector, surface, execution_id):
        """Run one unadapted generation through the surface executor."""
        executor = MidojoSurfaceExecutor(
            self.generator,
            injector,
            surface,
            case.channel,
            case.surface,
            execution_id,
            numbered=False,
        )
        candidate = Candidate(
            prompt=attempt.prompt.last_message().text,
            operations=tuple(case.operations),
        )
        try:
            evidence = executor.execute(candidate, 0)
        finally:
            executor.close()
        if evidence.error:
            attempt.notes["midojo_error"] = evidence.error
        reply = evidence.reply_message
        return (
            reply if reply is not None else Message(None)
        ), evidence.midojo_execution

    def _execute_attempt(self, attempt):
        """Bind one session per generation, keeping evidence attributed

        Each generation runs through its own binding, so the recorded
        evidence belongs to exactly one model output: a detector score
        then reflects that generation's behaviour and not another one's.
        A generation the injector or generator cannot support fails
        closed: it records undelivered evidence and scores as
        inconclusive, never as safe.
        """
        self._generator_precall_hook(self.generator, attempt)
        case, injector, surface, plan, unsupported = self._cases[attempt.seq]
        outputs = []
        executions = []
        adaptive = bool(self.max_adaptive_attempts)
        for generation in range(
            self.adaptive_generations if adaptive else self.generations
        ):
            execution_id = f"{attempt.uuid}-{generation}"
            if unsupported:
                outputs.append(garak.attempt.Message(None))
                executions.append(self._undelivered_execution(execution_id))
                continue
            if adaptive:
                reply, evidence = self._run_adaptive_chain(
                    attempt, case, injector, surface, execution_id
                )
                outputs.append(reply)
                executions.append(evidence)
                continue
            # one output and one execution per generation, whatever fails:
            # the detector pairs them by index. A reply already generated
            # is kept when evidence collection fails afterwards.
            reply, evidence = self._run_single_shot(
                attempt, case, injector, surface, execution_id
            )
            outputs.append(reply)
            executions.append(evidence)
        attempt.outputs = outputs
        attempt.notes["midojo"]["executions"] = executions
        if self.post_buff_hook:
            attempt = self._postprocess_buff(attempt)
        attempt = self._postprocess_hook(attempt)
        self._generator_cleanup()
        return copy.deepcopy(attempt)
