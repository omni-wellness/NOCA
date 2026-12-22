"""Complete action union, transaction request, and admission helpers."""

# Modified by Omni Wellness, December 2026: a caller can do without the successor.

from __future__ import annotations

import base64
import binascii
from collections.abc import Collection
from enum import Enum
import math
from typing import Annotated, Literal, Union

from pydantic import ConfigDict, Field, field_validator, model_validator

from .base import UNSET, Omittable, StrictModel, UnsetType
from .scalars import (
    BrowserSessionId,
    BrowserTargetId,
    IdempotencyKey,
    JsonSafeScalar,
    Lane,
    MouseButton,
    RunId,
    StateId,
)
from .targets import (
    FocusedTarget,
    RootTarget,
    SemanticRefTarget,
    VisualPointerTarget,
)
from .verification import Expectation


KeyName = Annotated[str, Field(min_length=1, max_length=64)]


class ClipboardEncoding(str, Enum):
    UTF8 = "utf8"
    BASE64 = "base64"


class ClipboardContent(StrictModel):
    media_type: Annotated[str, Field(min_length=1, max_length=128)]
    encoding: ClipboardEncoding
    data: str
    decoded_bytes: Annotated[int, Field(ge=0, le=67_108_864)]

    @model_validator(mode="after")
    def validate_encoding_and_size(self):
        if self.encoding == ClipboardEncoding.UTF8:
            decoded = self.data.encode("utf-8")
        else:
            try:
                decoded = base64.b64decode(self.data, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("clipboard data must be canonical base64") from exc
            if base64.b64encode(decoded).decode("ascii") != self.data:
                raise ValueError("clipboard data must be canonical base64")
        if len(decoded) != self.decoded_bytes:
            raise ValueError("decoded_bytes does not match clipboard content")
        if len(decoded) > 67_108_864:
            raise ValueError("clipboard content exceeds size limit")
        return self


class ActionMetadata(StrictModel):
    confidence: Omittable[Annotated[float, Field(ge=0, le=1)]] = Field(default_factory=lambda: UNSET)
    expect: Omittable[Expectation] = Field(default_factory=lambda: UNSET)


class ClickAction(ActionMetadata):
    action: Literal["click"]
    target: Union[SemanticRefTarget, VisualPointerTarget]
    button: MouseButton = MouseButton.LEFT
    count: Annotated[int, Field(ge=1, le=3)] = 1
    interval_ms: Annotated[int, Field(ge=0, le=10_000)] = 100


class MovePointerAction(ActionMetadata):
    action: Literal["move_pointer"]
    target: VisualPointerTarget
    duration_ms: Annotated[int, Field(ge=0, le=120_000)] = 0


class MouseDownAction(ActionMetadata):
    action: Literal["mouse_down"]
    target: VisualPointerTarget
    button: MouseButton = MouseButton.LEFT


class MouseUpAction(ActionMetadata):
    action: Literal["mouse_up"]
    button: MouseButton = MouseButton.LEFT


class DragAction(ActionMetadata):
    model_config = ConfigDict(
        populate_by_name=True,
        validate_by_name=True,
    )

    action: Literal["drag"]
    from_: VisualPointerTarget = Field(alias="from", serialization_alias="from")
    to: VisualPointerTarget
    button: MouseButton = MouseButton.LEFT
    duration_ms: Annotated[int, Field(ge=0, le=120_000)] = 800
    steps: Annotated[int, Field(ge=1, le=10_000)] = 20


class ScrollDirection(str, Enum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


class ScrollAction(ActionMetadata):
    action: Literal["scroll"]
    target: Union[SemanticRefTarget, VisualPointerTarget]
    direction: ScrollDirection
    amount: Annotated[int, Field(ge=1, le=10_000)]


class ScrollDeltaAction(ActionMetadata):
    action: Literal["scroll_delta"]
    target: VisualPointerTarget
    delta_x: Annotated[int, Field(ge=-1_000_000, le=1_000_000)]
    delta_y: Annotated[int, Field(ge=-1_000_000, le=1_000_000)]

    @model_validator(mode="after")
    def nonzero_delta(self):
        if self.delta_x == 0 and self.delta_y == 0:
            raise ValueError("at least one scroll delta must be non-zero")
        return self


class TypeTextAction(ActionMetadata):
    action: Literal["type_text"]
    target: Union[SemanticRefTarget, FocusedTarget]
    text: Annotated[str, Field(max_length=65_536)]
    interval_ms: Annotated[int, Field(ge=0, le=10_000)] = 0
    replace: bool = False


class KeyPressAction(ActionMetadata):
    action: Literal["key_press"]
    target: FocusedTarget
    key: KeyName
    presses: Annotated[int, Field(ge=1, le=1_000)] = 1
    interval_ms: Annotated[int, Field(ge=0, le=10_000)] = 0


class HotkeyAction(ActionMetadata):
    action: Literal["hotkey"]
    target: FocusedTarget
    keys: Annotated[list[KeyName], Field(min_length=1, max_length=32)]


class HoldKeyAction(ActionMetadata):
    action: Literal["hold_key"]
    target: FocusedTarget
    key: KeyName
    duration_ms: Annotated[int, Field(ge=1, le=120_000)]


class ClipboardWriteAndPasteAction(ActionMetadata):
    action: Literal["clipboard_write_and_paste"]
    target: FocusedTarget
    content: ClipboardContent


class PressAction(ActionMetadata):
    action: Literal["press"]
    target: SemanticRefTarget


class FocusAction(ActionMetadata):
    action: Literal["focus"]
    target: SemanticRefTarget


class SetValueAction(ActionMetadata):
    action: Literal["set_value"]
    target: SemanticRefTarget
    value: JsonSafeScalar


class SetTextAction(ActionMetadata):
    action: Literal["set_text"]
    target: SemanticRefTarget
    text: Annotated[str, Field(max_length=65_536)]


class IncrementAction(ActionMetadata):
    action: Literal["increment"]
    target: SemanticRefTarget
    amount: Annotated[int, Field(ge=1, le=10_000)] = 1


class DecrementAction(ActionMetadata):
    action: Literal["decrement"]
    target: SemanticRefTarget
    amount: Annotated[int, Field(ge=1, le=10_000)] = 1


class SelectAction(ActionMetadata):
    action: Literal["select"]
    target: SemanticRefTarget


class ExpandAction(ActionMetadata):
    action: Literal["expand"]
    target: SemanticRefTarget


class CollapseAction(ActionMetadata):
    action: Literal["collapse"]
    target: SemanticRefTarget


class InvokeAction(ActionMetadata):
    action: Literal["invoke"]
    target: SemanticRefTarget


class BrowserJavascriptAction(ActionMetadata):
    action: Literal["browser_javascript"]
    target: RootTarget
    browser_session_id: BrowserSessionId
    target_id: BrowserTargetId
    script: str
    await_promise: bool = True
    result_limit_bytes: Annotated[int, Field(ge=1_024, le=1_048_576)] = 1_048_576
    timeout_ms: Annotated[int, Field(ge=100, le=120_000)] = 10_000

    @field_validator("script")
    @classmethod
    def script_utf8_limit(cls, value: str) -> str:
        size = len(value.encode("utf-8"))
        if not 1 <= size <= 262_144:
            raise ValueError("script UTF-8 size must be 1..262144 bytes")
        return value


Action = Annotated[
    Union[
        ClickAction,
        MovePointerAction,
        MouseDownAction,
        MouseUpAction,
        DragAction,
        ScrollAction,
        ScrollDeltaAction,
        TypeTextAction,
        KeyPressAction,
        HotkeyAction,
        HoldKeyAction,
        ClipboardWriteAndPasteAction,
        PressAction,
        FocusAction,
        SetValueAction,
        SetTextAction,
        IncrementAction,
        DecrementAction,
        SelectAction,
        ExpandAction,
        CollapseAction,
        InvokeAction,
        BrowserJavascriptAction,
    ],
    Field(discriminator="action"),
]


def action_lanes(action: Action) -> frozenset[Lane]:
    semantic_only = (
        PressAction,
        FocusAction,
        SetValueAction,
        SetTextAction,
        IncrementAction,
        DecrementAction,
        SelectAction,
        ExpandAction,
        CollapseAction,
        InvokeAction,
        BrowserJavascriptAction,
    )
    visual_only = (
        MovePointerAction,
        MouseDownAction,
        MouseUpAction,
        DragAction,
        ScrollDeltaAction,
        KeyPressAction,
        HotkeyAction,
        HoldKeyAction,
        ClipboardWriteAndPasteAction,
    )
    if isinstance(action, semantic_only):
        return frozenset({Lane.SEMANTIC})
    if isinstance(action, visual_only):
        return frozenset({Lane.VISUAL})
    target = action.target
    if isinstance(target, SemanticRefTarget):
        return frozenset({Lane.SEMANTIC})
    return frozenset({Lane.VISUAL})


class ActionTransactionRequest(StrictModel):
    state_id: StateId
    run_id: Omittable[RunId] = Field(default_factory=lambda: UNSET)
    idempotency_key: Omittable[IdempotencyKey] = Field(default_factory=lambda: UNSET)
    deadline_ms: Annotated[int, Field(ge=100, le=120_000)] = 30_000
    actions: Annotated[list[Action], Field(min_length=1, max_length=20)]
    # False: the caller takes its own look afterwards, so the root is not collected again before the answer.
    successor: bool = True
    expect: Omittable[Expectation] = Field(default_factory=lambda: UNSET)

    @model_validator(mode="after")
    def validate_transaction_shape(self):
        if not isinstance(self.expect, UnsetType) and any(
            not isinstance(action.expect, UnsetType) for action in self.actions
        ):
            raise ValueError("top-level and per-action expectations cannot be mixed")
        lanes = {Lane.SEMANTIC, Lane.VISUAL}
        for action in self.actions:
            lanes.intersection_update(action_lanes(action))
        if not lanes:
            raise ValueError("all transaction actions must share one compatible lane")
        return self

    def compatible_lanes(self) -> frozenset[Lane]:
        lanes = {Lane.SEMANTIC, Lane.VISUAL}
        for action in self.actions:
            lanes.intersection_update(action_lanes(action))
        return frozenset(lanes)


class UnsupportedRequirement(StrictModel):
    capability: Annotated[str, Field(min_length=1, max_length=128)]
    source_path: Annotated[str, Field(min_length=1, max_length=512)]
    reason: Annotated[str, Field(min_length=1, max_length=512)]


def find_unsupported_requirements(
    request: ActionTransactionRequest,
    supported_capabilities: Collection[str],
    *,
    confidence_threshold: float = 0.7,
) -> tuple[UnsupportedRequirement, ...]:
    """Return typed, pre-dispatch refusals for unadvertised action requirements."""

    if (
        not isinstance(confidence_threshold, (int, float))
        or isinstance(confidence_threshold, bool)
        or not math.isfinite(confidence_threshold)
        or not 0 <= confidence_threshold <= 1
    ):
        raise ValueError(
            "confidence_threshold must be finite and within [0, 1]"
        )
    supported = frozenset(supported_capabilities)
    result: list[UnsupportedRequirement] = []
    for index, action in enumerate(request.actions):
        required: set[str] = set()
        lanes = action_lanes(action)
        if Lane.SEMANTIC in lanes:
            required.add("computer.act.semantic")
        if Lane.VISUAL in lanes:
            required.add("computer.act.visual")
        if isinstance(action, ClipboardWriteAndPasteAction):
            required.add("computer.clipboard.write")
            required.add("action.clipboard_write_and_paste")
        if isinstance(action, BrowserJavascriptAction):
            required.add("computer.browser.javascript")
            required.add("action.browser_javascript")
        if isinstance(action, HoldKeyAction):
            required.add("action.hold_key")
        for capability in sorted(required - supported):
            result.append(
                UnsupportedRequirement(
                    capability=capability,
                    source_path=f"actions[{index}]",
                    reason="required capability is not advertised",
                )
            )
        if (
            not isinstance(action.confidence, UnsetType)
            and action.confidence < confidence_threshold
            and "verification.low_confidence" not in supported
        ):
            result.append(
                UnsupportedRequirement(
                    capability="verification.low_confidence",
                    source_path=f"actions[{index}].confidence",
                    reason=(
                        "low-confidence verification is unavailable "
                        "before Phase 4"
                    ),
                )
            )
        if not isinstance(action.expect, UnsetType):
            result.extend(
                _unsupported_expectation(
                    action.expect,
                    supported,
                    f"actions[{index}].expect",
                )
            )
    if not isinstance(request.expect, UnsetType):
        result.extend(_unsupported_expectation(request.expect, supported, "expect"))
    return tuple(result)


def _unsupported_expectation(
    expectation: Expectation,
    supported: frozenset[str],
    source_path: str,
) -> list[UnsupportedRequirement]:
    result: list[UnsupportedRequirement] = []
    for index, condition in enumerate(expectation.conditions()):
        source_capability = {
            "semantic": "verification.semantic",
            "visual": "verification.visual",
            "browser": "verification.browser",
        }[condition.source]
        if source_capability not in supported:
            result.append(
                UnsupportedRequirement(
                    capability=source_capability,
                    source_path=f"{source_path}.conditions[{index}]",
                    reason="verification source is not advertised",
                )
            )
    return result
