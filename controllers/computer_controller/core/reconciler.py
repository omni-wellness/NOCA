"""Phase 1 transaction admission and execution planning."""

# Modified by Omni Wellness, December 2026: a caller can do without the successor.

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from computer_controller.contracts.actions import (
    Action,
    ActionTransactionRequest,
    BrowserJavascriptAction,
    ClickAction,
    ClipboardWriteAndPasteAction,
    DragAction,
    HoldKeyAction,
    HotkeyAction,
    KeyPressAction,
    MouseDownAction,
    MouseUpAction,
    MovePointerAction,
    ScrollAction,
    ScrollDeltaAction,
    TypeTextAction,
    find_unsupported_requirements,
)
from computer_controller.contracts.adapters import (
    AdapterCapabilities,
    AdapterMethod,
    VisualPreflightCheck,
)
from computer_controller.contracts.base import (
    CONTRACT_VERSION,
    UnsetType,
)
from computer_controller.contracts.errors import ErrorCode, ErrorObject, build_error
from computer_controller.contracts.execution import (
    AdmissionIntegrityProjection,
    ActionExecutionPlan,
    GroundedDragTarget,
    GroundedFocusTarget,
    GroundedRootTarget,
    GroundedSemanticTarget,
    GroundedVisualTarget,
    HydratedState,
    PreconditionCheck,
    PreconditionKind,
    PreconditionPhase,
    PreconditionStatus,
    ReconcileAccepted,
    ReconcileRejected,
    ReconcileResult,
    RequestContext,
    SuccessorPolicy,
    SuccessorReason,
    TransactionExecutionPlan,
)
from computer_controller.contracts.protocols import (
    Clock,
    ResourceScheduler,
    RootRegistry,
    SemanticStateStore,
    VisualStateStore,
)
from computer_controller.contracts.roots import RootCapability
from computer_controller.contracts.scalars import (
    CoordinateSpace,
    IntPoint,
    IntRect,
    Lane,
    LeaseMode,
    MouseButton,
    Point,
    Rect,
    RootKind,
)
from computer_controller.contracts.scheduler import EpochPolicy, ResourceClaim
from computer_controller.contracts.serialization import canonical_request_hash
from computer_controller.contracts.stores import (
    RootLifecycle,
    RootRecord,
    SemanticStateRecord,
    StateFound,
    StateMissingReason,
    StatePurpose,
    StateStoreGet,
    VisualStateRecord,
)
from computer_controller.contracts.targets import (
    CoordinatePoint,
    FocusedTarget,
    SemanticRefTarget,
    VisualPointTarget,
    ZoomPointTarget,
)
from computer_controller.core.identities import OpaqueIdAuthority
from computer_controller.core.resource_lifecycle import root_resource_key
from computer_controller.core.resource_keys import resource_class
from computer_controller.core.semantic import SemanticCapabilityError
from computer_controller.core.visual_transforms import (
    VisualTransformError,
    point_inside_rect,
    resolve_visual_point,
)
from computer_controller.services.semantic import (
    SemanticActionUnsupported,
    semantic_action_name,
)


logger = logging.getLogger(__name__)

_TRACEBACK_FRAMES_MAX = 32
_TRACEBACK_CHARS_MAX = 4_096
_COMMON_POINTER_CHECKS = (
    VisualPreflightCheck.ROOT_EXISTS,
    VisualPreflightCheck.ROOT_VISIBLE,
    VisualPreflightCheck.ROOT_NOT_MINIMIZED,
    VisualPreflightCheck.CURRENT_BOUNDS,
    VisualPreflightCheck.INSIDE_ROOT,
)
_WINDOW_POINTER_CHECKS = _COMMON_POINTER_CHECKS + (
    VisualPreflightCheck.HIT_TEST,
    VisualPreflightCheck.NOT_OCCLUDED,
)
_FOCUS_CHECKS = (
    VisualPreflightCheck.ROOT_EXISTS,
    VisualPreflightCheck.FOCUS_OWNER,
)
_POINTER_ACTIONS = (
    ClickAction,
    MovePointerAction,
    MouseDownAction,
    MouseUpAction,
    DragAction,
    ScrollAction,
    ScrollDeltaAction,
)
_KEYBOARD_ACTIONS = (TypeTextAction, KeyPressAction, HotkeyAction, HoldKeyAction)


def _redacted_traceback(exc: BaseException) -> str:
    rendered_frames = []
    for frame in traceback.extract_tb(
        exc.__traceback__,
        limit=_TRACEBACK_FRAMES_MAX,
    ):
        filename = frame.filename.replace("\\", "/").rsplit("/", 1)[-1]
        rendered_frames.append(f"{filename}:{frame.lineno}:{frame.name}")
    rendered = " <- ".join(rendered_frames)
    return rendered[-_TRACEBACK_CHARS_MAX:] or "unavailable"


@dataclass(frozen=True)
class SemanticWorkerSnapshot:
    provider: str
    slot_id: int
    generation: int

    def __post_init__(self) -> None:
        if not 0 <= self.slot_id <= 31:
            raise ValueError("semantic worker slot must be within 0..31")
        if self.generation < 1:
            raise ValueError("semantic worker generation must be positive")


@dataclass(frozen=True)
class VisualPlanningSnapshot:
    provider: str
    capabilities: AdapterCapabilities
    desktop_resource_key: str
    valid_keys: frozenset[str] = frozenset()
    key_aliases: Mapping[str, str] = field(default_factory=dict)
    geometry_tolerance_px: int = 2

    def __post_init__(self) -> None:
        if not self.provider:
            raise ValueError("visual planning provider must not be empty")
        try:
            desktop_class = resource_class(self.desktop_resource_key)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "visual planning requires a canonical desktop resource key"
            ) from exc
        if desktop_class != "desktop":
            raise ValueError(
                "visual planning requires a desktop resource key"
            )
        if not 0 <= self.geometry_tolerance_px <= 32:
            raise ValueError("geometry tolerance must be within 0..32")
        canonical = frozenset(_key_token(item) for item in self.valid_keys)
        aliases = {
            _key_token(alias): _key_token(target)
            for alias, target in self.key_aliases.items()
        }
        if any(target not in canonical for target in aliases.values()):
            raise ValueError("visual key aliases must resolve to valid canonical keys")
        object.__setattr__(self, "valid_keys", canonical)
        object.__setattr__(self, "key_aliases", MappingProxyType(aliases))

    def normalize_key(self, key: str) -> str | None:
        normalized = _key_token(key)
        normalized = self.key_aliases.get(normalized, normalized)
        if normalized in self.valid_keys:
            return normalized
        return None


SemanticWorkerSnapshotSource = (
    SemanticWorkerSnapshot
    | Callable[[], SemanticWorkerSnapshot | None]
    | None
)
VisualPlanningSnapshotSource = (
    VisualPlanningSnapshot
    | Callable[[RootRecord], VisualPlanningSnapshot | None]
    | None
)


class _AdmissionRejected(RuntimeError):
    def __init__(self, error: ErrorObject) -> None:
        super().__init__(error.message)
        self.error = error


class StrictReconciler:
    """Compile immutable state and read-only authority snapshots into a plan."""

    def __init__(
        self,
        *,
        semantic_state_store: SemanticStateStore,
        visual_state_store: VisualStateStore,
        root_registry: RootRegistry,
        scheduler: ResourceScheduler,
        identities: OpaqueIdAuthority,
        clock: Clock,
        semantic_worker: SemanticWorkerSnapshotSource = None,
        visual: VisualPlanningSnapshotSource = None,
        confidence_threshold: float = 0.7,
    ) -> None:
        self._semantic_states = semantic_state_store
        self._visual_states = visual_state_store
        self._roots = root_registry
        self._scheduler = scheduler
        self._identities = identities
        self._clock = clock
        self._service_instance_id = identities.service_instance_id
        self._semantic_worker_source = semantic_worker
        self._visual_source = visual
        self._confidence_threshold = confidence_threshold

    def reconcile(
        self,
        context: RequestContext,
        request: ActionTransactionRequest,
    ) -> ReconcileResult:
        try:
            return ReconcileAccepted(
                accepted=True,
                plan=self._reconcile(context, request),
            )
        except _AdmissionRejected as exc:
            return ReconcileRejected(accepted=False, error=exc.error)
        except Exception as exc:
            category = type(exc).__name__[:64]
            logger.error(
                "Unexpected transaction admission failure "
                "request_id=%s category=%s redacted_traceback=%s",
                context.request_id,
                category,
                _redacted_traceback(exc),
            )
            return ReconcileRejected(
                accepted=False,
                error=build_error(
                    code=ErrorCode.INTERNAL_ERROR,
                    message="Transaction admission failed unexpectedly.",
                    details={
                        "category": category,
                        "correlation_id": context.request_id,
                    },
                    retryable=False,
                ),
            )

    def _current_semantic_worker(self) -> SemanticWorkerSnapshot | None:
        source = self._semantic_worker_source
        snapshot = source() if callable(source) else source
        if snapshot is not None and not isinstance(
            snapshot,
            SemanticWorkerSnapshot,
        ):
            raise TypeError(
                "semantic worker snapshot source returned an incompatible value"
            )
        return snapshot

    def _current_visual(self, root: RootRecord) -> VisualPlanningSnapshot | None:
        source = self._visual_source
        snapshot = source(root) if callable(source) else source
        if snapshot is not None and not isinstance(
            snapshot,
            VisualPlanningSnapshot,
        ):
            raise TypeError(
                "visual planning snapshot source returned an incompatible value"
            )
        return snapshot

    def _reconcile(
        self,
        context: RequestContext,
        request: ActionTransactionRequest,
    ) -> TransactionExecutionPlan:
        self._validate_context(context, request)
        found, record = self._hydrate_record(context, request)
        root = self._validate_root(record, context.auth.principal_hash)
        lane = record.header.lane
        semantic_worker = (
            self._current_semantic_worker()
            if lane == Lane.SEMANTIC
            else None
        )
        visual = (
            self._current_visual(root)
            if lane == Lane.VISUAL
            else None
        )
        self._reject_deferred_requirements(
            request,
            semantic_worker=semantic_worker,
            visual=visual,
        )
        if lane not in request.compatible_lanes():
            self._reject_invalid_target("lane", "action targets do not match the state lane")
        required_scope = f"computer.act.{lane.value}"
        if required_scope not in context.auth.scopes:
            self._reject(
                ErrorCode.SCOPE_REQUIRED,
                "The action scope required by the state lane is missing.",
                {"required_scope": required_scope},
            )
        self._validate_minimum_duration(context, request)

        state_key = self._validate_state_binding(record, root, context.auth.principal_hash)
        self._validate_actionability(found, record, semantic_worker)
        claims = self._claims_for_lane(
            lane,
            state_key,
            record.header.resource_epoch,
            context.auth.principal_hash,
            visual,
        )
        hydrated_values: dict[str, object] = {
            "header": record.header,
            "principal_hash": record.principal_hash,
            "root": root,
            "readable": found.readable,
            "actionable": found.actionable,
            "invalidation_reasons": list(found.invalidation_reasons),
        }
        hydrated_values[lane.value] = record
        hydrated = HydratedState(**hydrated_values)
        transaction_id = self._identities.new_transaction_id(
            context.auth.principal_hash
        )

        held_buttons: set[MouseButton] = set()
        action_plans: list[ActionExecutionPlan] = []
        for index, action in enumerate(request.actions):
            self._validate_mouse_dependency(action, held_buttons)
            if lane == Lane.SEMANTIC:
                grounded, normalized, path, preconditions = self._semantic_action(
                    record,
                    root,
                    action,
                    semantic_worker,
                )
                physical = False
            else:
                grounded, normalized, path, preconditions = self._visual_action(
                    record,
                    root,
                    action,
                    visual,
                )
                physical = True
            preconditions = self._epoch_preconditions(claims) + preconditions
            final = index == len(request.actions) - 1
            successor_values: dict[str, object] = {
                "create": final and request.successor,
                "lane": lane,
                "reason": SuccessorReason.MUTATION if final and request.successor else SuccessorReason.NONE,
                "include_diff": False,
            }
            if final and request.successor and isinstance(record, SemanticStateRecord):
                successor_values["max_nodes"] = record.collection_request.max_nodes
            action_plans.append(
                ActionExecutionPlan(
                    contract_version=CONTRACT_VERSION,
                    transaction_id=transaction_id,
                    action_index=index,
                    normalized_action=normalized,
                    lane=lane,
                    grounded_target=grounded,
                    execution_path=path,
                    provider=root.descriptor.provider,
                    resource_claims=list(claims),
                    physical_input_required=physical,
                    preconditions=preconditions,
                    mutation=True,
                    successor_policy=SuccessorPolicy(**successor_values),
                )
            )

        if held_buttons:
            self._reject_invalid_request(
                "every mouse_down must have a matching mouse_up in the batch"
            )

        aggregate = self._aggregate_claims(action_plans)
        integrity_projection = AdmissionIntegrityProjection(
            contract_version=CONTRACT_VERSION,
            context=context,
            transaction_id=transaction_id,
            base_state_header=hydrated.header,
            actions=action_plans,
            aggregate_resource_claims=aggregate,
        )
        plan = TransactionExecutionPlan(
            contract_version=CONTRACT_VERSION,
            context=context,
            transaction_id=transaction_id,
            base_state=hydrated,
            actions=action_plans,
            aggregate_resource_claims=aggregate,
            admission_hash=canonical_request_hash(integrity_projection),
        )
        self._validate_minimum_duration(context, request)
        return plan

    def _validate_context(
        self,
        context: RequestContext,
        request: ActionTransactionRequest,
    ) -> None:
        if not _same_optional(context.run_id, request.run_id):
            self._reject_invalid_request("request context run_id does not match")
        if not _same_optional(context.idempotency_key, request.idempotency_key):
            self._reject_invalid_request(
                "request context idempotency_key does not match"
            )
        request_deadline_ns = (
            context.admitted_at_monotonic_ns + request.deadline_ms * 1_000_000
        )
        if context.absolute_deadline_monotonic_ns > request_deadline_ns:
            self._reject_invalid_request(
                "absolute deadline exceeds the requested deadline"
            )
        now_ns = self._clock.monotonic_ns()
        if now_ns >= context.absolute_deadline_monotonic_ns:
            self._reject_deadline(context, request, now_ns)

    def _reject_deferred_requirements(
        self,
        request: ActionTransactionRequest,
        *,
        semantic_worker: SemanticWorkerSnapshot | None,
        visual: VisualPlanningSnapshot | None,
    ) -> None:
        supported: set[str] = set()
        if semantic_worker is not None:
            supported.add("computer.act.semantic")
        if visual is not None:
            supported.add("computer.act.visual")
            if AdapterMethod.DISPATCH_VISUAL_KEYBOARD in visual.capabilities.methods:
                supported.add("action.hold_key")
        unsupported = find_unsupported_requirements(
            request,
            supported,
            confidence_threshold=self._confidence_threshold,
        )
        if unsupported:
            item = unsupported[0]
            self._reject_unsupported(item.capability, "reconciler")
        for action in request.actions:
            if isinstance(action, BrowserJavascriptAction):
                self._reject_unsupported("computer.browser.javascript", "browser")
            if isinstance(action, ClipboardWriteAndPasteAction):
                self._reject_unsupported("computer.clipboard.write", "clipboard")
            if isinstance(action, TypeTextAction) and action.replace:
                self._reject_unsupported("action.type_text.replace", "coordinator")
            for target in _visual_targets(action):
                if isinstance(target, ZoomPointTarget):
                    self._reject_unsupported("visual.zoom_point", "reconciler")

    def _hydrate_record(self, context, request):
        lookup = StateStoreGet(
            state_id=request.state_id,
            principal_hash=context.auth.principal_hash,
            purpose=StatePurpose.ACTION,
        )
        semantic = self._semantic_states.get(lookup)
        visual = self._visual_states.get(lookup)
        found = [item for item in (semantic, visual) if isinstance(item, StateFound)]
        if len(found) > 1:
            raise RuntimeError("state ID exists in both lane stores")
        if not found:
            missing = (semantic.reason, visual.reason)
            if StateMissingReason.WRONG_SERVICE in missing:
                self._reject(
                    ErrorCode.WRONG_SERVICE_INSTANCE,
                    "The state belongs to another service instance.",
                    {
                        "expected_service_id": "different_service_instance",
                        "current_service_id": self._service_instance_id,
                    },
                )
            if StateMissingReason.EXPIRED in missing:
                self._reject(
                    ErrorCode.STATE_EXPIRED,
                    "The requested state has expired.",
                    {"state_id": request.state_id},
                )
            self._reject(
                ErrorCode.STATE_NOT_FOUND,
                "The requested state was not found.",
                {"state_id": request.state_id},
            )
        result = found[0]
        record = result.record
        if not isinstance(record, (SemanticStateRecord, VisualStateRecord)):
            raise RuntimeError("state store returned an unsupported record")
        if not result.readable:
            self._reject(
                ErrorCode.STATE_NOT_FOUND,
                "The requested state is not readable.",
                {"state_id": request.state_id},
            )
        if record.principal_hash != context.auth.principal_hash:
            self._reject(
                ErrorCode.STATE_NOT_FOUND,
                "The requested state was not found.",
                {"state_id": request.state_id},
            )
        if record.header.service_instance_id != self._service_instance_id:
            self._reject(
                ErrorCode.WRONG_SERVICE_INSTANCE,
                "The state belongs to another service instance.",
                {
                    "expected_service_id": record.header.service_instance_id,
                    "current_service_id": self._service_instance_id,
                },
            )
        return result, record

    def _validate_root(self, record, principal_hash):
        root = self._roots.lookup(record.header.root_id, principal_hash)
        if root is None or root.lifecycle != RootLifecycle.ACTIVE:
            self._reject(
                ErrorCode.ROOT_GONE,
                "The state root is no longer active.",
                {
                    "root_id": record.header.root_id,
                    "root_generation": record.header.root_generation,
                },
                retryable=False,
            )
        if root.principal_hash != principal_hash:
            self._reject(
                ErrorCode.STATE_NOT_FOUND,
                "The requested state was not found.",
                {"state_id": record.header.state_id},
            )
        if root.service_instance_id != self._service_instance_id:
            self._reject(
                ErrorCode.WRONG_SERVICE_INSTANCE,
                "The root belongs to another service instance.",
                {
                    "expected_service_id": root.service_instance_id,
                    "current_service_id": self._service_instance_id,
                },
            )
        if root.descriptor.root_generation != record.header.root_generation:
            self._reject(
                ErrorCode.ROOT_GONE,
                "The state root generation has been replaced.",
                {
                    "root_id": record.header.root_id,
                    "root_generation": record.header.root_generation,
                },
                retryable=False,
            )
        required = (
            RootCapability.SEMANTIC_ACTION
            if record.header.lane == Lane.SEMANTIC
            else RootCapability.VISUAL_ACTION
        )
        if required not in root.descriptor.capabilities:
            self._reject_unsupported(required.value, root.descriptor.provider)
        if isinstance(record, SemanticStateRecord):
            if record.provider != root.descriptor.provider:
                self._reject_invalid_target("ref", "semantic provider changed")
            if record.provider_generation != root.provider_generation:
                self._reject(
                    ErrorCode.ROOT_GONE,
                    "The semantic provider generation has been replaced.",
                    {
                        "root_id": record.header.root_id,
                        "root_generation": record.header.root_generation,
                    },
                    retryable=False,
                )
        return root

    def _validate_actionability(self, found, record, semantic_worker):
        if found.actionable:
            return
        reason = (
            found.invalidation_reasons[0]
            if found.invalidation_reasons
            else "state_not_actionable"
        )
        if reason == "native_look_stale" and isinstance(
            record, SemanticStateRecord
        ):
            if isinstance(record.native_look, UnsetType):
                current = (
                    semantic_worker.generation
                    if semantic_worker is not None
                    else 0
                )
                self._reject_native_look(0, 0, current)
            owner = record.native_look
            current = (
                semantic_worker.generation
                if semantic_worker is not None
                else owner.owner_worker_generation
            )
            self._reject_native_look(
                owner.owner_slot_id,
                owner.owner_worker_generation,
                current,
            )
        self._reject_invalid_target("state", reason)

    def _validate_state_binding(self, record, root, principal_hash):
        try:
            authoritative_key = root_resource_key(root)
        except ValueError:
            self._reject_unsupported("root_resource_binding", root.descriptor.provider)
        if record.header.resource_key != authoritative_key:
            self._reject(
                ErrorCode.RESOURCE_CONFLICT,
                "The state resource does not match its authoritative root binding.",
                {"resource_keys": [record.header.resource_key, authoritative_key]},
                retryable=False,
            )
        binding = self._scheduler.inspect_resource_binding(
            authoritative_key,
            principal_hash,
        )
        if binding is None:
            self._reject(
                ErrorCode.RESOURCE_CONFLICT,
                "The state resource has no active authoritative binding.",
                {"resource_keys": [authoritative_key]},
                retryable=False,
            )
        if binding.resource_key != authoritative_key:
            self._reject(
                ErrorCode.RESOURCE_CONFLICT,
                "The scheduler returned a substituted state resource binding.",
                {
                    "resource_keys": [
                        authoritative_key,
                        binding.resource_key,
                    ]
                },
                retryable=False,
            )
        if binding.current_epoch != record.header.resource_epoch:
            self._reject_state_stale(
                record.header,
                authoritative_key,
                binding.current_epoch,
            )
        return authoritative_key

    def _claims_for_lane(
        self,
        lane,
        state_key,
        state_epoch,
        principal_hash,
        visual,
    ):
        epochs = {state_key: state_epoch}
        if lane == Lane.VISUAL:
            if visual is None:
                self._reject_unsupported("computer.act.visual", "reconciler")
            desktop = self._scheduler.inspect_resource_binding(
                visual.desktop_resource_key,
                principal_hash,
            )
            if desktop is None:
                self._reject(
                    ErrorCode.RESOURCE_CONFLICT,
                    "The desktop has no active authoritative input binding.",
                    {"resource_keys": [visual.desktop_resource_key]},
                    retryable=False,
                )
            if desktop.resource_key != visual.desktop_resource_key:
                self._reject(
                    ErrorCode.RESOURCE_CONFLICT,
                    "The scheduler returned a substituted desktop resource binding.",
                    {
                        "resource_keys": [
                            visual.desktop_resource_key,
                            desktop.resource_key,
                        ]
                    },
                    retryable=False,
                )
            epochs[visual.desktop_resource_key] = desktop.current_epoch
        return tuple(
            ResourceClaim(
                resource_key=key,
                mode=LeaseMode.WRITE,
                expected_epoch=epochs[key],
                epoch_policy=EpochPolicy.EQUAL,
                mutation=True,
            )
            for key in sorted(epochs)
        )

    def _semantic_action(self, record, root, action, semantic_worker):
        if not isinstance(record, SemanticStateRecord):
            raise RuntimeError("semantic compiler received a visual state")
        if semantic_worker is None:
            self._reject_unsupported("semantic_exact_resolution", record.provider)
        if semantic_worker.provider != record.provider:
            self._reject_unsupported("semantic_provider", record.provider)
        if isinstance(action, TypeTextAction):
            self._reject_unsupported("action.type_text.semantic", record.provider)
        target = getattr(action, "target", None)
        if not isinstance(target, SemanticRefTarget):
            self._reject_invalid_target("semantic", "semantic actions require a ref")
        reference = record.references.get(target.ref)
        if reference is None or not 0 <= reference.node_index < len(record.nodes):
            self._reject_target_gone(record, target.ref)
        node = record.nodes[reference.node_index]
        if (
            reference.ref != target.ref
            or reference.root_id != record.header.root_id
            or reference.root_generation != record.header.root_generation
            or reference.resource_epoch != record.header.resource_epoch
            or reference.provider != record.provider
        ):
            self._reject_target_gone(record, target.ref)
        if node.public.enabled is not True:
            self._reject_invalid_target(
                "semantic",
                "semantic target is not known to be enabled",
            )
        if node.public.visible is not True:
            self._reject_invalid_target(
                "semantic",
                "semantic target is not known to be visible",
            )
        if isinstance(record.native_look, UnsetType):
            self._reject_native_look(0, 0, semantic_worker.generation)
        owner = record.native_look
        expected_ref_generation = reference.owner_worker_generation
        if (
            not isinstance(expected_ref_generation, UnsetType)
            and expected_ref_generation != owner.owner_worker_generation
        ):
            self._reject_native_look(
                owner.owner_slot_id,
                int(expected_ref_generation),
                owner.owner_worker_generation,
            )
        if (
            owner.root_id != record.header.root_id
            or owner.root_generation != record.header.root_generation
            or owner.resource_epoch != record.header.resource_epoch
            or owner.provider_generation != record.provider_generation
        ):
            self._reject_target_gone(record, target.ref)
        if (
            owner.owner_slot_id != semantic_worker.slot_id
            or owner.owner_worker_generation != semantic_worker.generation
        ):
            self._reject_native_look(
                owner.owner_slot_id,
                owner.owner_worker_generation,
                semantic_worker.generation,
            )
        if isinstance(node.native_element_token, UnsetType):
            self._reject_target_gone(record, target.ref)
        identity_matches = sum(
            candidate.provider_node_identity == node.provider_node_identity
            for candidate in record.nodes
        )
        if identity_matches != 1:
            self._reject(
                ErrorCode.TARGET_AMBIGUOUS,
                "The retained semantic provider identity is ambiguous.",
                {
                    "candidate_count": identity_matches,
                    "reason": "duplicate provider_node_identity in retained state",
                },
            )
        advertised = tuple(node.public.actions)
        try:
            required = semantic_action_name(action, advertised)
        except (SemanticActionUnsupported, SemanticCapabilityError):
            self._reject_unsupported(
                f"semantic.{action.action}",
                record.provider,
            )
        grounded = GroundedSemanticTarget(
            kind="semantic",
            state_id=record.header.state_id,
            ref=target.ref,
            root_id=root.descriptor.root_id,
            provider=record.provider,
            provider_node_identity=node.provider_node_identity,
            native_element_token=node.native_element_token,
            look_owner=owner,
            advertised_actions=list(advertised),
        )
        checks = [
            _passed(PreconditionKind.CAPABILITY, PreconditionPhase.RECONCILE),
            _pending(
                PreconditionKind.CAPABILITY,
                PreconditionPhase.PROVIDER,
                ErrorCode.UNSUPPORTED_CAPABILITY,
            ),
        ]
        return grounded, action, f"semantic_{required.value}", checks

    def _visual_action(self, record, root, action, visual):
        if not isinstance(record, VisualStateRecord):
            raise RuntimeError("visual compiler received a semantic state")
        if visual is None:
            self._reject_unsupported("computer.act.visual", root.descriptor.provider)
        if visual.provider != root.descriptor.provider:
            self._reject_unsupported("visual_provider", root.descriptor.provider)
        if not isinstance(action, _POINTER_ACTIONS + _KEYBOARD_ACTIONS):
            self._reject_invalid_target("visual", "action is not supported by the visual lane")
        if isinstance(action, _KEYBOARD_ACTIONS):
            return self._visual_keyboard(record, root, action, visual)
        return self._visual_pointer(record, root, action, visual)

    def _visual_pointer(self, record, root, action, visual):
        if isinstance(action, MouseUpAction):
            self._require_visual_dispatch_capability(
                AdapterMethod.DISPATCH_VISUAL_POINTER,
                "pointer_backend",
                visual,
            )
            return (
                GroundedRootTarget(
                    kind="root",
                    state_id=record.header.state_id,
                    root_id=root.descriptor.root_id,
                ),
                action,
                visual.capabilities.pointer_backend,
                [
                    _passed(
                        PreconditionKind.CAPABILITY,
                        PreconditionPhase.RECONCILE,
                    )
                ],
            )

        pointer_checks = _pointer_checks(root.descriptor.kind)
        self._require_visual_capabilities(
            AdapterMethod.DISPATCH_VISUAL_POINTER,
            "pointer_backend",
            pointer_checks,
            visual,
        )
        geometry_checked = self._validate_recorded_geometry(record, root, visual)
        checks = [
            _passed(PreconditionKind.CAPABILITY, PreconditionPhase.RECONCILE)
        ]
        if isinstance(action, DragAction):
            start = self._resolve_visual_target(record, root, action.from_, visual)
            end = self._resolve_visual_target(record, root, action.to, visual)
            normalized = action.model_copy(
                update={
                    "from_": _desktop_target(start.desktop),
                    "to": _desktop_target(end.desktop),
                }
            )
            grounded = GroundedDragTarget(
                kind="drag",
                state_id=record.header.state_id,
                root_id=root.descriptor.root_id,
                start=self._grounded_visual(record, root, action.from_, start),
                end=self._grounded_visual(record, root, action.to, end),
            )
        else:
            target = getattr(action, "target", None)
            if not _is_visual_pointer_target(target):
                self._reject_invalid_target("visual", "pointer action requires a visual target")
            resolved = self._resolve_visual_target(record, root, target, visual)
            normalized = action.model_copy(
                update={"target": _desktop_target(resolved.desktop)}
            )
            grounded = self._grounded_visual(record, root, target, resolved)
        if geometry_checked:
            checks.append(
                _passed(PreconditionKind.GEOMETRY, PreconditionPhase.RECONCILE)
            )
        checks.append(
            _passed(PreconditionKind.INSIDE_ROOT, PreconditionPhase.RECONCILE)
        )
        checks.extend(_pointer_pending_checks(pointer_checks))
        return (
            grounded,
            normalized,
            visual.capabilities.pointer_backend,
            checks,
        )

    def _visual_keyboard(self, record, root, action, visual):
        self._require_visual_capabilities(
            AdapterMethod.DISPATCH_VISUAL_KEYBOARD,
            "keyboard_backend",
            _FOCUS_CHECKS,
            visual,
        )
        if not isinstance(action.target, FocusedTarget):
            self._reject_invalid_target("focused", "keyboard action requires focused=true")
        normalized = self._normalize_keys(action, visual)
        grounded = GroundedFocusTarget(
            focused_window=record.focused_window,
            kind="focus",
            state_id=record.header.state_id,
            root_id=root.descriptor.root_id,
            expected_active_root_id=root.descriptor.root_id,
        )
        checks = [
            _passed(PreconditionKind.CAPABILITY, PreconditionPhase.RECONCILE),
            _pending(
                PreconditionKind.ROOT_EXISTS,
                PreconditionPhase.UNDER_INPUT_LOCK,
                ErrorCode.VISUAL_FOCUS_PRECONDITION_FAILED,
            ),
            _pending(
                PreconditionKind.FOCUS_OWNER,
                PreconditionPhase.UNDER_INPUT_LOCK,
                ErrorCode.VISUAL_FOCUS_PRECONDITION_FAILED,
            ),
        ]
        return (
            grounded,
            normalized,
            visual.capabilities.keyboard_backend,
            checks,
        )

    def _resolve_visual_target(self, record, root, target, visual):
        if isinstance(target, ZoomPointTarget):
            self._reject_unsupported("visual.zoom_point", root.descriptor.provider)
        display_bounds = None
        point = target.point if isinstance(target, VisualPointTarget) else target.region
        if point.space == CoordinateSpace.DISPLAY_PX:
            if root.descriptor.kind != RootKind.DISPLAY:
                self._reject_invalid_target(
                    "display_px",
                    "display coordinates require a display root",
                )
            display_bounds = record.geometry.capture_bounds_desktop_px
        try:
            geometry = record.geometry.model_copy(
                update={
                    "rounding_rule": visual.capabilities.rounding_rule,
                }
            )
            resolved = resolve_visual_point(
                target,
                geometry,
                display_bounds_desktop_px=display_bounds,
            )
        except VisualTransformError as exc:
            self._reject_invalid_target("visual", str(exc))
        if not point_inside_rect(
            Point(x=float(resolved.desktop.x), y=float(resolved.desktop.y)),
            record.geometry.capture_bounds_desktop_px,
        ):
            self._reject_invalid_target(
                "visual",
                "resolved point is outside the captured root",
            )
        return resolved

    def _grounded_visual(self, record, root, source, resolved):
        captured = record.root_bounds if not isinstance(record.root_bounds, UnsetType) else record.geometry.capture_bounds_desktop_px
        values: dict[str, object] = {
            "kind": "visual",
            "state_id": record.header.state_id,
            "source_target": source,
            "capture_point": resolved.capture,
            "desktop_point": resolved.desktop,
            "root_id": root.descriptor.root_id,
            "captured_root_bounds": Rect(
                x=float(captured.x),
                y=float(captured.y),
                width=float(captured.width),
                height=float(captured.height),
            ),
        }
        if root.descriptor.kind == RootKind.WINDOW:
            values["expected_hit_root_id"] = root.descriptor.root_id
        if resolved.model is not None:
            values["model_point"] = resolved.model
        return GroundedVisualTarget(**values)

    def _validate_recorded_geometry(self, record, root, visual):
        bounds = root.descriptor.bounds
        if isinstance(bounds, UnsetType):
            return False
        captured = record.root_bounds if not isinstance(record.root_bounds, UnsetType) else record.geometry.capture_bounds_desktop_px
        tolerance = visual.geometry_tolerance_px
        if all(
            abs(current - saved) <= tolerance
            for current, saved in (
                (bounds.x, captured.x),
                (bounds.y, captured.y),
                (bounds.width, captured.width),
                (bounds.height, captured.height),
            )
        ):
            return True
        self._reject(
            ErrorCode.VISUAL_GEOMETRY_CHANGED,
            "The registry root bounds differ from the captured geometry.",
            {
                "captured_bounds": IntRect(
                    x=round(captured.x), y=round(captured.y),
                    width=max(1, round(captured.width)), height=max(1, round(captured.height)),
                ),
                "current_bounds": IntRect(
                    x=round(bounds.x),
                    y=round(bounds.y),
                    width=max(1, round(bounds.width)),
                    height=max(1, round(bounds.height)),
                ),
            },
        )

    def _require_visual_dispatch_capability(self, method, backend_name, visual):
        capabilities = visual.capabilities
        if method not in capabilities.methods or isinstance(
            getattr(capabilities, backend_name), UnsetType
        ):
            self._reject_unsupported(method.value, visual.provider)

    def _require_visual_capabilities(
        self,
        method,
        backend_name,
        required_checks,
        visual,
    ):
        self._require_visual_dispatch_capability(method, backend_name, visual)
        capabilities = visual.capabilities
        available = set(capabilities.visual_preflight_checks)
        if AdapterMethod.PREFLIGHT_VISUAL not in capabilities.methods:
            self._reject_unsupported("preflight_visual", visual.provider)
        for check in required_checks:
            if check not in available:
                self._reject_unsupported(
                    f"preflight_visual:{check.value}",
                    visual.provider,
                )

    def _normalize_keys(self, action, visual):
        if isinstance(action, TypeTextAction):
            return action
        if isinstance(action, HotkeyAction):
            keys = [self._normalized_key(item, visual) for item in action.keys]
            if len(set(keys)) != len(keys):
                self._reject_invalid_target(
                    "key",
                    "hotkey contains duplicate keys after normalization",
                )
            return action.model_copy(update={"keys": keys})
        return action.model_copy(
            update={"key": self._normalized_key(action.key, visual)}
        )

    def _normalized_key(self, key, visual):
        normalized = visual.normalize_key(key)
        if normalized is None:
            self._reject_invalid_target("key", "key is not in the enabled platform vocabulary")
        return normalized

    def _validate_mouse_dependency(self, action, held_buttons):
        if isinstance(action, MouseDownAction):
            if action.button in held_buttons:
                self._reject_invalid_request("mouse button is already held in this batch")
            held_buttons.add(action.button)
        elif isinstance(action, MouseUpAction):
            if action.button not in held_buttons:
                self._reject_invalid_request("mouse_up has no matching mouse_down")
            held_buttons.remove(action.button)
        elif isinstance(action, (ClickAction, DragAction)):
            if action.button in held_buttons:
                self._reject_invalid_request(
                    "composite pointer action cannot use an already-held mouse button"
                )

    def _validate_minimum_duration(self, context, request):
        now_ns = self._clock.monotonic_ns()
        minimum_ms = sum(_minimum_duration_ms(action) for action in request.actions)
        remaining_ns = context.absolute_deadline_monotonic_ns - now_ns
        if minimum_ms * 1_000_000 >= remaining_ns:
            self._reject_deadline(context, request, now_ns)

    @staticmethod
    def _epoch_preconditions(claims):
        return [
            PreconditionCheck(
                kind=PreconditionKind.EPOCH,
                phase=PreconditionPhase.RECONCILE,
                required=True,
                status=PreconditionStatus.PASSED,
                safe_details={"resource_key": claim.resource_key},
            )
            for claim in claims
        ]

    @staticmethod
    def _aggregate_claims(actions):
        aggregate: dict[str, ResourceClaim] = {}
        for action in actions:
            for claim in action.resource_claims:
                previous = aggregate.get(claim.resource_key)
                if previous is not None and previous != claim:
                    raise RuntimeError("action plans contain conflicting resource claims")
                aggregate[claim.resource_key] = claim
        return [aggregate[key] for key in sorted(aggregate)]

    def _reject_deadline(self, context, request, now_ns):
        elapsed = max(0, (now_ns - context.admitted_at_monotonic_ns) // 1_000_000)
        self._reject(
            ErrorCode.DEADLINE_EXCEEDED,
            "The transaction cannot complete within its deadline.",
            {
                "elapsed_ms": min(120_000, elapsed),
                "deadline_ms": request.deadline_ms,
            },
            retryable=False,
        )

    def _reject_state_stale(self, header, resource_key, current_epoch):
        self._reject(
            ErrorCode.STATE_STALE,
            "The state resource epoch is stale.",
            {
                "resource_key": resource_key,
                "state_epoch": header.resource_epoch,
                "current_epoch": current_epoch,
            },
        )

    def _reject_target_gone(self, record, ref):
        self._reject(
            ErrorCode.TARGET_GONE,
            "The exact state-scoped semantic target is unavailable.",
            {"root_id": record.header.root_id, "ref": ref},
        )

    def _reject_native_look(self, slot, expected, current):
        self._reject(
            ErrorCode.NATIVE_LOOK_STALE,
            "The semantic native look owner is stale.",
            {
                "owner_slot_id": slot,
                "expected_generation": expected,
                "current_generation": current,
            },
        )

    def _reject_invalid_request(self, reason):
        self._reject(
            ErrorCode.INVALID_REQUEST,
            "The action transaction is internally inconsistent.",
            {"reason": reason},
        )

    def _reject_invalid_target(self, kind, reason):
        self._reject(
            ErrorCode.INVALID_TARGET,
            "The action target cannot be grounded safely.",
            {"target_kind": kind, "reason": reason},
        )

    def _reject_unsupported(self, capability, provider):
        self._reject(
            ErrorCode.UNSUPPORTED_CAPABILITY,
            "A required Phase 1 capability is unavailable.",
            {"capability": capability[:128], "provider": provider[:64]},
        )

    @staticmethod
    def _reject(code, message, details, retryable=None):
        raise _AdmissionRejected(
            build_error(
                code=code,
                message=message,
                details=details,
                retryable=retryable,
            )
        )


def _same_optional(left, right):
    if isinstance(left, UnsetType) or isinstance(right, UnsetType):
        return isinstance(left, UnsetType) and isinstance(right, UnsetType)
    return left == right


def _key_token(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("key vocabulary entries must be non-empty strings")
    return value.strip().lower()


def _desktop_target(point: IntPoint) -> VisualPointTarget:
    return VisualPointTarget(
        point=CoordinatePoint(
            space=CoordinateSpace.DESKTOP_PX,
            x=float(point.x),
            y=float(point.y),
        )
    )


def _is_visual_pointer_target(target: object) -> bool:
    return isinstance(target, (VisualPointTarget, ZoomPointTarget)) or hasattr(
        target, "region"
    )


def _visual_targets(action: Action) -> tuple[object, ...]:
    if isinstance(action, DragAction):
        return action.from_, action.to
    target = getattr(action, "target", None)
    return () if target is None else (target,)


def _minimum_duration_ms(action: Action) -> int:
    if isinstance(action, (MovePointerAction, DragAction, HoldKeyAction)):
        return action.duration_ms
    if isinstance(action, ClickAction):
        return max(0, action.count - 1) * action.interval_ms
    if isinstance(action, KeyPressAction):
        return max(0, action.presses - 1) * action.interval_ms
    if isinstance(action, TypeTextAction):
        return max(0, len(action.text) - 1) * action.interval_ms
    return 0


def _passed(kind, phase):
    return PreconditionCheck(
        kind=kind,
        phase=phase,
        required=True,
        status=PreconditionStatus.PASSED,
    )


def _pending(kind, phase, failure_code):
    return PreconditionCheck(
        kind=kind,
        phase=phase,
        required=True,
        status=PreconditionStatus.PENDING,
        failure_code=failure_code.value,
    )


def _pointer_checks(root_kind: RootKind) -> tuple[VisualPreflightCheck, ...]:
    if root_kind == RootKind.WINDOW:
        return _WINDOW_POINTER_CHECKS
    return _COMMON_POINTER_CHECKS


def _pointer_pending_checks(
    required_checks: tuple[VisualPreflightCheck, ...],
) -> list[PreconditionCheck]:
    mapping = {
        VisualPreflightCheck.ROOT_EXISTS: PreconditionKind.ROOT_EXISTS,
        VisualPreflightCheck.ROOT_VISIBLE: PreconditionKind.ROOT_VISIBLE,
        VisualPreflightCheck.ROOT_NOT_MINIMIZED: PreconditionKind.ROOT_NOT_MINIMIZED,
        VisualPreflightCheck.CURRENT_BOUNDS: PreconditionKind.GEOMETRY,
        VisualPreflightCheck.INSIDE_ROOT: PreconditionKind.INSIDE_ROOT,
        VisualPreflightCheck.HIT_TEST: PreconditionKind.HIT_TEST,
        VisualPreflightCheck.NOT_OCCLUDED: PreconditionKind.NOT_OCCLUDED,
    }
    failure_codes = {
        VisualPreflightCheck.ROOT_EXISTS: ErrorCode.VISUAL_TARGET_STALE,
        VisualPreflightCheck.ROOT_VISIBLE: ErrorCode.VISUAL_TARGET_STALE,
        VisualPreflightCheck.ROOT_NOT_MINIMIZED: ErrorCode.VISUAL_TARGET_STALE,
        VisualPreflightCheck.CURRENT_BOUNDS: ErrorCode.VISUAL_GEOMETRY_CHANGED,
        VisualPreflightCheck.INSIDE_ROOT: ErrorCode.VISUAL_TARGET_STALE,
        VisualPreflightCheck.HIT_TEST: ErrorCode.VISUAL_TARGET_STALE,
        VisualPreflightCheck.NOT_OCCLUDED: ErrorCode.VISUAL_TARGET_OCCLUDED,
    }
    return [
        _pending(
            mapping[check],
            PreconditionPhase.UNDER_INPUT_LOCK,
            failure_codes[check],
        )
        for check in required_checks
    ]


__all__ = [
    "SemanticWorkerSnapshot",
    "SemanticWorkerSnapshotSource",
    "StrictReconciler",
    "VisualPlanningSnapshot",
    "VisualPlanningSnapshotSource",
]
