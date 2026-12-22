"""Authoritative Phase 1 action transaction coordinator."""

# Modified by Omni Wellness, December 2026: a caller can do without the successor.

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum

from computer_controller.contracts.actions import (
    ActionTransactionRequest,
    BrowserJavascriptAction,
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
)
from computer_controller.contracts.adapters import (
    AdapterContext,
    AdapterMethod,
    AdapterPlatform,
    VisualPreflightCheck,
)
from computer_controller.contracts.base import CONTRACT_VERSION, UNSET, UnsetType
from computer_controller.contracts.envelopes import WarningObject
from computer_controller.contracts.errors import ErrorCode, ErrorObject, build_error
from computer_controller.contracts.execution import (
    ActionExecutionPlan,
    CoordinatorCompleted,
    CoordinatorExecutionResult,
    CoordinatorRejected,
    GroundedDragTarget,
    GroundedFocusTarget,
    GroundedRootTarget,
    GroundedSemanticTarget,
    GroundedVisualTarget,
    PreconditionKind,
    PreconditionPhase,
    PreconditionStatus,
    ReconcileAccepted,
    RequestContext,
    TransactionExecutionPlan,
    admission_integrity_hash,
)
from computer_controller.contracts.outcomes import (
    ActionResult,
    ActionTransactionData,
    CleanupResult,
    CleanupStatus,
    DispatchStatus,
    ExecutionFacts,
    ResourceEpochTransition,
    ScrollUnit,
    SuccessorSummary,
    VerificationResult,
    VerificationStatus,
    VerificationTrigger,
)
from computer_controller.contracts.protocols import (
    Cancellation,
    Clock,
    Reconciler,
    ResourceScheduler,
    SemanticStateStore,
    VisualAdapter,
    VisualStateStore,
)
from computer_controller.contracts.scalars import AuthContext, Lane, LeaseMode, Point
from computer_controller.contracts.scheduler import (
    EpochAdvanceRequest,
    EpochDispatchState,
    LeaseGrant,
    LeaseRelease,
    LeaseRequest,
    PhysicalInputAcquire,
    PhysicalInputRelease,
)
from computer_controller.contracts.stores import (
    StateMissingReason,
    StateRetentionHold,
    StateRetentionRelease,
)
from computer_controller.core.identities import OpaqueIdAuthority
from computer_controller.core.resource_lifecycle import root_resource_key
from computer_controller.core.resource_keys import resource_class
from computer_controller.core.scheduler import (
    SchedulerCancelled,
    SchedulerError,
    SchedulerLeaseError,
    SchedulerRejected,
)
from computer_controller.core.states import (
    StateRetentionUnavailable,
    StateStoreCapacityError,
)
from computer_controller.core.visual_transforms import ResolvedVisualPoint, anchor_point
from computer_controller.services.semantic import (
    SemanticDispatchFailure,
    SemanticDispatchLease,
    SemanticObservationService,
    SemanticReferenceError,
    SemanticStateUnavailable,
)
from computer_controller.services.successors import BasicSuccessorService
from computer_controller.services.visual_commands import (
    build_keyboard_request,
    build_pointer_request,
    dispatch_cleanup_result,
    keyboard_execution_facts,
    pointer_execution_facts,
)
from computer_controller.services.visual_preflight import (
    VisualPreflightAccepted,
    VisualPreflightRejected,
    VisualPreflightService,
)


logger = logging.getLogger(__name__)

_TRACEBACK_FRAMES_MAX = 32
_TRACEBACK_CHARS_MAX = 4_096


@dataclass(frozen=True)
class VisualExecutionBinding:
    provider: str
    platform: AdapterPlatform
    adapter: VisualAdapter
    preflight: VisualPreflightService


VisualBindingSource = (
    VisualExecutionBinding
    | Callable[[object], VisualExecutionBinding | None]
    | None
)


class CoordinatorStage(str, Enum):
    RETENTION_ACQUIRE = "retention_acquire"
    LEASE_ACQUIRE = "lease_acquire"
    INPUT_ACQUIRE = "input_acquire"
    ACTION_BEGIN = "action_begin"
    PREFLIGHT = "preflight"
    NATIVE_DISPATCH = "native_dispatch"
    NATIVE_RETURN = "native_return"
    EPOCH_ADVANCE = "epoch_advance"
    SUCCESSOR_CAPTURE = "successor_capture"
    INPUT_RELEASE = "input_release"
    LEASE_RELEASE = "lease_release"
    RETENTION_RELEASE = "retention_release"


@dataclass(frozen=True)
class CoordinatorStageEvent:
    stage: CoordinatorStage
    occurred_at_monotonic_ns: int
    action_index: int | None = None


CoordinatorStageHook = Callable[[CoordinatorStageEvent], None]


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


def _log_unexpected(
    plan: TransactionExecutionPlan,
    exc: BaseException,
    *,
    stage: CoordinatorStage | str,
    action_index: int | None = None,
) -> None:
    stage_name = stage.value if isinstance(stage, CoordinatorStage) else stage
    logger.error(
        "Unexpected action coordinator failure request_id=%s "
        "transaction_id=%s stage=%s action_index=%s category=%s "
        "redacted_traceback=%s",
        plan.context.request_id,
        plan.transaction_id,
        stage_name[:64],
        action_index if action_index is not None else "none",
        type(exc).__name__[:64],
        _redacted_traceback(exc),
    )


@dataclass(frozen=True)
class _ActionExecution:
    facts: ExecutionFacts
    cleanup: CleanupResult
    transitions: tuple[ResourceEpochTransition, ...]
    error: ErrorObject | None = None


def build_request_context(
    request: ActionTransactionRequest,
    *,
    auth: AuthContext,
    request_id: str,
    route: str,
    trace_id: str,
    cancellation: Cancellation,
    clock: Clock,
) -> RequestContext:
    """Capture the single wall/monotonic admission boundary and deadline."""

    admitted_at_wall = clock.wall_timestamp()
    admitted_at_monotonic_ns = max(1, clock.monotonic_ns())
    return RequestContext(
        contract_version=CONTRACT_VERSION,
        request_id=request_id,
        route=route,
        admitted_at_wall=admitted_at_wall,
        admitted_at_monotonic_ns=admitted_at_monotonic_ns,
        absolute_deadline_monotonic_ns=(
            admitted_at_monotonic_ns + request.deadline_ms * 1_000_000
        ),
        auth=auth,
        run_id=request.run_id,
        idempotency_key=request.idempotency_key,
        trace_id=trace_id,
        cancellation_id=cancellation.cancellation_id,
    )


class ActionCoordinator:
    """Own one accepted plan until all native resources have been released."""

    def __init__(
        self,
        *,
        reconciler: Reconciler,
        scheduler: ResourceScheduler,
        semantic_state_store: SemanticStateStore,
        visual_state_store: VisualStateStore,
        identities: OpaqueIdAuthority,
        clock: Clock,
        successors: BasicSuccessorService,
        semantic_service: SemanticObservationService | None = None,
        visual: VisualBindingSource = None,
        stage_observer: CoordinatorStageHook | None = None,
        fault_control: CoordinatorStageHook | None = None,
    ) -> None:
        self._reconciler = reconciler
        self._scheduler = scheduler
        self._semantic_states = semantic_state_store
        self._visual_states = visual_state_store
        self._identities = identities
        self._clock = clock
        self._successors = successors
        self._semantic = semantic_service
        self._visual_source = visual
        self._stage_observer = stage_observer
        self._fault_control = fault_control

    def submit(
        self,
        request: ActionTransactionRequest,
        *,
        auth: AuthContext,
        request_id: str,
        trace_id: str,
        cancellation: Cancellation,
        route: str = "/actions",
    ) -> CoordinatorExecutionResult:
        context = build_request_context(
            request,
            auth=auth,
            request_id=request_id,
            route=route,
            trace_id=trace_id,
            cancellation=cancellation,
            clock=self._clock,
        )
        reconciliation = self._reconciler.reconcile(context, request)
        if not isinstance(reconciliation, ReconcileAccepted):
            return CoordinatorRejected(
                completed=False,
                error=reconciliation.error,
                cleanup=_not_needed_cleanup(),
                warnings=[],
            )
        return self.execute(reconciliation.plan, cancellation)

    def execute(
        self,
        plan: TransactionExecutionPlan,
        cancellation: Cancellation,
    ) -> CoordinatorExecutionResult:
        try:
            _validate_accepted_plan(plan)
        except (TypeError, ValueError):
            return CoordinatorRejected(
                completed=False,
                error=build_error(
                    code=ErrorCode.INVALID_REQUEST,
                    message="The accepted execution plan failed its integrity checks.",
                    details={"reason": "accepted_plan_integrity_mismatch"},
                    retryable=False,
                ),
                cleanup=_not_needed_cleanup(),
                warnings=[],
            )
        if plan.context.cancellation_id != cancellation.cancellation_id:
            return CoordinatorRejected(
                completed=False,
                error=build_error(
                    code=ErrorCode.INVALID_REQUEST,
                    message="The execution cancellation identity does not match admission.",
                    details={"reason": "cancellation_id mismatch"},
                ),
                cleanup=_not_needed_cleanup(),
                warnings=[],
            )

        store = (
            self._semantic_states
            if plan.base_state.header.lane == Lane.SEMANTIC
            else self._visual_states
        )
        hold_id = f"{plan.transaction_id}:base"
        lease: LeaseGrant | None = None
        token_id: str | None = None
        hold_acquired = False
        results: list[ActionResult] = []
        warnings: list[WarningObject] = []
        initial_epochs: dict[str, int] = {}
        current_epochs: dict[str, int] = {}
        final_successor: SuccessorSummary | None = None
        visual_binding: VisualExecutionBinding | None = None
        visual_platform: AdapterPlatform | None = None
        stop_reason: str | None = None
        pre_dispatch_error: ErrorObject | None = None
        final_cleanup = _not_needed_cleanup()
        current_stage: CoordinatorStage | str = CoordinatorStage.RETENTION_ACQUIRE

        try:
            current_stage = CoordinatorStage.RETENTION_ACQUIRE
            self._stage(CoordinatorStage.RETENTION_ACQUIRE)
            store.hold_retention(
                StateRetentionHold(
                    hold_id=hold_id,
                    state_id=plan.base_state.header.state_id,
                    cancellation_id=cancellation.cancellation_id,
                )
            )
            hold_acquired = True
            cancellation.checkpoint(plan.context.absolute_deadline_monotonic_ns)
            current_stage = CoordinatorStage.LEASE_ACQUIRE
            self._stage(CoordinatorStage.LEASE_ACQUIRE)
            lease = self._scheduler.acquire(
                LeaseRequest(
                    contract_version=CONTRACT_VERSION,
                    request_id=plan.context.request_id,
                    transaction_id=plan.transaction_id,
                    principal_hash=plan.context.auth.principal_hash,
                    run_id=plan.context.run_id,
                    claims=list(plan.aggregate_resource_claims),
                    absolute_deadline_monotonic_ns=(
                        plan.context.absolute_deadline_monotonic_ns
                    ),
                    cancellation_id=cancellation.cancellation_id,
                ),
                cancellation,
            )
            _validate_lease_grant(plan, lease)
            initial_epochs = {item.resource_key: item.epoch for item in lease.epochs}
            current_epochs = dict(initial_epochs)

            if any(action.physical_input_required for action in plan.actions):
                desktop_key = _desktop_resource_key(plan)
                current_stage = CoordinatorStage.INPUT_ACQUIRE
                self._stage(CoordinatorStage.INPUT_ACQUIRE)
                token = self._scheduler.acquire_physical_token(
                    PhysicalInputAcquire(
                        contract_version=CONTRACT_VERSION,
                        lease_id=lease.lease_id,
                        desktop_resource_key=desktop_key,
                        owner_id=self._identities.new_owner_id(
                            plan.context.auth.principal_hash
                        ),
                        absolute_deadline_monotonic_ns=(
                            plan.context.absolute_deadline_monotonic_ns
                        ),
                    ),
                    cancellation,
                )
                token_id = token.token_id
                if token.desktop_resource_key != desktop_key:
                    raise RuntimeError(
                        "physical-input token differs from the admitted desktop"
                    )
                visual_binding = self._resolve_visual(plan)
                if visual_binding is not None:
                    visual_platform = visual_binding.platform

            for action_plan in plan.actions:
                current_stage = CoordinatorStage.ACTION_BEGIN
                self._stage(
                    CoordinatorStage.ACTION_BEGIN,
                    action_plan.action_index,
                )
                if _cancelled_or_expired(plan, cancellation, self._clock):
                    if not results:
                        pre_dispatch_error = _pre_dispatch_stop_error(
                            plan,
                            cancellation,
                            self._clock,
                        )
                    else:
                        stop_reason = _stop_category(
                            plan,
                            cancellation,
                            self._clock,
                        )
                    break
                execution = self._execute_action(
                    plan,
                    action_plan,
                    lease=lease,
                    physical_input_token_id=token_id,
                    visual_binding=visual_binding,
                    current_epochs=current_epochs,
                    cancellation=cancellation,
                )
                for transition in execution.transitions:
                    current_epochs[transition.resource_key] = transition.after
                action_result = ActionResult(
                    index=action_plan.action_index,
                    action=action_plan.normalized_action.action,
                    admitted=True,
                    grounded=True,
                    dispatched=(
                        execution.facts.status == DispatchStatus.DISPATCHED
                    ),
                    execution=execution.facts,
                    verification=_not_requested_verification(),
                    cleanup=execution.cleanup,
                    resource_epochs=list(execution.transitions),
                    error=execution.error if execution.error is not None else UNSET,
                )
                results.append(action_result)
                final_cleanup = _combine_cleanup(
                    final_cleanup,
                    execution.cleanup,
                )
                if execution.cleanup.status not in {
                    CleanupStatus.NOT_NEEDED,
                    CleanupStatus.COMPLETED,
                }:
                    warnings.append(_cleanup_warning(execution.cleanup.status))
                if not _boundary_can_continue(execution):
                    stop_reason = execution.facts.status.value
                    break
                if _cancelled_or_expired(plan, cancellation, self._clock):
                    stop_reason = _stop_category(
                        plan,
                        cancellation,
                        self._clock,
                    )
                    break

            possible_mutation = any(
                transition.mutation_dispatched
                for result in results
                for transition in result.resource_epochs
            )
            if (
                pre_dispatch_error is None
                and results
                and possible_mutation
                and lease is not None
            ):
                root_epoch = current_epochs[plan.base_state.header.resource_key]
                try:
                    current_stage = CoordinatorStage.SUCCESSOR_CAPTURE
                    self._stage(CoordinatorStage.SUCCESSOR_CAPTURE)
                    successor = self._successors.capture(
                        plan,
                        lease_id=lease.lease_id,
                        root_resource_epoch=root_epoch,
                        action_index=results[-1].index,
                        cancellation=cancellation,
                        visual_platform=visual_platform,
                        physical_input_token_id=token_id,
                        base_retention_hold_id=hold_id,
                    )
                except BaseException as exc:
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        raise
                    _log_unexpected(
                        plan,
                        exc,
                        stage=CoordinatorStage.SUCCESSOR_CAPTURE,
                        action_index=results[-1].index,
                    )
                    warnings.append(_successor_warning(type(exc).__name__))
                else:
                    final_successor = successor.summary
                    warnings.extend(successor.warnings)
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if _is_unexpected_pre_dispatch_error(
                exc,
                plan=plan,
                clock=self._clock,
                cancellation=cancellation,
            ):
                _log_unexpected(
                    plan,
                    exc,
                    stage=current_stage,
                    action_index=(results[-1].index if results else None),
                )
            if not results:
                pre_dispatch_error = _map_pre_dispatch_error(
                    exc,
                    plan=plan,
                    clock=self._clock,
                    cancellation=cancellation,
                )
            else:
                stop_reason = type(exc).__name__[:128]
                warnings.append(
                    WarningObject(
                        code="coordinator_boundary_failure",
                        message=(
                            "Execution stopped after a completed action boundary."
                        ),
                        details={"category": type(exc).__name__[:64]},
                    )
                )
        finally:
            if token_id is not None:
                stage_failure = self._cleanup_stage(
                    CoordinatorStage.INPUT_RELEASE
                )
                release_error: BaseException | None = None
                for _ in range(2):
                    try:
                        released = self._scheduler.release_physical_token(
                            PhysicalInputRelease(
                                token_id=token_id,
                                cleanup=final_cleanup,
                            )
                        )
                    except BaseException as exc:
                        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                            raise
                        _log_unexpected(
                            plan,
                            exc,
                            stage=CoordinatorStage.INPUT_RELEASE,
                        )
                        release_error = exc
                    else:
                        authoritative = (
                            released
                            if isinstance(released, CleanupResult)
                            else final_cleanup
                        )
                        final_cleanup = _combine_cleanup(
                            final_cleanup,
                            authoritative,
                        )
                        break
                if release_error is not None:
                    final_cleanup = _combine_cleanup(
                        final_cleanup,
                        _failed_cleanup(type(release_error).__name__),
                    )
                if stage_failure is not None:
                    final_cleanup = _combine_cleanup(
                        final_cleanup,
                        _failed_cleanup(type(stage_failure).__name__),
                    )
            if lease is not None:
                stage_failure = self._cleanup_stage(
                    CoordinatorStage.LEASE_RELEASE
                )
                release_error = None
                for _ in range(2):
                    try:
                        self._scheduler.release(
                            LeaseRelease(
                                contract_version=CONTRACT_VERSION,
                                lease_id=lease.lease_id,
                                cleanup_status=final_cleanup.status,
                                released_at_monotonic_ns=max(
                                    1,
                                    self._clock.monotonic_ns(),
                                ),
                            )
                        )
                    except BaseException as exc:
                        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                            raise
                        _log_unexpected(
                            plan,
                            exc,
                            stage=CoordinatorStage.LEASE_RELEASE,
                        )
                        release_error = exc
                    else:
                        break
                if release_error is not None:
                    final_cleanup = _combine_cleanup(
                        final_cleanup,
                        _failed_cleanup(type(release_error).__name__),
                    )
                if stage_failure is not None:
                    final_cleanup = _combine_cleanup(
                        final_cleanup,
                        _failed_cleanup(type(stage_failure).__name__),
                    )
            if hold_acquired:
                stage_failure = self._cleanup_stage(
                    CoordinatorStage.RETENTION_RELEASE
                )
                release_error = None
                for _ in range(2):
                    try:
                        store.release_retention(
                            StateRetentionRelease(hold_id=hold_id)
                        )
                    except BaseException as exc:
                        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                            raise
                        _log_unexpected(
                            plan,
                            exc,
                            stage=CoordinatorStage.RETENTION_RELEASE,
                        )
                        release_error = exc
                    else:
                        break
                if release_error is not None:
                    final_cleanup = _combine_cleanup(
                        final_cleanup,
                        _failed_cleanup(type(release_error).__name__),
                    )
                    warnings.append(
                        WarningObject(
                            code="state_retention_release_failed",
                            message="The transaction state hold could not be released cleanly.",
                            details={
                                "category": type(release_error).__name__[:64]
                            },
                        )
                    )
                if stage_failure is not None:
                    final_cleanup = _combine_cleanup(
                        final_cleanup,
                        _failed_cleanup(type(stage_failure).__name__),
                    )
                    warnings.append(
                        WarningObject(
                            code="state_retention_release_failed",
                            message=(
                                "The transaction state hold could not be "
                                "released cleanly."
                            ),
                            details={
                                "category": type(stage_failure).__name__[:64]
                            },
                        )
                    )

        if pre_dispatch_error is not None:
            if final_cleanup.status not in {
                CleanupStatus.NOT_NEEDED,
                CleanupStatus.COMPLETED,
            }:
                warnings.append(_cleanup_warning(final_cleanup.status))
            return CoordinatorRejected(
                completed=False,
                error=pre_dispatch_error,
                cleanup=final_cleanup,
                warnings=_bounded_warnings(warnings),
            )
        if not results:
            return CoordinatorRejected(
                completed=False,
                error=_internal_error(plan, "missing_action_boundary"),
                cleanup=final_cleanup,
                warnings=_bounded_warnings(warnings),
            )

        last = results[-1]
        update: dict[str, object] = {
            "cleanup": _combine_cleanup(last.cleanup, final_cleanup),
        }
        if (
            final_successor is not None
            and len(results) == len(plan.actions)
            and any(
                transition.mutation_dispatched
                for transition in last.resource_epochs
            )
        ):
            update.update(
                {
                    "successor_state_id": final_successor.state_id,
                    "successor": final_successor,
                }
            )
        results[-1] = last.model_copy(update=update)
        if results[-1].cleanup.status not in {
            CleanupStatus.NOT_NEEDED,
            CleanupStatus.COMPLETED,
        }:
            warnings.append(_cleanup_warning(results[-1].cleanup.status))

        reached_count = len(results)
        if reached_count < len(plan.actions):
            for action_plan in plan.actions[reached_count:]:
                results.append(_not_run_result(action_plan))
            effective_stop_reason = (stop_reason or "boundary_failed")[:128]
        else:
            effective_stop_reason = None

        aggregate_epochs = _aggregate_transitions(
            plan,
            initial_epochs,
            current_epochs,
        )
        data_values: dict[str, object] = {
            "transaction_id": plan.transaction_id,
            "base_state_id": plan.base_state.header.state_id,
            "lane": plan.base_state.header.lane,
            "run_id": plan.context.run_id,
            "idempotency_key": plan.context.idempotency_key,
            "replayed_result": False,
            "admitted_at": plan.context.admitted_at_wall,
            "completed_at": self._clock.wall_timestamp(),
            "results": results,
            "resource_epochs": aggregate_epochs,
            "stopped_after": reached_count - 1,
        }
        if final_successor is not None:
            data_values.update(
                {
                    "final_successor_state_id": final_successor.state_id,
                    "final_successor": final_successor,
                }
            )
        if effective_stop_reason is not None:
            data_values["stop_reason"] = effective_stop_reason
        data = ActionTransactionData(**data_values)
        return CoordinatorCompleted(
            completed=True,
            data=data,
            warnings=_bounded_warnings(warnings),
        )

    def _stage(
        self,
        stage: CoordinatorStage,
        action_index: int | None = None,
    ) -> None:
        if self._stage_observer is None and self._fault_control is None:
            return
        event = CoordinatorStageEvent(
            stage=stage,
            action_index=action_index,
            occurred_at_monotonic_ns=max(1, self._clock.monotonic_ns()),
        )
        if self._stage_observer is not None:
            try:
                self._stage_observer(event)
            except Exception:
                pass
        if self._fault_control is not None:
            self._fault_control(event)

    def _cleanup_stage(
        self,
        stage: CoordinatorStage,
    ) -> BaseException | None:
        try:
            self._stage(stage)
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            return exc
        return None

    def _execute_action(
        self,
        plan: TransactionExecutionPlan,
        action_plan: ActionExecutionPlan,
        *,
        lease: LeaseGrant,
        physical_input_token_id: str | None,
        visual_binding: VisualExecutionBinding | None,
        current_epochs: Mapping[str, int],
        cancellation: Cancellation,
    ) -> _ActionExecution:
        if action_plan.lane == Lane.SEMANTIC:
            return self._execute_semantic(
                plan,
                action_plan,
                lease=lease,
                current_epochs=current_epochs,
                cancellation=cancellation,
            )
        return self._execute_visual(
            plan,
            action_plan,
            lease=lease,
            physical_input_token_id=physical_input_token_id,
            binding=visual_binding,
            current_epochs=current_epochs,
            cancellation=cancellation,
        )

    def _execute_semantic(
        self,
        plan: TransactionExecutionPlan,
        action_plan: ActionExecutionPlan,
        *,
        lease: LeaseGrant,
        current_epochs: Mapping[str, int],
        cancellation: Cancellation,
    ) -> _ActionExecution:
        if self._semantic is None:
            return _failed_before_dispatch(
                action_plan,
                _unsupported_error("semantic_dispatch", action_plan.provider),
                current_epochs,
            )
        resource_key = plan.base_state.header.resource_key
        stopped = _stopped_before_native_dispatch(
            plan,
            action_plan,
            current_epochs,
            cancellation,
            self._clock,
        )
        if stopped is not None:
            return stopped
        try:
            self._stage(
                CoordinatorStage.NATIVE_DISPATCH,
                action_plan.action_index,
            )
            stopped = _stopped_before_native_dispatch(
                plan,
                action_plan,
                current_epochs,
                cancellation,
                self._clock,
            )
            if stopped is not None:
                return stopped
            outcome = self._semantic.dispatch_classified(
                state_id=plan.base_state.header.state_id,
                action=action_plan.normalized_action,
                transaction_id=plan.transaction_id,
                action_index=action_plan.action_index,
                lease=SemanticDispatchLease(
                    lease_id=lease.lease_id,
                    request_id=plan.context.request_id,
                    resource_key=resource_key,
                    base_resource_epoch=(
                        plan.base_state.header.resource_epoch
                    ),
                    resource_epoch=current_epochs[resource_key],
                ),
                principal_hash=plan.context.auth.principal_hash,
                absolute_deadline_monotonic_ns=(
                    plan.context.absolute_deadline_monotonic_ns
                ),
                cancellation=cancellation,
                provider=action_plan.provider,
                retention_hold_id=f"{plan.transaction_id}:base",
            )
            transitions = outcome.transitions or _stationary_transitions(
                action_plan,
                current_epochs,
            )
            return _ActionExecution(
                facts=outcome.facts,
                cleanup=CleanupResult(
                    status=outcome.result.cleanup_status,
                    released_buttons=[],
                    released_keys=[],
                    attempted=(
                        outcome.result.cleanup_status != CleanupStatus.NOT_NEEDED
                    ),
                ),
                transitions=tuple(transitions),
            )
        except SemanticDispatchFailure as exc:
            return _ActionExecution(
                facts=exc.facts,
                cleanup=_not_needed_cleanup(),
                transitions=(
                    exc.transitions
                    or _stationary_transitions(action_plan, current_epochs)
                ),
                error=_internal_error(plan, type(exc).__name__),
            )
        except (SemanticStateUnavailable, SemanticReferenceError) as exc:
            return _failed_before_dispatch(
                action_plan,
                build_error(
                    code=ErrorCode.TARGET_GONE,
                    message="The exact semantic target is no longer available.",
                    details={
                        "root_id": plan.base_state.header.root_id,
                        "ref": getattr(
                            action_plan.grounded_target,
                            "ref",
                            "@unknown",
                        ),
                    },
                ),
                current_epochs,
                category=type(exc).__name__,
            )
        except SchedulerError as exc:
            transitions, epoch_error = self._advance_after_native_start(
                plan,
                action_plan,
                lease,
                current_epochs,
                EpochDispatchState.OUTCOME_UNCERTAIN,
            )
            return _ActionExecution(
                facts=ExecutionFacts(
                    lane=Lane.SEMANTIC,
                    path=action_plan.execution_path,
                    provider=action_plan.provider,
                    status=DispatchStatus.UNKNOWN,
                    native_call_started=None,
                    native_call_returned=None,
                    provider_accepted=None,
                    native_error_category=type(exc).__name__[:128],
                    system_pointer_moved=False,
                ),
                cleanup=_not_needed_cleanup(),
                transitions=transitions,
                error=_internal_error(
                    plan,
                    type(epoch_error or exc).__name__,
                ),
            )
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            _log_unexpected(
                plan,
                exc,
                stage=CoordinatorStage.NATIVE_DISPATCH,
                action_index=action_plan.action_index,
            )
            transitions, epoch_error = self._advance_after_native_start(
                plan,
                action_plan,
                lease,
                current_epochs,
                EpochDispatchState.OUTCOME_UNCERTAIN,
            )
            return _ActionExecution(
                facts=ExecutionFacts(
                    lane=Lane.SEMANTIC,
                    path=action_plan.execution_path,
                    provider=action_plan.provider,
                    status=DispatchStatus.UNKNOWN,
                    native_call_started=None,
                    native_call_returned=None,
                    provider_accepted=None,
                    native_error_category=type(exc).__name__[:128],
                    system_pointer_moved=False,
                ),
                cleanup=_unknown_cleanup(type(exc).__name__),
                transitions=transitions,
                error=_internal_error(
                    plan,
                    type(epoch_error or exc).__name__,
                ),
            )

    def _execute_visual(
        self,
        plan: TransactionExecutionPlan,
        action_plan: ActionExecutionPlan,
        *,
        lease: LeaseGrant,
        physical_input_token_id: str | None,
        binding: VisualExecutionBinding | None,
        current_epochs: Mapping[str, int],
        cancellation: Cancellation,
    ) -> _ActionExecution:
        if binding is None or physical_input_token_id is None:
            return _failed_before_dispatch(
                action_plan,
                build_error(
                    code=ErrorCode.DESKTOP_UNAVAILABLE,
                    message="The planned visual adapter is unavailable.",
                    details={"backend_category": "visual_adapter"},
                ),
                current_epochs,
            )
        context = AdapterContext(
            contract_version=CONTRACT_VERSION,
            request_id=plan.context.request_id,
            transaction_id=plan.transaction_id,
            action_index=action_plan.action_index,
            absolute_deadline_monotonic_ns=(
                plan.context.absolute_deadline_monotonic_ns
            ),
            platform=binding.platform,
            provider=binding.provider,
            lease_id=lease.lease_id,
            physical_input_token_id=physical_input_token_id,
        )
        try:
            cancellation.checkpoint(plan.context.absolute_deadline_monotonic_ns)
            self._stage(CoordinatorStage.PREFLIGHT, action_plan.action_index)
            accepted = self._visual_preflight(
                action_plan,
                context=context,
                binding=binding,
                root=plan.base_state.root,
            )
        except VisualPreflightRejected as exc:
            return _refused(action_plan, exc.error, current_epochs)
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            _log_unexpected(
                plan,
                exc,
                stage=CoordinatorStage.PREFLIGHT,
                action_index=action_plan.action_index,
            )
            return _failed_before_dispatch(
                action_plan,
                _internal_error(plan, type(exc).__name__),
                current_epochs,
                category=type(exc).__name__,
            )

        stopped = _stopped_before_native_dispatch(
            plan,
            action_plan,
            current_epochs,
            cancellation,
            self._clock,
        )
        if stopped is not None:
            return stopped
        try:
            capabilities = binding.adapter.capabilities()
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            _log_unexpected(
                plan,
                exc,
                stage="capabilities",
                action_index=action_plan.action_index,
            )
            return _failed_before_dispatch(
                action_plan,
                _internal_error(plan, type(exc).__name__),
                current_epochs,
                category=type(exc).__name__,
            )
        if not _visual_execution_path_matches(action_plan, capabilities):
            return _failed_before_dispatch(
                action_plan,
                _unsupported_error(
                    action_plan.execution_path,
                    binding.provider,
                ),
                current_epochs,
                category="execution_path_changed",
            )
        stopped = _stopped_before_native_dispatch(
            plan,
            action_plan,
            current_epochs,
            cancellation,
            self._clock,
        )
        if stopped is not None:
            return stopped
        complete_checks = _complete_preconditions(action_plan, accepted)
        target = action_plan.grounded_target
        dispatch_started = False
        try:
            if isinstance(target, GroundedFocusTarget):
                request = build_keyboard_request(
                    action_plan.normalized_action,
                    capabilities=capabilities,
                    context=context,
                    expected_focus_root_id=target.expected_active_root_id,
                    preconditions=complete_checks,
                )
                self._stage(
                    CoordinatorStage.NATIVE_DISPATCH,
                    action_plan.action_index,
                )
                stopped = _stopped_before_native_dispatch(
                    plan,
                    action_plan,
                    current_epochs,
                    cancellation,
                    self._clock,
                )
                if stopped is not None:
                    return stopped
                dispatch_started = True
                native_result = binding.adapter.dispatch_keyboard(request)
                self._stage(
                    CoordinatorStage.NATIVE_RETURN,
                    action_plan.action_index,
                )
                facts = keyboard_execution_facts(
                    native_result,
                    provider=binding.provider,
                )
            else:
                resolved, start, end = _visual_points(target)
                request = build_pointer_request(
                    action_plan.normalized_action,
                    capabilities=capabilities,
                    context=context,
                    preconditions=complete_checks,
                    target=resolved,
                    start=start,
                    end=end,
                )
                self._stage(
                    CoordinatorStage.NATIVE_DISPATCH,
                    action_plan.action_index,
                )
                stopped = _stopped_before_native_dispatch(
                    plan,
                    action_plan,
                    current_epochs,
                    cancellation,
                    self._clock,
                )
                if stopped is not None:
                    return stopped
                dispatch_started = True
                native_result = binding.adapter.dispatch_pointer(request)
                self._stage(
                    CoordinatorStage.NATIVE_RETURN,
                    action_plan.action_index,
                )
                scroll_unit = (
                    ScrollUnit.PROVIDER_DEFINED
                    if isinstance(
                        action_plan.normalized_action,
                        (ScrollAction, ScrollDeltaAction),
                    )
                    else None
                )
                facts = pointer_execution_facts(
                    native_result,
                    provider=binding.provider,
                    target=resolved or end,
                    scroll_unit=scroll_unit,
                )
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            _log_unexpected(
                plan,
                exc,
                stage=CoordinatorStage.NATIVE_DISPATCH,
                action_index=action_plan.action_index,
            )
            if not dispatch_started:
                return _failed_before_dispatch(
                    action_plan,
                    _internal_error(plan, type(exc).__name__),
                    current_epochs,
                    category=type(exc).__name__,
                )
            transitions, epoch_error = self._advance_after_native_start(
                plan,
                action_plan,
                lease,
                current_epochs,
                EpochDispatchState.OUTCOME_UNCERTAIN,
            )
            return _ActionExecution(
                facts=ExecutionFacts(
                    lane=Lane.VISUAL,
                    path=action_plan.execution_path,
                    provider=action_plan.provider,
                    status=DispatchStatus.UNKNOWN,
                    native_call_started=None,
                    native_call_returned=None,
                    provider_accepted=None,
                    native_error_category=type(exc).__name__[:128],
                    system_pointer_moved=None,
                ),
                cleanup=_unknown_cleanup(type(exc).__name__),
                transitions=transitions,
                error=_internal_error(
                    plan,
                    type(epoch_error or exc).__name__,
                ),
            )

        if not _visual_native_path_matches(
            action_plan,
            native_result.path_name,
            provider=binding.provider,
            operation=request.operation.value,
        ):
            if native_result.call_started:
                transitions, epoch_error = self._advance_after_native_start(
                    plan,
                    action_plan,
                    lease,
                    current_epochs,
                    (
                        EpochDispatchState.STARTED
                        if native_result.call_returned
                        else EpochDispatchState.OUTCOME_UNCERTAIN
                    ),
                )
            else:
                transitions = _stationary_transitions(
                    action_plan,
                    current_epochs,
                )
                epoch_error = None
            return _ActionExecution(
                facts=ExecutionFacts(
                    lane=Lane.VISUAL,
                    path=action_plan.execution_path,
                    provider=action_plan.provider,
                    status=(
                        DispatchStatus.UNKNOWN
                        if native_result.call_started
                        else DispatchStatus.NOT_DISPATCHED
                    ),
                    native_call_started=native_result.call_started,
                    native_call_returned=native_result.call_returned,
                    provider_accepted=None,
                    native_error_category="native_path_mismatch",
                    emitted_event_count=native_result.emitted_event_count,
                    system_pointer_moved=native_result.system_pointer_moved,
                ),
                cleanup=dispatch_cleanup_result(native_result),
                transitions=tuple(transitions),
                error=_internal_error(
                    plan,
                    (
                        type(epoch_error).__name__
                        if epoch_error is not None
                        else "native_path_mismatch"
                    ),
                ),
            )

        epoch_error: BaseException | None = None
        if native_result.call_started:
            transitions, epoch_error = self._advance_after_native_start(
                plan,
                action_plan,
                lease,
                current_epochs,
                (
                    EpochDispatchState.STARTED
                    if native_result.call_returned
                    else EpochDispatchState.OUTCOME_UNCERTAIN
                ),
            )
        else:
            transitions = _stationary_transitions(action_plan, current_epochs)
        readback_error = _readback_failure_error(plan, facts)
        return _ActionExecution(
            facts=facts,
            cleanup=dispatch_cleanup_result(native_result),
            transitions=tuple(transitions),
            error=(
                _internal_error(plan, type(epoch_error).__name__)
                if epoch_error is not None
                else readback_error
            ),
        )

    def _advance_after_native_start(
        self,
        plan: TransactionExecutionPlan,
        action_plan: ActionExecutionPlan,
        lease: LeaseGrant,
        current_epochs: Mapping[str, int],
        dispatch_state: EpochDispatchState,
    ) -> tuple[tuple[ResourceEpochTransition, ...], BaseException | None]:
        last_error: BaseException | None = None
        for _ in range(2):
            try:
                self._stage(
                    CoordinatorStage.EPOCH_ADVANCE,
                    action_plan.action_index,
                )
                return (
                    self._advance_visual_epoch(
                        plan,
                        action_plan,
                        lease,
                        current_epochs,
                        dispatch_state,
                    ),
                    None,
                )
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                _log_unexpected(
                    plan,
                    exc,
                    stage=CoordinatorStage.EPOCH_ADVANCE,
                    action_index=action_plan.action_index,
                )
                last_error = exc
        try:
            return (
                self._ensure_visual_epoch(
                    plan,
                    action_plan,
                    lease,
                    current_epochs,
                    dispatch_state,
                ),
                None,
            )
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            _log_unexpected(
                plan,
                exc,
                stage=CoordinatorStage.EPOCH_ADVANCE,
                action_index=action_plan.action_index,
            )
            return (), exc if last_error is None else last_error

    def _advance_visual_epoch(
        self,
        plan: TransactionExecutionPlan,
        action_plan: ActionExecutionPlan,
        lease: LeaseGrant,
        current_epochs: Mapping[str, int],
        dispatch_state: EpochDispatchState,
    ) -> tuple[ResourceEpochTransition, ...]:
        request = self._epoch_advance_request(
            plan,
            action_plan,
            lease,
            dispatch_state,
        )
        result = self._scheduler.advance_epoch(request)
        return _validated_epoch_transitions(
            request,
            result.transitions,
            current_epochs,
        )

    def _ensure_visual_epoch(
        self,
        plan: TransactionExecutionPlan,
        action_plan: ActionExecutionPlan,
        lease: LeaseGrant,
        current_epochs: Mapping[str, int],
        dispatch_state: EpochDispatchState,
    ) -> tuple[ResourceEpochTransition, ...]:
        request = self._epoch_advance_request(
            plan,
            action_plan,
            lease,
            dispatch_state,
        )
        result = self._scheduler.ensure_epoch_advance(request)
        return _validated_epoch_transitions(
            request,
            result.transitions,
            current_epochs,
        )

    def _epoch_advance_request(
        self,
        plan: TransactionExecutionPlan,
        action_plan: ActionExecutionPlan,
        lease: LeaseGrant,
        dispatch_state: EpochDispatchState,
    ) -> EpochAdvanceRequest:
        return EpochAdvanceRequest(
            contract_version=CONTRACT_VERSION,
            lease_id=lease.lease_id,
            request_id=plan.context.request_id,
            transaction_id=plan.transaction_id,
            action_index=action_plan.action_index,
            resource_keys=[
                claim.resource_key
                for claim in action_plan.resource_claims
                if claim.mutation and claim.mode == LeaseMode.WRITE
            ],
            dispatch_state=dispatch_state,
            occurred_at_monotonic_ns=max(1, self._clock.monotonic_ns()),
        )

    def _visual_preflight(
        self,
        action_plan: ActionExecutionPlan,
        *,
        context: AdapterContext,
        binding: VisualExecutionBinding,
        root,
    ) -> VisualPreflightAccepted | None:
        target = action_plan.grounded_target
        failure_codes = _planned_visual_failure_codes(action_plan)
        required_checks = _planned_visual_checks(action_plan)
        if isinstance(target, GroundedFocusTarget):
            return binding.preflight.focus(
                focused_window=target.focused_window,
                context=context,
                root=root,
                required_checks=required_checks,
                failure_codes=failure_codes,
            )
        if isinstance(target, GroundedDragTarget):
            return binding.preflight.pointer(
                context=context,
                root=root,
                captured_root_bounds=target.start.captured_root_bounds,
                desktop_points=[
                    target.start.desktop_point,
                    target.end.desktop_point,
                ],
                required_checks=required_checks,
                failure_codes=failure_codes,
            )
        if isinstance(target, GroundedVisualTarget):
            return binding.preflight.pointer(
                context=context,
                root=root,
                captured_root_bounds=target.captured_root_bounds,
                desktop_points=[target.desktop_point],
                required_checks=required_checks,
                failure_codes=failure_codes,
            )
        if isinstance(target, GroundedRootTarget) and isinstance(
            action_plan.normalized_action,
            MouseUpAction,
        ):
            return None
        raise RuntimeError("visual action has an incompatible grounded target")

    def _resolve_visual(
        self,
        plan: TransactionExecutionPlan,
    ) -> VisualExecutionBinding | None:
        source = self._visual_source
        binding = source(plan.base_state.root) if callable(source) else source
        if binding is None:
            return None
        if (
            binding.provider != plan.base_state.root.descriptor.provider
            or any(action.provider != binding.provider for action in plan.actions)
        ):
            return None
        return binding


def _validated_epoch_transitions(
    request: EpochAdvanceRequest,
    transitions: list[ResourceEpochTransition],
    current_epochs: Mapping[str, int],
) -> tuple[ResourceEpochTransition, ...]:
    validated = tuple(transitions)
    if tuple(item.resource_key for item in validated) != tuple(
        request.resource_keys
    ):
        raise SchedulerLeaseError(
            "scheduler epoch transitions differ from the requested resources"
        )
    for transition in validated:
        before = current_epochs.get(transition.resource_key)
        if (
            before is None
            or transition.mode != LeaseMode.WRITE
            or transition.before != before
            or transition.after != before + 1
            or not transition.mutation_dispatched
        ):
            raise SchedulerLeaseError(
                "scheduler returned an invalid epoch transition"
            )
    return validated


_VISUAL_CHECK_BY_KIND = {
    PreconditionKind.ROOT_EXISTS: VisualPreflightCheck.ROOT_EXISTS,
    PreconditionKind.ROOT_VISIBLE: VisualPreflightCheck.ROOT_VISIBLE,
    PreconditionKind.ROOT_NOT_MINIMIZED: VisualPreflightCheck.ROOT_NOT_MINIMIZED,
    PreconditionKind.GEOMETRY: VisualPreflightCheck.CURRENT_BOUNDS,
    PreconditionKind.INSIDE_ROOT: VisualPreflightCheck.INSIDE_ROOT,
    PreconditionKind.HIT_TEST: VisualPreflightCheck.HIT_TEST,
    PreconditionKind.NOT_OCCLUDED: VisualPreflightCheck.NOT_OCCLUDED,
    PreconditionKind.FOCUS_OWNER: VisualPreflightCheck.FOCUS_OWNER,
}


def _planned_visual_failure_codes(
    plan: ActionExecutionPlan,
) -> dict[VisualPreflightCheck, ErrorCode]:
    result: dict[VisualPreflightCheck, ErrorCode] = {}
    for check in plan.preconditions:
        if (
            check.phase != PreconditionPhase.UNDER_INPUT_LOCK
            or check.status != PreconditionStatus.PENDING
            or isinstance(check.failure_code, UnsetType)
        ):
            continue
        adapter_check = _VISUAL_CHECK_BY_KIND.get(check.kind)
        if adapter_check is not None:
            result[adapter_check] = ErrorCode(check.failure_code)
    return result


def _planned_visual_checks(
    plan: ActionExecutionPlan,
) -> tuple[VisualPreflightCheck, ...]:
    checks = tuple(
        adapter_check
        for check in plan.preconditions
        if (
            check.phase == PreconditionPhase.UNDER_INPUT_LOCK
            and check.status == PreconditionStatus.PENDING
        )
        for adapter_check in [_VISUAL_CHECK_BY_KIND.get(check.kind)]
        if adapter_check is not None
    )
    if len(checks) != len(set(checks)):
        raise ValueError("planned visual preflight checks must be unique")
    return checks


def _visual_execution_path_matches(action_plan, capabilities) -> bool:
    keyboard = isinstance(action_plan.grounded_target, GroundedFocusTarget)
    backend = (
        capabilities.keyboard_backend
        if keyboard
        else capabilities.pointer_backend
    )
    required_method = (
        AdapterMethod.DISPATCH_VISUAL_KEYBOARD
        if keyboard
        else AdapterMethod.DISPATCH_VISUAL_POINTER
    )
    return (
        required_method in capabilities.methods
        and not isinstance(backend, UnsetType)
        and backend == action_plan.execution_path
    )


def _visual_native_path_matches(
    action_plan: ActionExecutionPlan,
    path_name: str,
    *,
    provider: str,
    operation: str,
) -> bool:
    parts = path_name.split(":")
    return (
        len(parts) == 3
        and parts[0] == provider
        and parts[-1] == operation
        and parts[1] == action_plan.execution_path
    )


def _complete_preconditions(
    plan: ActionExecutionPlan,
    accepted: VisualPreflightAccepted | None,
) -> list:
    planned = _planned_visual_checks(plan)
    accepted_checks = () if accepted is None else accepted.checks
    accepted_kinds = tuple(
        _VISUAL_CHECK_BY_KIND[item.kind]
        for item in accepted_checks
        if item.kind in _VISUAL_CHECK_BY_KIND
    )
    if accepted_kinds != planned:
        raise RuntimeError("visual preflight result differs from the admitted check set")
    passed = {item.kind: item for item in accepted_checks}
    result = []
    for check in plan.preconditions:
        if (
            check.phase == PreconditionPhase.UNDER_INPUT_LOCK
            and check.status == PreconditionStatus.PENDING
            and check.kind in passed
        ):
            result.append(passed[check.kind])
        elif check.status != PreconditionStatus.PENDING:
            result.append(check)
    if not result:
        raise RuntimeError("visual dispatch requires completed preconditions")
    return result


def _visual_points(target):
    if isinstance(target, GroundedDragTarget):
        return None, _resolved_point(target.start), _resolved_point(target.end)
    if isinstance(target, GroundedVisualTarget):
        return _resolved_point(target), None, None
    if isinstance(target, GroundedRootTarget):
        return None, None, None
    raise RuntimeError("visual pointer target is incompatible")


def _resolved_point(target: GroundedVisualTarget) -> ResolvedVisualPoint:
    return ResolvedVisualPoint(
        source=anchor_point(target.source_target),
        model=(None if isinstance(target.model_point, UnsetType) else target.model_point),
        capture=target.capture_point,
        desktop_unrounded=Point(
            x=float(target.desktop_point.x),
            y=float(target.desktop_point.y),
        ),
        desktop=target.desktop_point,
    )


def _validate_lease_grant(
    plan: TransactionExecutionPlan,
    lease: LeaseGrant,
) -> None:
    expected = []
    for claim in plan.aggregate_resource_claims:
        if isinstance(claim.expected_epoch, UnsetType):
            raise RuntimeError("admitted claim is missing its expected epoch")
        expected.append(
            (claim.resource_key, claim.mode, int(claim.expected_epoch))
        )
    actual = [
        (epoch.resource_key, epoch.mode, epoch.epoch)
        for epoch in lease.epochs
    ]
    if actual != expected:
        raise RuntimeError("scheduler grant differs from the admitted claim set")


_VISUAL_POINTER_ACTIONS = (
    DragAction,
    MouseDownAction,
    MouseUpAction,
    MovePointerAction,
    ScrollAction,
    ScrollDeltaAction,
)
_VISUAL_KEYBOARD_ACTIONS = (
    HoldKeyAction,
    HotkeyAction,
    KeyPressAction,
    TypeTextAction,
)


def _validate_accepted_plan(plan: TransactionExecutionPlan) -> None:
    """Validate all plan provenance before acquiring transaction ownership."""

    if plan.admission_hash != admission_integrity_hash(plan):
        raise ValueError("admission hash mismatch")
    base = plan.base_state
    header = base.header
    root = base.root
    if (
        plan.context.auth.principal_hash != base.principal_hash
        or root.principal_hash != base.principal_hash
        or root.service_instance_id != header.service_instance_id
    ):
        raise ValueError("accepted principal or service provenance mismatch")
    if not base.readable or not base.actionable or base.invalidation_reasons:
        raise ValueError("accepted base state is not actionable")
    authoritative_root_key = root_resource_key(root)
    if header.resource_key != authoritative_root_key:
        raise ValueError("accepted root resource key mismatch")

    expected_claim_classes = {resource_class(authoritative_root_key)}
    if header.lane == Lane.VISUAL:
        expected_claim_classes.add("desktop")
    aggregate_keys = [claim.resource_key for claim in plan.aggregate_resource_claims]
    if len(aggregate_keys) != len(set(aggregate_keys)):
        raise ValueError("aggregate resource claims are not unique")
    if aggregate_keys != sorted(aggregate_keys):
        raise ValueError("aggregate resource claims are not canonically ordered")
    if authoritative_root_key not in aggregate_keys:
        raise ValueError("aggregate claims omit the authoritative root")
    actual_claim_classes = {resource_class(key) for key in aggregate_keys}
    if actual_claim_classes != expected_claim_classes:
        raise ValueError("aggregate resource classes do not match the lane")
    if header.lane == Lane.VISUAL:
        desktop_keys = [key for key in aggregate_keys if resource_class(key) == "desktop"]
        if len(desktop_keys) != 1:
            raise ValueError("visual plans require exactly one desktop claim")

    expected_claims = list(plan.aggregate_resource_claims)
    for index, action_plan in enumerate(plan.actions):
        if (
            action_plan.transaction_id != plan.transaction_id
            or action_plan.action_index != index
            or action_plan.lane != header.lane
            or action_plan.provider != root.descriptor.provider
        ):
            raise ValueError("action identity or provider provenance mismatch")
        target = action_plan.grounded_target
        if isinstance(target, UnsetType):
            raise ValueError("accepted actions require grounded targets")
        if target.state_id != header.state_id or target.root_id != header.root_id:
            raise ValueError("grounded target provenance mismatch")
        if list(action_plan.resource_claims) != expected_claims:
            raise ValueError("action claims differ from the aggregate lease")
        for claim in action_plan.resource_claims:
            if (
                claim.mode != LeaseMode.WRITE
                or not claim.mutation
                or isinstance(claim.expected_epoch, UnsetType)
            ):
                raise ValueError("Phase 1 actions require exact mutating write claims")
            expected_epoch = (
                header.resource_epoch
                if claim.resource_key == authoritative_root_key
                else next(
                    int(item.expected_epoch)
                    for item in plan.aggregate_resource_claims
                    if item.resource_key == claim.resource_key
                )
            )
            if int(claim.expected_epoch) != expected_epoch:
                raise ValueError("action claim epoch differs from admission")
        if action_plan.physical_input_required != (header.lane == Lane.VISUAL):
            raise ValueError("physical-input requirement differs from the lane")
        if not action_plan.mutation:
            raise ValueError("Phase 1 accepted actions must be mutating")
        if not isinstance(action_plan.verifier_job, UnsetType):
            raise ValueError("Phase 1 does not execute verifier jobs")
        policy = action_plan.successor_policy
        final = index == len(plan.actions) - 1
        if (policy.create and not final) or policy.lane != header.lane or policy.include_diff:
            raise ValueError("successor policy differs from the Phase 1 boundary")

        action = action_plan.normalized_action
        if isinstance(action, (BrowserJavascriptAction, ClipboardWriteAndPasteAction)):
            raise ValueError("later-phase action reached the Phase 1 coordinator")
        if isinstance(action, TypeTextAction) and action.replace:
            raise ValueError("replace-text reached the Phase 1 coordinator")
        if header.lane == Lane.SEMANTIC:
            if not isinstance(target, GroundedSemanticTarget):
                raise ValueError("semantic action lacks a semantic grounding")
        elif isinstance(action, _VISUAL_KEYBOARD_ACTIONS):
            if not isinstance(target, GroundedFocusTarget):
                raise ValueError("visual keyboard action lacks focus grounding")
        elif isinstance(action, DragAction):
            if not isinstance(target, GroundedDragTarget):
                raise ValueError("drag action lacks endpoint grounding")
        elif isinstance(action, MouseUpAction):
            if not isinstance(target, GroundedRootTarget):
                raise ValueError("mouse_up lacks root grounding")
        elif isinstance(action, _VISUAL_POINTER_ACTIONS) or action.action == "click":
            if not isinstance(target, GroundedVisualTarget):
                raise ValueError("visual pointer action lacks point grounding")
        else:
            raise ValueError("unsupported action reached the Phase 1 coordinator")

    if not isinstance(plan.batch_verifier_job, UnsetType):
        raise ValueError("Phase 1 does not execute batch verifier jobs")


def _desktop_resource_key(plan: TransactionExecutionPlan) -> str:
    keys = [
        claim.resource_key
        for claim in plan.aggregate_resource_claims
        if resource_class(claim.resource_key) == "desktop"
    ]
    if len(keys) != 1:
        raise RuntimeError("visual plan requires exactly one desktop resource")
    return keys[0]


def _stationary_transitions(
    plan: ActionExecutionPlan,
    current_epochs: Mapping[str, int],
) -> tuple[ResourceEpochTransition, ...]:
    return tuple(
        ResourceEpochTransition(
            resource_key=claim.resource_key,
            mode=claim.mode,
            before=current_epochs[claim.resource_key],
            after=current_epochs[claim.resource_key],
            mutation_dispatched=False,
        )
        for claim in plan.resource_claims
    )


def _aggregate_transitions(
    plan: TransactionExecutionPlan,
    initial_epochs: Mapping[str, int],
    current_epochs: Mapping[str, int],
) -> list[ResourceEpochTransition]:
    return [
        ResourceEpochTransition(
            resource_key=claim.resource_key,
            mode=claim.mode,
            before=initial_epochs[claim.resource_key],
            after=current_epochs[claim.resource_key],
            mutation_dispatched=(
                current_epochs[claim.resource_key]
                > initial_epochs[claim.resource_key]
            ),
        )
        for claim in plan.aggregate_resource_claims
    ]


def _refused(
    plan: ActionExecutionPlan,
    error: ErrorObject,
    current_epochs: Mapping[str, int],
) -> _ActionExecution:
    return _ActionExecution(
        facts=ExecutionFacts(
            lane=plan.lane,
            path=plan.execution_path,
            provider=plan.provider,
            status=DispatchStatus.REFUSED,
            native_call_started=False,
            native_call_returned=False,
            provider_accepted=False,
            system_pointer_moved=False,
        ),
        cleanup=_not_needed_cleanup(),
        transitions=_stationary_transitions(plan, current_epochs),
        error=error,
    )


def _failed_before_dispatch(
    plan: ActionExecutionPlan,
    error: ErrorObject,
    current_epochs: Mapping[str, int],
    *,
    category: str | None = None,
) -> _ActionExecution:
    return _ActionExecution(
        facts=ExecutionFacts(
            lane=plan.lane,
            path=plan.execution_path,
            provider=plan.provider,
            status=DispatchStatus.FAILED,
            native_call_started=False,
            native_call_returned=False,
            provider_accepted=None,
            native_error_category=(category[:128] if category else UNSET),
            system_pointer_moved=False,
        ),
        cleanup=_not_needed_cleanup(),
        transitions=_stationary_transitions(plan, current_epochs),
        error=error,
    )


def _not_run_result(plan: ActionExecutionPlan) -> ActionResult:
    return ActionResult(
        index=plan.action_index,
        action=plan.normalized_action.action,
        admitted=True,
        grounded=False,
        dispatched=False,
        execution=ExecutionFacts(
            lane=plan.lane,
            path=plan.execution_path,
            provider=plan.provider,
            status=DispatchStatus.NOT_RUN,
            native_call_started=False,
            native_call_returned=False,
            provider_accepted=False,
            system_pointer_moved=False,
        ),
        verification=_not_requested_verification(),
        cleanup=_not_needed_cleanup(),
        resource_epochs=[],
    )


def _not_requested_verification() -> VerificationResult:
    return VerificationResult(
        trigger=VerificationTrigger.NOT_REQUESTED,
        status=VerificationStatus.NOT_REQUESTED,
        baseline_state_ids=[],
        evidence_state_ids=[],
        evidence=[],
        preexisting=False,
    )


def _not_needed_cleanup() -> CleanupResult:
    return CleanupResult(
        status=CleanupStatus.NOT_NEEDED,
        released_buttons=[],
        released_keys=[],
        attempted=False,
    )


def _failed_cleanup(category: str) -> CleanupResult:
    return CleanupResult(
        status=CleanupStatus.FAILED,
        released_buttons=[],
        released_keys=[],
        attempted=True,
        error_category=category[:128],
    )


def _unknown_cleanup(category: str) -> CleanupResult:
    return CleanupResult(
        status=CleanupStatus.UNKNOWN,
        released_buttons=[],
        released_keys=[],
        attempted=True,
        error_category=category[:128],
    )


def _combine_cleanup(first: CleanupResult, second: CleanupResult) -> CleanupResult:
    severity = {
        CleanupStatus.NOT_NEEDED: 0,
        CleanupStatus.COMPLETED: 1,
        CleanupStatus.PARTIAL: 2,
        CleanupStatus.FAILED: 3,
        CleanupStatus.UNKNOWN: 4,
    }
    selected = first if severity[first.status] >= severity[second.status] else second
    values: dict[str, object] = {
        "status": selected.status,
        "released_buttons": list(
            dict.fromkeys((*first.released_buttons, *second.released_buttons))
        ),
        "released_keys": list(
            dict.fromkeys((*first.released_keys, *second.released_keys))
        ),
        "attempted": first.attempted or second.attempted,
    }
    completed_at = (
        second.completed_at
        if not isinstance(second.completed_at, UnsetType)
        else first.completed_at
    )
    if not isinstance(completed_at, UnsetType):
        values["completed_at"] = completed_at
    error_category = (
        selected.error_category
        if not isinstance(selected.error_category, UnsetType)
        else (
            first.error_category
            if not isinstance(first.error_category, UnsetType)
            else second.error_category
        )
    )
    if not isinstance(error_category, UnsetType):
        values["error_category"] = error_category
    return CleanupResult(**values)


def _boundary_can_continue(execution: _ActionExecution) -> bool:
    return (
        execution.facts.status == DispatchStatus.DISPATCHED
        and execution.error is None
        and execution.cleanup.status
        in {CleanupStatus.NOT_NEEDED, CleanupStatus.COMPLETED}
    )


def _readback_failure_error(
    plan: TransactionExecutionPlan,
    facts: ExecutionFacts,
) -> ErrorObject | None:
    category = facts.native_error_category
    if (
        facts.status != DispatchStatus.DISPATCHED
        or isinstance(category, UnsetType)
        or "readback" not in category.lower()
    ):
        return None
    return _internal_error(plan, category)


def _cancelled_or_expired(
    plan: TransactionExecutionPlan,
    cancellation: Cancellation,
    clock: Clock,
) -> bool:
    return (
        cancellation.is_cancelled()
        or clock.monotonic_ns() >= plan.context.absolute_deadline_monotonic_ns
    )


def _stopped_before_native_dispatch(
    plan: TransactionExecutionPlan,
    action_plan: ActionExecutionPlan,
    current_epochs: Mapping[str, int],
    cancellation: Cancellation,
    clock: Clock,
) -> _ActionExecution | None:
    if not _cancelled_or_expired(plan, cancellation, clock):
        return None
    return _failed_before_dispatch(
        action_plan,
        _pre_dispatch_stop_error(plan, cancellation, clock),
        current_epochs,
        category=_stop_category(plan, cancellation, clock),
    )


def _stop_category(
    plan: TransactionExecutionPlan,
    cancellation: Cancellation,
    clock: Clock,
) -> str:
    if cancellation.is_cancelled():
        return "cancelled"
    if clock.monotonic_ns() >= plan.context.absolute_deadline_monotonic_ns:
        return "deadline_exceeded"
    return "boundary_failed"


def _pre_dispatch_stop_error(
    plan: TransactionExecutionPlan,
    cancellation: Cancellation,
    clock: Clock,
) -> ErrorObject:
    if clock.monotonic_ns() >= plan.context.absolute_deadline_monotonic_ns:
        return _deadline_error(plan, clock)
    return build_error(
        code=ErrorCode.RESOURCE_BUSY,
        message="The transaction was cancelled before dispatch.",
        details={"resource_classes": ["transaction"]},
    )


def _map_pre_dispatch_error(
    exc: BaseException,
    *,
    plan: TransactionExecutionPlan,
    clock: Clock,
    cancellation: Cancellation,
) -> ErrorObject:
    if clock.monotonic_ns() >= plan.context.absolute_deadline_monotonic_ns:
        return _deadline_error(plan, clock)
    if cancellation.is_cancelled():
        return build_error(
            code=ErrorCode.RESOURCE_BUSY,
            message="The transaction was cancelled before dispatch.",
            details={"resource_classes": ["transaction"]},
        )
    if isinstance(exc, SchedulerRejected):
        return exc.error
    if isinstance(exc, StateRetentionUnavailable):
        if exc.reason == StateMissingReason.EXPIRED:
            return build_error(
                code=ErrorCode.STATE_EXPIRED,
                message="The admitted state expired before execution.",
                details={"state_id": plan.base_state.header.state_id},
            )
        return build_error(
            code=ErrorCode.STATE_NOT_FOUND,
            message="The admitted state is no longer retained.",
            details={"state_id": plan.base_state.header.state_id},
        )
    if isinstance(exc, StateStoreCapacityError):
        return build_error(
            code=ErrorCode.RESOURCE_BUSY,
            message="State retention capacity is temporarily unavailable.",
            details={"resource_classes": ["state_retention"]},
        )
    if isinstance(exc, SchedulerCancelled):
        if exc.reason == "deadline":
            return _deadline_error(plan, clock)
        return build_error(
            code=ErrorCode.RESOURCE_BUSY,
            message="The transaction was cancelled before dispatch.",
            details={"resource_classes": ["scheduler"]},
        )
    if isinstance(exc, TimeoutError):
        return _deadline_error(plan, clock)
    return _internal_error(plan, type(exc).__name__)


def _is_unexpected_pre_dispatch_error(
    exc: BaseException,
    *,
    plan: TransactionExecutionPlan,
    clock: Clock,
    cancellation: Cancellation,
) -> bool:
    if (
        cancellation.is_cancelled()
        or clock.monotonic_ns() >= plan.context.absolute_deadline_monotonic_ns
    ):
        return False
    return not isinstance(
        exc,
        (
            SchedulerRejected,
            SchedulerCancelled,
            StateRetentionUnavailable,
            StateStoreCapacityError,
            TimeoutError,
        ),
    )


def _deadline_error(plan: TransactionExecutionPlan, clock: Clock) -> ErrorObject:
    elapsed = max(0, clock.monotonic_ns() - plan.context.admitted_at_monotonic_ns)
    budget = max(
        0,
        plan.context.absolute_deadline_monotonic_ns
        - plan.context.admitted_at_monotonic_ns,
    )
    return build_error(
        code=ErrorCode.DEADLINE_EXCEEDED,
        message="The transaction deadline elapsed before dispatch.",
        details={
            "elapsed_ms": min(120_000, elapsed // 1_000_000),
            "deadline_ms": min(120_000, budget // 1_000_000),
        },
        retryable=True,
    )


def _internal_error(plan: TransactionExecutionPlan, category: str) -> ErrorObject:
    return build_error(
        code=ErrorCode.INTERNAL_ERROR,
        message="The action transaction failed at an internal boundary.",
        details={
            "category": category[:64],
            "correlation_id": plan.context.request_id,
        },
        retryable=False,
    )


def _unsupported_error(capability: str, provider: str) -> ErrorObject:
    return build_error(
        code=ErrorCode.UNSUPPORTED_CAPABILITY,
        message="A required action capability is unavailable.",
        details={
            "capability": capability[:128],
            "provider": provider[:64],
        },
    )


def _cleanup_warning(status: CleanupStatus) -> WarningObject:
    return WarningObject(
        code="cleanup_incomplete",
        message="Input cleanup did not complete with a fully clean result.",
        details={"status": status.value},
    )


def _successor_warning(category: str) -> WarningObject:
    return WarningObject(
        code="successor_unavailable",
        message="The final successor could not be captured.",
        details={"category": category[:64]},
    )


def _bounded_warnings(warnings: list[WarningObject]) -> list[WarningObject]:
    result: list[WarningObject] = []
    seen: set[tuple[str, str]] = set()
    for warning in warnings:
        key = (warning.code, warning.message)
        if key in seen:
            continue
        seen.add(key)
        result.append(warning)
        if len(result) == 100:
            break
    return result


__all__ = [
    "ActionCoordinator",
    "VisualExecutionBinding",
    "build_request_context",
]
