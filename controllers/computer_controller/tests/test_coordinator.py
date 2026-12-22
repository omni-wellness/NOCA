import unittest

from pydantic import ValidationError

from computer_controller.contracts.actions import (
    ActionTransactionRequest,
    BrowserJavascriptAction,
    ClickAction,
    ClipboardContent,
    ClipboardEncoding,
    ClipboardWriteAndPasteAction,
    CollapseAction,
    DecrementAction,
    DragAction,
    ExpandAction,
    FocusAction,
    HoldKeyAction,
    HotkeyAction,
    IncrementAction,
    InvokeAction,
    KeyPressAction,
    MouseDownAction,
    MouseUpAction,
    MovePointerAction,
    PressAction,
    ScrollAction,
    ScrollDeltaAction,
    ScrollDirection,
    SelectAction,
    SetTextAction,
    SetValueAction,
    TypeTextAction,
)
from computer_controller.contracts.adapters import (
    AdapterDispatchResult,
    AdapterFocusPreflightFacts,
    AdapterKeyboardResult,
    AdapterMethod,
    AdapterPlatform,
    AdapterPointPreflightFacts,
    AdapterPointerPreflightFacts,
    AdapterVisualPreflightResult,
    KeyboardOperation,
    PointerOperation,
    VisualPreflightCheck,
)
from computer_controller.contracts.base import UNSET, UnsetType
from computer_controller.contracts.config import RuntimeConfig
from computer_controller.contracts.errors import ErrorCode, build_error
from computer_controller.contracts.execution import (
    CoordinatorCompleted,
    CoordinatorRejected,
    ReconcileAccepted,
    TransactionExecutionPlan,
    admission_integrity_hash,
)
from computer_controller.contracts.outcomes import (
    CleanupResult,
    CleanupStatus,
    DispatchStatus,
    ResourceEpochTransition,
)
from computer_controller.contracts.protocols import Coordinator
from computer_controller.contracts.scalars import (
    AuthContext,
    CoordinateSpace,
    Lane,
    LeaseMode,
    RootKind,
)
from computer_controller.contracts.scheduler import (
    EpochAdvanceResult,
    LeaseEpoch,
    LeaseGrant,
    PhysicalInputToken,
)
from computer_controller.contracts.states import (
    SemanticActionName,
    VisualCaptureData,
    VisualStateSummary,
)
from computer_controller.contracts.stores import StateMissingReason, StateStorePut
from computer_controller.contracts.targets import (
    CoordinatePoint,
    FocusedTarget,
    RootTarget,
    SemanticRefTarget,
    VisualPointTarget,
)
from computer_controller.contracts.testing import (
    ManualCancellation,
    RecordingReconciler,
    RecordingRootRegistry,
    RecordingVisualAdapter,
    build_ax_node,
    build_ax_tree,
)
from computer_controller.contracts.workers import AxDispatchResult
from computer_controller.core.physical_input import PhysicalInputAuthority
from computer_controller.core.reconciler import (
    SemanticWorkerSnapshot,
    StrictReconciler,
)
from computer_controller.core.scheduler import BoundedResourceScheduler
from computer_controller.core.states import (
    StateRetentionUnavailable,
    StateStoreLimits,
    VisualStateStore,
    estimate_state_bytes,
)
from computer_controller.services.coordinator import (
    ActionCoordinator,
    CoordinatorStage,
    VisualExecutionBinding,
    build_request_context,
)
from computer_controller.services.semantic import (
    SemanticDispatchOutcome,
    semantic_execution_facts,
)
from computer_controller.services.successors import BasicSuccessorService
from computer_controller.services.visual_preflight import VisualPreflightService
from computer_controller.tests.test_reconciler import (
    DESKTOP_KEY,
    ROOT_KEY,
    ReconcilerFixture,
    context,
    visual_snapshot,
)
from computer_controller.tests.test_semantic_pipeline import SemanticFixture


SEMANTIC_OPERATION_BY_ACTION = {
    "click": SemanticActionName.PRESS,
    "press": SemanticActionName.PRESS,
    "focus": SemanticActionName.FOCUS,
    "set_value": SemanticActionName.SET_VALUE,
    "set_text": SemanticActionName.SET_TEXT,
    "increment": SemanticActionName.INCREMENT,
    "decrement": SemanticActionName.DECREMENT,
    "select": SemanticActionName.SELECT,
    "expand": SemanticActionName.EXPAND,
    "collapse": SemanticActionName.COLLAPSE,
    "invoke": SemanticActionName.INVOKE,
}


def expected_semantic_operation(action):
    if isinstance(action, ScrollAction):
        return {
            ScrollDirection.UP: SemanticActionName.SCROLL_UP,
            ScrollDirection.DOWN: SemanticActionName.SCROLL_DOWN,
            ScrollDirection.LEFT: SemanticActionName.SCROLL_LEFT,
            ScrollDirection.RIGHT: SemanticActionName.SCROLL_RIGHT,
        }[action.direction]
    return SEMANTIC_OPERATION_BY_ACTION[action.action]


def visual_click():
    return ClickAction(
        action="click",
        target=VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        ),
    )


def visual_key_press():
    return KeyPressAction(
        action="key_press",
        target=FocusedTarget(focused=True),
        key="enter",
    )


def visual_drag():
    return DragAction(
        action="drag",
        from_=VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        ),
        to=VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=30.0,
                y=40.0,
            )
        ),
        duration_ms=0,
        steps=1,
    )


def successful_dispatch(
    operation="click",
    backend="synthetic-pointer",
):
    return AdapterDispatchResult(
        path_name=f"synthetic:{backend}:{operation}",
        call_started=True,
        call_returned=True,
        provider_accepted=True,
        cleanup_status=CleanupStatus.NOT_NEEDED,
        emitted_event_count=0,
        emitted_events=[],
        emitted_events_truncated=False,
        system_pointer_moved=True,
    )


def successful_keyboard_dispatch(operation="key_press"):
    return AdapterKeyboardResult(
        **successful_dispatch(
            operation=operation,
            backend="synthetic-keyboard",
        ).model_dump(),
        normalized_keys=["enter"],
        focus_owner_precheck_passed=True,
        released_keys=[],
    )


class SemanticDispatcher:
    def __init__(self):
        self.calls = []

    def dispatch_classified(self, **kwargs):
        self.calls.append(kwargs)
        before = kwargs["lease"].resource_epoch
        operation = expected_semantic_operation(kwargs["action"])
        result = AxDispatchResult(
            path_name=f"semantic_{operation.value}",
            provider_operation=operation,
            call_started=True,
            call_returned=True,
            provider_accepted=True,
            cleanup_status=CleanupStatus.NOT_NEEDED,
        )
        return SemanticDispatchOutcome(
            result=result,
            facts=semantic_execution_facts(result, provider=kwargs["provider"]),
            transitions=(
                ResourceEpochTransition(
                    resource_key=kwargs["lease"].resource_key,
                    mode=LeaseMode.WRITE,
                    before=before,
                    after=before + 1,
                    mutation_dispatched=True,
                ),
            ),
        )


class VisualSuccessorCapture:
    def __init__(self, base, clock, *, store=None):
        self.base = base
        self.clock = clock
        self.store = store
        self.calls = []

    def capture_successor(self, query, **kwargs):
        self.calls.append((query, kwargs))
        header = self.base.header.model_copy(
            update={
                "state_id": "state_coordinator_successor",
                "resource_epoch": kwargs["resource_epoch"],
                "created_at": self.clock.wall_timestamp(),
            }
        )
        data = VisualCaptureData(
            state=VisualStateSummary(
                header=header,
                image=self.base.image,
                geometry=self.base.geometry,
                capture_backend=self.base.capture_backend,
                cursor=self.base.cursor,
                predecessor_state_id=kwargs["predecessor_state_id"],
            )
        )
        if self.store is not None:
            record = self.base.model_copy(
                update={
                    "header": header,
                    "predecessor_state_id": kwargs["predecessor_state_id"],
                    "estimated_bytes": 0,
                }
            )
            record = record.model_copy(
                update={"estimated_bytes": estimate_state_bytes(record)}
            )
            self.store.put(StateStorePut(record=record))
        return data


class CoordinatorFixture:
    def __init__(
        self,
        lane=Lane.VISUAL,
        *,
        actions=None,
        visual_successor=False,
        root_kind=RootKind.WINDOW,
        stage_observer=None,
        fault_control=None,
    ):
        self.actions = actions or (
            [visual_click()]
            if lane == Lane.VISUAL
            else [
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                )
            ]
        )
        semantic_actions = (
            None
            if lane == Lane.VISUAL
            else list(
                dict.fromkeys(
                    expected_semantic_operation(action)
                    for action in self.actions
                )
            )
        )
        self.reconciler_fixture = ReconcilerFixture(
            lane,
            root_kind=root_kind,
            semantic_actions=semantic_actions,
        )
        self.clock = self.reconciler_fixture.clock
        self.cancellation = ManualCancellation(
            "cancel_reconciler_test",
            clock=self.clock,
        )
        accepted = self.reconciler_fixture.reconcile(self.actions)
        if not isinstance(accepted, ReconcileAccepted):
            raise AssertionError(accepted)
        self.plan = accepted.plan
        self.scheduler = self.reconciler_fixture.scheduler
        self.epochs = {
            claim.resource_key: int(claim.expected_epoch)
            for claim in self.plan.aggregate_resource_claims
        }
        self.scheduler.responses.update(
            acquire=LeaseGrant(
                contract_version=1,
                lease_id="lease_coordinator_test",
                granted_at_monotonic_ns=self.clock.monotonic_ns(),
                epochs=[
                    LeaseEpoch(
                        resource_key=claim.resource_key,
                        mode=claim.mode,
                        epoch=self.epochs[claim.resource_key],
                    )
                    for claim in self.plan.aggregate_resource_claims
                ],
            ),
            acquire_physical_token=PhysicalInputToken(
                token_id="pit_coordinator_test",
                desktop_resource_key="desktop:synthetic",
                acquired_at_monotonic_ns=self.clock.monotonic_ns(),
            ),
            advance_epoch=self.advance_epoch,
            ensure_epoch_advance=self.advance_epoch,
            release_physical_token=CleanupResult(
                status=CleanupStatus.COMPLETED,
                released_buttons=[],
                released_keys=[],
                attempted=True,
                completed_at=self.clock.wall_timestamp(),
            ),
            release=None,
        )
        self.adapter = None
        visual_binding = None
        semantic = None
        if lane == Lane.VISUAL:
            self.adapter = RecordingVisualAdapter(
                capabilities=visual_snapshot().capabilities,
                preflight_visual=self.preflight,
                dispatch_pointer=lambda request: successful_dispatch(
                    request.operation.value
                ),
                dispatch_keyboard=lambda request: successful_keyboard_dispatch(
                    request.operation.value
                ),
            )
            visual_binding = VisualExecutionBinding(
                provider="synthetic",
                platform=AdapterPlatform.LINUX,
                adapter=self.adapter,
                preflight=VisualPreflightService(
                    adapter=self.adapter,
                    config=RuntimeConfig(),
                ),
            )
        else:
            semantic = SemanticDispatcher()
        self.successor_capture = (
            VisualSuccessorCapture(self.plan.base_state.visual, self.clock)
            if lane == Lane.VISUAL and visual_successor
            else None
        )
        successors = BasicSuccessorService(
            clock=self.clock,
            semantic_state_store=self.reconciler_fixture.semantic_store,
            visual_state_store=self.reconciler_fixture.visual_store,
            visual_capture=self.successor_capture,
        )
        self.coordinator = ActionCoordinator(
            reconciler=self.reconciler_fixture.reconciler,
            scheduler=self.scheduler,
            semantic_state_store=self.reconciler_fixture.semantic_store,
            visual_state_store=self.reconciler_fixture.visual_store,
            identities=self.reconciler_fixture.identities,
            clock=self.clock,
            successors=successors,
            semantic_service=semantic,
            visual=visual_binding,
            stage_observer=stage_observer,
            fault_control=fault_control,
        )
        self.semantic = semantic

    def advance_epoch(self, request):
        transitions = []
        for key in request.resource_keys:
            before = self.epochs[key]
            self.epochs[key] += 1
            transitions.append(
                ResourceEpochTransition(
                    resource_key=key,
                    mode=LeaseMode.WRITE,
                    before=before,
                    after=before + 1,
                    mutation_dispatched=True,
                )
            )
        return EpochAdvanceResult(transitions=transitions)

    def preflight(self, request):
        target = request.target
        if target.kind == "focus":
            root_id = target.root.descriptor.root_id
            return AdapterVisualPreflightResult(
                facts=AdapterFocusPreflightFacts(
                    kind="focus",
                    root_exists=True,
                    active_root_id=root_id,
                    focus_root_id=root_id,
                    observed_at=self.clock.wall_timestamp(),
                )
            )
        return AdapterVisualPreflightResult(
            facts=AdapterPointerPreflightFacts(
                kind="pointer",
                root_exists=True,
                root_visible=True,
                root_minimized=False,
                current_bounds=target.captured_root_bounds,
                points=[
                    AdapterPointPreflightFacts(
                        desktop_point=point,
                        inside_root=True,
                        hit_root_id=target.root.descriptor.root_id,
                        occluded=False,
                    )
                    for point in target.desktop_points
                ],
                observed_at=self.clock.wall_timestamp(),
            )
        )


class CoordinatorTests(unittest.TestCase):
    def test_implementation_satisfies_the_frozen_coordinator_protocol(self):
        fixture = CoordinatorFixture(Lane.VISUAL)
        self.assertIsInstance(fixture.coordinator, Coordinator)

    def test_stage_ledger_records_safe_ordered_transaction_boundaries(self):
        events = []
        fixture = CoordinatorFixture(
            Lane.VISUAL,
            stage_observer=events.append,
        )

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorCompleted)
        self.assertEqual(
            [event.stage for event in events],
            [
                CoordinatorStage.RETENTION_ACQUIRE,
                CoordinatorStage.LEASE_ACQUIRE,
                CoordinatorStage.INPUT_ACQUIRE,
                CoordinatorStage.ACTION_BEGIN,
                CoordinatorStage.PREFLIGHT,
                CoordinatorStage.NATIVE_DISPATCH,
                CoordinatorStage.NATIVE_RETURN,
                CoordinatorStage.EPOCH_ADVANCE,
                CoordinatorStage.SUCCESSOR_CAPTURE,
                CoordinatorStage.INPUT_RELEASE,
                CoordinatorStage.LEASE_RELEASE,
                CoordinatorStage.RETENTION_RELEASE,
            ],
        )
        self.assertTrue(
            all(event.occurred_at_monotonic_ns >= 1 for event in events)
        )
        self.assertTrue(
            all(
                not hasattr(event, "transaction_id")
                for event in events
            )
        )

    def test_context_factory_captures_one_admission_boundary(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        request = ActionTransactionRequest(
            state_id=fixture.record.header.state_id,
            actions=[visual_click()],
        )
        cancellation = ManualCancellation("cancel_context", clock=fixture.clock)
        auth = context(fixture.clock, lane=Lane.VISUAL).auth
        fixture.clock.calls.clear()

        built = build_request_context(
            request,
            auth=auth,
            request_id="req_context_test",
            route="/actions",
            trace_id="trace_context_test",
            cancellation=cancellation,
            clock=fixture.clock,
        )

        self.assertEqual(
            built.absolute_deadline_monotonic_ns,
            built.admitted_at_monotonic_ns + request.deadline_ms * 1_000_000,
        )
        self.assertEqual(fixture.clock.calls, ["wall_timestamp", "monotonic_ns"])

    def test_submit_reconciles_the_complete_request_exactly_once(self):
        fixture = CoordinatorFixture(Lane.VISUAL)

        def admit(submitted_context, request):
            plan = fixture.plan.model_copy(
                update={"context": submitted_context}
            )
            plan = plan.model_copy(
                update={"admission_hash": admission_integrity_hash(plan)}
            )
            return ReconcileAccepted(
                accepted=True,
                plan=plan,
            )

        reconciler = RecordingReconciler(reconcile=admit)
        fixture.coordinator._reconciler = reconciler
        request = ActionTransactionRequest(
            state_id=fixture.plan.base_state.header.state_id,
            actions=[visual_click()],
        )

        result = fixture.coordinator.submit(
            request,
            auth=fixture.plan.context.auth,
            request_id="req_submit_test",
            trace_id="trace_submit_test",
            cancellation=fixture.cancellation,
        )

        self.assertIsInstance(result, CoordinatorCompleted)
        self.assertEqual(
            [call.method for call in reconciler.calls],
            ["reconcile"],
        )

    def test_stale_admission_hash_is_rejected_before_any_ownership(self):
        fixture = CoordinatorFixture(Lane.VISUAL)
        scheduler_calls = len(fixture.scheduler.calls)
        store_calls = len(fixture.reconciler_fixture.visual_store.calls)
        plan = fixture.plan.model_copy(update={"admission_hash": "0" * 64})

        result = fixture.coordinator.execute(plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorRejected)
        self.assertEqual(result.error.code, ErrorCode.INVALID_REQUEST)
        self.assertEqual(len(fixture.scheduler.calls), scheduler_calls)
        self.assertNotIn(
            "hold_retention",
            [
                call.method
                for call in fixture.reconciler_fixture.visual_store.calls[store_calls:]
            ],
        )
        self.assertEqual(fixture.adapter.calls, [])

    def test_action_claim_missing_from_aggregate_is_rejected_before_hold(self):
        fixture = CoordinatorFixture(Lane.VISUAL)
        scheduler_calls = len(fixture.scheduler.calls)
        store_calls = len(fixture.reconciler_fixture.visual_store.calls)
        aggregate = [
            claim
            for claim in fixture.plan.aggregate_resource_claims
            if claim.resource_key == DESKTOP_KEY
        ]
        plan = fixture.plan.model_copy(
            update={"aggregate_resource_claims": aggregate}
        )
        plan = plan.model_copy(
            update={"admission_hash": admission_integrity_hash(plan)}
        )

        result = fixture.coordinator.execute(plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorRejected)
        self.assertEqual(result.error.code, ErrorCode.INVALID_REQUEST)
        self.assertEqual(len(fixture.scheduler.calls), scheduler_calls)
        self.assertNotIn(
            "hold_retention",
            [
                call.method
                for call in fixture.reconciler_fixture.visual_store.calls[store_calls:]
            ],
        )
        self.assertEqual(fixture.adapter.calls, [])

    def test_wrong_root_resource_class_is_rejected_before_hold(self):
        fixture = CoordinatorFixture(Lane.VISUAL)
        scheduler_calls = len(fixture.scheduler.calls)
        store_calls = len(fixture.reconciler_fixture.visual_store.calls)
        wrong_root = next(
            claim
            for claim in fixture.plan.aggregate_resource_claims
            if claim.resource_key == ROOT_KEY
        ).model_copy(update={"resource_key": "clipboard:synthetic"})
        desktop = next(
            claim
            for claim in fixture.plan.aggregate_resource_claims
            if claim.resource_key == DESKTOP_KEY
        )
        claims = sorted([wrong_root, desktop], key=lambda item: item.resource_key)
        actions = [
            action.model_copy(update={"resource_claims": claims})
            for action in fixture.plan.actions
        ]
        plan = fixture.plan.model_copy(
            update={"actions": actions, "aggregate_resource_claims": claims}
        )
        plan = plan.model_copy(
            update={"admission_hash": admission_integrity_hash(plan)}
        )

        result = fixture.coordinator.execute(plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorRejected)
        self.assertEqual(result.error.code, ErrorCode.INVALID_REQUEST)
        self.assertEqual(len(fixture.scheduler.calls), scheduler_calls)
        self.assertNotIn(
            "hold_retention",
            [
                call.method
                for call in fixture.reconciler_fixture.visual_store.calls[store_calls:]
            ],
        )
        self.assertEqual(fixture.adapter.calls, [])

    def test_plan_constructor_rejects_noncontiguous_action_indices(self):
        fixture = CoordinatorFixture(
            Lane.VISUAL,
            actions=[visual_click(), visual_click()],
        )
        actions = list(fixture.plan.actions)
        actions[1] = actions[1].model_copy(update={"action_index": 0})
        values = fixture.plan.model_dump(mode="python")
        values["actions"] = actions

        with self.assertRaises(ValidationError):
            TransactionExecutionPlan.model_validate(values)

    def test_rejected_result_constructor_requires_cleanup_and_warnings(self):
        with self.assertRaises(ValidationError):
            CoordinatorRejected.model_validate(
                {
                    "completed": False,
                    "error": build_error(
                        code=ErrorCode.INTERNAL_ERROR,
                        message="Synthetic constructor test.",
                        details={
                            "category": "synthetic",
                            "correlation_id": "req_constructor_test",
                        },
                        retryable=False,
                    ),
                }
            )

    def test_submit_rejection_has_no_hold_lease_token_or_adapter_call(self):
        fixture = CoordinatorFixture(Lane.VISUAL)
        scheduler_calls = len(fixture.scheduler.calls)
        store_calls = len(fixture.reconciler_fixture.visual_store.calls)
        request = ActionTransactionRequest(
            state_id=fixture.plan.base_state.header.state_id,
            actions=[
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                )
            ],
        )

        result = fixture.coordinator.submit(
            request,
            auth=fixture.plan.context.auth,
            request_id="req_submit_rejected",
            trace_id="trace_submit_rejected",
            cancellation=fixture.cancellation,
        )

        self.assertIsInstance(result, CoordinatorRejected)
        self.assertEqual(result.error.code, ErrorCode.UNSUPPORTED_CAPABILITY)
        self.assertEqual(len(fixture.scheduler.calls), scheduler_calls)
        new_store_methods = [
            call.method
            for call in fixture.reconciler_fixture.visual_store.calls[
                store_calls:
            ]
        ]
        self.assertNotIn("hold_retention", new_store_methods)
        self.assertEqual(fixture.adapter.calls, [])

    def test_later_phase_actions_fail_explicitly_before_ownership(self):
        cases = (
            (
                Lane.SEMANTIC,
                BrowserJavascriptAction(
                    action="browser_javascript",
                    target=RootTarget(root=True),
                    browser_session_id="browser-session",
                    target_id="browser-target",
                    script="1+1",
                ),
            ),
            (
                Lane.VISUAL,
                ClipboardWriteAndPasteAction(
                    action="clipboard_write_and_paste",
                    target=FocusedTarget(focused=True),
                    content=ClipboardContent(
                        media_type="text/plain",
                        encoding=ClipboardEncoding.UTF8,
                        data="protected clipboard payload",
                        decoded_bytes=27,
                    ),
                ),
            ),
            (
                Lane.VISUAL,
                TypeTextAction(
                    action="type_text",
                    target=FocusedTarget(focused=True),
                    text="replace payload",
                    replace=True,
                ),
            ),
        )
        for lane, action in cases:
            with self.subTest(action=action.action):
                fixture = CoordinatorFixture(lane)
                scheduler_calls = len(fixture.scheduler.calls)
                store = (
                    fixture.reconciler_fixture.semantic_store
                    if lane == Lane.SEMANTIC
                    else fixture.reconciler_fixture.visual_store
                )
                store_calls = len(store.calls)

                result = fixture.coordinator.submit(
                    ActionTransactionRequest(
                        state_id=fixture.plan.base_state.header.state_id,
                        actions=[action],
                    ),
                    auth=fixture.plan.context.auth,
                    request_id=f"req_unsupported_{action.action}",
                    trace_id=f"trace_unsupported_{action.action}",
                    cancellation=fixture.cancellation,
                )

                self.assertIsInstance(result, CoordinatorRejected)
                self.assertEqual(
                    result.error.code,
                    ErrorCode.UNSUPPORTED_CAPABILITY,
                )
                self.assertEqual(len(fixture.scheduler.calls), scheduler_calls)
                self.assertNotIn(
                    "hold_retention",
                    [call.method for call in store.calls[store_calls:]],
                )
                self.assertEqual(fixture.adapter.calls if fixture.adapter else [], [])

    def test_visual_success_uses_one_hold_lease_token_and_advances_both_epochs(self):
        fixture = CoordinatorFixture(Lane.VISUAL)

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorCompleted)
        action = result.data.results[0]
        self.assertEqual(action.execution.status, DispatchStatus.DISPATCHED)
        self.assertTrue(action.dispatched)
        self.assertEqual(len(action.resource_epochs), 2)
        self.assertTrue(all(item.after == 1 for item in action.resource_epochs))
        self.assertEqual(len(result.data.resource_epochs), 2)
        self.assertEqual(
            [call.method for call in fixture.adapter.calls].count(
                "dispatch_pointer"
            ),
            1,
        )
        scheduler_methods = [call.method for call in fixture.scheduler.calls]
        self.assertEqual(scheduler_methods.count("acquire"), 1)
        self.assertEqual(scheduler_methods.count("acquire_physical_token"), 1)
        self.assertEqual(scheduler_methods.count("release_physical_token"), 1)
        self.assertEqual(scheduler_methods.count("release"), 1)
        store_methods = [
            call.method for call in fixture.reconciler_fixture.visual_store.calls
        ]
        self.assertEqual(store_methods.count("hold_retention"), 1)
        self.assertEqual(store_methods.count("release_retention"), 1)

    def test_every_supported_visual_action_uses_expected_native_operation(self):
        point = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        )
        cases = (
            ([ClickAction(action="click", target=point)], "dispatch_pointer", [PointerOperation.CLICK]),
            ([MovePointerAction(action="move_pointer", target=point)], "dispatch_pointer", [PointerOperation.MOVE]),
            (
                [
                    MouseDownAction(action="mouse_down", target=point),
                    MouseUpAction(action="mouse_up"),
                ],
                "dispatch_pointer",
                [PointerOperation.MOUSE_DOWN, PointerOperation.MOUSE_UP],
            ),
            ([visual_drag()], "dispatch_pointer", [PointerOperation.DRAG]),
            (
                [
                    ScrollAction(
                        action="scroll",
                        target=point,
                        direction=ScrollDirection.DOWN,
                        amount=3,
                    )
                ],
                "dispatch_pointer",
                [PointerOperation.SCROLL],
            ),
            (
                [
                    ScrollDeltaAction(
                        action="scroll_delta",
                        target=point,
                        delta_x=2,
                        delta_y=-4,
                    )
                ],
                "dispatch_pointer",
                [PointerOperation.SCROLL],
            ),
            (
                [
                    TypeTextAction(
                        action="type_text",
                        target=FocusedTarget(focused=True),
                        text="bounded visual text",
                    )
                ],
                "dispatch_keyboard",
                [KeyboardOperation.TYPE_TEXT],
            ),
            ([visual_key_press()], "dispatch_keyboard", [KeyboardOperation.KEY_PRESS]),
            (
                [
                    HotkeyAction(
                        action="hotkey",
                        target=FocusedTarget(focused=True),
                        keys=["control", "s"],
                    )
                ],
                "dispatch_keyboard",
                [KeyboardOperation.HOTKEY],
            ),
            (
                [
                    HoldKeyAction(
                        action="hold_key",
                        target=FocusedTarget(focused=True),
                        key="enter",
                        duration_ms=1,
                    )
                ],
                "dispatch_keyboard",
                [KeyboardOperation.HOLD_KEY],
            ),
        )
        for root_kind in (RootKind.DESKTOP, RootKind.DISPLAY, RootKind.WINDOW):
            for actions, method, operations in cases:
                with self.subTest(
                    root_kind=root_kind.value,
                    actions=[action.action for action in actions],
                ):
                    fixture = CoordinatorFixture(
                        Lane.VISUAL,
                        actions=actions,
                        root_kind=root_kind,
                    )

                    result = fixture.coordinator.execute(
                        fixture.plan,
                        fixture.cancellation,
                    )

                    self.assertIsInstance(result, CoordinatorCompleted)
                    self.assertTrue(
                        all(
                            item.execution.status == DispatchStatus.DISPATCHED
                            for item in result.data.results
                        ),
                        result,
                    )
                    dispatches = [
                        call
                        for call in fixture.adapter.calls
                        if call.method == method
                    ]
                    self.assertEqual(
                        [call.args[0].operation for call in dispatches],
                        operations,
                    )

    def test_every_supported_semantic_action_preserves_provider_operation(self):
        target = SemanticRefTarget(ref="@e1")
        cases = (
            ClickAction(action="click", target=target),
            PressAction(action="press", target=target),
            FocusAction(action="focus", target=target),
            SetValueAction(action="set_value", target=target, value=7),
            SetTextAction(action="set_text", target=target, text="bounded text"),
            IncrementAction(action="increment", target=target, amount=2),
            DecrementAction(action="decrement", target=target, amount=2),
            SelectAction(action="select", target=target),
            ExpandAction(action="expand", target=target),
            CollapseAction(action="collapse", target=target),
            InvokeAction(action="invoke", target=target),
            ScrollAction(
                action="scroll",
                target=target,
                direction=ScrollDirection.UP,
                amount=2,
            ),
        )
        for action in cases:
            with self.subTest(action=action.action):
                expected = expected_semantic_operation(action)
                fixture = CoordinatorFixture(Lane.SEMANTIC, actions=[action])

                result = fixture.coordinator.execute(
                    fixture.plan,
                    fixture.cancellation,
                )

                self.assertIsInstance(result, CoordinatorCompleted)
                self.assertEqual(
                    result.data.results[0].execution.status,
                    DispatchStatus.DISPATCHED,
                    result,
                )
                self.assertEqual(
                    fixture.plan.actions[0].execution_path,
                    f"semantic_{expected.value}",
                )
                self.assertEqual(len(fixture.semantic.calls), 1)
                self.assertEqual(
                    expected_semantic_operation(fixture.semantic.calls[0]["action"]),
                    expected,
                )

    def test_visual_native_fact_matrix_has_independent_epoch_oracle(self):
        cases = (
            (True, True, True, DispatchStatus.DISPATCHED, True),
            (True, True, False, DispatchStatus.NOT_DISPATCHED, True),
            (True, True, None, DispatchStatus.UNKNOWN, True),
            (True, False, None, DispatchStatus.UNKNOWN, True),
            (False, False, False, DispatchStatus.NOT_DISPATCHED, False),
        )
        for started, returned, accepted, status, mutated in cases:
            with self.subTest(
                started=started,
                returned=returned,
                accepted=accepted,
            ):
                fixture = CoordinatorFixture(Lane.VISUAL)
                fixture.adapter.responses["dispatch_pointer"] = (
                    successful_dispatch().model_copy(
                        update={
                            "call_started": started,
                            "call_returned": returned,
                            "provider_accepted": accepted,
                            "system_pointer_moved": True if started else False,
                        }
                    )
                )

                result = fixture.coordinator.execute(
                    fixture.plan,
                    fixture.cancellation,
                )

                action = result.data.results[0]
                self.assertEqual(action.execution.status, status)
                self.assertEqual(
                    all(
                        transition.mutation_dispatched
                        for transition in action.resource_epochs
                    ),
                    mutated,
                )

    def test_semantic_native_fact_matrix_has_independent_epoch_oracle(self):
        cases = (
            (True, True, True, DispatchStatus.DISPATCHED, True),
            (True, True, False, DispatchStatus.NOT_DISPATCHED, True),
            (True, True, None, DispatchStatus.UNKNOWN, True),
            (True, False, None, DispatchStatus.UNKNOWN, True),
            (False, False, None, DispatchStatus.NOT_DISPATCHED, False),
        )
        for started, returned, accepted, status, mutated in cases:
            with self.subTest(
                started=started,
                returned=returned,
                accepted=accepted,
            ):
                fixture = CoordinatorFixture(Lane.SEMANTIC)

                def dispatch(**kwargs):
                    before = kwargs["lease"].resource_epoch
                    result = AxDispatchResult(
                        path_name="semantic_press",
                        provider_operation=SemanticActionName.PRESS,
                        call_started=started,
                        call_returned=returned,
                        provider_accepted=accepted,
                        cleanup_status=CleanupStatus.NOT_NEEDED,
                    )
                    transitions = (
                        (
                            ResourceEpochTransition(
                                resource_key=kwargs["lease"].resource_key,
                                mode=LeaseMode.WRITE,
                                before=before,
                                after=before + 1,
                                mutation_dispatched=True,
                            ),
                        )
                        if started
                        else ()
                    )
                    return SemanticDispatchOutcome(
                        result=result,
                        facts=semantic_execution_facts(
                            result,
                            provider=kwargs["provider"],
                        ),
                        transitions=transitions,
                    )

                fixture.semantic.dispatch_classified = dispatch

                result = fixture.coordinator.execute(
                    fixture.plan,
                    fixture.cancellation,
                )

                action = result.data.results[0]
                self.assertEqual(action.execution.status, status)
                self.assertEqual(
                    action.resource_epochs[0].mutation_dispatched,
                    mutated,
                )
                self.assertEqual(
                    action.resource_epochs[0].after
                    == action.resource_epochs[0].before + 1,
                    mutated,
                )
                self.assertNotIn(
                    "acquire_physical_token",
                    [call.method for call in fixture.scheduler.calls],
                )
                self.assertEqual(
                    all(
                        transition.after == transition.before + 1
                        for transition in action.resource_epochs
                    ),
                    mutated,
                )

    def test_preflight_requests_exact_root_kind_check_matrix(self):
        common = (
            VisualPreflightCheck.ROOT_EXISTS,
            VisualPreflightCheck.ROOT_VISIBLE,
            VisualPreflightCheck.ROOT_NOT_MINIMIZED,
            VisualPreflightCheck.CURRENT_BOUNDS,
            VisualPreflightCheck.INSIDE_ROOT,
        )
        cases = {
            RootKind.DESKTOP: common,
            RootKind.DISPLAY: common,
            RootKind.WINDOW: common
            + (
                VisualPreflightCheck.HIT_TEST,
                VisualPreflightCheck.NOT_OCCLUDED,
            ),
        }
        for root_kind, expected in cases.items():
            with self.subTest(root_kind=root_kind.value):
                fixture = CoordinatorFixture(
                    Lane.VISUAL,
                    root_kind=root_kind,
                )

                result = fixture.coordinator.execute(
                    fixture.plan,
                    fixture.cancellation,
                )

                self.assertIsInstance(result, CoordinatorCompleted)
                preflight = next(
                    call
                    for call in fixture.adapter.calls
                    if call.method == "preflight_visual"
                )
                self.assertEqual(tuple(preflight.args[0].target.checks), expected)

    def test_changed_omitted_or_unsupported_live_backend_stops_dispatch(self):
        admitted = visual_snapshot().capabilities
        cases = {
            "changed": admitted.model_copy(
                update={"pointer_backend": "changed-pointer-backend"}
            ),
            "omitted": admitted.model_copy(update={"pointer_backend": UNSET}),
            "unsupported": admitted.model_copy(
                update={
                    "methods": [
                        method
                        for method in admitted.methods
                        if method != AdapterMethod.DISPATCH_VISUAL_POINTER
                    ]
                }
            ),
        }
        for label, fresh in cases.items():
            with self.subTest(label=label):
                fixture = CoordinatorFixture(Lane.VISUAL)
                fixture.adapter.responses["capabilities"] = [admitted, fresh]

                result = fixture.coordinator.execute(
                    fixture.plan,
                    fixture.cancellation,
                )

                self.assertIsInstance(result, CoordinatorCompleted)
                action = result.data.results[0]
                self.assertEqual(action.execution.status, DispatchStatus.FAILED)
                self.assertEqual(
                    action.error.code,
                    ErrorCode.UNSUPPORTED_CAPABILITY,
                )
                self.assertEqual(
                    [call.method for call in fixture.adapter.calls].count(
                        "dispatch_pointer"
                    ),
                    0,
                )

    def test_fresh_preflight_false_omitted_stale_and_mismatched_facts_refuse(self):
        cases = {
            "root_false": ErrorCode.VISUAL_TARGET_STALE,
            "geometry_stale": ErrorCode.VISUAL_GEOMETRY_CHANGED,
            "hit_omitted": ErrorCode.VISUAL_TARGET_STALE,
            "hit_mismatched": ErrorCode.VISUAL_TARGET_STALE,
            "occluded": ErrorCode.VISUAL_TARGET_OCCLUDED,
        }
        for mode, expected_error in cases.items():
            with self.subTest(mode=mode):
                fixture = CoordinatorFixture(Lane.VISUAL)

                def differential_preflight(request):
                    result = fixture.preflight(request)
                    facts = result.facts
                    if mode == "root_false":
                        facts = facts.model_copy(
                            update={
                                "root_exists": False,
                                "current_bounds": UNSET,
                            }
                        )
                    elif mode == "geometry_stale":
                        facts = facts.model_copy(
                            update={
                                "current_bounds": facts.current_bounds.model_copy(
                                    update={"x": facts.current_bounds.x + 100}
                                )
                            }
                        )
                    else:
                        point = facts.points[0]
                        if mode == "hit_omitted":
                            point = point.model_copy(
                                update={"hit_root_id": UNSET}
                            )
                        elif mode == "hit_mismatched":
                            point = point.model_copy(
                                update={
                                    "hit_root_id": (
                                        fixture.reconciler_fixture.identities.new_root_id(
                                            fixture.plan.context.auth.principal_hash
                                        )
                                    )
                                }
                            )
                        else:
                            point = point.model_copy(
                                update={
                                    "occluded": True,
                                    "occluder_class": "window",
                                }
                            )
                        facts = facts.model_copy(update={"points": [point]})
                    return AdapterVisualPreflightResult(facts=facts)

                fixture.adapter.responses[
                    "preflight_visual"
                ] = differential_preflight

                result = fixture.coordinator.execute(
                    fixture.plan,
                    fixture.cancellation,
                )

                action = result.data.results[0]
                self.assertEqual(
                    action.execution.status,
                    DispatchStatus.REFUSED,
                )
                self.assertEqual(action.error.code, expected_error)
                self.assertEqual(
                    [call.method for call in fixture.adapter.calls].count(
                        "dispatch_pointer"
                    ),
                    0,
                )

    def test_drag_preflight_preserves_both_endpoints_and_exact_checks(self):
        fixture = CoordinatorFixture(
            Lane.VISUAL,
            actions=[visual_drag()],
        )

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorCompleted)
        preflight = next(
            call
            for call in fixture.adapter.calls
            if call.method == "preflight_visual"
        ).args[0]
        grounded = fixture.plan.actions[0].grounded_target
        self.assertEqual(
            list(preflight.target.desktop_points),
            [grounded.start.desktop_point, grounded.end.desktop_point],
        )
        self.assertEqual(
            tuple(preflight.target.checks),
            (
                VisualPreflightCheck.ROOT_EXISTS,
                VisualPreflightCheck.ROOT_VISIBLE,
                VisualPreflightCheck.ROOT_NOT_MINIMIZED,
                VisualPreflightCheck.CURRENT_BOUNDS,
                VisualPreflightCheck.INSIDE_ROOT,
                VisualPreflightCheck.HIT_TEST,
                VisualPreflightCheck.NOT_OCCLUDED,
            ),
        )

    def test_real_visual_store_scheduler_successor_and_input_owner_are_drained(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        state_store = VisualStateStore(
            service_instance_id=fixture.identities.service_instance_id,
            clock=fixture.clock,
            limits=StateStoreLimits(
                ttl_ms=60_000,
                global_count=8,
                bytes_max=8_000_000,
            ),
        )
        state_store.put(StateStorePut(record=fixture.record))
        scheduler = BoundedResourceScheduler(
            clock=fixture.clock,
            physical_input=PhysicalInputAuthority(
                clock=fixture.clock.monotonic_ns
            ),
            pending_global_max=8,
            pending_owner_max=4,
            pending_resource_max=4,
            resource_entries_max=16,
            lease_id_factory=lambda: "lease_visual_coordinator_integration",
        )
        scheduler.register_resource(
            ROOT_KEY,
            fixture.root.descriptor.root_id,
            fixture.record.principal_hash,
        )
        scheduler.register_resource(
            DESKTOP_KEY,
            "desktop_visual_coordinator_integration",
        )
        root_registry = RecordingRootRegistry(lookup=fixture.root)
        adapter = RecordingVisualAdapter(
            capabilities=visual_snapshot().capabilities,
            preflight_visual=lambda request: AdapterVisualPreflightResult(
                facts=AdapterPointerPreflightFacts(
                    kind="pointer",
                    root_exists=True,
                    root_visible=True,
                    root_minimized=False,
                    current_bounds=request.target.captured_root_bounds,
                    points=[
                        AdapterPointPreflightFacts(
                            desktop_point=point,
                            inside_root=True,
                            hit_root_id=request.target.root.descriptor.root_id,
                            occluded=False,
                        )
                        for point in request.target.desktop_points
                    ],
                    observed_at=fixture.clock.wall_timestamp(),
                )
            ),
            dispatch_pointer=successful_dispatch(),
        )
        reconciler = StrictReconciler(
            semantic_state_store=fixture.semantic_store,
            visual_state_store=state_store,
            root_registry=root_registry,
            scheduler=scheduler,
            identities=fixture.identities,
            clock=fixture.clock,
            visual=visual_snapshot(),
        )
        capture = VisualSuccessorCapture(
            fixture.record,
            fixture.clock,
            store=state_store,
        )
        successors = BasicSuccessorService(
            clock=fixture.clock,
            semantic_state_store=fixture.semantic_store,
            visual_state_store=state_store,
            visual_capture=capture,
        )
        coordinator = ActionCoordinator(
            reconciler=reconciler,
            scheduler=scheduler,
            semantic_state_store=fixture.semantic_store,
            visual_state_store=state_store,
            identities=fixture.identities,
            clock=fixture.clock,
            successors=successors,
            visual=VisualExecutionBinding(
                provider="synthetic",
                platform=AdapterPlatform.LINUX,
                adapter=adapter,
                preflight=VisualPreflightService(
                    adapter=adapter,
                    config=RuntimeConfig(),
                ),
            ),
        )
        request = ActionTransactionRequest(
            state_id=fixture.record.header.state_id,
            actions=[visual_click()],
        )

        result = coordinator.submit(
            request,
            auth=context(fixture.clock, lane=Lane.VISUAL).auth,
            request_id="req_visual_coordinator_integration",
            trace_id="trace_visual_coordinator_integration",
            cancellation=ManualCancellation(
                "cancel_visual_coordinator_integration",
                clock=fixture.clock,
            ),
        )

        self.assertIsInstance(result, CoordinatorCompleted)
        successor = result.data.final_successor
        self.assertEqual(successor.lane, Lane.VISUAL)
        relations = state_store.relations_from(fixture.record.header.state_id)
        self.assertEqual(
            [item.successor_state_id for item in relations],
            [successor.state_id],
        )
        snapshot = scheduler.snapshot()
        self.assertEqual(snapshot.active_lease_count, 0)
        self.assertEqual(snapshot.physical_token_count, 0)
        self.assertEqual(state_store.diagnostics().retention_holds, 0)

    def test_twenty_actions_run_in_order_with_one_aggregate_owner(self):
        fixture = CoordinatorFixture(
            Lane.VISUAL,
            actions=[visual_click() for _ in range(20)],
        )

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorCompleted)
        self.assertEqual(len(result.data.results), 20)
        self.assertTrue(
            all(
                item.execution.status == DispatchStatus.DISPATCHED
                for item in result.data.results
            )
        )
        self.assertEqual(result.data.stopped_after, 19)
        self.assertEqual(
            [item.after for item in result.data.resource_epochs],
            [20, 20],
        )
        methods = [call.method for call in fixture.scheduler.calls]
        self.assertEqual(methods.count("acquire"), 1)
        self.assertEqual(methods.count("acquire_physical_token"), 1)
        self.assertEqual(methods.count("release_physical_token"), 1)

    def test_each_twenty_action_stopping_index_has_contiguous_not_run_suffix(self):
        refusal = successful_dispatch().model_copy(
            update={
                "call_started": False,
                "call_returned": False,
                "provider_accepted": False,
                "system_pointer_moved": False,
            }
        )
        for failed_index in range(20):
            with self.subTest(failed_index=failed_index):
                fixture = CoordinatorFixture(
                    Lane.VISUAL,
                    actions=[visual_click() for _ in range(20)],
                )
                fixture.adapter.responses["dispatch_pointer"] = [
                    *[
                        successful_dispatch()
                        for _ in range(failed_index)
                    ],
                    refusal,
                ]

                result = fixture.coordinator.execute(
                    fixture.plan,
                    fixture.cancellation,
                )

                statuses = [
                    item.execution.status for item in result.data.results
                ]
                self.assertEqual(
                    statuses[:failed_index],
                    [DispatchStatus.DISPATCHED] * failed_index,
                )
                self.assertEqual(
                    statuses[failed_index],
                    DispatchStatus.NOT_DISPATCHED,
                )
                self.assertEqual(
                    statuses[failed_index + 1 :],
                    [DispatchStatus.NOT_RUN] * (19 - failed_index),
                )
                self.assertEqual(result.data.stopped_after, failed_index)
                self.assertEqual(
                    [call.method for call in fixture.adapter.calls].count(
                        "dispatch_pointer"
                    ),
                    failed_index + 1,
                )

    def test_final_visual_successor_is_same_lane_related_and_attached_once(self):
        fixture = CoordinatorFixture(Lane.VISUAL, visual_successor=True)

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorCompleted)
        successor = result.data.final_successor
        self.assertEqual(successor.lane, Lane.VISUAL)
        self.assertEqual(
            successor.predecessor_state_id,
            fixture.plan.base_state.header.state_id,
        )
        self.assertEqual(successor.visual.diff.status.value, "not_requested")
        self.assertEqual(
            result.data.results[0].successor_state_id,
            successor.state_id,
        )
        self.assertEqual(len(fixture.successor_capture.calls), 1)
        relations = [
            call
            for call in fixture.reconciler_fixture.visual_store.calls
            if call.method == "put_relation"
        ]
        self.assertEqual(len(relations), 1)
        self.assertEqual(
            relations[0].args[0].relation.successor_state_id,
            successor.state_id,
        )

    def test_semantic_success_never_acquires_physical_input(self):
        fixture = CoordinatorFixture(Lane.SEMANTIC)

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorCompleted)
        self.assertEqual(
            result.data.results[0].execution.status,
            DispatchStatus.DISPATCHED,
        )
        self.assertEqual(len(fixture.semantic.calls), 1)
        methods = [call.method for call in fixture.scheduler.calls]
        self.assertNotIn("acquire_physical_token", methods)
        self.assertNotIn("release_physical_token", methods)

    def test_real_semantic_store_scheduler_two_actions_and_successor_leave_no_owner(self):
        self._two_semantic_actions(successor=True)

    def test_a_caller_that_looks_for_itself_gets_no_successor_and_the_root_is_not_read(self):
        self._two_semantic_actions(successor=False)

    def _two_semantic_actions(self, *, successor):
        fixture = SemanticFixture(
            tree=build_ax_tree(
                [build_ax_node(0, states=("enabled", "visible"))]
            ),
            native_look_ttl_ms=120_000,
        )
        base_state = fixture.observe().state
        visual_store = VisualStateStore(
            service_instance_id=fixture.identities.service_instance_id,
            clock=fixture.clock,
            limits=StateStoreLimits(
                ttl_ms=60_000,
                global_count=8,
                bytes_max=8_000_000,
            ),
        )
        root_registry = RecordingRootRegistry(lookup=fixture.root)
        reconciler = StrictReconciler(
            semantic_state_store=fixture.store,
            visual_state_store=visual_store,
            root_registry=root_registry,
            scheduler=fixture.scheduler,
            identities=fixture.identities,
            clock=fixture.clock,
            semantic_worker=SemanticWorkerSnapshot(
                provider="synthetic",
                slot_id=fixture.worker.slot_id,
                generation=fixture.worker.generation,
            ),
        )
        successors = BasicSuccessorService(
            clock=fixture.clock,
            semantic_state_store=fixture.store,
            visual_state_store=visual_store,
            semantic_service=fixture.service,
        )
        coordinator = ActionCoordinator(
            reconciler=reconciler,
            scheduler=fixture.scheduler,
            semantic_state_store=fixture.store,
            visual_state_store=visual_store,
            identities=fixture.identities,
            clock=fixture.clock,
            successors=successors,
            semantic_service=fixture.service,
        )
        request = ActionTransactionRequest(
            state_id=base_state.header.state_id,
            actions=[
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                ),
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                ),
            ],
            successor=successor,
        )
        before = len(fixture.worker.requests)
        cancellation = ManualCancellation(
            "cancel_semantic_coordinator_integration",
            clock=fixture.clock,
        )

        result = coordinator.submit(
            request,
            auth=AuthContext(
                principal_id="semantic-coordinator-test",
                principal_hash=fixture.principal,
                scopes=["computer.act.semantic"],
                token_fingerprint="f" * 16,
            ),
            request_id="req_semantic_coordinator_integration",
            trace_id="trace_semantic_coordinator_integration",
            cancellation=cancellation,
        )

        self.assertIsInstance(result, CoordinatorCompleted)
        self.assertEqual(
            [item.execution.status for item in result.data.results],
            [DispatchStatus.DISPATCHED, DispatchStatus.DISPATCHED],
            result,
        )
        self.assertEqual(
            fixture.scheduler.current_epoch(fixture.resource_key),
            2,
        )
        commands = [item.command.value for item in fixture.worker.requests[before:]]
        relations = fixture.store.relations_from(base_state.header.state_id)
        final = result.data.final_successor
        if successor:
            self.assertEqual(final.lane, Lane.SEMANTIC)
            self.assertEqual(final.predecessor_state_id, base_state.header.state_id)
            self.assertEqual([item.successor_state_id for item in relations], [final.state_id])
        else:
            self.assertIsInstance(final, UnsetType)
            self.assertEqual(list(relations), [])
            self.assertEqual(commands, ['resolve_target', 'dispatch_semantic'] * 2)
            self.assertEqual(list(result.warnings), [])
        scheduler = fixture.scheduler.snapshot()
        self.assertEqual(scheduler.active_lease_count, 0)
        self.assertEqual(scheduler.physical_token_count, 0)
        self.assertEqual(fixture.store.diagnostics().retention_holds, 0)

    def test_expired_held_semantic_base_dispatches_and_relates_successor(self):
        fixture = SemanticFixture(
            tree=build_ax_tree(
                [build_ax_node(0, states=("enabled", "visible"))]
            ),
            native_look_ttl_ms=120_000,
        )
        base_state = fixture.observe().state
        visual_store = VisualStateStore(
            service_instance_id=fixture.identities.service_instance_id,
            clock=fixture.clock,
            limits=StateStoreLimits(
                ttl_ms=60_000,
                global_count=8,
                bytes_max=8_000_000,
            ),
        )
        reconciler = StrictReconciler(
            semantic_state_store=fixture.store,
            visual_state_store=visual_store,
            root_registry=RecordingRootRegistry(lookup=fixture.root),
            scheduler=fixture.scheduler,
            identities=fixture.identities,
            clock=fixture.clock,
            semantic_worker=SemanticWorkerSnapshot(
                provider="synthetic",
                slot_id=fixture.worker.slot_id,
                generation=fixture.worker.generation,
            ),
        )
        successors = BasicSuccessorService(
            clock=fixture.clock,
            semantic_state_store=fixture.store,
            visual_state_store=visual_store,
            semantic_service=fixture.service,
        )

        relations_before_hold_release = []

        def expire_after_hold(event):
            if event.stage == CoordinatorStage.LEASE_ACQUIRE:
                fixture.clock.advance_ms(60_001)
            elif event.stage == CoordinatorStage.RETENTION_RELEASE:
                relations_before_hold_release.extend(
                    fixture.store.relations_from(base_state.header.state_id)
                )

        coordinator = ActionCoordinator(
            reconciler=reconciler,
            scheduler=fixture.scheduler,
            semantic_state_store=fixture.store,
            visual_state_store=visual_store,
            identities=fixture.identities,
            clock=fixture.clock,
            successors=successors,
            semantic_service=fixture.service,
            stage_observer=expire_after_hold,
        )
        request = ActionTransactionRequest(
            state_id=base_state.header.state_id,
            actions=[
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                )
            ],
            deadline_ms=120_000,
        )

        result = coordinator.submit(
            request,
            auth=AuthContext(
                principal_id="semantic-held-coordinator-test",
                principal_hash=fixture.principal,
                scopes=["computer.act.semantic"],
                token_fingerprint="f" * 16,
            ),
            request_id="req_semantic_held_expiry",
            trace_id="trace_semantic_held_expiry",
            cancellation=ManualCancellation(
                "cancel_semantic_held_expiry",
                clock=fixture.clock,
            ),
        )

        self.assertIsInstance(result, CoordinatorCompleted)
        self.assertEqual(
            result.data.results[0].execution.status,
            DispatchStatus.DISPATCHED,
            result,
        )
        successor = result.data.final_successor
        self.assertEqual(successor.predecessor_state_id, base_state.header.state_id)
        self.assertEqual(
            [relation.successor_state_id for relation in relations_before_hold_release],
            [successor.state_id],
        )
        self.assertEqual(fixture.store.relations_from(base_state.header.state_id), ())
        self.assertEqual(fixture.store.diagnostics().retention_holds, 0)

    def test_failed_second_action_preserves_prefix_and_marks_suffix_not_run(self):
        fixture = CoordinatorFixture(
            Lane.VISUAL,
            actions=[visual_click(), visual_click(), visual_click()],
        )
        fixture.adapter.responses["dispatch_pointer"] = [
            successful_dispatch(),
            AdapterDispatchResult(
                path_name="synthetic:synthetic-pointer:click",
                call_started=False,
                call_returned=False,
                provider_accepted=False,
                cleanup_status=CleanupStatus.NOT_NEEDED,
                emitted_event_count=0,
                emitted_events=[],
                emitted_events_truncated=False,
                system_pointer_moved=False,
            ),
        ]

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorCompleted)
        self.assertEqual(
            [item.execution.status for item in result.data.results],
            [
                DispatchStatus.DISPATCHED,
                DispatchStatus.NOT_DISPATCHED,
                DispatchStatus.NOT_RUN,
            ],
        )
        self.assertEqual(result.data.stopped_after, 1)
        self.assertEqual(result.data.stop_reason, "not_dispatched")
        self.assertEqual(
            [call.method for call in fixture.adapter.calls].count(
                "dispatch_pointer"
            ),
            2,
        )

    def test_successor_after_earlier_mutation_is_not_attributed_to_failed_action(self):
        fixture = CoordinatorFixture(
            Lane.VISUAL,
            actions=[visual_click(), visual_click(), visual_click()],
            visual_successor=True,
        )
        fixture.adapter.responses["dispatch_pointer"] = [
            successful_dispatch(),
            AdapterDispatchResult(
                path_name="synthetic:synthetic-pointer:click",
                call_started=False,
                call_returned=False,
                provider_accepted=False,
                cleanup_status=CleanupStatus.NOT_NEEDED,
                emitted_event_count=0,
                emitted_events=[],
                emitted_events_truncated=False,
                system_pointer_moved=False,
            ),
        ]

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorCompleted)
        self.assertFalse(isinstance(result.data.final_successor, UnsetType))
        self.assertTrue(
            all(
                isinstance(item.successor, UnsetType)
                for item in result.data.results
            )
        )

    def test_malformed_scheduler_grant_stops_before_input_or_adapter(self):
        fixture = CoordinatorFixture(Lane.VISUAL)
        grant = fixture.scheduler.responses["acquire"]
        fixture.scheduler.responses["acquire"] = grant.model_copy(
            update={"epochs": list(reversed(grant.epochs))}
        )

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorRejected)
        self.assertEqual(result.error.code, ErrorCode.INTERNAL_ERROR)
        methods = [call.method for call in fixture.scheduler.calls]
        self.assertNotIn("acquire_physical_token", methods)
        self.assertEqual(methods.count("release"), 1)
        self.assertEqual(fixture.adapter.calls, [])

    def test_planned_hit_test_failure_code_is_authoritative(self):
        fixture = CoordinatorFixture(Lane.VISUAL)

        def wrong_root(request):
            target = request.target
            return AdapterVisualPreflightResult(
                facts=AdapterPointerPreflightFacts(
                    kind="pointer",
                    root_exists=True,
                    root_visible=True,
                    root_minimized=False,
                    current_bounds=target.captured_root_bounds,
                    points=[
                        AdapterPointPreflightFacts(
                            desktop_point=point,
                            inside_root=True,
                            hit_root_id="root_other",
                            occluded=False,
                        )
                        for point in target.desktop_points
                    ],
                    observed_at=fixture.clock.wall_timestamp(),
                )
            )

        fixture.adapter.responses["preflight_visual"] = wrong_root

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorCompleted)
        action = result.data.results[0]
        self.assertEqual(action.execution.status, DispatchStatus.REFUSED)
        self.assertEqual(action.error.code, ErrorCode.VISUAL_TARGET_STALE)
        self.assertNotIn(
            "dispatch_pointer",
            [call.method for call in fixture.adapter.calls],
        )

    def test_retention_expiry_stops_before_scheduler_or_adapter(self):
        fixture = CoordinatorFixture(Lane.VISUAL)
        fixture.reconciler_fixture.visual_store.responses["hold_retention"] = (
            StateRetentionUnavailable(StateMissingReason.EXPIRED)
        )
        calls_before = len(fixture.scheduler.calls)

        result = fixture.coordinator.execute(fixture.plan, fixture.cancellation)

        self.assertIsInstance(result, CoordinatorRejected)
        self.assertEqual(result.error.code, ErrorCode.STATE_EXPIRED)
        self.assertEqual(len(fixture.scheduler.calls), calls_before)
        self.assertEqual(fixture.adapter.calls, [])


if __name__ == "__main__":
    unittest.main()
