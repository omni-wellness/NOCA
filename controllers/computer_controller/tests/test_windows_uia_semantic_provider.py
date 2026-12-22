from __future__ import annotations

import pickle
import platform
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

from computer_controller.contracts.actions import (
    ClickAction,
    CollapseAction,
    DecrementAction,
    ExpandAction,
    FocusAction,
    IncrementAction,
    InvokeAction,
    ScrollAction,
    ScrollDirection,
    SelectAction,
    SetTextAction,
    SetValueAction,
)
from computer_controller.contracts.base import CONTRACT_VERSION, UnsetType
from computer_controller.contracts.roots import NativeRootDescriptor, RootCapability
from computer_controller.contracts.scalars import MouseButton, Rect, RootKind
from computer_controller.contracts.states import (
    ProtectedFieldState,
    SemanticActionName,
    SemanticView,
    TruncationReason,
)
from computer_controller.contracts.stores import NativeLookOwner
from computer_controller.contracts.targets import SemanticRefTarget
from computer_controller.contracts.testing.semantic_conformance import (
    SemanticProviderConformanceMixin,
)
from computer_controller.contracts.workers import (
    AxCommand,
    AxDispatchSemanticPayload,
    AxEnumerateRootsPayload,
    AxObserveSemanticPayload,
    AxProbePayload,
    AxReleaseLookPayload,
    AxRequestEnvelope,
    AxResolveTargetPayload,
    AxWorkerErrorCode,
    NativeElementLocator,
    NativeRootLocator,
)
from computer_controller.platforms.windows.semantic import (
    WINDOWS_UIA_PROVIDER,
    ComtypesUiaBackend,
    UiaChildren,
    UiaElementInfo,
    UiaFocusState,
    UiaPattern,
    UiaTextValue,
    WindowsUiaDeadlineExceeded,
    WindowsUiaNativeError,
    WindowsUiaSemanticWorker,
    _window_provider_identity,
    _windows_process_generation,
    windows_uia_semantic_handler_factory,
)


@dataclass
class FakeUiaElement:
    identity: str
    control_type: str
    name: str | None = None
    description: str | None = None
    automation_id: str | None = None
    class_name: str | None = None
    hwnd: int | None = None
    process_id: int = 1234
    enabled: bool = True
    focusable: bool = False
    focused: bool = False
    offscreen: bool = False
    password: bool = False
    bounds: tuple[float, float, float, float] | None = (1, 2, 30, 40)
    patterns: set[UiaPattern] = field(default_factory=set)
    read_only: set[UiaPattern] = field(default_factory=set)
    children: list["FakeUiaElement"] = field(default_factory=list)
    text: str | None = None
    value: object = None
    pattern_states: dict[UiaPattern, object] = field(default_factory=dict)


class FakeWindowsUiaBackend:
    def __init__(self, root: FakeUiaElement, *, ready: bool = True) -> None:
        self.root = root
        self.ready = ready
        self.closed = False
        self.calls: list[tuple] = []
        self.performed: list[tuple] = []
        self.failures: dict[str, WindowsUiaNativeError] = {}
        self.readback_failure = False

    def is_ready(self, deadline_ns: int | None = None) -> bool:
        self._fail("is_ready")
        return self.ready and not self.closed

    def close(self) -> None:
        self.closed = True

    def enumerate_roots(
        self,
        *,
        pid: int | None,
        include_transient: bool,
        deadline_ns: int,
    ) -> tuple[NativeRootDescriptor, ...]:
        self.calls.append(("enumerate_roots", pid, include_transient))
        self._fail("enumerate_roots")
        roots: list[NativeRootDescriptor] = []
        if pid is None:
            roots.append(
                NativeRootDescriptor(
                    provider=WINDOWS_UIA_PROVIDER,
                    provider_identity="uia:desktop",
                    native_surface_identity="desktop",
                    kind=RootKind.DESKTOP,
                    bounds=Rect(x=0, y=0, width=1920, height=1080),
                    active=True,
                    focused=False,
                    transient=False,
                    capabilities=[
                        RootCapability.SEMANTIC_OBSERVE,
                        RootCapability.SEMANTIC_ACTION,
                    ],
                )
            )
        candidates = self.root.children or [self.root]
        for element in candidates:
            if element.hwnd is None or (pid is not None and element.process_id != pid):
                continue
            transient = element.class_name in {"#32768", "#32770"}
            if transient and not include_transient:
                continue
            info = self.info(element, deadline_ns)
            roots.append(
                NativeRootDescriptor(
                    provider=WINDOWS_UIA_PROVIDER,
                    provider_identity=_window_provider_identity(
                        element.hwnd, info.runtime_id
                    ),
                    native_surface_identity=f"window:{element.hwnd}",
                    pid=element.process_id,
                    process_generation=5678,
                    kind=(
                        RootKind.MENU
                        if element.class_name == "#32768"
                        else RootKind.DIALOG
                        if element.class_name == "#32770"
                        else RootKind.WINDOW
                    ),
                    title=element.name or "",
                    bounds=Rect(x=1, y=2, width=30, height=40),
                    active=element.focused,
                    focused=element.focused,
                    transient=transient,
                    capabilities=[
                        RootCapability.SEMANTIC_OBSERVE,
                        RootCapability.SEMANTIC_ACTION,
                    ],
                )
            )
        return tuple(roots)

    def resolve_root(self, root: NativeRootLocator, deadline_ns: int) -> object:
        self.calls.append(("resolve_root", root.native_surface_identity))
        self._fail("resolve_root")
        if root.provider != WINDOWS_UIA_PROVIDER:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.ROOT_NOT_FOUND,
                category="fake_root_not_found",
                message="fake root not found",
            )
        return self.root

    def info(self, element: object, deadline_ns: int) -> UiaElementInfo:
        assert isinstance(element, FakeUiaElement)
        self.calls.append(("info", element.identity))
        self._fail("info")
        return UiaElementInfo(
            control_type=element.control_type,
            name=element.name,
            description=element.description,
            automation_id=element.automation_id,
            class_name=element.class_name,
            native_window_handle=element.hwnd,
            process_id=element.process_id,
            runtime_id=(42, hash(element.identity) & 0xFFFF),
            enabled=element.enabled,
            focusable=element.focusable,
            focused=element.focused,
            offscreen=element.offscreen,
            password=element.password,
            bounds=element.bounds,
        )

    def children(self, element: object, limit: int, deadline_ns: int) -> UiaChildren:
        assert isinstance(element, FakeUiaElement)
        self.calls.append(("children", element.identity, limit))
        self._fail("children")
        values = tuple(element.children[:limit])
        return UiaChildren(values=values, total_count=len(element.children))

    def patterns(self, element: object, deadline_ns: int) -> frozenset[UiaPattern]:
        assert isinstance(element, FakeUiaElement)
        self.calls.append(("patterns", element.identity))
        self._fail("patterns")
        return frozenset(element.patterns)

    def pattern_read_only(
        self, element: object, pattern: UiaPattern, deadline_ns: int
    ) -> bool:
        assert isinstance(element, FakeUiaElement)
        self._fail("pattern_read_only")
        return pattern in element.read_only

    def text(self, element: object, limit: int, deadline_ns: int) -> UiaTextValue:
        assert isinstance(element, FakeUiaElement)
        self.calls.append(("text", element.identity, limit))
        self._fail("text")
        if element.text is None:
            return UiaTextValue(supported=False)
        return UiaTextValue(
            supported=True,
            value=element.text[:limit],
            truncated=len(element.text) > limit,
        )

    def value(self, element: object, deadline_ns: int) -> object:
        assert isinstance(element, FakeUiaElement)
        self.calls.append(("value", element.identity))
        self._fail("value")
        if self.readback_failure:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.NATIVE_ERROR,
                category="fake_readback_failure",
                message="fake readback failed",
            )
        return element.value

    def pattern_state(
        self, element: object, pattern: UiaPattern, deadline_ns: int
    ) -> object:
        assert isinstance(element, FakeUiaElement)
        self.calls.append(("pattern_state", element.identity, pattern))
        self._fail("pattern_state")
        if pattern == UiaPattern.SCROLL:
            return element.pattern_states.get(pattern, (True, True))
        if pattern == UiaPattern.RANGE_VALUE:
            return element.pattern_states.get(pattern, 1.0)
        return element.pattern_states.get(pattern)

    def focus_state(self, element: object, deadline_ns: int) -> UiaFocusState:
        assert isinstance(element, FakeUiaElement)
        self.calls.append(("focus_state", element.identity))
        self._fail("focus_state")
        return UiaFocusState(
            enabled=element.enabled,
            focusable=element.focusable,
            focused=element.focused,
        )

    def is_protected(self, element: object, deadline_ns: int) -> bool:
        assert isinstance(element, FakeUiaElement)
        self.calls.append(("is_protected", element.identity))
        self._fail("is_protected")
        return element.password

    def perform(
        self,
        element: object,
        pattern: UiaPattern | None,
        operation: SemanticActionName,
        argument: object,
        deadline_ns: int,
    ) -> None:
        assert isinstance(element, FakeUiaElement)
        self.calls.append(("perform", element.identity, pattern, operation, argument))
        self._fail("perform")
        self.performed.append((element.identity, pattern, operation, argument))
        if operation == SemanticActionName.FOCUS:
            element.focused = True
        elif operation == SemanticActionName.SET_TEXT:
            element.text = str(argument)
            element.value = str(argument)
        elif operation == SemanticActionName.SET_VALUE:
            element.value = argument
        elif operation == SemanticActionName.INCREMENT:
            element.value = float(element.value or 0) + int(argument)
        elif operation == SemanticActionName.DECREMENT:
            element.value = float(element.value or 0) - int(argument)
        elif operation == SemanticActionName.SELECT:
            element.pattern_states[UiaPattern.SELECTION_ITEM] = True
        elif operation == SemanticActionName.EXPAND:
            element.pattern_states[UiaPattern.EXPAND_COLLAPSE] = 1
        elif operation == SemanticActionName.COLLAPSE:
            element.pattern_states[UiaPattern.EXPAND_COLLAPSE] = 0

    def _fail(self, operation: str) -> None:
        failure = self.failures.get(operation)
        if failure is not None:
            raise failure


def semantic_root() -> NativeRootLocator:
    return NativeRootLocator(
        provider=WINDOWS_UIA_PROVIDER,
        provider_generation=1,
        provider_identity=_window_provider_identity(100, (42, 100)),
        native_surface_identity="window:100",
        pid=1234,
        process_generation=5678,
    )


def button() -> FakeUiaElement:
    return FakeUiaElement(
        identity="button-save",
        control_type="ControlType.Button",
        name="Save",
        automation_id="saveButton",
        focusable=True,
        patterns={UiaPattern.INVOKE},
    )


def worker_for(
    root: FakeUiaElement,
    *,
    ready: bool = True,
    looks_max: int = 8,
    monotonic_ns=lambda: 0,
):
    backend = FakeWindowsUiaBackend(root, ready=ready)
    return (
        WindowsUiaSemanticWorker(
            generation=1,
            backend=backend,
            monotonic_ns=monotonic_ns,
            looks_max=looks_max,
        ),
        backend,
    )


def request(command: AxCommand, payload, suffix: str, *, deadline: int = 10**20):
    return AxRequestEnvelope(
        contract_version=CONTRACT_VERSION,
        request_id=f"req_win_{suffix}",
        command=command,
        absolute_deadline_monotonic_ns=deadline,
        worker_generation=1,
        payload=payload,
    )


def observe(
    worker: WindowsUiaSemanticWorker,
    *,
    suffix: str = "observe",
    retain: bool = True,
    max_nodes: int = 100,
    max_depth: int = 20,
    name_limit: int = 128,
    description_limit: int = 256,
    value_limit: int = 256,
):
    return worker.send(
        request(
            AxCommand.OBSERVE_SEMANTIC,
            AxObserveSemanticPayload(
                root=semantic_root(),
                view=SemanticView.TREE,
                roles=[],
                states=[],
                retain_look=retain,
                max_nodes=max_nodes,
                max_depth=max_depth,
                name_limit=name_limit,
                description_limit=description_limit,
                value_limit=value_limit,
                context_name_limit=128,
            ),
            suffix,
        )
    )


def owner_and_element(response, index: int = 0):
    tree = response.data
    node = tree.nodes[index]
    owner = NativeLookOwner(
        look_id=tree.look_id,
        owner_slot_id=0,
        owner_worker_generation=1,
        provider_generation=1,
        root_id="root_win_test",
        root_generation=1,
        resource_epoch=0,
    )
    element = NativeElementLocator(
        look_id=tree.look_id,
        native_element_token=node.native_element_token,
        provider_node_identity=node.provider_node_identity,
    )
    return owner, element


def dispatch(worker, owner, element, action, suffix):
    return worker.send(
        request(
            AxCommand.DISPATCH_SEMANTIC,
            AxDispatchSemanticPayload(
                transaction_id=f"txn_win_{suffix}",
                action_index=0,
                owner=owner,
                element=element,
                action=action,
            ),
            suffix,
        )
    )


class WindowsUiaSemanticProviderTests(
    SemanticProviderConformanceMixin, unittest.TestCase
):
    def make_semantic_provider_client(self):
        root = FakeUiaElement(
            identity="window",
            control_type="ControlType.Window",
            children=[button()],
        )
        worker, _ = worker_for(root)
        return worker

    def semantic_provider_root(self) -> NativeRootLocator:
        return semantic_root()

    def test_root_enumeration_is_pid_filtered_without_application_aliases(self):
        first = FakeUiaElement(
            "window-one",
            "ControlType.Window",
            name="First",
            hwnd=100,
            process_id=1234,
        )
        second = FakeUiaElement(
            "window-two",
            "ControlType.Window",
            name="Second",
            hwnd=200,
            process_id=5678,
        )
        transient = FakeUiaElement(
            "dialog",
            "ControlType.Window",
            name="Dialog",
            class_name="#32770",
            hwnd=300,
            process_id=1234,
        )
        worker, _ = worker_for(
            FakeUiaElement(
                "desktop",
                "ControlType.Pane",
                children=[first, second, transient],
            )
        )

        filtered = worker.send(
            request(
                AxCommand.ENUMERATE_ROOTS,
                AxEnumerateRootsPayload(
                    provider=WINDOWS_UIA_PROVIDER,
                    include_transient=False,
                    pid=1234,
                ),
                "enumerate_pid",
            )
        )
        complete = worker.send(
            request(
                AxCommand.ENUMERATE_ROOTS,
                AxEnumerateRootsPayload(
                    provider=WINDOWS_UIA_PROVIDER,
                    include_transient=True,
                ),
                "enumerate_all",
            )
        )

        self.assertTrue(filtered.ok, filtered.error)
        self.assertEqual(filtered.data.provider_generation, 1)
        self.assertEqual(
            [root.native_surface_identity for root in filtered.data.roots],
            ["window:100"],
        )
        self.assertEqual(filtered.data.roots[0].kind, RootKind.WINDOW)
        self.assertNotIn(
            "application:",
            " ".join(root.native_surface_identity for root in complete.data.roots),
        )
        self.assertEqual(
            {root.native_surface_identity for root in complete.data.roots},
            {"desktop", "window:100", "window:200", "window:300"},
        )
        dialog = next(
            root
            for root in complete.data.roots
            if root.native_surface_identity == "window:300"
        )
        self.assertEqual(dialog.kind, RootKind.DIALOG)
        self.assertTrue(dialog.transient)

    def test_pid_filter_returns_all_matches_instead_of_choosing_one(self):
        worker, _ = worker_for(
            FakeUiaElement(
                "desktop",
                "ControlType.Pane",
                children=[
                    FakeUiaElement(
                        "first", "ControlType.Window", hwnd=100, process_id=1234
                    ),
                    FakeUiaElement(
                        "second", "ControlType.Window", hwnd=200, process_id=1234
                    ),
                ],
            )
        )

        result = worker.send(
            request(
                AxCommand.ENUMERATE_ROOTS,
                AxEnumerateRootsPayload(
                    provider=WINDOWS_UIA_PROVIDER,
                    include_transient=False,
                    pid=1234,
                ),
                "enumerate_ambiguous_pid",
            )
        )

        self.assertTrue(result.ok, result.error)
        self.assertEqual(
            [root.native_surface_identity for root in result.data.roots],
            ["window:100", "window:200"],
        )

    def test_observation_rejects_an_old_provider_generation(self):
        worker, backend = worker_for(button())
        payload = AxObserveSemanticPayload(
            root=semantic_root().model_copy(update={"provider_generation": 2}),
            view=SemanticView.TREE,
            roles=[],
            states=[],
            retain_look=False,
            max_nodes=100,
            max_depth=20,
            name_limit=128,
            description_limit=256,
            value_limit=256,
            context_name_limit=128,
        )

        result = worker.send(
            request(AxCommand.OBSERVE_SEMANTIC, payload, "old_provider_generation")
        )

        self.assertFalse(result.ok)
        self.assertEqual(result.error.code, AxWorkerErrorCode.ROOT_NOT_FOUND)
        self.assertEqual(result.error.category, "uia_provider_generation_changed")
        self.assertNotIn(("resolve_root", "window:100"), backend.calls)

    def test_pattern_capabilities_are_not_inferred_from_control_type(self):
        inert_button = FakeUiaElement("inert", "ControlType.Button", name="Inert")
        worker, backend = worker_for(inert_button)

        node = observe(worker).data.nodes[0]

        self.assertEqual(node.role, "button")
        self.assertEqual(node.actions, [])
        self.assertFalse(any(call[0] == "perform" for call in backend.calls))

    def test_focus_requires_explicit_enabled_and_focusable_properties(self):
        for enabled, focusable in (
            (None, True),
            (True, None),
            (False, True),
            (True, False),
        ):
            with self.subTest(enabled=enabled, focusable=focusable):
                target = FakeUiaElement(
                    "focus",
                    "ControlType.Edit",
                    enabled=enabled,
                    focusable=focusable,
                )
                worker, _ = worker_for(target)

                node = observe(worker).data.nodes[0]

                self.assertNotIn(SemanticActionName.FOCUS, node.actions)

    def test_focus_authority_is_rechecked_before_native_mutation(self):
        target = FakeUiaElement(
            "focus",
            "ControlType.Edit",
            enabled=True,
            focusable=True,
        )
        worker, backend = worker_for(target)
        observed = observe(worker)
        owner, element = owner_and_element(observed)
        target.enabled = False

        result = dispatch(
            worker,
            owner,
            element,
            FocusAction(action="focus", target=SemanticRefTarget(ref="@e1")),
            "focus_became_disabled",
        )

        self.assertFalse(result.ok)
        self.assertEqual(result.error.code, AxWorkerErrorCode.OPERATION_UNSUPPORTED)
        self.assertEqual(result.error.category, "uia_focus_not_authorized")
        self.assertFalse(result.native_call_started)
        self.assertFalse(result.native_call_completed)
        self.assertEqual(backend.performed, [])

    def test_bounded_topology_and_field_truncation_are_reported(self):
        leaf = FakeUiaElement(
            "leaf",
            "ControlType.Text",
            name="abcdef",
            description="description-long",
        )
        root = FakeUiaElement(
            "root", "ControlType.Window", children=[leaf, button()]
        )
        worker, _ = worker_for(root)

        response = observe(
            worker,
            max_nodes=2,
            name_limit=3,
            description_limit=4,
        )

        self.assertTrue(response.ok)
        self.assertEqual(len(response.data.nodes), 2)
        self.assertTrue(response.data.truncated)
        self.assertEqual(response.data.truncation_reason, TruncationReason.NODE_LIMIT)
        self.assertEqual(response.data.frontier_indices, [0])
        self.assertEqual(response.data.nodes[1].name.value, "abc")
        self.assertTrue(response.data.nodes[1].name.truncated)

    def test_depth_limit_preserves_parent_frontier(self):
        grandchild = FakeUiaElement("grandchild", "ControlType.Text")
        child = FakeUiaElement(
            "child", "ControlType.Group", children=[grandchild]
        )
        root = FakeUiaElement("root", "ControlType.Window", children=[child])
        worker, _ = worker_for(root)

        result = observe(worker, max_depth=1).data

        self.assertEqual(len(result.nodes), 2)
        self.assertEqual(result.truncation_reason, TruncationReason.DEPTH_LIMIT)
        self.assertEqual(result.frontier_indices, [1])

    def test_password_suppresses_reads_and_mutation_capabilities(self):
        password = FakeUiaElement(
            "password",
            "ControlType.Edit",
            name="Password",
            password=True,
            patterns={UiaPattern.VALUE, UiaPattern.RANGE_VALUE},
            pattern_states={UiaPattern.RANGE_VALUE: 1.0},
            text="do-not-export",
            value="do-not-export",
        )
        worker, backend = worker_for(password)

        node = observe(worker).data.nodes[0]

        self.assertTrue(node.protected)
        self.assertEqual(node.text.status, ProtectedFieldState.REDACTED)
        self.assertEqual(node.value.status, ProtectedFieldState.REDACTED)
        for action in (
            SemanticActionName.SET_TEXT,
            SemanticActionName.SET_VALUE,
            SemanticActionName.INCREMENT,
            SemanticActionName.DECREMENT,
        ):
            with self.subTest(action=action):
                self.assertNotIn(action, node.actions)
        self.assertFalse(any(call[0] in {"text", "value"} for call in backend.calls))

    def test_password_rejects_all_value_mutations_before_native_call(self):
        password = FakeUiaElement(
            "password",
            "ControlType.Edit",
            name="Password",
            password=True,
            patterns={UiaPattern.VALUE, UiaPattern.RANGE_VALUE},
            pattern_states={UiaPattern.RANGE_VALUE: 1.0},
            text="do-not-change",
            value=10,
        )
        worker, backend = worker_for(password)
        response = observe(worker)
        owner, element = owner_and_element(response)
        actions = (
            SetTextAction(
                action="set_text",
                target=SemanticRefTarget(ref="@e1"),
                text="changed",
            ),
            SetValueAction(
                action="set_value",
                target=SemanticRefTarget(ref="@e1"),
                value=20,
            ),
            IncrementAction(
                action="increment",
                target=SemanticRefTarget(ref="@e1"),
                amount=1,
            ),
            DecrementAction(
                action="decrement",
                target=SemanticRefTarget(ref="@e1"),
                amount=1,
            ),
        )

        for index, action in enumerate(actions):
            with self.subTest(action=action.action):
                result = dispatch(
                    worker,
                    owner,
                    element,
                    action,
                    f"protected_value_{index}",
                )
                self.assertFalse(result.ok)
                self.assertEqual(result.error.code, AxWorkerErrorCode.PROTECTED_VALUE)
                self.assertFalse(result.native_call_started)
                self.assertFalse(result.native_call_completed)
                self.assertEqual(backend.performed, [])
                self.assertEqual(password.text, "do-not-change")
                self.assertEqual(password.value, 10)

    def test_password_transition_is_rechecked_before_value_mutation(self):
        target = FakeUiaElement(
            "dynamic-password",
            "ControlType.Edit",
            password=False,
            patterns={UiaPattern.VALUE, UiaPattern.RANGE_VALUE},
            pattern_states={UiaPattern.RANGE_VALUE: 1.0},
            text="do-not-change",
            value=10,
        )
        worker, backend = worker_for(target)
        response = observe(worker)
        owner, element = owner_and_element(response)
        self.assertFalse(response.data.nodes[0].protected)
        target.password = True
        actions = (
            SetTextAction(
                action="set_text",
                target=SemanticRefTarget(ref="@e1"),
                text="changed",
            ),
            SetValueAction(
                action="set_value",
                target=SemanticRefTarget(ref="@e1"),
                value=20,
            ),
            IncrementAction(
                action="increment",
                target=SemanticRefTarget(ref="@e1"),
                amount=1,
            ),
            DecrementAction(
                action="decrement",
                target=SemanticRefTarget(ref="@e1"),
                amount=1,
            ),
        )

        for index, action in enumerate(actions):
            with self.subTest(action=action.action):
                result = dispatch(
                    worker,
                    owner,
                    element,
                    action,
                    f"dynamic_protected_value_{index}",
                )
                self.assertFalse(result.ok)
                self.assertEqual(result.error.code, AxWorkerErrorCode.PROTECTED_VALUE)
                self.assertFalse(result.native_call_started)
                self.assertFalse(result.native_call_completed)
                self.assertEqual(backend.performed, [])
                self.assertEqual(target.text, "do-not-change")
                self.assertEqual(target.value, 10)

    def test_read_only_patterns_do_not_advertise_mutation(self):
        element = FakeUiaElement(
            "readonly",
            "ControlType.Edit",
            patterns={UiaPattern.VALUE, UiaPattern.RANGE_VALUE},
            read_only={UiaPattern.VALUE, UiaPattern.RANGE_VALUE},
        )
        worker, _ = worker_for(element)

        actions = observe(worker).data.nodes[0].actions

        self.assertNotIn(SemanticActionName.SET_TEXT, actions)
        self.assertNotIn(SemanticActionName.SET_VALUE, actions)
        self.assertNotIn(SemanticActionName.INCREMENT, actions)

    def test_leaf_and_zero_step_patterns_do_not_overadvertise(self):
        leaf = FakeUiaElement(
            "leaf",
            "ControlType.TreeItem",
            patterns={UiaPattern.EXPAND_COLLAPSE, UiaPattern.RANGE_VALUE},
            pattern_states={
                UiaPattern.EXPAND_COLLAPSE: 3,
                UiaPattern.RANGE_VALUE: 0.0,
            },
        )
        worker, _ = worker_for(leaf)

        actions = observe(worker).data.nodes[0].actions

        self.assertNotIn(SemanticActionName.EXPAND, actions)
        self.assertNotIn(SemanticActionName.COLLAPSE, actions)
        self.assertNotIn(SemanticActionName.PRESS, actions)
        self.assertIn(SemanticActionName.SET_VALUE, actions)
        self.assertNotIn(SemanticActionName.INCREMENT, actions)
        self.assertNotIn(SemanticActionName.DECREMENT, actions)

    def test_multivalued_toggle_and_expansion_states_are_preserved(self):
        cases = (
            (UiaPattern.TOGGLE, 0, "unchecked"),
            (UiaPattern.TOGGLE, 1, "checked"),
            (UiaPattern.TOGGLE, 2, "indeterminate"),
            (UiaPattern.EXPAND_COLLAPSE, 0, "collapsed"),
            (UiaPattern.EXPAND_COLLAPSE, 1, "expanded"),
            (UiaPattern.EXPAND_COLLAPSE, 2, "partially_expanded"),
            (UiaPattern.EXPAND_COLLAPSE, 3, "leaf"),
        )
        mapped_states = {
            "unchecked",
            "checked",
            "indeterminate",
            "collapsed",
            "expanded",
            "partially_expanded",
            "leaf",
        }
        for pattern, native_state, expected in cases:
            with self.subTest(pattern=pattern, native_state=native_state):
                target = FakeUiaElement(
                    f"{pattern.value}-{native_state}",
                    "ControlType.Custom",
                    patterns={pattern},
                    pattern_states={pattern: native_state},
                )
                worker, _ = worker_for(target)

                states = set(observe(worker).data.nodes[0].states)

                self.assertEqual(states & mapped_states, {expected})

    def test_scroll_directions_follow_current_pattern_state(self):
        vertical = FakeUiaElement(
            "vertical",
            "ControlType.Pane",
            patterns={UiaPattern.SCROLL},
            pattern_states={UiaPattern.SCROLL: (False, True)},
        )
        worker, _ = worker_for(vertical)

        actions = observe(worker).data.nodes[0].actions

        self.assertIn(SemanticActionName.SCROLL_UP, actions)
        self.assertIn(SemanticActionName.SCROLL_DOWN, actions)
        self.assertNotIn(SemanticActionName.SCROLL_LEFT, actions)
        self.assertNotIn(SemanticActionName.SCROLL_RIGHT, actions)

    def test_invoke_toggle_selection_and_expand_patterns_ground_press(self):
        for pattern in (
            UiaPattern.INVOKE,
            UiaPattern.TOGGLE,
            UiaPattern.SELECTION_ITEM,
            UiaPattern.EXPAND_COLLAPSE,
        ):
            with self.subTest(pattern=pattern.value):
                target = FakeUiaElement(
                    pattern.value,
                    "ControlType.Button",
                    patterns={pattern},
                )
                worker, backend = worker_for(target)
                response = observe(worker)
                owner, element = owner_and_element(response)
                result = dispatch(
                    worker,
                    owner,
                    element,
                    ClickAction(
                        action="click",
                        target=SemanticRefTarget(ref="@e1"),
                    ),
                    f"press_{pattern.value}",
                )

                self.assertTrue(result.ok, result.error)
                self.assertEqual(result.data.provider_operation, SemanticActionName.PRESS)
                self.assertEqual(backend.performed[-1][1], pattern)

    def test_pattern_specific_actions_and_readback(self):
        text = FakeUiaElement(
            "text",
            "ControlType.Edit",
            patterns={UiaPattern.VALUE},
            value="before",
            text="before",
        )
        range_value = FakeUiaElement(
            "range",
            "ControlType.Slider",
            patterns={UiaPattern.RANGE_VALUE},
            value=2,
        )
        item = FakeUiaElement(
            "item",
            "ControlType.ListItem",
            patterns={UiaPattern.SELECTION_ITEM},
            pattern_states={UiaPattern.SELECTION_ITEM: False},
        )
        expansion = FakeUiaElement(
            "expansion",
            "ControlType.TreeItem",
            patterns={UiaPattern.EXPAND_COLLAPSE},
            pattern_states={UiaPattern.EXPAND_COLLAPSE: 0},
        )
        scroller = FakeUiaElement(
            "scroll",
            "ControlType.Pane",
            patterns={UiaPattern.SCROLL},
        )
        focus = FakeUiaElement(
            "focus", "ControlType.Edit", focusable=True
        )
        root = FakeUiaElement(
            "root",
            "ControlType.Window",
            children=[text, range_value, item, expansion, scroller, focus],
        )
        worker, backend = worker_for(root)
        response = observe(worker)
        actions = (
            (
                1,
                SetTextAction(
                    action="set_text",
                    target=SemanticRefTarget(ref="@e1"),
                    text="after",
                ),
                {"value": "after"},
            ),
            (
                2,
                SetValueAction(
                    action="set_value",
                    target=SemanticRefTarget(ref="@e1"),
                    value=4,
                ),
                {"value": 4},
            ),
            (
                2,
                IncrementAction(
                    action="increment",
                    target=SemanticRefTarget(ref="@e1"),
                    amount=3,
                ),
                {"value": 7.0},
            ),
            (
                2,
                DecrementAction(
                    action="decrement",
                    target=SemanticRefTarget(ref="@e1"),
                    amount=2,
                ),
                {"value": 5.0},
            ),
            (
                3,
                SelectAction(action="select", target=SemanticRefTarget(ref="@e1")),
                {"state": True},
            ),
            (
                4,
                ExpandAction(action="expand", target=SemanticRefTarget(ref="@e1")),
                {"state": 1},
            ),
            (
                4,
                CollapseAction(action="collapse", target=SemanticRefTarget(ref="@e1")),
                {"state": 0},
            ),
            (
                5,
                ScrollAction(
                    action="scroll",
                    target=SemanticRefTarget(ref="@e1"),
                    direction=ScrollDirection.DOWN,
                    amount=2,
                ),
                {
                    "accepted": True,
                    "scroll_unit": "uia_large_increment",
                    "requested_units": 2,
                    "completed_units": 2,
                },
            ),
            (
                6,
                FocusAction(action="focus", target=SemanticRefTarget(ref="@e1")),
                {"accepted": True, "focused": True},
            ),
        )
        for ordinal, (index, action, expected) in enumerate(actions):
            with self.subTest(action=action.action):
                owner, element = owner_and_element(response, index)
                result = dispatch(worker, owner, element, action, f"specific_{ordinal}")
                self.assertTrue(result.ok, result.error)
                self.assertEqual(result.data.provider_readback, expected)
                self.assertTrue(result.native_call_started)
                self.assertTrue(result.native_call_completed)
        self.assertEqual(len(backend.performed), len(actions))

    def test_invoke_action_requires_invoke_pattern(self):
        target = FakeUiaElement(
            "toggle", "ControlType.CheckBox", patterns={UiaPattern.TOGGLE}
        )
        worker, backend = worker_for(target)
        response = observe(worker)
        owner, element = owner_and_element(response)

        result = dispatch(
            worker,
            owner,
            element,
            InvokeAction(action="invoke", target=SemanticRefTarget(ref="@e1")),
            "invoke_without_pattern",
        )

        self.assertFalse(result.ok)
        self.assertEqual(result.error.code, AxWorkerErrorCode.OPERATION_UNSUPPORTED)
        self.assertFalse(result.native_call_started)
        self.assertEqual(backend.performed, [])

    def test_right_middle_and_multi_click_never_use_system_input(self):
        worker, backend = worker_for(button())
        response = observe(worker)
        owner, element = owner_and_element(response)
        actions = (
            ClickAction(
                action="click",
                target=SemanticRefTarget(ref="@e1"),
                button=MouseButton.RIGHT,
            ),
            ClickAction(
                action="click",
                target=SemanticRefTarget(ref="@e1"),
                button=MouseButton.MIDDLE,
            ),
            ClickAction(
                action="click",
                target=SemanticRefTarget(ref="@e1"),
                count=2,
            ),
        )
        for index, action in enumerate(actions):
            result = dispatch(worker, owner, element, action, f"refused_click_{index}")
            self.assertFalse(result.ok)
            self.assertEqual(result.error.code, AxWorkerErrorCode.OPERATION_UNSUPPORTED)
            self.assertFalse(result.native_call_started)
        self.assertEqual(backend.performed, [])

    def test_exact_look_binding_release_and_bounded_retention(self):
        worker, _ = worker_for(button(), looks_max=2)
        first = observe(worker, suffix="look_first")
        second = observe(worker, suffix="look_second")
        third = observe(worker, suffix="look_third")
        first_owner, first_element = owner_and_element(first)
        second_owner, second_element = owner_and_element(second)
        third_owner, third_element = owner_and_element(third)

        evicted = worker.send(
            request(
                AxCommand.RESOLVE_TARGET,
                AxResolveTargetPayload(
                    owner=first_owner,
                    element=first_element,
                    required_action=SemanticActionName.PRESS,
                    allow_safe_reresolution=False,
                ),
                "evicted_look",
            )
        )
        self.assertEqual(evicted.error.code, AxWorkerErrorCode.LOOK_NOT_FOUND)

        forged = second_element.model_copy(update={"native_element_token": "forged"})
        forged_result = worker.send(
            request(
                AxCommand.RESOLVE_TARGET,
                AxResolveTargetPayload(
                    owner=second_owner,
                    element=forged,
                    required_action=SemanticActionName.PRESS,
                    allow_safe_reresolution=False,
                ),
                "forged_element",
            )
        )
        self.assertEqual(forged_result.error.code, AxWorkerErrorCode.ELEMENT_NOT_FOUND)

        released = worker.send(
            request(
                AxCommand.RELEASE_LOOK,
                AxReleaseLookPayload(owner=third_owner),
                "release",
            )
        )
        self.assertTrue(released.ok)
        self.assertTrue(released.data.released)
        self.assertFalse(
            worker.send(
                request(
                    AxCommand.RESOLVE_TARGET,
                    AxResolveTargetPayload(
                        owner=third_owner,
                        element=third_element,
                        required_action=SemanticActionName.PRESS,
                        allow_safe_reresolution=False,
                    ),
                    "released_look",
                )
            ).ok
        )

    def test_release_look_remains_available_after_provider_loss(self):
        worker, backend = worker_for(button())
        response = observe(worker)
        owner, _ = owner_and_element(response)
        backend.ready = False

        released = worker.send(
            request(
                AxCommand.RELEASE_LOOK,
                AxReleaseLookPayload(owner=owner),
                "release_after_provider_loss",
            )
        )

        self.assertTrue(released.ok)
        self.assertTrue(released.data.released)

    def test_native_fault_and_deadline_preserve_causal_facts(self):
        worker, backend = worker_for(button())
        response = observe(worker)
        owner, element = owner_and_element(response)
        backend.failures["perform"] = WindowsUiaNativeError(
            code=AxWorkerErrorCode.NATIVE_ERROR,
            category="fake_native_fault",
            message="fake native fault",
            native_call_started=True,
            native_call_completed=True,
        )

        failed = dispatch(
            worker,
            owner,
            element,
            ClickAction(action="click", target=SemanticRefTarget(ref="@e1")),
            "native_fault",
        )

        self.assertFalse(failed.ok)
        self.assertTrue(failed.native_call_started)
        self.assertTrue(failed.native_call_completed)

        deadline_error = WindowsUiaDeadlineExceeded()
        deadline_error.native_call_started = True
        backend.failures["perform"] = deadline_error
        timed_out = dispatch(
            worker,
            owner,
            element,
            ClickAction(action="click", target=SemanticRefTarget(ref="@e1")),
            "native_deadline",
        )
        self.assertEqual(timed_out.error.code, AxWorkerErrorCode.DEADLINE_EXCEEDED)
        self.assertTrue(timed_out.native_call_started)
        self.assertFalse(timed_out.native_call_completed)

    def test_partial_scroll_progress_reaches_worker_error_envelope(self):
        target = FakeUiaElement(
            "scroll",
            "ControlType.Pane",
            patterns={UiaPattern.SCROLL},
        )
        worker, backend = worker_for(target)
        response = observe(worker)
        owner, element = owner_and_element(response)
        backend.failures["perform"] = WindowsUiaNativeError(
            code=AxWorkerErrorCode.NATIVE_ERROR,
            category="fake_partial_scroll",
            message="fake partial scroll failure",
            native_call_started=True,
            native_call_completed=True,
            safe_details={
                "scroll_unit": "uia_large_increment",
                "requested_units": 4,
                "completed_units": 2,
            },
        )

        failed = dispatch(
            worker,
            owner,
            element,
            ScrollAction(
                action="scroll",
                target=SemanticRefTarget(ref="@e1"),
                direction=ScrollDirection.DOWN,
                amount=4,
            ),
            "partial_scroll",
        )

        self.assertFalse(failed.ok)
        self.assertTrue(failed.native_call_started)
        self.assertTrue(failed.native_call_completed)
        self.assertEqual(
            failed.error.safe_details,
            {
                "scroll_unit": "uia_large_increment",
                "requested_units": 4,
                "completed_units": 2,
            },
        )

    def test_preparation_fault_does_not_claim_mutation_started(self):
        worker, backend = worker_for(button())
        response = observe(worker)
        owner, element = owner_and_element(response)
        backend.failures["perform"] = WindowsUiaNativeError(
            code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
            category="fake_pattern_disappeared",
            message="fake pattern disappeared before native mutation",
        )

        failed = dispatch(
            worker,
            owner,
            element,
            ClickAction(action="click", target=SemanticRefTarget(ref="@e1")),
            "preparation_fault",
        )

        self.assertFalse(failed.ok)
        self.assertFalse(failed.native_call_started)
        self.assertFalse(failed.native_call_completed)

    def test_readback_failure_preserves_known_acceptance(self):
        target = FakeUiaElement(
            "text",
            "ControlType.Edit",
            patterns={UiaPattern.VALUE},
            text="before",
            value="before",
        )
        worker, backend = worker_for(target)
        response = observe(worker)
        owner, element = owner_and_element(response)
        backend.readback_failure = True

        result = dispatch(
            worker,
            owner,
            element,
            SetTextAction(
                action="set_text",
                target=SemanticRefTarget(ref="@e1"),
                text="after",
            ),
            "readback_failure",
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.data.provider_readback, {"accepted": True})

    def test_unretained_observation_has_no_actionable_native_token(self):
        worker, _ = worker_for(button())

        result = observe(worker, retain=False).data

        self.assertIsInstance(result.look_id, UnsetType)
        self.assertTrue(result.nodes)
        self.assertTrue(
            all(
                isinstance(node.native_element_token, UnsetType)
                for node in result.nodes
            )
        )

    def test_production_factory_is_picklable_and_platform_safe(self):
        factory = pickle.loads(pickle.dumps(windows_uia_semantic_handler_factory))
        worker = factory(7)
        try:
            response = worker.send(
                AxRequestEnvelope(
                    contract_version=1,
                    request_id="req_win_factory",
                    command=AxCommand.PROBE,
                    absolute_deadline_monotonic_ns=10**20,
                    worker_generation=7,
                    payload=AxProbePayload(provider=WINDOWS_UIA_PROVIDER),
                )
            )
            self.assertTrue(response.ok)
            self.assertIsInstance(response.data.ready, bool)
            if platform.system() != "Windows":
                self.assertFalse(response.data.ready)
            self.assertEqual(response.data.provider, WINDOWS_UIA_PROVIDER)
            self.assertIn("uia_invoke", response.data.capabilities)
            self.assertFalse(
                any("legacy" in item.lower() for item in response.data.capabilities)
            )
        finally:
            worker.close()

    def test_probe_is_not_ready_when_root_enumeration_fails(self):
        worker, backend = worker_for(button())
        backend.failures["enumerate_roots"] = WindowsUiaNativeError(
            code=AxWorkerErrorCode.NATIVE_ERROR,
            category="fake_enumeration_fault", message="fake enumeration fault",
        )
        response = worker.send(request(
            AxCommand.PROBE, AxProbePayload(provider=WINDOWS_UIA_PROVIDER),
            "enumeration_failure",
        ))
        self.assertTrue(response.ok)
        self.assertFalse(response.data.ready)

    def test_production_factory_reports_incompatible_dpi_context_unavailable(self):
        with (
            mock.patch(
                "computer_controller.platforms.windows.semantic.platform.system",
                return_value="Windows",
            ),
            mock.patch(
                "computer_controller.platforms.windows.semantic."
                "configure_windows_dpi_awareness",
                return_value=False,
            ) as configure_dpi,
        ):
            worker = windows_uia_semantic_handler_factory(7)

        try:
            response = worker.send(
                AxRequestEnvelope(
                    contract_version=1,
                    request_id="req_win_factory_dpi_unavailable",
                    command=AxCommand.PROBE,
                    absolute_deadline_monotonic_ns=10**20,
                    worker_generation=7,
                    payload=AxProbePayload(provider=WINDOWS_UIA_PROVIDER),
                )
            )

            self.assertTrue(response.ok)
            self.assertFalse(response.data.ready)
            configure_dpi.assert_called_once_with(required=False)
        finally:
            worker.close()

    def test_provider_source_has_no_system_input_or_coordinate_fallback(self):
        source = (
            Path(__file__).parents[1] / "platforms" / "windows" / "semantic.py"
        ).read_text(encoding="utf-8")
        for forbidden in (
            "SendInput",
            "PostMessage",
            "LegacyIAccessiblePattern",
            "DoDefaultAction",
            "UIA_LegacyIAccessiblePatternId",
            "mouse_event",
            "keybd_event",
            "pyautogui",
            "input_controller",
            "VisualPointerTarget",
            "ElementFromPoint",
        ):
            self.assertNotIn(forbidden, source)


class ComtypesUiaBackendTests(unittest.TestCase):
    @staticmethod
    def backend(*, process_generation=lambda _pid: 5678):
        backend = ComtypesUiaBackend.__new__(ComtypesUiaBackend)
        backend._monotonic_ns = lambda: 0
        backend._process_generation = process_generation
        backend._foreground_window = lambda: None
        backend._owner_thread_id = __import__("threading").get_ident()
        backend._comtypes = object()
        backend._uia_module = object()
        backend._import_error = False
        backend._closed = False
        return backend

    def test_com_initialization_failures_leave_backend_unavailable(self):
        class ComFault(Exception):
            pass

        comtypes_module = mock.Mock(COMError=ComFault)
        uia_module = mock.Mock(CUIAutomation=object(), IUIAutomation=object())
        client_module = mock.Mock()
        client_module.CreateObject.side_effect = ComFault("create failed")

        def create_failure_import(name):
            return {
                "comtypes": comtypes_module,
                "comtypes.client": client_module,
                "comtypes.gen.UIAutomationClient": uia_module,
            }[name]

        for stage, importer in (
            ("import", mock.Mock(side_effect=ComFault("initialize failed"))),
            ("create", create_failure_import),
        ):
            with (
                self.subTest(stage=stage),
                mock.patch(
                    "computer_controller.platforms.windows.semantic.platform.system",
                    return_value="Windows",
                ),
                mock.patch(
                    "computer_controller.platforms.windows.semantic."
                    "configure_windows_dpi_awareness",
                    return_value=True,
                ),
                mock.patch(
                    "computer_controller.platforms.windows.semantic."
                    "_COM_ERROR",
                    ComFault,
                ),
                mock.patch(
                    "computer_controller.platforms.windows.semantic."
                    "importlib.import_module",
                    side_effect=importer,
                ),
            ):
                backend = ComtypesUiaBackend()

            self.assertFalse(backend.is_ready())
            self.assertTrue(backend._import_error)
            self.assertIsNone(backend._automation)
            self.assertIsNone(backend._uia_module)
            self.assertIsNone(backend._comtypes)

    def test_info_tolerates_optional_property_gaps_and_fails_closed(self):
        class Element:
            CurrentControlType = 50004
            CurrentBoundingRectangle = (1, 2, 30, 40)
            CurrentName = "Name"
            CurrentAutomationId = "identifier"
            CurrentClassName = "Edit"
            CurrentNativeWindowHandle = 0
            CurrentProcessId = 1234
            CurrentIsEnabled = True
            CurrentIsKeyboardFocusable = True
            CurrentHasKeyboardFocus = False
            CurrentIsOffscreen = False

            @staticmethod
            def GetRuntimeId():
                return (42, 100)

        backend = self.backend()
        backend._automation = object()

        info = backend.info(Element(), 10_000_000_000)

        self.assertIsNone(info.description)
        self.assertTrue(info.password)
        self.assertEqual(info.name, "Name")

        Element.CurrentIsPassword = None
        self.assertTrue(backend.info(Element(), 10_000_000_000).password)

    def test_info_preserves_required_and_lifecycle_property_failures(self):
        class ComFault(Exception):
            def __init__(self, hresult):
                super().__init__("sensitive native details")
                self.hresult = hresult

        class MissingControlType:
            pass

        class VanishedOptionalProperty:
            CurrentControlType = 50004
            CurrentBoundingRectangle = (1, 2, 30, 40)
            CurrentName = "Name"
            CurrentAutomationId = "identifier"
            CurrentClassName = "Edit"
            CurrentNativeWindowHandle = 0
            CurrentProcessId = 1234
            CurrentIsEnabled = True
            CurrentIsKeyboardFocusable = True
            CurrentHasKeyboardFocus = False
            CurrentIsOffscreen = False
            CurrentIsPassword = False

            @property
            def CurrentHelpText(self):
                raise ComFault(0x80040201)

            @staticmethod
            def GetRuntimeId():
                return (42, 100)

        backend = self.backend()
        backend._automation = object()

        with self.assertRaises(WindowsUiaNativeError) as required:
            backend.info(MissingControlType(), 10_000_000_000)
        self.assertEqual(required.exception.code, AxWorkerErrorCode.NATIVE_ERROR)

        with self.assertRaises(WindowsUiaNativeError) as vanished:
            backend.info(VanishedOptionalProperty(), 10_000_000_000)
        self.assertEqual(vanished.exception.code, AxWorkerErrorCode.ELEMENT_NOT_FOUND)

    def test_exact_hwnd_root_rechecks_process_generation(self):
        runtime_id = [42, 100]

        class Element:
            CurrentControlType = 50032
            CurrentBoundingRectangle = (1, 2, 30, 40)
            CurrentName = "Window"
            CurrentHelpText = ""
            CurrentAutomationId = "window"
            CurrentClassName = "Notepad"
            CurrentNativeWindowHandle = 100
            CurrentProcessId = 1234
            CurrentIsEnabled = True
            CurrentIsKeyboardFocusable = True
            CurrentHasKeyboardFocus = False
            CurrentIsOffscreen = False
            CurrentIsPassword = False

            @staticmethod
            def GetRuntimeId():
                return tuple(runtime_id)

        element = Element()

        class Automation:
            @staticmethod
            def GetRootElement():
                return object()

            @staticmethod
            def ElementFromHandle(hwnd):
                return element if hwnd == 100 else None

        generations = iter((5678, 5678))
        backend = self.backend(process_generation=lambda _pid: next(generations))
        backend._automation = Automation()

        self.assertIs(
            backend.resolve_root(semantic_root(), 10_000_000_000), element
        )

        backend._process_generation = lambda _pid: 5678
        with self.assertRaises(WindowsUiaNativeError) as forged:
            backend.resolve_root(
                semantic_root().model_copy(update={"provider_identity": "uia:forged"}),
                10_000_000_000,
            )
        self.assertEqual(forged.exception.code, AxWorkerErrorCode.ROOT_NOT_FOUND)

        runtime_id[:] = [42, 101]
        with self.assertRaises(WindowsUiaNativeError) as reused:
            backend.resolve_root(semantic_root(), 10_000_000_000)
        self.assertEqual(reused.exception.code, AxWorkerErrorCode.ROOT_NOT_FOUND)
        runtime_id[:] = [42, 100]

        changed = iter((5678, 9999))
        backend._process_generation = lambda _pid: next(changed)
        with self.assertRaises(WindowsUiaNativeError) as replaced:
            backend.resolve_root(semantic_root(), 10_000_000_000)
        self.assertEqual(replaced.exception.code, AxWorkerErrorCode.ROOT_NOT_FOUND)

        backend._process_generation = lambda _pid: None
        with self.assertRaises(WindowsUiaNativeError) as unknown:
            backend.resolve_root(semantic_root(), 10_000_000_000)
        self.assertEqual(unknown.exception.code, AxWorkerErrorCode.ROOT_NOT_FOUND)

    def test_one_reading_answers_as_separate_calls_do_in_one_round_trip(self):
        trips: list[str] = []
        requested: list[str] = []
        properties = {
            "RuntimeId": (42, 7), "ControlType": 50004, "Name": "Note", "HelpText": "",
            "AutomationId": "note", "ClassName": "Edit", "NativeWindowHandle": 0,
            "ProcessId": 1234, "IsEnabled": True, "IsKeyboardFocusable": True,
            "HasKeyboardFocus": False, "IsOffscreen": False, "IsPassword": False,
            "IsValuePatternAvailable": True, "ValueValue": "Seen today",
            "ValueIsReadOnly": False,
        }  # fmt: skip

        class Module:
            """Property ids are their own names here; pattern ids the pattern's."""

            def __getattr__(self, name: str) -> object:
                return name.removeprefix("UIA_").removesuffix("PropertyId")

        class Value:
            def __getattr__(self, name: str) -> object:
                if name == "QueryInterface":
                    return lambda _interface: self
                trips.append(name)
                return properties["Value" + name.removeprefix("Current")]

        class Element:
            def __getattr__(self, name: str) -> object:
                if not name.startswith("Current"):
                    raise AttributeError(name)
                trips.append(name)
                if name == "CurrentBoundingRectangle":
                    return (1, 2, 3, 4)
                return properties[name.removeprefix("Current")]

            def GetRuntimeId(self) -> object:
                trips.append("GetRuntimeId")
                return properties["RuntimeId"]

            def GetCurrentPattern(self, identifier: str) -> object:
                trips.append(identifier)
                return Value() if identifier == "ValuePatternId" else None

        class Cached:
            CachedBoundingRectangle = (1, 2, 3, 4)

            def GetCachedPropertyValue(self, name: str) -> object:
                return properties.get(name, False)

        class CachingElement(Element):
            def BuildUpdatedCache(self, request: object) -> object:
                trips.append("BuildUpdatedCache")
                return Cached()

        class Request:
            def AddProperty(self, identifier: str) -> None:
                requested.append(identifier)

        class Automation:
            def CreateCacheRequest(self) -> object:
                return Request()

        def read(element: object) -> tuple[object, ...]:
            backend = self.backend()
            backend._automation = Automation()
            backend._uia_module = Module()
            deadline = 10_000_000_000
            trips.clear()
            with backend.one_reading(element, deadline, patterns=True):
                answers = (
                    backend.info(element, deadline),
                    backend.patterns(element, deadline),
                    backend.text(element, 4, deadline),
                    backend.value(element, deadline),
                    backend.pattern_read_only(element, UiaPattern.VALUE, deadline),
                )
            inside = list(trips)
            # Afterwards the element is asked again: an action must see it live.
            backend.info(element, deadline)
            self.assertIn("CurrentName", trips[len(inside) :])
            return (*answers, inside)

        *separate, many = read(Element())
        *together, one = read(CachingElement())
        self.assertEqual(together, separate)
        self.assertEqual(one[0], "BuildUpdatedCache")
        self.assertLess(len(one), 10)
        self.assertGreater(len(many), 20)
        # The value may belong to a password box, so it is never in the request.
        self.assertFalse([name for name in requested if name.endswith("ValueValue")])

    def test_enumeration_marks_foreground_root_active_when_descendant_has_focus(self):
        class Element:
            def __init__(
                self,
                *,
                hwnd: int,
                pid: int,
                runtime_id: tuple[int, ...],
                name: str,
                class_name: str,
                focused: bool = False,
            ) -> None:
                self.CurrentControlType = 50032 if hwnd else 50033
                self.CurrentBoundingRectangle = (1, 2, 300, 400)
                self.CurrentName = name
                self.CurrentHelpText = ""
                self.CurrentAutomationId = ""
                self.CurrentClassName = class_name
                self.CurrentNativeWindowHandle = hwnd
                self.CurrentProcessId = pid
                self.CurrentIsEnabled = True
                self.CurrentIsKeyboardFocusable = True
                self.CurrentHasKeyboardFocus = focused
                self.CurrentIsOffscreen = False
                self.CurrentIsPassword = False
                self._runtime_id = runtime_id

            def GetRuntimeId(self):
                return self._runtime_id

        desktop = Element(
            hwnd=0,
            pid=0,
            runtime_id=(1,),
            name="Desktop",
            class_name="Desktop",
        )
        window = Element(
            hwnd=100,
            pid=1234,
            runtime_id=(42, 100),
            name="Editor",
            class_name="Notepad",
            focused=False,
        )
        dialog = Element(
            hwnd=200,
            pid=1234,
            runtime_id=(42, 200),
            name="Open",
            class_name="#32770",
        )
        other = Element(
            hwnd=300,
            pid=5678,
            runtime_id=(42, 300),
            name="Other",
            class_name="Other",
        )
        children = [window, dialog, other]
        walker_calls = []

        class Walker:
            @staticmethod
            def GetFirstChildElement(element):
                walker_calls.append("first")
                return children[0]

            @staticmethod
            def GetNextSiblingElement(element):
                walker_calls.append("next")
                index = children.index(element) + 1
                return children[index] if index < len(children) else None

        class Automation:
            ControlViewWalker = Walker()

            @staticmethod
            def GetRootElement():
                return desktop

        backend = self.backend(process_generation=lambda _pid: 5678)
        backend._automation = Automation()
        backend._foreground_window = lambda: 100

        filtered = backend.enumerate_roots(
            pid=1234,
            include_transient=False,
            deadline_ns=10_000_000_000,
        )
        complete = backend.enumerate_roots(
            pid=None,
            include_transient=True,
            deadline_ns=10_000_000_000,
        )

        self.assertEqual(
            [root.native_surface_identity for root in filtered], ["window:100"]
        )
        self.assertEqual(
            filtered[0].provider_identity,
            _window_provider_identity(100, (42, 100)),
        )
        self.assertTrue(filtered[0].active)
        self.assertFalse(filtered[0].focused)
        self.assertEqual(
            {root.native_surface_identity for root in complete},
            {"desktop", "window:100", "window:200", "window:300"},
        )
        active_windows = {
            root.native_surface_identity
            for root in complete
            if root.kind != RootKind.DESKTOP and root.active
        }
        self.assertEqual(active_windows, {"window:100"})
        self.assertEqual(walker_calls, ["first", "next", "next", "next"] * 2)

        # With the system's own list of a process's windows, the desktop is not walked.
        walked = backend.enumerate_roots(
            pid=1234, include_transient=True, deadline_ns=10_000_000_000
        )
        walker_calls.clear()
        Automation.ElementFromHandle = staticmethod(
            lambda handle: {100: window, 200: dialog}.get(handle)
        )
        backend._process_windows = lambda pid: (100, 200, 999) if pid == 1234 else ()
        listed = backend.enumerate_roots(
            pid=1234, include_transient=True, deadline_ns=10_000_000_000
        )
        self.assertEqual((listed, walker_calls), (walked, []))
        # A shell surface is in the walk only.
        self.assertTrue(
            backend.enumerate_roots(
                pid=5678, include_transient=True, deadline_ns=10_000_000_000
            )
        )
        self.assertTrue(walker_calls)

    def test_root_walker_rejects_capacity_without_unbounded_materialization(self):
        class Walker:
            first_calls = 0
            next_calls = 0

            @classmethod
            def GetFirstChildElement(cls, element):
                cls.first_calls += 1
                return 1

            @classmethod
            def GetNextSiblingElement(cls, element):
                cls.next_calls += 1
                return element + 1

        class Automation:
            ControlViewWalker = Walker()

        backend = self.backend()
        backend._automation = Automation()

        with self.assertRaises(WindowsUiaNativeError) as exceeded:
            backend._top_level_elements(object(), 10_000_000_000)

        self.assertEqual(exceeded.exception.category, "uia_root_capacity_exceeded")
        self.assertEqual(Walker.first_calls, 1)
        self.assertEqual(Walker.next_calls, 10_000)

        Walker.first_calls = 0
        Walker.next_calls = 0
        bounded = backend.children(object(), 10_000, 10_000_000_000)
        self.assertEqual(len(bounded.values), 10_000)
        self.assertEqual(bounded.total_count, 10_001)
        self.assertTrue(bounded.incomplete)
        self.assertEqual(Walker.first_calls, 1)
        self.assertEqual(Walker.next_calls, 10_000)

    def test_root_walker_accepts_exact_capacity(self):
        class Walker:
            first_calls = 0
            next_calls = 0

            @classmethod
            def GetFirstChildElement(cls, element):
                cls.first_calls += 1
                return 1

            @classmethod
            def GetNextSiblingElement(cls, element):
                cls.next_calls += 1
                return None if element == 10_000 else element + 1

        class Automation:
            ControlViewWalker = Walker()

        backend = self.backend()
        backend._automation = Automation()

        elements = backend._top_level_elements(object(), 10_000_000_000)

        self.assertEqual(len(elements), 10_000)
        self.assertEqual(elements[0], 1)
        self.assertEqual(elements[-1], 10_000)
        self.assertEqual(Walker.first_calls, 1)
        self.assertEqual(Walker.next_calls, 10_000)

    def test_control_view_walker_handles_empty_parent(self):
        class Walker:
            first_calls = 0

            @classmethod
            def GetFirstChildElement(cls, element):
                cls.first_calls += 1
                return None

            @staticmethod
            def GetNextSiblingElement(element):
                raise AssertionError("empty parents have no sibling to query")

        class Automation:
            ControlViewWalker = Walker()

        backend = self.backend()
        backend._automation = Automation()

        result = backend.children(object(), 5, 10_000_000_000)

        self.assertEqual(result.values, ())
        self.assertEqual(result.total_count, 0)
        self.assertFalse(result.incomplete)
        self.assertEqual(Walker.first_calls, 1)

    def test_control_view_walker_stops_at_null_com_pointer(self):
        class NullPointer:
            def __bool__(self):
                return False

        element = object()
        class Walker:
            def GetFirstChildElement(self, parent):
                return element

            def GetNextSiblingElement(self, current):
                self_outer.assertIs(current, element)
                return NullPointer()

        self_outer = self
        backend = self.backend()
        backend._automation = type("Automation", (), {"ControlViewWalker": Walker()})()
        result = backend.children(object(), 5, 10_000_000_000)
        self.assertEqual(result.values, (element,))
        self.assertEqual(result.total_count, 1)
        self.assertFalse(result.incomplete)

    def test_control_view_walker_propagates_mid_walk_native_failures(self):
        class ComFault(Exception):
            def __init__(self, hresult):
                super().__init__("sensitive native details")
                self.hresult = hresult

        for hresult, expected in (
            (0x80004005, AxWorkerErrorCode.NATIVE_ERROR),
            (0x80131505, AxWorkerErrorCode.DEADLINE_EXCEEDED),
        ):
            with self.subTest(hresult=hex(hresult)):
                class Walker:
                    @staticmethod
                    def GetFirstChildElement(element):
                        return object()

                    @staticmethod
                    def GetNextSiblingElement(element):
                        raise ComFault(hresult)

                class Automation:
                    ControlViewWalker = Walker()

                backend = self.backend()
                backend._automation = Automation()

                with self.assertRaises(WindowsUiaNativeError) as failed:
                    backend.children(object(), 5, 10_000_000_000)

                self.assertEqual(failed.exception.code, expected)

    def test_root_enumeration_skips_candidate_that_disappears(self):
        desktop = object()
        vanished = object()
        live = object()

        class Automation:
            @staticmethod
            def GetRootElement():
                return desktop

        backend = self.backend(process_generation=lambda _pid: 5678)
        backend._automation = Automation()
        backend._top_level_elements = lambda _desktop, _deadline: (vanished, live)

        def info(element, deadline_ns):
            if element is vanished:
                raise WindowsUiaNativeError(
                    code=AxWorkerErrorCode.ELEMENT_NOT_FOUND,
                    category="uia_element_unavailable:current_controltype",
                    message="Windows UI Automation element is unavailable",
                )
            return UiaElementInfo(
                control_type="ControlType.Window",
                name="Live",
                class_name="Window",
                native_window_handle=100,
                process_id=1234,
                runtime_id=(42, 100),
            )

        backend.info = info

        roots = backend.enumerate_roots(
            pid=1234,
            include_transient=True,
            deadline_ns=10_000_000_000,
        )

        self.assertEqual(
            [root.native_surface_identity for root in roots], ["window:100"]
        )

    def test_process_generation_uses_safe_unix_creation_microseconds(self):
        unix_microseconds = 1_787_000_000_123_456
        filetime = 116_444_736_000_000_000 + unix_microseconds * 10

        class Kernel32:
            closed = []

            @staticmethod
            def OpenProcess(access, inherit, pid):
                return 99

            @staticmethod
            def GetProcessTimes(handle, creation, exit_time, kernel, user):
                creation._obj.low = filetime & 0xFFFFFFFF
                creation._obj.high = filetime >> 32
                return 1

            @classmethod
            def CloseHandle(cls, handle):
                cls.closed.append(handle)

        self.assertEqual(
            _windows_process_generation(1234, kernel32=Kernel32),
            unix_microseconds,
        )
        self.assertEqual(Kernel32.closed, [99])

    def test_children_bound_control_view_walker_and_probe_for_more(self):
        values = [object() for _ in range(5)]
        requested = []

        class Walker:
            @staticmethod
            def GetFirstChildElement(element):
                requested.append("first")
                return values[0]

            @staticmethod
            def GetNextSiblingElement(element):
                index = values.index(element) + 1
                requested.append(index)
                return values[index] if index < len(values) else None

        class Automation:
            ControlViewWalker = Walker()

        backend = self.backend()
        backend._automation = Automation()

        result = backend.children(object(), 2, 10_000_000_000)

        self.assertEqual(result.values, tuple(values[:2]))
        self.assertEqual(result.total_count, 3)
        self.assertFalse(result.incomplete)
        self.assertEqual(requested, ["first", 1, 2])

        requested.clear()
        empty = backend.children(object(), 0, 10_000_000_000)
        self.assertEqual(empty.values, ())
        self.assertEqual(empty.total_count, 1)
        self.assertFalse(empty.incomplete)
        self.assertEqual(requested, ["first"])

    def test_scroll_amount_is_exact_uia_large_increment_count(self):
        class Module:
            ScrollAmount_NoAmount = 0
            ScrollAmount_LargeDecrement = 1
            ScrollAmount_LargeIncrement = 2

        expected = {
            SemanticActionName.SCROLL_UP: (0, 1),
            SemanticActionName.SCROLL_DOWN: (0, 2),
            SemanticActionName.SCROLL_LEFT: (1, 0),
            SemanticActionName.SCROLL_RIGHT: (2, 0),
        }
        for operation, amounts in expected.items():
            with self.subTest(operation=operation):
                class Native:
                    calls = []

                    @classmethod
                    def Scroll(cls, horizontal, vertical):
                        cls.calls.append((horizontal, vertical))

                backend = self.backend()
                backend._automation = object()
                backend._uia_module = Module()
                backend._pattern = lambda *args, **kwargs: Native

                backend.perform(
                    object(),
                    UiaPattern.SCROLL,
                    operation,
                    3,
                    10_000_000_000,
                )

                self.assertEqual(Native.calls, [amounts, amounts, amounts])

    def test_out_of_range_values_are_rejected_before_native_mutation(self):
        class Native:
            CurrentValue = 5.0
            CurrentMinimum = 0.0
            CurrentMaximum = 10.0
            CurrentSmallChange = 2.0
            calls = []

            @classmethod
            def SetValue(cls, value):
                cls.calls.append(value)

        cases = (
            (SemanticActionName.SET_VALUE, 25.0),
            (SemanticActionName.INCREMENT, 3),
            (SemanticActionName.DECREMENT, 3),
        )
        for operation, argument in cases:
            with self.subTest(operation=operation):
                backend = self.backend()
                backend._automation = object()
                backend._pattern = lambda *args, **kwargs: Native

                with self.assertRaises(WindowsUiaNativeError) as rejected:
                    backend.perform(
                        object(),
                        UiaPattern.RANGE_VALUE,
                        operation,
                        argument,
                        10_000_000_000,
                    )

                self.assertEqual(
                    rejected.exception.code,
                    AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                )
                self.assertEqual(
                    rejected.exception.category,
                    "uia_range_value_out_of_bounds",
                )
                self.assertFalse(rejected.exception.native_call_started)
                self.assertFalse(rejected.exception.native_call_completed)
                self.assertEqual(Native.calls, [])

        backend = self.backend()
        backend._automation = object()
        backend._pattern = lambda *args, **kwargs: Native
        backend.perform(
            object(),
            UiaPattern.RANGE_VALUE,
            SemanticActionName.SET_VALUE,
            7.5,
            10_000_000_000,
        )
        self.assertEqual(Native.calls, [7.5])

    def test_scroll_failure_reports_partial_completed_units(self):
        class Module:
            ScrollAmount_NoAmount = 0
            ScrollAmount_LargeDecrement = 1
            ScrollAmount_LargeIncrement = 2

        class ComFault(Exception):
            hresult = 0x80004005

        class Native:
            calls = 0

            @classmethod
            def Scroll(cls, horizontal, vertical):
                cls.calls += 1
                if cls.calls == 3:
                    raise ComFault()

        backend = self.backend()
        backend._automation = object()
        backend._uia_module = Module()
        backend._pattern = lambda *args, **kwargs: Native

        with self.assertRaises(WindowsUiaNativeError) as failed:
            backend.perform(
                object(),
                UiaPattern.SCROLL,
                SemanticActionName.SCROLL_DOWN,
                4,
                10_000_000_000,
            )

        self.assertTrue(failed.exception.native_call_started)
        self.assertTrue(failed.exception.native_call_completed)
        self.assertEqual(
            failed.exception.safe_details,
            {
                "scroll_unit": "uia_large_increment",
                "requested_units": 4,
                "completed_units": 2,
            },
        )

    def test_scroll_post_call_timeout_counts_completed_unit(self):
        class Module:
            ScrollAmount_NoAmount = 0
            ScrollAmount_LargeDecrement = 1
            ScrollAmount_LargeIncrement = 2

        class Native:
            calls = 0

            @classmethod
            def Scroll(cls, horizontal, vertical):
                cls.calls += 1

        times = iter((0, 0, 10))
        backend = self.backend()
        backend._automation = object()
        backend._uia_module = Module()
        backend._pattern = lambda *args, **kwargs: Native
        backend._monotonic_ns = lambda: next(times)

        with self.assertRaises(WindowsUiaDeadlineExceeded) as failed:
            backend.perform(
                object(),
                UiaPattern.SCROLL,
                SemanticActionName.SCROLL_DOWN,
                4,
                5,
            )

        self.assertEqual(Native.calls, 1)
        self.assertTrue(failed.exception.native_call_started)
        self.assertTrue(failed.exception.native_call_completed)
        self.assertEqual(
            failed.exception.safe_details,
            {
                "scroll_unit": "uia_large_increment",
                "requested_units": 4,
                "completed_units": 1,
            },
        )

    def test_null_com_pattern_pointer_is_treated_as_unavailable(self):
        class NullPointer:
            def __bool__(self):
                return False

        class Element:
            @staticmethod
            def GetCurrentPattern(pattern_id):
                return NullPointer()

        class Module:
            UIA_InvokePatternId = 10000
            IUIAutomationInvokePattern = object

        backend = self.backend()
        backend._automation = object()
        backend._uia_module = Module()

        self.assertIsNone(
            backend._pattern(
                Element(), UiaPattern.INVOKE, 10_000_000_000, optional=True
            )
        )

    def test_com_apartment_owner_is_enforced(self):
        backend = self.backend()
        backend._automation = object()
        backend._owner_thread_id += 1

        with self.assertRaises(WindowsUiaNativeError) as mismatch:
            backend.close()

        self.assertEqual(mismatch.exception.category, "uia_com_apartment_mismatch")

    def test_hresult_translation_is_typed_and_redacted(self):
        backend = self.backend()

        class ComFault(Exception):
            def __init__(self, hresult):
                super().__init__("sensitive native details")
                self.hresult = hresult

        cases = (
            (
                0x80040201,
                "property",
                AxWorkerErrorCode.ELEMENT_NOT_FOUND,
                "uia_element_unavailable:property",
            ),
            (
                0x80040200,
                "invoke",
                AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                "uia_element_not_enabled:invoke",
            ),
            (
                0x80040204,
                "pattern",
                AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                "uia_pattern_unsupported:pattern",
            ),
            (
                0x80004002,
                "pattern",
                AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                "uia_pattern_unsupported:pattern",
            ),
            (
                0x80131509,
                "expand",
                AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                "uia_invalid_operation:expand",
            ),
            (
                0x80131505,
                "invoke",
                AxWorkerErrorCode.DEADLINE_EXCEEDED,
                "uia_deadline_exceeded",
            ),
            (
                0x80070005,
                "root",
                AxWorkerErrorCode.PROVIDER_UNAVAILABLE,
                "uia_access_denied:root",
            ),
        )

        for hresult, operation, code, category in cases:
            with self.subTest(hresult=hex(hresult), operation=operation):
                translated = backend._translate_error(
                    ComFault(hresult), operation, 10_000_000_000
                )
                self.assertEqual(translated.code, code)
                self.assertEqual(translated.category, category)
                self.assertNotIn("sensitive", translated.safe_message)

    def test_native_uia_timeout_preserves_unknown_mutation_completion(self):
        backend = self.backend()
        backend._automation = object()

        class ComFault(Exception):
            hresult = 0x80131505

        def timed_out():
            raise ComFault("sensitive native details")

        with self.assertRaises(WindowsUiaDeadlineExceeded) as failed:
            backend._call(
                "invoke",
                10_000_000_000,
                timed_out,
                mutation=True,
            )

        self.assertTrue(failed.exception.native_call_started)
        self.assertFalse(failed.exception.native_call_completed)


if __name__ == "__main__":
    unittest.main()
