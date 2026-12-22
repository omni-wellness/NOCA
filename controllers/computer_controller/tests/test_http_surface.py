import ast
import hashlib
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from computer_controller.contracts.adapters import (
    AdapterEnumerateRootsResult,
    AdapterPlatform,
)
from computer_controller.contracts.base import UNSET
from computer_controller.contracts.errors import ErrorCode, build_error
from computer_controller.contracts.execution import (
    CoordinatorCompleted,
    CoordinatorRejected,
)
from computer_controller.contracts.http import (
    AccessibilityActionRequest,
    KeyboardHotkeyRequest,
    KeyboardKeyDownUpRequest,
    KeyboardKeyPressRequest,
    KeyboardTypeRequest,
    MouseClickRequest,
    MouseDragRequest,
    MouseMoveToRequest,
    MouseScrollRequest,
)
from computer_controller.contracts.outcomes import (
    ActionTransactionData,
    CleanupResult,
    CleanupStatus,
    ResourceEpochTransition,
)
from computer_controller.contracts.roots import RootListData, RootQuery
from computer_controller.contracts.scalars import Lane, LeaseMode, RootKind
from computer_controller.contracts.states import (
    ActiveWindowScope,
    DesktopScope,
    RootScope,
    SemanticObserveRequest,
    VisualCaptureQuery,
)
from computer_controller.contracts.testing.builders import (
    build_outcome,
    build_root,
    build_root_record,
)
from computer_controller.core.identities import identity_authority
from computer_controller.services.canonical_adapters import canonical_action_transaction
from computer_controller.services.http_surface import (
    HttpCapabilityUnavailable,
    HttpRootNotFound,
    HttpSurfaceRefusal,
    Phase1HttpApplicationService,
)
from computer_controller.services.root_discovery import RootGoneError, RootNotFoundError
from computer_controller.main import app


SERVICE_ROOT = Path(__file__).resolve().parents[1]
STATE_ID = "state_http_surface_test"
SEMANTIC = {"ref": "@e1"}
VISUAL = {"point": {"space": "capture_px", "x": 10, "y": 20}}
FOCUSED = {"focused": True}


def _wire(model, value):
    return model.model_validate_json(json.dumps(value))


def _requests():
    return (
        (
            _wire(
                AccessibilityActionRequest,
                {
                    "state_id": STATE_ID,
                    "action": {"action": "press", "target": SEMANTIC},
                }
            ),
            "press",
        ),
        (
            _wire(
                MouseClickRequest,
                {"state_id": STATE_ID, "target": VISUAL, "count": 2}
            ),
            "click",
        ),
        (
            _wire(
                MouseMoveToRequest,
                {"state_id": STATE_ID, "target": VISUAL}
            ),
            "move_pointer",
        ),
        (
            _wire(
                MouseDragRequest,
                {"state_id": STATE_ID, "from": VISUAL, "to": VISUAL}
            ),
            "drag",
        ),
        (
            _wire(
                MouseScrollRequest,
                {
                    "state_id": STATE_ID,
                    "target": SEMANTIC,
                    "direction": "down",
                    "amount": 3,
                }
            ),
            "scroll",
        ),
        (
            _wire(
                KeyboardTypeRequest,
                {"state_id": STATE_ID, "target": FOCUSED, "text": "hello"}
            ),
            "type_text",
        ),
        (
            _wire(
                KeyboardKeyPressRequest,
                {"state_id": STATE_ID, "target": FOCUSED, "key": "enter"}
            ),
            "key_press",
        ),
        (
            _wire(
                KeyboardHotkeyRequest,
                {
                    "state_id": STATE_ID,
                    "target": FOCUSED,
                    "keys": ["control", "s"],
                }
            ),
            "hotkey",
        ),
        (
            _wire(
                KeyboardKeyDownUpRequest,
                {
                    "state_id": STATE_ID,
                    "target": FOCUSED,
                    "key": "shift",
                    "duration_ms": 100,
                }
            ),
            "hold_key",
        ),
    )


class CanonicalAdapterTests(unittest.TestCase):
    def test_each_adapter_builds_exactly_one_canonical_action(self):
        for request, expected_action in _requests():
            with self.subTest(action=expected_action):
                canonical = canonical_action_transaction(request)
                self.assertEqual(canonical.state_id, request.state_id)
                self.assertEqual(canonical.deadline_ms, request.deadline_ms)
                self.assertEqual(len(canonical.actions), 1)
                self.assertEqual(canonical.actions[0].action, expected_action)

    def test_convenience_adapters_preserve_action_confidence(self):
        for request, _ in _requests()[1:]:
            with self.subTest(request=type(request).__name__):
                confident = request.model_copy(update={"confidence": 0.25})
                canonical = canonical_action_transaction(confident)
                self.assertEqual(canonical.actions[0].confidence, 0.25)

    def test_drag_wire_request_rejects_python_field_name(self):
        with self.assertRaises(ValueError):
            _wire(
                MouseDragRequest,
                {"state_id": STATE_ID, "from_": VISUAL, "to": VISUAL},
            )

    def test_accessibility_adapter_rejects_visual_actions(self):
        with self.assertRaises(ValueError):
            AccessibilityActionRequest.model_validate(
                {
                    "state_id": STATE_ID,
                    "action": {"action": "move_pointer", "target": VISUAL},
                }
            )

    def test_route_modules_do_not_import_native_or_runtime_owners(self):
        forbidden = {
            "computer_controller.platforms",
            "computer_controller.core.scheduler",
            "computer_controller.core.states",
            "computer_controller.core.physical_input",
        }
        violations = []
        for relative in (
            "api/action_routes.py",
            "api/diagnostic_routes.py",
            "api/health_routes.py",
            "api/read_routes.py",
        ):
            path = SERVICE_ROOT / relative
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    if any(
                        node.module == item or node.module.startswith(item + ".")
                        for item in forbidden
                    ):
                        violations.append((relative, node.lineno, node.module))
        self.assertEqual(violations, [])


class _MutationSpy:
    def __init__(self):
        self.calls = []

    def submit(self, request, **kwargs):
        self.calls.append((request, kwargs))
        return CoordinatorRejected(
            completed=False,
            error=build_error(
                code=ErrorCode.INVALID_TARGET,
                message="Synthetic pre-dispatch refusal.",
                details={"target_kind": "synthetic", "reason": "route test"},
            ),
            cleanup=CleanupResult(
                status=CleanupStatus.NOT_NEEDED,
                released_buttons=[],
                released_keys=[],
                attempted=False,
            ),
            warnings=[],
        )


class _CompletedMutationSpy:
    def __init__(self):
        self.calls = []

    def submit(self, request, **kwargs):
        self.calls.append((request, kwargs))
        return CoordinatorCompleted(
            completed=True,
            data=ActionTransactionData(
                transaction_id="txn_http_completed",
                base_state_id=request.state_id,
                lane=Lane.VISUAL,
                replayed_result=False,
                admitted_at="2026-01-01T00:00:00.000Z",
                completed_at="2026-01-01T00:00:01.000Z",
                results=[build_outcome(lane=Lane.VISUAL)],
                resource_epochs=[
                    ResourceEpochTransition(
                        resource_key="window:synthetic:http:1",
                        mode=LeaseMode.WRITE,
                        before=0,
                        after=0,
                        mutation_dispatched=False,
                    )
                ],
                stopped_after=0,
            ),
            warnings=[],
        )


class _RootService:
    def roots(self, query, **kwargs):
        return RootListData(
            roots=[
                build_root(1, lane=Lane.SEMANTIC).model_copy(
                    update={"parent_root_id": UNSET}
                ),
                build_root(2, lane=Lane.VISUAL).model_copy(
                    update={"parent_root_id": UNSET}
                ),
            ],
            truncated=False,
        )


class _SemanticRoots:
    def __init__(self, records):
        self.records = {record.descriptor.root_id: record for record in records}

    def list_roots(self, query, *, principal_hash):
        return RootListData(
            roots=[record.descriptor for record in self.records.values()],
            truncated=False,
        )

    def require_live(self, root_id, *, principal_hash):
        return self.records[root_id]


class _UnavailableDiagnostics:
    def visual_capabilities(self):
        raise RuntimeError("synthetic unavailable")

    def valid_keys(self):
        raise RuntimeError("synthetic unavailable")


class _FailingMutationService:
    def submit(self, request, **kwargs):
        raise RuntimeError("sensitive internal failure text")


class _MissingVisualRootService:
    def visual_capture(self, query, **kwargs):
        raise HttpRootNotFound(query.root_id)


def _semantic_record(index: int, kind: RootKind, *, active: bool, focused: bool):
    record = build_root_record(index, lane=Lane.SEMANTIC)
    descriptor = record.descriptor.model_copy(
        update={
            "kind": kind,
            "provider": "semantic-http-test",
            "active": active,
            "focused": focused,
        }
    )
    return record.model_copy(
        update={
            "descriptor": descriptor,
            "provider_identity": f"semantic-provider-{index}",
            "native_surface_identity": f"semantic-surface-{index}",
        }
    )


class HttpSemanticScopeTests(unittest.TestCase):
    def test_active_window_matches_native_foreground_not_toolkit_helper(self):
        helper = _semantic_record(41, RootKind.WINDOW, active=True, focused=True)
        window = _semantic_record(42, RootKind.WINDOW, active=False, focused=False)
        from computer_controller.contracts.scalars import Rect
        helper = helper.model_copy(update={"descriptor": helper.descriptor.model_copy(update={
            "pid": 100, "bounds": Rect(x=-1000, y=-1000, width=5, height=5),
        })})
        window = window.model_copy(update={"descriptor": window.descriptor.model_copy(update={
            "pid": 200, "bounds": Rect(x=100, y=100, width=600, height=400),
        })})
        native = window.model_copy(update={"descriptor": window.descriptor.model_copy(update={
            "root_id": "root_native_foreground", "provider": "visual-test", "active": True,
        })})
        # Even a focused helper from the same application must not win when
        # its bounds do not overlap the native foreground window.
        same_app_helper = helper.model_copy(update={"descriptor": helper.descriptor.model_copy(update={
            "pid": 200, "root_id": "root_same_app_helper",
        })})
        service = self._service([helper, same_app_helper, window, native])
        service._visual_provider = "visual-test"
        request = SemanticObserveRequest(scope=ActiveWindowScope(type="active_window"))
        self.assertEqual(service._semantic_root(request, "0" * 16).descriptor.root_id,
                         window.descriptor.root_id)
        service = self._service([helper, same_app_helper, native])
        service._visual_provider = "visual-test"
        with self.assertRaises(HttpRootNotFound):
            service._semantic_root(request, "0" * 16)

    def _service(self, records):
        return Phase1HttpApplicationService(
            identities=None,
            clock=None,
            scheduler=None,
            root_discovery=_SemanticRoots(records),
            semantic_provider="semantic-http-test",
        )

    def test_active_window_scope_does_not_select_active_desktop(self):
        desktop = _semantic_record(
            31, RootKind.DESKTOP, active=True, focused=False
        )
        window = _semantic_record(
            32, RootKind.WINDOW, active=True, focused=True
        )
        selected = self._service([desktop, window])._semantic_root(
            SemanticObserveRequest(scope=ActiveWindowScope(type="active_window")),
            "0" * 16,
        )
        self.assertEqual(selected.descriptor.root_id, window.descriptor.root_id)

    def test_desktop_scope_does_not_select_active_window(self):
        window = _semantic_record(
            33, RootKind.WINDOW, active=True, focused=True
        )
        desktop = _semantic_record(
            34, RootKind.DESKTOP, active=True, focused=False
        )
        selected = self._service([window, desktop])._semantic_root(
            SemanticObserveRequest(scope=DesktopScope(type="desktop")),
            "0" * 16,
        )
        self.assertEqual(selected.descriptor.root_id, desktop.descriptor.root_id)


class HttpRootRefreshTests(unittest.TestCase):
    def test_unknown_display_is_validation_error_before_capture(self):
        service, _ = self._service(visual_adapter=mock.Mock())
        service.screen_geometry = mock.Mock(return_value=mock.Mock(displays=[]))
        with self.assertRaises(HttpSurfaceRefusal) as caught:
            service.visual_capture(
                VisualCaptureQuery(display_id="missing"),
                principal_hash="0" * 16,
                absolute_deadline_monotonic_ns=1_000,
                cancellation=mock.Mock(),
            )
        self.assertEqual(caught.exception.code, ErrorCode.VALIDATION_ERROR)

    def test_capture_request_errors_are_validation_errors_not_capture_unavailable(self):
        from computer_controller.services import http_surface
        from computer_controller.services.visual_capture import (
            VisualCaptureError,
            VisualCaptureRequestError,
        )

        service, _ = self._service(visual_adapter=mock.Mock())
        service._refresh_roots = mock.Mock(return_value={"visual-http-test"})
        service._visual_root = mock.Mock(return_value=mock.Mock())
        service._scheduler.acquire.return_value = mock.Mock(
            lease_id="lease_capture", epochs=[mock.Mock(resource_key="window:test", epoch=0)]
        )
        service._clock.monotonic_ns.return_value = 1
        cases = (
            (VisualCaptureRequestError("width too large", "query.model_width"), ErrorCode.VALIDATION_ERROR),
            (VisualCaptureError("capture failed"), ErrorCode.CAPTURE_UNAVAILABLE),
        )
        with mock.patch.object(http_surface, "root_resource_key", return_value="window:test"):
            for error, expected in cases:
                service._visual_capture.capture.side_effect = error
                with self.assertRaises(HttpSurfaceRefusal) as caught:
                    service.visual_capture(
                        VisualCaptureQuery(model_width=100_000),
                        principal_hash="0" * 16,
                        absolute_deadline_monotonic_ns=1_000,
                        cancellation=mock.Mock(cancellation_id="cancel_capture"),
                    )
                self.assertEqual(caught.exception.code, expected)
        self.assertEqual(caught.exception.code, ErrorCode.CAPTURE_UNAVAILABLE)

    @staticmethod
    def _service(*, visual_adapter=None, semantic_service=None):
        identities = mock.Mock()
        identities.new_request_id.return_value = "req_http_root_refresh"
        clock = mock.Mock()
        clock.wall_timestamp.return_value = "2026-08-31T12:00:00.000Z"
        roots = mock.Mock()
        service = Phase1HttpApplicationService(
            identities=identities,
            clock=clock,
            scheduler=mock.Mock(),
            root_discovery=roots,
            visual_adapter=visual_adapter,
            visual_provider="visual-http-test" if visual_adapter else None,
            visual_platform=(AdapterPlatform.MACOS if visual_adapter else None),
            visual_capture=mock.Mock() if visual_adapter else None,
            semantic_provider=(
                "semantic-http-test" if semantic_service is not None else None
            ),
            semantic_service=semantic_service,
        )
        return service, roots

    def test_transient_excluding_refresh_is_not_authoritative(self):
        adapter = mock.Mock()
        adapter.enumerate_roots.return_value = AdapterEnumerateRootsResult(
            provider_generation=1,
            roots=[],
        )
        service, roots = self._service(visual_adapter=adapter)

        service._refresh_roots(
            RootQuery(include_transient=False, limit=500),
            principal_hash="0" * 16,
            absolute_deadline_monotonic_ns=1_000,
            cancellation=mock.Mock(),
        )
        self.assertFalse(
            roots.reconcile_provider_result.call_args.kwargs["authoritative"]
        )

        service._refresh_roots(
            RootQuery(include_transient=True, limit=500),
            principal_hash="0" * 16,
            absolute_deadline_monotonic_ns=1_000,
            cancellation=mock.Mock(),
        )
        self.assertTrue(
            roots.reconcile_provider_result.call_args.kwargs["authoritative"]
        )

    def test_visual_discovery_failure_is_logged(self):
        adapter = mock.Mock()
        adapter.enumerate_roots.side_effect = RuntimeError("x11 went away")
        service, _roots = self._service(visual_adapter=adapter)

        with self.assertLogs("computer_controller.services.http_surface", "WARNING") as logs, \
                self.assertRaises(HttpCapabilityUnavailable):
            service._refresh_roots(
                RootQuery(include_transient=True, limit=500),
                principal_hash="0" * 16,
                absolute_deadline_monotonic_ns=1_000,
                cancellation=mock.Mock(),
            )
        self.assertIn("Visual root discovery failed: provider=visual-http-test", logs.output[0])

    def test_semantic_observation_refresh_includes_transient_roots(self):
        semantic = mock.Mock()
        semantic.observe.return_value = object()
        service, _ = self._service(semantic_service=semantic)
        service._refresh_roots = mock.Mock(return_value={"semantic-http-test"})
        service._semantic_root = mock.Mock(return_value=mock.Mock())

        service.semantic_observe(
            SemanticObserveRequest(scope=DesktopScope(type="desktop")),
            principal_hash="0" * 16,
            absolute_deadline_monotonic_ns=1_000,
            cancellation=mock.Mock(),
        )

        query = service._refresh_roots.call_args.args[0]
        self.assertTrue(query.include_transient)

    def test_reading_a_window_lists_its_process_and_everything_only_on_failure(self):
        semantic, observed = mock.Mock(), object()
        service, roots = self._service(semantic_service=semantic)
        roots.require_live.return_value.descriptor.pid = 1234
        service._refresh_roots = mock.Mock(return_value={"semantic-http-test"})
        service._semantic_root = mock.Mock(return_value=mock.Mock())

        def read(*answers):
            semantic.observe.side_effect = answers
            service._refresh_roots.reset_mock()
            answer = service.semantic_observe(
                SemanticObserveRequest(scope=RootScope(type="root", root_id="root_" + "a" * 24)),
                principal_hash="0" * 16,
                absolute_deadline_monotonic_ns=1_000,
                cancellation=mock.Mock(),
            )
            self.assertIs(answer, observed)
            pids = [call.args[0].pid for call in service._refresh_roots.call_args_list]
            return [pid if isinstance(pid, int) else None for pid in pids]

        self.assertEqual(read(observed), [1234])
        self.assertEqual(read(RootGoneError(roots.require_live.return_value), observed), [1234, None])

    def test_visual_capture_refresh_includes_transient_roots(self):
        service, _ = self._service(visual_adapter=mock.Mock())
        service._refresh_roots = mock.Mock(return_value={"visual-http-test"})
        service._visual_root = mock.Mock(side_effect=RootNotFoundError())

        with self.assertRaises(HttpRootNotFound):
            service.visual_capture(
                VisualCaptureQuery(),
                principal_hash="0" * 16,
                absolute_deadline_monotonic_ns=1_000,
                cancellation=mock.Mock(),
            )

        query = service._refresh_roots.call_args.args[0]
        self.assertTrue(query.include_transient)


class HttpAdmissionTests(unittest.TestCase):
    def test_verifier_credentials_preserve_scopes_and_reject_legacy_in_strict_mode(self):
        token="synthetic-verifier-admission"
        self.token_file.write_text("sha256:"+hashlib.sha256(token.encode()).hexdigest()+"\tcomputer.observe.semantic\n")
        with mock.patch.dict(os.environ,{"NOCA_SERVICE_CREDENTIAL_FORMAT":"sha256-v1"}),TestClient(app) as client:
            accepted=client.get("/health/live",headers={"Authorization":"Bearer "+token})
            self.assertEqual(accepted.status_code,200)
            denied=client.get("/health/live",headers={"Authorization":"Bearer wrong"})
            self.assertEqual(denied.status_code,401)
            forbidden=client.post("/mouse/moveTo",headers={"Authorization":"Bearer "+token},json={"state_id":STATE_ID,"target":VISUAL})
            self.assertEqual(forbidden.status_code,403)
            self.token_file.write_text(token+"\n")
            legacy=client.get("/health/live",headers={"Authorization":"Bearer "+token})
            self.assertEqual(legacy.status_code,401)

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        token_file = Path(self.temp_dir.name) / "tokens"
        token_file.write_text("full-token\nother-token\n", encoding="utf-8")
        self.token_file = token_file
        self.environment = mock.patch.dict(
            os.environ,
            {
                "NOCA_SERVICE_AUTH_TOKEN_FILE": str(token_file),
                "NOCA_SERVICE_AUTH_PUBLIC_DOCS": "true",
            },
            clear=False,
        )
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.temp_dir.cleanup()

    def test_convenience_route_calls_mutation_service_once_with_route_binding(self):
        spy = _MutationSpy()
        with TestClient(app) as client:
            client.app.state.mutation_service = spy
            response = client.post(
                "/mouse/click",
                headers={"Authorization": "Bearer full-token"},
                json={"state_id": STATE_ID, "target": VISUAL},
            )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "invalid_target")
        self.assertEqual(len(spy.calls), 1)
        canonical, kwargs = spy.calls[0]
        self.assertEqual(len(canonical.actions), 1)
        self.assertEqual(canonical.actions[0].action, "click")
        self.assertEqual(kwargs["route"], "/mouse/click")
        self.assertNotIn("full-token", repr(kwargs["auth"]))

    def test_scope_failure_and_validation_failure_precede_dispatch(self):
        scoped_file = Path(self.temp_dir.name) / "scoped-token"
        scoped_file.write_text(
            "observe-token\tcomputer.observe.semantic\n",
            encoding="utf-8",
        )
        spy = _MutationSpy()
        with (
            mock.patch.dict(
                os.environ,
                {"NOCA_SERVICE_AUTH_TOKEN_FILE": str(scoped_file)},
                clear=False,
            ),
            TestClient(app) as client,
        ):
            client.app.state.mutation_service = spy
            forbidden = client.post(
                "/mouse/moveTo",
                headers={"Authorization": "Bearer observe-token"},
                json={"state_id": STATE_ID, "target": VISUAL},
            )
            invalid = client.post(
                "/mouse/moveTo",
                headers={"Authorization": "Bearer observe-token"},
                json={
                    "state_id": STATE_ID,
                    "target": VISUAL,
                    "unexpected": True,
                },
            )
        self.assertEqual(forbidden.status_code, 403)
        self.assertEqual(forbidden.json()["error"]["code"], "scope_required")
        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(invalid.json()["error"]["code"], "validation_error")
        self.assertEqual(spy.calls, [])

    def test_wrong_media_type_is_typed_before_dispatch(self):
        spy = _MutationSpy()
        with TestClient(app) as client:
            client.app.state.mutation_service = spy
            response = client.post(
                "/actions",
                headers={
                    "Authorization": "Bearer full-token",
                    "Content-Type": "text/plain",
                },
                content="{}",
            )
        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.json()["error"]["code"], "unsupported_media_type")
        self.assertEqual(
            response.headers["content-type"],
            "application/json; charset=utf-8",
        )
        self.assertEqual(spy.calls, [])

    def test_missing_target_and_over_limit_body_fail_before_dispatch(self):
        spy = _MutationSpy()
        with TestClient(app) as client:
            client.app.state.mutation_service = spy
            missing_target = client.post(
                "/mouse/click",
                headers={"Authorization": "Bearer full-token"},
                json={"state_id": STATE_ID},
            )
            too_large = client.post(
                "/actions",
                headers={
                    "Authorization": "Bearer full-token",
                    "Content-Type": "application/json",
                    "Content-Length": str(
                        client.app.state.runtime_config.public_json_request_max_bytes
                        + 1
                    ),
                },
                content="{}",
            )
        self.assertEqual(missing_target.status_code, 422)
        self.assertEqual(
            missing_target.json()["error"]["code"], "validation_error"
        )
        self.assertEqual(too_large.status_code, 413)
        self.assertEqual(too_large.json()["error"]["code"], "request_too_large")
        self.assertEqual(spy.calls, [])

    def test_chunked_body_is_bounded_while_streaming(self):
        spy = _MutationSpy()
        with TestClient(app) as client:
            client.app.state.mutation_service = spy
            client.app.state.runtime_config = (
                client.app.state.runtime_config.model_copy(
                    update={"public_json_request_max_bytes": 1_024}
                )
            )
            response = client.post(
                "/actions",
                headers={
                    "Authorization": "Bearer full-token",
                    "Content-Type": "application/json",
                },
                content=(chunk for chunk in (b"{" + b" " * 700, b" " * 700 + b"}")),
            )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["error"]["code"], "request_too_large")
        self.assertEqual(spy.calls, [])

    def test_completed_non_dispatched_result_is_http_200(self):
        spy = _CompletedMutationSpy()
        with TestClient(app) as client:
            client.app.state.mutation_service = spy
            response = client.post(
                "/mouse/click",
                headers={"Authorization": "Bearer full-token"},
                json={"state_id": STATE_ID, "target": VISUAL},
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        result = response.json()["data"]["results"][0]
        self.assertFalse(result["dispatched"])
        self.assertEqual(len(spy.calls), 1)

    def test_root_discovery_filters_results_to_admitted_observation_lane(self):
        self.token_file.write_text(
            "semantic-token\tcomputer.observe.semantic\n"
            "visual-token\tcomputer.observe.visual\n",
            encoding="utf-8",
        )
        with TestClient(app) as client:
            client.app.state.http_service = _RootService()
            semantic = client.get(
                "/accessibility/roots",
                headers={"Authorization": "Bearer semantic-token"},
            )
            visual = client.get(
                "/accessibility/roots",
                headers={"Authorization": "Bearer visual-token"},
            )
        self.assertEqual(semantic.status_code, 200)
        self.assertEqual(visual.status_code, 200)
        self.assertCountEqual(
            semantic.json()["data"]["roots"][0]["capabilities"],
            ["semantic_observe", "semantic_action"],
        )
        self.assertCountEqual(
            visual.json()["data"]["roots"][0]["capabilities"],
            ["visual_observe", "visual_action"],
        )
        self.assertNotIn("parent_root_id", semantic.json()["data"]["roots"][0])
        self.assertNotIn("parent_root_id", visual.json()["data"]["roots"][0])

    def test_unavailable_capability_is_typed(self):
        with TestClient(app) as client:
            client.app.state.diagnostics_service = _UnavailableDiagnostics()
            response = client.get(
                "/screenshot/capabilities",
                headers={"Authorization": "Bearer full-token"},
            )
        self.assertEqual(response.json()["error"]["code"], "unsupported_capability")

    def test_unavailable_valid_key_catalog_is_typed(self):
        with TestClient(app) as client:
            client.app.state.diagnostics_service = _UnavailableDiagnostics()
            response = client.get(
                "/debug/validKeys",
                headers={"Authorization": "Bearer full-token"},
            )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["error"]["code"], "unsupported_capability"
        )

    def test_unhandled_route_failure_uses_redacted_universal_envelope(self):
        with TestClient(app, raise_server_exceptions=False) as client:
            client.app.state.mutation_service = _FailingMutationService()
            response = client.post(
                "/mouse/click",
                headers={"Authorization": "Bearer full-token"},
                json={"state_id": STATE_ID, "target": VISUAL},
            )
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["code"], "internal_error")
        self.assertNotIn("sensitive", response.text)
        self.assertEqual(response.headers["x-request-id"], response.json()["request_id"])

    def test_missing_screenshot_root_is_typed_and_not_retryable(self):
        with TestClient(app) as client:
            client.app.state.http_service = _MissingVisualRootService()
            response = client.get(
                "/screenshot/?root_id=root_missing_visual",
                headers={"Authorization": "Bearer full-token"},
            )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "root_not_found")
        self.assertFalse(response.json()["error"]["retryable"])

    def test_conflicting_screenshot_selectors_are_validation_error(self):
        with TestClient(app) as client:
            service = mock.Mock()
            client.app.state.http_service = service
            response = client.get(
                "/screenshot/?root_id=root_visual_test&display_id=display-test",
                headers={"Authorization": "Bearer full-token"},
            )
            service.visual_capture.assert_not_called()
        self.assertEqual(response.status_code, 422)
        self.assertFalse(response.json()["ok"])
        self.assertEqual(response.json()["error"]["code"], "validation_error")

    def test_root_discovery_without_observation_scope_is_typed(self):
        self.token_file.write_text(
            "debug-token\tcomputer.debug\n",
            encoding="utf-8",
        )
        with TestClient(app) as client:
            client.app.state.http_service = _RootService()
            response = client.get(
                "/accessibility/roots",
                headers={"Authorization": "Bearer debug-token"},
            )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["error"]["code"], "scope_required")

    def test_artifact_download_is_owner_and_scope_bound_with_strong_headers(self):
        payload = b"synthetic-artifact-bytes"
        with TestClient(app) as client:
            principal_hash = _principal_hash("full-token")
            expires_at = (
                datetime.now(timezone.utc) + timedelta(minutes=5)
            ).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            artifact = client.app.state.base_artifact_store.put_screenshot(
                payload,
                principal_hash=principal_hash,
                media_type="image/png",
                sha256=hashlib.sha256(payload).hexdigest(),
                expires_at=expires_at,
                state_id="state_http_artifact",
            )
            downloaded = client.get(
                f"/artifacts/{artifact.artifact_id}",
                headers={"Authorization": "Bearer full-token"},
            )
            wrong_owner = client.get(
                f"/artifacts/{artifact.artifact_id}",
                headers={"Authorization": "Bearer other-token"},
            )
            ranged = client.get(
                f"/artifacts/{artifact.artifact_id}",
                headers={
                    "Authorization": "Bearer full-token",
                    "Range": "bytes=0-3",
                },
            )
        self.assertEqual(downloaded.status_code, 200)
        self.assertEqual(downloaded.content, payload)
        self.assertEqual(downloaded.headers["content-length"], str(len(payload)))
        self.assertEqual(
            downloaded.headers["etag"],
            f'"{hashlib.sha256(payload).hexdigest()}"',
        )
        self.assertEqual(downloaded.headers["cache-control"], "private, no-store")
        self.assertEqual(wrong_owner.status_code, 404)
        self.assertEqual(wrong_owner.json()["error"]["code"], "artifact_not_found")
        self.assertEqual(ranged.status_code, 400)

    def test_artifact_bound_scope_is_checked_after_owner_resolution(self):
        self.token_file.write_text(
            "visual-token\tcomputer.observe.visual\n",
            encoding="utf-8",
        )
        payload = b"debug-scoped-artifact"
        with TestClient(app) as client:
            artifact = client.app.state.base_artifact_store.put_screenshot(
                payload,
                principal_hash=_principal_hash("visual-token"),
                media_type="image/png",
                sha256=hashlib.sha256(payload).hexdigest(),
                expires_at=(
                    datetime.now(timezone.utc) + timedelta(minutes=5)
                ).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                state_id="state_http_artifact_scope",
                required_scope="computer.debug",
            )
            response = client.get(
                f"/artifacts/{artifact.artifact_id}",
                headers={"Authorization": "Bearer visual-token"},
            )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["error"]["code"], "scope_required")


def _principal_hash(token: str) -> str:
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return identity_authority.principal_hash(f"bearer:{fingerprint}")


if __name__ == "__main__":
    unittest.main()
