"""Transport-independent application service for the Phase 1 HTTP surface."""

# Modified by Omni Wellness, December 2026: reading a window lists its own process first.

from __future__ import annotations

import contextlib
import logging

from computer_controller.contracts.adapters import (
    AdapterContext,
    AdapterEnumerateRootsRequest,
    AdapterGeometryRequest,
    AdapterPlatform,
)
from computer_controller.contracts.base import CONTRACT_VERSION, UnsetType
from computer_controller.contracts.errors import ErrorCode
from computer_controller.contracts.outcomes import CleanupStatus
from computer_controller.contracts.roots import RootCapability, RootListData, RootQuery
from computer_controller.contracts.scalars import RootKind
from computer_controller.contracts.scheduler import (
    EpochPolicy,
    LeaseMode,
    LeaseRelease,
    LeaseRequest,
    ResourceClaim,
)
from computer_controller.contracts.states import (
    ActiveWindowScope,
    DesktopScope,
    RootScope,
    ScreenGeometryData,
    SemanticExpandRequest,
    SemanticInspectRequest,
    SemanticObserveRequest,
    SemanticReadTextRequest,
    SemanticSearchRequest,
    VisualCaptureData,
    VisualCaptureQuery,
)
from computer_controller.contracts.stores import RootRecord
from computer_controller.contracts.workers import (
    AxCommand,
    AxEnumerateRootsPayload,
    AxEnumerateRootsResult,
    AxRequestEnvelope,
)
from computer_controller.core.resource_lifecycle import root_resource_key
from computer_controller.core.semantic import (
    SemanticContinuationError,
    SemanticLiveReadUnsupported,
    SemanticReferenceError,
    SemanticStateUnavailable,
)
from computer_controller.services.root_discovery import (
    RootGoneError,
    RootNotFoundError,
)
from computer_controller.services.semantic import (
    SemanticObservationRefused,
    SemanticWorkerFailure,
)
from computer_controller.services.visual_capture import (
    VisualCaptureError,
    VisualCaptureRequestError,
    VisualCaptureUnsupported,
)


_WINDOW_ROOT_KINDS = frozenset(
    {
        RootKind.WINDOW,
        RootKind.DIALOG,
        RootKind.SHEET,
        RootKind.POPOVER,
        RootKind.MENU,
    }
)


class HttpSurfaceError(RuntimeError):
    pass


class HttpSurfaceRefusal(HttpSurfaceError):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, object],
        *,
        retryable: bool | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details
        self.retryable = retryable


class HttpRootNotFound(HttpSurfaceError):
    def __init__(self, root_id: str) -> None:
        super().__init__("root is not available")
        self.root_id = root_id


class HttpCapabilityUnavailable(HttpSurfaceError):
    def __init__(self, capability: str, provider: str) -> None:
        super().__init__("required capability is unavailable")
        self.capability = capability
        self.provider = provider


class Phase1HttpApplicationService:
    """Join route-safe application seams without exposing native owners."""

    def __init__(
        self,
        *,
        identities,
        clock,
        scheduler,
        root_discovery,
        visual_adapter=None,
        visual_provider: str | None = None,
        visual_platform: AdapterPlatform | None = None,
        visual_capture=None,
        semantic_worker=None,
        semantic_provider: str | None = None,
        semantic_service=None,
    ) -> None:
        self._identities = identities
        self._clock = clock
        self._scheduler = scheduler
        self._roots = root_discovery
        self._visual_adapter = visual_adapter
        self._visual_provider = visual_provider
        self._visual_platform = visual_platform
        self._visual_capture = visual_capture
        self._semantic_worker = semantic_worker
        self._semantic_provider = semantic_provider
        self._semantic = semantic_service

    def roots(
        self,
        query: RootQuery,
        *,
        principal_hash: str,
        absolute_deadline_monotonic_ns: int,
        cancellation,
    ) -> RootListData:
        self._refresh_roots(
            query,
            principal_hash=principal_hash,
            absolute_deadline_monotonic_ns=absolute_deadline_monotonic_ns,
            cancellation=cancellation,
        )
        return self._roots.list_roots(query, principal_hash=principal_hash)

    def semantic_observe(
        self,
        request: SemanticObserveRequest,
        *,
        principal_hash: str,
        absolute_deadline_monotonic_ns: int,
        cancellation,
    ):
        if self._semantic is None or self._semantic_provider is None:
            raise HttpCapabilityUnavailable("semantic_observe", "unavailable")
        pid = self._scoped_pid(request, principal_hash)
        if pid is not None:
            # Only the window's own process is listed again. Whatever goes wrong is
            # answered from a whole listing below, so a closed window still reads as gone.
            with contextlib.suppress(
                HttpSurfaceError, RootNotFoundError, RootGoneError,
                SemanticObservationRefused, SemanticWorkerFailure,
            ):  # fmt: skip
                self._refresh_roots(
                    RootQuery(include_transient=True, limit=500, pid=pid),
                    principal_hash=principal_hash,
                    absolute_deadline_monotonic_ns=absolute_deadline_monotonic_ns,
                    cancellation=cancellation,
                )
                return self._semantic.observe(
                    request,
                    root=self._semantic_root(request, principal_hash),
                    principal_hash=principal_hash,
                    absolute_deadline_monotonic_ns=absolute_deadline_monotonic_ns,
                    cancellation=cancellation,
                )
        refreshed = self._refresh_roots(
            RootQuery(include_transient=True, limit=500),
            principal_hash=principal_hash,
            absolute_deadline_monotonic_ns=absolute_deadline_monotonic_ns,
            cancellation=cancellation,
        )
        if self._semantic_provider not in refreshed:
            raise HttpCapabilityUnavailable(
                "semantic_root_discovery",
                self._semantic_provider,
            )
        try:
            root = self._semantic_root(request, principal_hash)
            return self._semantic.observe(
                request,
                root=root,
                principal_hash=principal_hash,
                absolute_deadline_monotonic_ns=absolute_deadline_monotonic_ns,
                cancellation=cancellation,
            )
        except (RootNotFoundError, HttpRootNotFound):
            requested = (
                request.scope.root_id
                if isinstance(request.scope, RootScope)
                else "root_semantic_active"
            )
            raise self._root_not_found(requested) from None
        except RootGoneError as exc:
            descriptor = exc.record.descriptor
            raise HttpSurfaceRefusal(
                ErrorCode.ROOT_GONE,
                "The requested root is no longer active.",
                {
                    "root_id": descriptor.root_id,
                    "root_generation": descriptor.root_generation,
                },
                retryable=False,
            ) from None
        except SemanticObservationRefused as exc:
            raise HttpSurfaceRefusal(
                ErrorCode.INVALID_REQUEST,
                "The semantic observation was refused.",
                {"reason": str(exc)[:512]},
            ) from None
        except SemanticWorkerFailure as exc:
            raise HttpSurfaceRefusal(
                ErrorCode.WORKER_UNAVAILABLE,
                "The semantic worker could not form an observation.",
                {
                    "provider": self._semantic_provider,
                    "ready_count": 0,
                    "configured_count": 1,
                },
            ) from exc

    def semantic_search(self, request: SemanticSearchRequest, *, principal_hash: str):
        self._require_semantic()
        return self._semantic_read(
            request.state_id,
            lambda: self._semantic.search(request, principal_hash=principal_hash),
        )

    def semantic_expand(self, request: SemanticExpandRequest, *, principal_hash: str):
        self._require_semantic()
        return self._semantic_read(
            request.state_id,
            lambda: self._semantic.expand(request, principal_hash=principal_hash),
        )

    def semantic_inspect(self, request: SemanticInspectRequest, *, principal_hash: str):
        self._require_semantic()
        return self._semantic_read(
            request.state_id,
            lambda: self._semantic.inspect(request, principal_hash=principal_hash),
        )

    def semantic_read_text(self, request: SemanticReadTextRequest, *, principal_hash: str):
        self._require_semantic()
        return self._semantic_read(
            request.state_id,
            lambda: self._semantic.read_text(request, principal_hash=principal_hash),
        )

    def visual_capture(
        self,
        query: VisualCaptureQuery,
        *,
        principal_hash: str,
        absolute_deadline_monotonic_ns: int,
        cancellation,
    ) -> VisualCaptureData:
        self._require_visual()
        if not isinstance(query.display_id, UnsetType):
            screen = self.screen_geometry(absolute_deadline_monotonic_ns=absolute_deadline_monotonic_ns)
            if not any(display.display_id == query.display_id for display in screen.displays):
                raise HttpSurfaceRefusal(
                    ErrorCode.VALIDATION_ERROR, "The requested display does not exist.",
                    {"fields": ["query.display_id"]}, retryable=False,
                )
        refreshed = self._refresh_roots(
            RootQuery(include_transient=True, limit=500),
            principal_hash=principal_hash,
            absolute_deadline_monotonic_ns=absolute_deadline_monotonic_ns,
            cancellation=cancellation,
        )
        if self._visual_provider not in refreshed:
            raise HttpCapabilityUnavailable(
                "visual_root_discovery",
                self._visual_provider,
            )
        try:
            root = self._visual_root(query, principal_hash)
        except RootNotFoundError:
            requested = (
                query.root_id
                if not isinstance(query.root_id, UnsetType)
                else "root_visual_desktop"
            )
            raise HttpRootNotFound(requested) from None
        except RootGoneError as exc:
            descriptor = exc.record.descriptor
            raise HttpSurfaceRefusal(
                ErrorCode.ROOT_GONE,
                "The requested root is no longer active.",
                {
                    "root_id": descriptor.root_id,
                    "root_generation": descriptor.root_generation,
                },
                retryable=False,
            ) from None
        resource_key = root_resource_key(root)
        request_id = self._identities.new_request_id()
        lease = self._scheduler.acquire(
            LeaseRequest(
                contract_version=CONTRACT_VERSION,
                request_id=request_id,
                principal_hash=principal_hash,
                claims=[
                    ResourceClaim(
                        resource_key=resource_key,
                        mode=LeaseMode.READ,
                        epoch_policy=EpochPolicy.IGNORE_FOR_READ,
                        mutation=False,
                    )
                ],
                absolute_deadline_monotonic_ns=absolute_deadline_monotonic_ns,
                cancellation_id=cancellation.cancellation_id,
            ),
            cancellation,
        )
        primary_failed = False
        try:
            epoch = next(
                item.epoch
                for item in lease.epochs
                if item.resource_key == resource_key
            )
            try:
                return self._visual_capture.capture(
                    query,
                    context=AdapterContext(
                        contract_version=CONTRACT_VERSION,
                        request_id=request_id,
                        absolute_deadline_monotonic_ns=(
                            absolute_deadline_monotonic_ns
                        ),
                        platform=self._visual_platform,
                        provider=self._visual_provider,
                        lease_id=lease.lease_id,
                    ),
                    principal_hash=principal_hash,
                    root=root,
                    resource_epoch=epoch,
                    cancellation=cancellation,
                )
            except VisualCaptureRequestError as exc:
                raise HttpSurfaceRefusal(
                    ErrorCode.VALIDATION_ERROR,
                    str(exc),
                    {"fields": [exc.field]},
                    retryable=False,
                ) from None
            except VisualCaptureUnsupported:
                raise HttpSurfaceRefusal(
                    ErrorCode.CAPTURE_UNAVAILABLE,
                    "Visual capture is unavailable for the requested root.",
                    {"backend_category": "capture_unsupported"},
                ) from None
            except VisualCaptureError:
                raise HttpSurfaceRefusal(
                    ErrorCode.CAPTURE_UNAVAILABLE,
                    "Visual capture could not form a valid state.",
                    {"backend_category": "capture_failed"},
                ) from None
        except BaseException:
            primary_failed = True
            raise
        finally:
            try:
                self._scheduler.release(
                    LeaseRelease(
                        contract_version=CONTRACT_VERSION,
                        lease_id=lease.lease_id,
                        cleanup_status=CleanupStatus.NOT_NEEDED,
                        released_at_monotonic_ns=max(1, self._clock.monotonic_ns()),
                    )
                )
            except BaseException:
                if not primary_failed:
                    raise

    def screen_geometry(
        self,
        *,
        absolute_deadline_monotonic_ns: int,
    ) -> ScreenGeometryData:
        self._require_visual_geometry()
        try:
            result = self._visual_adapter.get_screen_geometry(
                AdapterGeometryRequest(
                    context=AdapterContext(
                        contract_version=CONTRACT_VERSION,
                        request_id=self._identities.new_request_id(),
                        absolute_deadline_monotonic_ns=(
                            absolute_deadline_monotonic_ns
                        ),
                        platform=self._visual_platform,
                        provider=self._visual_provider,
                        lease_id="lease_geometry_read",
                    )
                )
            )
        except RuntimeError:
            raise HttpCapabilityUnavailable(
                "screen_geometry",
                self._visual_provider,
            ) from None
        return result.screen

    def _refresh_roots(
        self,
        query: RootQuery,
        *,
        principal_hash: str,
        absolute_deadline_monotonic_ns: int,
        cancellation,
    ) -> frozenset[str]:
        refreshed: set[str] = set()
        pid = None if isinstance(query.pid, UnsetType) else query.pid
        authoritative = pid is None and query.include_transient
        if self._visual_adapter is not None and self._visual_provider is not None:
            try:
                result = self._visual_adapter.enumerate_roots(
                    AdapterEnumerateRootsRequest(
                        context=AdapterContext(
                            contract_version=CONTRACT_VERSION,
                            request_id=self._identities.new_request_id(),
                            absolute_deadline_monotonic_ns=(
                                absolute_deadline_monotonic_ns
                            ),
                            platform=self._visual_platform,
                            provider=self._visual_provider,
                            lease_id="lease_root_discovery",
                        ),
                        include_transient=query.include_transient,
                        **({"pid": pid} if pid is not None else {}),
                    )
                )
            except RuntimeError as exc:
                logging.getLogger(__name__).warning(
                    "Visual root discovery failed: provider=%s error=%s: %s",
                    self._visual_provider, type(exc).__name__, getattr(exc, "reason", exc),
                )
            else:
                self._roots.reconcile_provider_result(
                    result,
                    principal_hash=principal_hash,
                    provider=self._visual_provider,
                    authoritative=authoritative,
                    discovered_at=self._clock.wall_timestamp(),
                    absolute_deadline_monotonic_ns=(
                        absolute_deadline_monotonic_ns
                    ),
                    cancellation=cancellation,
                )
                refreshed.add(self._visual_provider)
        if self._semantic_worker is not None and self._semantic_provider is not None:
            request_id = self._identities.new_request_id()
            try:
                response = self._semantic_worker.send(
                    AxRequestEnvelope(
                        contract_version=CONTRACT_VERSION,
                        request_id=request_id,
                        command=AxCommand.ENUMERATE_ROOTS,
                        absolute_deadline_monotonic_ns=(
                            absolute_deadline_monotonic_ns
                        ),
                        worker_generation=self._semantic_worker.generation,
                        payload=AxEnumerateRootsPayload(
                            provider=self._semantic_provider,
                            include_transient=query.include_transient,
                            **({"pid": pid} if pid is not None else {}),
                        ),
                    )
                )
            except RuntimeError:
                response = None
            if response is not None and not response.ok:
                logging.getLogger(__name__).warning(
                    "Semantic root discovery failed: provider=%s code=%s category=%s",
                    self._semantic_provider, response.error.code, response.error.category,
                )
            if response is not None and response.ok and isinstance(
                response.data, AxEnumerateRootsResult
            ):
                self._roots.reconcile_provider_result(
                    response.data,
                    principal_hash=principal_hash,
                    provider=self._semantic_provider,
                    authoritative=authoritative,
                    discovered_at=self._clock.wall_timestamp(),
                    absolute_deadline_monotonic_ns=(
                        absolute_deadline_monotonic_ns
                    ),
                    cancellation=cancellation,
                )
                refreshed.add(self._semantic_provider)
        if not refreshed:
            raise HttpCapabilityUnavailable("root_discovery", "unavailable")
        return frozenset(refreshed)

    def _scoped_pid(
        self, request: SemanticObserveRequest, principal_hash: str
    ) -> int | None:
        if not isinstance(request.scope, RootScope):
            return None
        try:
            record = self._roots.require_live(
                request.scope.root_id, principal_hash=principal_hash
            )
        except (RootNotFoundError, RootGoneError):
            return None
        pid = record.descriptor.pid
        return None if isinstance(pid, UnsetType) else pid

    def _semantic_root(
        self,
        request: SemanticObserveRequest,
        principal_hash: str,
    ) -> RootRecord:
        if isinstance(request.scope, RootScope):
            root = self._roots.require_live(
                request.scope.root_id,
                principal_hash=principal_hash,
            )
            candidates = [root]
        else:
            roots = self._roots.list_roots(
                RootQuery(limit=500),
                principal_hash=principal_hash,
            ).roots
            records = [
                self._roots.require_live(item.root_id, principal_hash=principal_hash)
                for item in roots
            ]
            if isinstance(request.scope, ActiveWindowScope):
                candidates = [
                    item
                    for item in records
                    if item.descriptor.kind in _WINDOW_ROOT_KINDS
                    and (item.descriptor.active or item.descriptor.focused)
                ]
                # Native foreground identity outranks toolkit active/focused
                # flags (window-manager helper windows can retain those flags).
                foreground = next((
                    item.descriptor for item in records
                    if item.descriptor.provider == self._visual_provider
                    and item.descriptor.kind in _WINDOW_ROOT_KINDS
                    and item.descriptor.active
                    and not isinstance(item.descriptor.pid, UnsetType)
                ), None)
                if foreground is not None:
                    def overlap(record):
                        bounds = record.descriptor.bounds
                        other = foreground.bounds
                        if isinstance(bounds, UnsetType) or isinstance(other, UnsetType):
                            return 0
                        width = max(0, min(bounds.x + bounds.width, other.x + other.width)
                                    - max(bounds.x, other.x))
                        height = max(0, min(bounds.y + bounds.height, other.y + other.height)
                                     - max(bounds.y, other.y))
                        return width * height

                    candidates = [
                        item for item in records
                        if item.descriptor.provider == self._semantic_provider
                        and item.descriptor.kind in _WINDOW_ROOT_KINDS
                        and item.descriptor.pid == foreground.pid
                        and (
                            isinstance(item.descriptor.bounds, UnsetType)
                            or isinstance(foreground.bounds, UnsetType)
                            or overlap(item) > 0
                        )
                    ]
                    candidates.sort(key=lambda item: (
                        overlap(item), item.descriptor.focused, item.descriptor.active
                    ), reverse=True)
            elif isinstance(request.scope, DesktopScope):
                candidates = [
                    item
                    for item in records
                    if item.descriptor.kind == RootKind.DESKTOP
                ]
            else:  # pragma: no cover - discriminated scope union
                candidates = []
        for root in candidates:
            if (
                root.descriptor.provider == self._semantic_provider
                and RootCapability.SEMANTIC_OBSERVE
                in root.descriptor.capabilities
            ):
                return root
        requested = (
            request.scope.root_id
            if isinstance(request.scope, RootScope)
            else "root_semantic_active"
        )
        raise HttpRootNotFound(requested)
    def _semantic_read(self, state_id: str, operation):
        try:
            return operation()
        except SemanticStateUnavailable as exc:
            if exc.reason == "expired":
                raise HttpSurfaceRefusal(
                    ErrorCode.STATE_EXPIRED,
                    "The semantic state has expired.",
                    {"state_id": state_id},
                ) from None
            raise HttpSurfaceRefusal(
                ErrorCode.STATE_NOT_FOUND,
                "The semantic state is not available.",
                {"state_id": state_id},
            ) from None
        except SemanticContinuationError:
            raise HttpSurfaceRefusal(
                ErrorCode.CONTINUATION_MISMATCH,
                "The continuation cursor does not match this request.",
                {"changed_fields": ["cursor"]},
            ) from None
        except SemanticReferenceError as exc:
            raise HttpSurfaceRefusal(
                ErrorCode.INVALID_TARGET,
                "The semantic reference is invalid for this state.",
                {"target_kind": "semantic_ref", "reason": str(exc)[:512]},
            ) from None
        except SemanticLiveReadUnsupported:
            raise HttpSurfaceRefusal(
                ErrorCode.UNSUPPORTED_CAPABILITY,
                "Live semantic reads are not available in Phase 1.",
                {"capability": "semantic_live_read", "provider": "phase_1"},
            ) from None

    def _visual_root(
        self,
        query: VisualCaptureQuery,
        principal_hash: str,
    ) -> RootRecord:
        if not isinstance(query.root_id, UnsetType):
            candidates = [
                self._roots.require_live(
                    query.root_id,
                    principal_hash=principal_hash,
                )
            ]
        else:
            roots = self._roots.list_roots(
                RootQuery(limit=500), principal_hash=principal_hash
            ).roots
            records = [
                self._roots.require_live(item.root_id, principal_hash=principal_hash)
                for item in roots
            ]
            candidates = sorted(
                records,
                key=lambda item: item.descriptor.kind != RootKind.DESKTOP,
            )
        for root in candidates:
            if (
                root.descriptor.provider == self._visual_provider
                and RootCapability.VISUAL_OBSERVE in root.descriptor.capabilities
            ):
                return root
        requested = (
            query.root_id
            if not isinstance(query.root_id, UnsetType)
            else "root_visual_desktop"
        )
        raise HttpRootNotFound(requested)

    def _require_visual(self) -> None:
        if (
            self._visual_adapter is None
            or self._visual_capture is None
            or self._visual_provider is None
            or self._visual_platform is None
        ):
            raise HttpCapabilityUnavailable("visual_observe", "unavailable")

    def _require_visual_geometry(self) -> None:
        if (
            self._visual_adapter is None
            or self._visual_provider is None
            or self._visual_platform is None
        ):
            raise HttpCapabilityUnavailable("screen_geometry", "unavailable")

    def _require_semantic(self) -> None:
        if self._semantic is None:
            raise HttpCapabilityUnavailable("semantic_observe", "unavailable")

    @staticmethod
    def _root_not_found(root_id: str) -> HttpSurfaceRefusal:
        return HttpSurfaceRefusal(
            ErrorCode.ROOT_NOT_FOUND,
            "The requested root was not found.",
            {"root_id": root_id},
            retryable=False,
        )


__all__ = [
    "HttpCapabilityUnavailable",
    "HttpRootNotFound",
    "HttpSurfaceRefusal",
    "HttpSurfaceError",
    "Phase1HttpApplicationService",
]
