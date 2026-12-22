"""Worker-local Windows UI Automation translation for the P1-07 protocol."""

# Modified by Omni Wellness, December 2026: an element's properties are read in one
# request instead of one each, and one process's windows are listed directly. Based on NVIDIA NOCA 1bcba60; see NOTICE.

from __future__ import annotations

import ctypes
import hashlib
import importlib
import math
import platform
import secrets
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Protocol

from computer_controller.contracts.actions import (
    ClickAction,
    CollapseAction,
    DecrementAction,
    ExpandAction,
    FocusAction,
    IncrementAction,
    InvokeAction,
    PressAction,
    ScrollAction,
    SelectAction,
    SetTextAction,
    SetValueAction,
)
from computer_controller.contracts.base import CONTRACT_VERSION, UNSET, UnsetType
from computer_controller.contracts.outcomes import CleanupStatus
from computer_controller.contracts.roots import NativeRootDescriptor, RootCapability
from computer_controller.contracts.scalars import (
    MAX_SAFE_JSON_INTEGER,
    MouseButton,
    Rect,
    RootKind,
)
from computer_controller.contracts.states import (
    ProtectedFieldState,
    SemanticActionName,
    SemanticFieldBoundedText4096,
    SemanticFieldBoundedText65536,
    SemanticFieldJsonSafeScalar,
    TruncationReason,
)
from computer_controller.contracts.stores import NativeLookOwner
from computer_controller.contracts.workers import (
    AxCommand,
    AxDispatchResult,
    AxDispatchSemanticPayload,
    AxEnumerateRootsPayload,
    AxEnumerateRootsResult,
    AxNormalizedNode,
    AxObserveSemanticPayload,
    AxProbePayload,
    AxProbeResult,
    AxReleaseLookPayload,
    AxReleaseLookResult,
    AxRequestEnvelope,
    AxResolveTargetPayload,
    AxResolveTargetResult,
    AxResponseEnvelope,
    AxSemanticTreeResult,
    AxShutdownResult,
    AxWorkerError,
    AxWorkerErrorCode,
    NativeElementLocator,
    NativeRootLocator,
)
from computer_controller.core.runtime import configure_windows_dpi_awareness


WINDOWS_UIA_PROVIDER = "windows_uia"
WINDOWS_UIA_LOOKS_MAX = 8
_MAX_NATIVE_CHILDREN = 10_000
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_DWMWA_CLOAKED = 14
_WINDOWS_TO_UNIX_EPOCH_100NS = 116_444_736_000_000_000
_E_NOINTERFACE = 0x80004002
_E_ACCESSDENIED = 0x80070005
_UIA_E_ELEMENTNOTENABLED = 0x80040200
_UIA_E_ELEMENTNOTAVAILABLE = 0x80040201
_UIA_E_NOTSUPPORTED = 0x80040204
_UIA_E_TIMEOUT = 0x80131505
_UIA_E_INVALIDOPERATION = 0x80131509
_COM_ERROR = getattr(ctypes, "COMError", OSError)


class UiaPattern(str, Enum):
    INVOKE = "invoke"
    TOGGLE = "toggle"
    SELECTION_ITEM = "selection_item"
    EXPAND_COLLAPSE = "expand_collapse"
    VALUE = "value"
    RANGE_VALUE = "range_value"
    SCROLL = "scroll"


_PATTERN_NAMES = MappingProxyType(
    {
        UiaPattern.INVOKE: "Invoke",
        UiaPattern.TOGGLE: "Toggle",
        UiaPattern.SELECTION_ITEM: "SelectionItem",
        UiaPattern.EXPAND_COLLAPSE: "ExpandCollapse",
        UiaPattern.VALUE: "Value",
        UiaPattern.RANGE_VALUE: "RangeValue",
        UiaPattern.SCROLL: "Scroll",
    }
)

_PROTECTED_VALUE_MUTATIONS = frozenset(
    {
        SemanticActionName.SET_TEXT,
        SemanticActionName.SET_VALUE,
        SemanticActionName.INCREMENT,
        SemanticActionName.DECREMENT,
    }
)
_TOGGLE_STATES = {
    0: "unchecked",
    1: "checked",
    2: "indeterminate",
}
_EXPAND_COLLAPSE_STATES = {
    0: "collapsed",
    1: "expanded",
    2: "partially_expanded",
    3: "leaf",
}


@dataclass(frozen=True)
class UiaChildren:
    values: tuple[object, ...]
    total_count: int
    incomplete: bool = False


@dataclass(frozen=True)
class UiaTextValue:
    supported: bool
    value: str | None = None
    truncated: bool = False


@dataclass(frozen=True)
class UiaFocusState:
    enabled: bool | None
    focusable: bool | None
    focused: bool | None


@dataclass(frozen=True)
class UiaElementInfo:
    control_type: str
    name: str | None = None
    description: str | None = None
    automation_id: str | None = None
    class_name: str | None = None
    native_window_handle: int | None = None
    process_id: int | None = None
    runtime_id: tuple[int, ...] = ()
    enabled: bool | None = None
    focusable: bool | None = None
    focused: bool | None = None
    offscreen: bool | None = None
    password: bool = False
    bounds: tuple[float, float, float, float] | None = None


class WindowsUiaNativeError(RuntimeError):
    """Safe native fault carrying no COM object or protected value."""

    def __init__(
        self,
        *,
        code: AxWorkerErrorCode,
        category: str,
        message: str,
        retryable: bool = False,
        native_call_started: bool = False,
        native_call_completed: bool = False,
        safe_details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.category = category
        self.safe_message = message
        self.retryable = retryable
        self.native_call_started = native_call_started
        self.native_call_completed = native_call_completed
        self.safe_details = dict(safe_details or {})


class WindowsUiaDeadlineExceeded(WindowsUiaNativeError):
    def __init__(self) -> None:
        super().__init__(
            code=AxWorkerErrorCode.DEADLINE_EXCEEDED,
            category="uia_deadline_exceeded",
            message="Windows UI Automation operation exceeded its deadline",
            native_call_completed=False,
        )


class WindowsUiaBackend(Protocol):
    def is_ready(self, deadline_ns: int | None = None) -> bool: ...

    def close(self) -> None: ...

    def enumerate_roots(
        self,
        *,
        pid: int | None,
        include_transient: bool,
        deadline_ns: int,
    ) -> tuple[NativeRootDescriptor, ...]: ...

    def resolve_root(self, root: NativeRootLocator, deadline_ns: int) -> object: ...

    def info(self, element: object, deadline_ns: int) -> UiaElementInfo: ...

    def children(self, element: object, limit: int, deadline_ns: int) -> UiaChildren: ...

    def patterns(self, element: object, deadline_ns: int) -> frozenset[UiaPattern]: ...

    def pattern_read_only(
        self, element: object, pattern: UiaPattern, deadline_ns: int
    ) -> bool: ...

    def text(self, element: object, limit: int, deadline_ns: int) -> UiaTextValue: ...

    def value(self, element: object, deadline_ns: int) -> object: ...

    def pattern_state(
        self, element: object, pattern: UiaPattern, deadline_ns: int
    ) -> object: ...

    def focus_state(self, element: object, deadline_ns: int) -> UiaFocusState: ...

    def is_protected(self, element: object, deadline_ns: int) -> bool: ...

    def perform(
        self,
        element: object,
        pattern: UiaPattern | None,
        operation: SemanticActionName,
        argument: object,
        deadline_ns: int,
    ) -> None: ...


class _FileTime(ctypes.Structure):
    _fields_ = (("low", ctypes.c_uint32), ("high", ctypes.c_uint32))


def _windows_process_windows(pid: int) -> tuple[int, ...]:
    """Return a process's visible top-level windows, front to back.

    UI Automation's own walk of the desktop answers the same windows in the same
    order, but looks at every hidden one on the way: 430 ms against 1 ms on a
    desktop with 11 windows and 266 handles. It also has a few shell surfaces that
    ``EnumWindows`` leaves out, so an empty answer here is not a final one.
    """

    if platform.system() != "Windows":
        return ()
    user32 = ctypes.WinDLL("user32")
    dwmapi = ctypes.WinDLL("dwmapi")
    handle_type, dword = ctypes.c_void_p, ctypes.c_uint32
    collector = ctypes.WINFUNCTYPE(ctypes.c_int, handle_type, ctypes.c_ssize_t)
    user32.EnumWindows.argtypes = (collector, ctypes.c_ssize_t)
    user32.IsWindowVisible.argtypes = (handle_type,)
    user32.GetWindowThreadProcessId.argtypes = (handle_type, ctypes.POINTER(dword))
    dwmapi.DwmGetWindowAttribute.argtypes = (
        handle_type,
        dword,
        handle_type,
        dword,
    )
    found: list[int] = []

    def collect(handle: int | None, _data: int) -> int:
        owner, cloaked = dword(), dword()
        user32.GetWindowThreadProcessId(handle, ctypes.byref(owner))
        if handle and owner.value == pid and user32.IsWindowVisible(handle):
            dwmapi.DwmGetWindowAttribute(
                handle, _DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
            )
            if not cloaked.value:
                found.append(handle)
        return len(found) < _MAX_NATIVE_CHILDREN

    user32.EnumWindows(collector(collect), 0)
    return tuple(found)


def _windows_process_generation(
    pid: int,
    *,
    kernel32: object | None = None,
) -> int | None:
    """Return Unix creation microseconds used as bounded PID-reuse evidence."""

    if pid < 1 or (kernel32 is None and platform.system() != "Windows"):
        return None
    api = kernel32
    try:
        if api is None:
            api = ctypes.WinDLL("kernel32", use_last_error=True)
            api.OpenProcess.restype = ctypes.c_void_p
            api.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
            api.GetProcessTimes.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(_FileTime),
                ctypes.POINTER(_FileTime),
                ctypes.POINTER(_FileTime),
                ctypes.POINTER(_FileTime),
            )
            api.GetProcessTimes.restype = ctypes.c_int
            api.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = api.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return None
        creation = _FileTime()
        exit_time = _FileTime()
        kernel = _FileTime()
        user = _FileTime()
        try:
            if not api.GetProcessTimes(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_time),
                ctypes.byref(kernel),
                ctypes.byref(user),
            ):
                return None
        finally:
            api.CloseHandle(handle)
        filetime = (int(creation.high) << 32) | int(creation.low)
        value = (filetime - _WINDOWS_TO_UNIX_EPOCH_100NS) // 10
        return value if 0 < value <= MAX_SAFE_JSON_INTEGER else None
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _windows_foreground_window() -> int | None:
    if platform.system() != "Windows":
        return None
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetForegroundWindow.restype = ctypes.c_void_p
        handle = user32.GetForegroundWindow()
        value = handle.value if isinstance(handle, ctypes.c_void_p) else handle
        integer = int(value or 0)
        return integer if integer > 0 else None
    except (AttributeError, OSError, TypeError, ValueError):
        return None


_BASIC_PROPERTIES = (
    "ControlType",
    "BoundingRectangle",
    "Name",
    "HelpText",
    "AutomationId",
    "ClassName",
    "NativeWindowHandle",
    "ProcessId",
    "IsEnabled",
    "IsKeyboardFocusable",
    "HasKeyboardFocus",
    "IsOffscreen",
    "IsPassword",
)
# An element's value is deliberately absent: whether it is a password is learned in
# the same request, and a protected value is never asked for.
_PATTERN_PROPERTIES = (
    "IsInvokePatternAvailable",
    "IsTogglePatternAvailable",
    "IsSelectionItemPatternAvailable",
    "IsExpandCollapsePatternAvailable",
    "IsValuePatternAvailable",
    "IsRangeValuePatternAvailable",
    "IsScrollPatternAvailable",
    "IsTextPatternAvailable",
    "ValueIsReadOnly",
    "RangeValueIsReadOnly",
    "RangeValueSmallChange",
    "ToggleToggleState",
    "SelectionItemIsSelected",
    "ExpandCollapseExpandCollapseState",
    "ScrollHorizontallyScrollable",
    "ScrollVerticallyScrollable",
)


class ComtypesUiaBackend:
    """Lazy, single-MTA comtypes binding for worker-side Windows UIA calls."""

    # One element's properties as one cross-process request returned them. Set
    # only by ``one_reading`` and only while that element is being read.
    _reading: tuple[object, object] | None = None
    _requests: dict[bool, object] | None = None
    _process_windows: Callable[[int], tuple[int, ...]] = staticmethod(
        _windows_process_windows
    )

    def __init__(
        self,
        *,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
        process_generation: Callable[[int], int | None] = _windows_process_generation,
        foreground_window: Callable[[], int | None] = _windows_foreground_window,
    ) -> None:
        self._monotonic_ns = monotonic_ns
        self._process_generation = process_generation
        self._foreground_window = foreground_window
        self._owner_thread_id = threading.get_ident()
        self._comtypes: Any | None = None
        self._uia_module: Any | None = None
        self._automation: Any | None = None
        self._import_error = False
        self._closed = False
        if platform.system() != "Windows":
            self._import_error = True
            return
        if not configure_windows_dpi_awareness(required=False):
            self._import_error = True
            return
        try:
            # UIA clients that traverse arbitrary desktop processes must use a
            # non-UI MTA thread. comtypes reads this before initializing COM.
            sys.coinit_flags = 0
            self._comtypes = importlib.import_module("comtypes")
            client = importlib.import_module("comtypes.client")
            client.GetModule("UIAutomationCore.dll")
            self._uia_module = importlib.import_module(
                "comtypes.gen.UIAutomationClient"
            )
            self._automation = client.CreateObject(
                self._uia_module.CUIAutomation,
                interface=self._uia_module.IUIAutomation,
            )
        except (AttributeError, ImportError, OSError, ValueError, _COM_ERROR):
            self._import_error = True
            self._automation = None
            self._uia_module = None
            self._comtypes = None

    def is_ready(self, deadline_ns: int | None = None) -> bool:
        if not self._available():
            return False
        effective = (
            self._monotonic_ns() + 1_000_000_000
            if deadline_ns is None
            else deadline_ns
        )
        try:
            return bool(self._call(
                "get_root", effective, lambda: self._automation.GetRootElement()
            ))
        except WindowsUiaDeadlineExceeded:
            raise
        except WindowsUiaNativeError:
            return False

    def close(self) -> None:
        self._require_owner_thread()
        self._automation = None
        self._closed = True

    def resolve_root(self, root: NativeRootLocator, deadline_ns: int) -> object:
        self._require_available(deadline_ns)
        if root.provider != WINDOWS_UIA_PROVIDER:
            raise self._root_not_found("uia_provider_mismatch")
        desktop = self._call("get_root", deadline_ns, self._automation.GetRootElement)
        if not desktop:
            raise self._root_not_found()
        if isinstance(root.pid, UnsetType):
            if (
                root.native_surface_identity != "desktop"
                or root.provider_identity != "uia:desktop"
            ):
                raise self._root_not_found()
            return desktop

        self._require_process_identity(root, deadline_ns)
        surface = root.native_surface_identity
        if surface.startswith("window:"):
            raw_hwnd = surface.partition(":")[2]
            if not raw_hwnd.isdigit() or int(raw_hwnd) < 1:
                raise self._root_not_found()
            element = self._call(
                "element_from_handle",
                deadline_ns,
                lambda: self._automation.ElementFromHandle(int(raw_hwnd)),
            )
            if not element:
                raise self._root_not_found()
            info = self.info(element, deadline_ns)
            if (
                info.process_id != root.pid
                or info.native_window_handle != int(raw_hwnd)
                or root.provider_identity
                != _window_provider_identity(int(raw_hwnd), info.runtime_id)
            ):
                raise self._root_not_found()
        else:
            raise self._root_not_found()
        self._require_process_identity(root, deadline_ns)
        return element

    def enumerate_roots(
        self,
        *,
        pid: int | None,
        include_transient: bool,
        deadline_ns: int,
    ) -> tuple[NativeRootDescriptor, ...]:
        self._require_available(deadline_ns)
        desktop = self._call("get_root", deadline_ns, self._automation.GetRootElement)
        if not desktop:
            raise self._root_not_found()
        foreground_hwnd = self._call(
            "get_foreground_window",
            deadline_ns,
            self._foreground_window,
        )
        roots: list[NativeRootDescriptor] = []
        if pid is None:
            desktop_info = self.info(desktop, deadline_ns)
            values: dict[str, object] = {
                "provider": WINDOWS_UIA_PROVIDER,
                "provider_identity": "uia:desktop",
                "native_surface_identity": "desktop",
                "kind": RootKind.DESKTOP,
                "active": True,
                "focused": False,
                "transient": False,
                "capabilities": list(_ROOT_CAPABILITIES),
            }
            bounds = _rect(desktop_info.bounds)
            if not isinstance(bounds, UnsetType):
                values["bounds"] = bounds
            roots.append(NativeRootDescriptor(**values))

        elements = () if pid is None else self._elements_of(pid, deadline_ns)
        for element in elements or self._top_level_elements(desktop, deadline_ns):
            try:
                with self.one_reading(element, deadline_ns, patterns=False):
                    info = self.info(element, deadline_ns)
            except WindowsUiaNativeError as exc:
                if exc.code == AxWorkerErrorCode.ELEMENT_NOT_FOUND:
                    continue
                raise
            hwnd = info.native_window_handle
            process_id = info.process_id
            if hwnd is None or process_id is None or not info.runtime_id:
                continue
            if pid is not None and process_id != pid:
                continue
            process_generation = self._process_generation(process_id)
            self._check_deadline(deadline_ns)
            if process_generation is None:
                continue
            kind, transient = _root_kind(info.class_name)
            if transient and not include_transient:
                continue
            values = {
                "provider": WINDOWS_UIA_PROVIDER,
                "provider_identity": _window_provider_identity(hwnd, info.runtime_id),
                "native_surface_identity": f"window:{hwnd}",
                "pid": process_id,
                "process_generation": process_generation,
                "kind": kind,
                "active": hwnd == foreground_hwnd,
                "focused": bool(info.focused),
                "transient": transient,
                "capabilities": list(_ROOT_CAPABILITIES),
            }
            if info.name is not None:
                values["title"] = info.name[:4_096]
            bounds = _rect(info.bounds)
            if not isinstance(bounds, UnsetType):
                values["bounds"] = bounds
            if self._process_generation(process_id) != process_generation:
                continue
            self._check_deadline(deadline_ns)
            roots.append(NativeRootDescriptor(**values))
        roots.sort(
            key=lambda item: (
                item.kind != RootKind.DESKTOP,
                0 if isinstance(item.pid, UnsetType) else item.pid,
                item.native_surface_identity,
            )
        )
        return tuple(roots)

    @contextmanager
    def one_reading(
        self, element: object, deadline_ns: int, *, patterns: bool
    ) -> Iterator[None]:
        """Read ``element``'s properties in one request for the calls made inside.

        Every ``Current...`` property is a round trip to the process that owns the
        element. A node needs about forty of them and a desktop has a hundred
        windows, so the round trips, not UI Automation, were what took the time.
        ``BuildUpdatedCache`` asks for the same live values together. Where it is
        unavailable or refused, the calls inside read one by one as before. An
        action never runs inside a reading: it always sees the element as it is.
        """

        reading = None
        build = getattr(element, "BuildUpdatedCache", None)
        if build is not None:
            try:
                request = self._cache_request(patterns, deadline_ns)
                cached = self._call(
                    "build_updated_cache", deadline_ns, lambda: build(request)
                )
                reading = (element, cached) if cached else None
            except WindowsUiaNativeError as exc:
                if exc.code in {
                    AxWorkerErrorCode.DEADLINE_EXCEEDED,
                    AxWorkerErrorCode.PROVIDER_UNAVAILABLE,
                    AxWorkerErrorCode.ELEMENT_NOT_FOUND,
                }:
                    raise
        previous, self._reading = self._reading, reading
        try:
            yield
        finally:
            self._reading = previous

    def _cache_request(self, patterns: bool, deadline_ns: int) -> object:
        if self._requests is None:
            self._requests = {}
        if patterns not in self._requests:
            request = self._call(
                "create_cache_request",
                deadline_ns,
                lambda: self._automation.CreateCacheRequest(),
            )
            names = ("RuntimeId", *_BASIC_PROPERTIES)
            for name in names + (_PATTERN_PROPERTIES if patterns else ()):
                identifier = getattr(self._uia_module, f"UIA_{name}PropertyId")
                self._call(
                    "add_cached_property",
                    deadline_ns,
                    lambda identifier=identifier: request.AddProperty(identifier),
                )
            self._requests[patterns] = request
        return self._requests[patterns]

    def _read_together(
        self, element: object, name: str, deadline_ns: int
    ) -> tuple[bool, object]:
        """``(True, value)`` when ``name`` is part of the reading in progress."""

        if self._reading is None or self._reading[0] is not element:
            return False, None
        cached = self._reading[1]
        try:
            return True, self._call(
                f"cached_{name.lower()}",
                deadline_ns,
                lambda: cached.GetCachedPropertyValue(
                    getattr(self._uia_module, f"UIA_{name}PropertyId")
                ),
            )
        except WindowsUiaNativeError as exc:
            if exc.code == AxWorkerErrorCode.DEADLINE_EXCEEDED:
                raise
            return False, None

    def _elements_of(self, pid: int, deadline_ns: int) -> tuple[object, ...]:
        elements = []
        for handle in self._process_windows(pid):
            try:
                element = self._call(
                    "element_from_handle",
                    deadline_ns,
                    lambda handle=handle: self._automation.ElementFromHandle(handle),
                )
            except WindowsUiaNativeError as exc:
                if exc.code == AxWorkerErrorCode.DEADLINE_EXCEEDED:
                    raise
                continue  # It closed since it was listed.
            if element:
                elements.append(element)
        return tuple(elements)

    def _top_level_elements(
        self, desktop: object, deadline_ns: int
    ) -> tuple[object, ...]:
        elements, has_more = self._control_view_children(
            desktop, _MAX_NATIVE_CHILDREN, deadline_ns
        )
        if has_more:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.NATIVE_ERROR,
                category="uia_root_capacity_exceeded",
                message="Windows UI Automation root enumeration exceeded its bound",
            )
        return elements

    def _control_view_children(
        self, element: object, limit: int, deadline_ns: int
    ) -> tuple[tuple[object, ...], bool]:
        if limit < 0 or limit > _MAX_NATIVE_CHILDREN:
            raise ValueError("control-view child limit is out of bounds")
        walker = self._call(
            "get_control_view_walker",
            deadline_ns,
            lambda: self._automation.ControlViewWalker,
        )
        child = self._call(
            "get_first_control_view_child",
            deadline_ns,
            lambda: walker.GetFirstChildElement(element),
        )
        values: list[object] = []
        # comtypes represents a null interface as a false pointer, not None.
        while child and len(values) < limit:
            values.append(child)
            child = self._call(
                "get_next_control_view_sibling",
                deadline_ns,
                lambda child=child: walker.GetNextSiblingElement(child),
            )
        return tuple(values), bool(child)

    def info(self, element: object, deadline_ns: int) -> UiaElementInfo:
        required = object()

        def current(name: str, fallback: object = required) -> object:
            # A rectangle is a structure on the element and an array in a cache.
            if name != "BoundingRectangle":
                found, value = self._read_together(element, name, deadline_ns)
                if found:
                    return value
            elif self._reading is not None and self._reading[0] is element:
                cached = self._reading[1]
                try:
                    return self._call(
                        "cached_boundingrectangle",
                        deadline_ns,
                        lambda: cached.CachedBoundingRectangle,
                    )
                except WindowsUiaNativeError as exc:
                    if exc.code == AxWorkerErrorCode.DEADLINE_EXCEEDED:
                        raise
            try:
                return self._call(
                    f"current_{name.lower()}",
                    deadline_ns,
                    lambda: getattr(element, f"Current{name}"),
                )
            except WindowsUiaNativeError as exc:
                if fallback is required or exc.code in {
                    AxWorkerErrorCode.DEADLINE_EXCEEDED,
                    AxWorkerErrorCode.PROVIDER_UNAVAILABLE,
                    AxWorkerErrorCode.ELEMENT_NOT_FOUND,
                }:
                    raise
                return fallback

        control_type = current("ControlType")
        if not isinstance(control_type, int):
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.ELEMENT_NOT_FOUND,
                category="uia_control_type_missing",
                message="Windows UI Automation element has no valid control type",
            )
        bounds_value = current("BoundingRectangle", None)
        bounds = _bounds_tuple(bounds_value)
        runtime_id: tuple[int, ...] = ()
        try:
            found, raw_runtime_id = self._read_together(
                element, "RuntimeId", deadline_ns
            )
            if not found or not raw_runtime_id:
                raw_runtime_id = self._call(
                    "get_runtime_id", deadline_ns, element.GetRuntimeId
                )
            runtime_id = tuple(int(item) for item in raw_runtime_id[:64])
        except (TypeError, ValueError, WindowsUiaNativeError):
            runtime_id = ()
        return UiaElementInfo(
            control_type=_control_type_name(control_type),
            name=_optional_string(current("Name", None)),
            description=_optional_string(current("HelpText", None)),
            automation_id=_optional_string(current("AutomationId", None)),
            class_name=_optional_string(current("ClassName", None)),
            native_window_handle=_optional_positive_int(
                current("NativeWindowHandle", None)
            ),
            process_id=_optional_positive_int(current("ProcessId", None)),
            runtime_id=runtime_id,
            enabled=_optional_bool(current("IsEnabled", None)),
            focusable=_optional_bool(current("IsKeyboardFocusable", None)),
            focused=_optional_bool(current("HasKeyboardFocus", None)),
            offscreen=_optional_bool(current("IsOffscreen", None)),
            password=_optional_bool(current("IsPassword", True)) is not False,
            bounds=bounds,
        )

    def children(self, element: object, limit: int, deadline_ns: int) -> UiaChildren:
        if limit < 0:
            raise ValueError("child limit must not be negative")
        materialize_limit = min(limit, _MAX_NATIVE_CHILDREN)
        values, has_more = self._control_view_children(
            element, materialize_limit, deadline_ns
        )
        return UiaChildren(
            values=values,
            total_count=len(values) + int(has_more),
            incomplete=has_more and materialize_limit == _MAX_NATIVE_CHILDREN,
        )

    def patterns(self, element: object, deadline_ns: int) -> frozenset[UiaPattern]:
        found = set()
        for pattern in UiaPattern:
            if self._supports(element, pattern, deadline_ns):
                found.add(pattern)
        return frozenset(found)

    def _supports(
        self, element: object, pattern: UiaPattern, deadline_ns: int
    ) -> bool:
        together, available = self._read_together(
            element, f"Is{_PATTERN_NAMES[pattern]}PatternAvailable", deadline_ns
        )
        if together:
            return available is True
        return self._pattern(element, pattern, deadline_ns, optional=True) is not None

    def pattern_read_only(
        self, element: object, pattern: UiaPattern, deadline_ns: int
    ) -> bool:
        if pattern not in {UiaPattern.VALUE, UiaPattern.RANGE_VALUE}:
            return False
        together, read_only = self._read_together(
            element, f"{_PATTERN_NAMES[pattern]}IsReadOnly", deadline_ns
        )
        if together and isinstance(read_only, bool):
            return read_only
        native = self._pattern(element, pattern, deadline_ns)
        return bool(
            self._call(
                "pattern_is_read_only",
                deadline_ns,
                lambda: native.CurrentIsReadOnly,
            )
        )

    def text(self, element: object, limit: int, deadline_ns: int) -> UiaTextValue:
        together, has_text = self._read_together(
            element, "IsTextPatternAvailable", deadline_ns
        )
        if together and has_text is not True:
            if not self._supports(element, UiaPattern.VALUE, deadline_ns):
                return UiaTextValue(supported=False)
        text_pattern = self._pattern(
            element, UiaPattern.VALUE, deadline_ns, optional=True
        )
        uia_text = self._pattern_by_name(
            element, "Text", deadline_ns, optional=True
        )
        if uia_text is not None:
            document = self._call(
                "text_document_range", deadline_ns, lambda: uia_text.DocumentRange
            )
            raw = self._call(
                "text_get_text",
                deadline_ns,
                lambda: document.GetText(min(limit + 1, 65_537)),
            )
        elif text_pattern is not None:
            raw = self._call(
                "value_current_value", deadline_ns, lambda: text_pattern.CurrentValue
            )
        else:
            return UiaTextValue(supported=False)
        if not isinstance(raw, str):
            return UiaTextValue(supported=False)
        return UiaTextValue(
            supported=True,
            value=raw[:limit],
            truncated=len(raw) > limit,
        )

    def value(self, element: object, deadline_ns: int) -> object:
        together, _ = self._read_together(
            element, "IsValuePatternAvailable", deadline_ns
        )
        if together and not any(
            self._supports(element, pattern, deadline_ns)
            for pattern in (UiaPattern.RANGE_VALUE, UiaPattern.VALUE)
        ):
            return None
        range_pattern = self._pattern(
            element, UiaPattern.RANGE_VALUE, deadline_ns, optional=True
        )
        if range_pattern is not None:
            return self._call(
                "range_current_value", deadline_ns, lambda: range_pattern.CurrentValue
            )
        value_pattern = self._pattern(
            element, UiaPattern.VALUE, deadline_ns, optional=True
        )
        if value_pattern is not None:
            return self._call(
                "value_current_value", deadline_ns, lambda: value_pattern.CurrentValue
            )
        return None

    def pattern_state(
        self, element: object, pattern: UiaPattern, deadline_ns: int
    ) -> object:
        names = {
            UiaPattern.TOGGLE: ("ToggleToggleState",),
            UiaPattern.SELECTION_ITEM: ("SelectionItemIsSelected",),
            UiaPattern.EXPAND_COLLAPSE: ("ExpandCollapseExpandCollapseState",),
            UiaPattern.RANGE_VALUE: ("RangeValueSmallChange",),
            UiaPattern.SCROLL: (
                "ScrollHorizontallyScrollable",
                "ScrollVerticallyScrollable",
            ),
        }.get(pattern, ())
        together = [self._read_together(element, name, deadline_ns) for name in names]
        if together and all(found for found, _ in together):
            if pattern == UiaPattern.SCROLL:
                return tuple(bool(value) for _, value in together)
            return together[0][1]
        native = self._pattern(element, pattern, deadline_ns)
        attribute = {
            UiaPattern.TOGGLE: "CurrentToggleState",
            UiaPattern.SELECTION_ITEM: "CurrentIsSelected",
            UiaPattern.EXPAND_COLLAPSE: "CurrentExpandCollapseState",
            UiaPattern.RANGE_VALUE: "CurrentSmallChange",
        }.get(pattern)
        if pattern == UiaPattern.SCROLL:
            return (
                bool(
                    self._call(
                        "scroll_horizontally_scrollable",
                        deadline_ns,
                        lambda: native.CurrentHorizontallyScrollable,
                    )
                ),
                bool(
                    self._call(
                        "scroll_vertically_scrollable",
                        deadline_ns,
                        lambda: native.CurrentVerticallyScrollable,
                    )
                ),
            )
        if attribute is None:
            return None
        return self._call(
            f"pattern_{attribute.lower()}", deadline_ns, lambda: getattr(native, attribute)
        )

    def focus_state(self, element: object, deadline_ns: int) -> UiaFocusState:
        return UiaFocusState(
            enabled=_optional_bool(
                self._call(
                    "focus_is_enabled",
                    deadline_ns,
                    lambda: element.CurrentIsEnabled,
                )
            ),
            focusable=_optional_bool(
                self._call(
                    "focus_is_keyboard_focusable",
                    deadline_ns,
                    lambda: element.CurrentIsKeyboardFocusable,
                )
            ),
            focused=_optional_bool(
                self._call(
                    "focus_has_keyboard_focus",
                    deadline_ns,
                    lambda: element.CurrentHasKeyboardFocus,
                )
            ),
        )

    def is_protected(self, element: object, deadline_ns: int) -> bool:
        return bool(
            self._call(
                "current_ispassword",
                deadline_ns,
                lambda: element.CurrentIsPassword,
            )
        )

    def perform(
        self,
        element: object,
        pattern: UiaPattern | None,
        operation: SemanticActionName,
        argument: object,
        deadline_ns: int,
    ) -> None:
        if operation == SemanticActionName.FOCUS:
            self._call("set_focus", deadline_ns, element.SetFocus, mutation=True)
            return
        if pattern is None:
            raise self._unsupported("uia_pattern_missing")
        native = self._pattern(element, pattern, deadline_ns)
        if pattern == UiaPattern.INVOKE:
            self._call("invoke", deadline_ns, native.Invoke, mutation=True)
        elif pattern == UiaPattern.TOGGLE:
            self._call("toggle", deadline_ns, native.Toggle, mutation=True)
        elif pattern == UiaPattern.SELECTION_ITEM:
            self._call("select", deadline_ns, native.Select, mutation=True)
        elif pattern == UiaPattern.EXPAND_COLLAPSE:
            if operation == SemanticActionName.PRESS:
                current = self._call(
                    "expand_collapse_state",
                    deadline_ns,
                    lambda: native.CurrentExpandCollapseState,
                )
                expanded = getattr(
                    self._uia_module, "ExpandCollapseState_Expanded", 1
                )
                method = native.Collapse if current == expanded else native.Expand
            else:
                method = (
                    native.Expand
                    if operation == SemanticActionName.EXPAND
                    else native.Collapse
                )
            self._call("expand_collapse", deadline_ns, method, mutation=True)
        elif pattern == UiaPattern.VALUE:
            self._call(
                "set_value",
                deadline_ns,
                lambda: native.SetValue(str(argument)),
                mutation=True,
            )
        elif pattern == UiaPattern.RANGE_VALUE:
            current = float(
                self._call("range_current", deadline_ns, lambda: native.CurrentValue)
            )
            minimum = float(
                self._call("range_minimum", deadline_ns, lambda: native.CurrentMinimum)
            )
            maximum = float(
                self._call("range_maximum", deadline_ns, lambda: native.CurrentMaximum)
            )
            if operation in {SemanticActionName.INCREMENT, SemanticActionName.DECREMENT}:
                step = float(
                    self._call(
                        "range_small_change",
                        deadline_ns,
                        lambda: native.CurrentSmallChange,
                    )
                )
                delta = step * int(argument)
                value = (
                    current + delta
                    if operation == SemanticActionName.INCREMENT
                    else current - delta
                )
            else:
                value = float(argument)
            if value < minimum or value > maximum:
                raise WindowsUiaNativeError(
                    code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                    category="uia_range_value_out_of_bounds",
                    message=(
                        "the requested Windows UI Automation value is outside "
                        "the supported range"
                    ),
                )
            self._call(
                "range_set_value",
                deadline_ns,
                lambda: native.SetValue(value),
                mutation=True,
            )
        elif pattern == UiaPattern.SCROLL:
            horizontal, vertical = _scroll_amounts(
                operation, self._uia_module
            )
            requested_units = int(argument)
            completed_units = 0

            def scroll_once() -> None:
                nonlocal completed_units
                native.Scroll(horizontal, vertical)
                completed_units += 1

            try:
                for _ in range(requested_units):
                    self._call(
                        "scroll",
                        deadline_ns,
                        scroll_once,
                        mutation=True,
                    )
            except WindowsUiaNativeError as exc:
                exc.safe_details.update(
                    {
                        "scroll_unit": "uia_large_increment",
                        "requested_units": requested_units,
                        "completed_units": completed_units,
                    }
                )
                raise
        else:
            raise self._unsupported("uia_operation_unmapped")

    def _pattern(
        self,
        element: object,
        pattern: UiaPattern,
        deadline_ns: int,
        *,
        optional: bool = False,
    ) -> object | None:
        return self._pattern_by_name(
            element,
            _PATTERN_NAMES[pattern],
            deadline_ns,
            optional=optional,
        )

    def _pattern_by_name(
        self,
        element: object,
        name: str,
        deadline_ns: int,
        *,
        optional: bool = False,
    ) -> object | None:
        pattern_id = getattr(self._uia_module, f"UIA_{name}PatternId")
        interface = getattr(self._uia_module, f"IUIAutomation{name}Pattern")
        try:
            unknown = self._call(
                f"get_{name.lower()}_pattern",
                deadline_ns,
                lambda: element.GetCurrentPattern(pattern_id),
            )
            if not unknown:
                return None
            return self._call(
                f"query_{name.lower()}_pattern",
                deadline_ns,
                lambda: unknown.QueryInterface(interface),
            )
        except WindowsUiaNativeError as exc:
            if optional and exc.code == AxWorkerErrorCode.OPERATION_UNSUPPORTED:
                return None
            raise

    def _call(
        self,
        operation: str,
        deadline_ns: int,
        callback: Callable[[], Any],
        *,
        mutation: bool = False,
    ) -> Any:
        self._require_available(deadline_ns)
        self._check_deadline(deadline_ns)
        try:
            value = callback()
        except Exception as exc:
            error = self._translate_error(exc, operation, deadline_ns)
            error.native_call_started = mutation
            error.native_call_completed = mutation and not isinstance(
                error, WindowsUiaDeadlineExceeded
            )
            raise error from None
        if self._monotonic_ns() >= deadline_ns:
            error = WindowsUiaDeadlineExceeded()
            error.native_call_started = mutation
            error.native_call_completed = mutation
            raise error
        return value

    def _translate_error(
        self, exc: Exception, operation: str, deadline_ns: int
    ) -> WindowsUiaNativeError:
        if self._monotonic_ns() >= deadline_ns:
            return WindowsUiaDeadlineExceeded()
        hresult = int(getattr(exc, "hresult", 0)) & 0xFFFFFFFF
        if hresult == _UIA_E_ELEMENTNOTAVAILABLE:
            return WindowsUiaNativeError(
                code=AxWorkerErrorCode.ELEMENT_NOT_FOUND,
                category=f"uia_element_unavailable:{operation}"[:128],
                message="Windows UI Automation element is unavailable",
            )
        if hresult == _UIA_E_ELEMENTNOTENABLED:
            return self._unsupported(f"uia_element_not_enabled:{operation}"[:128])
        if hresult in {_UIA_E_NOTSUPPORTED, _E_NOINTERFACE}:
            return self._unsupported(f"uia_pattern_unsupported:{operation}"[:128])
        if hresult == _UIA_E_INVALIDOPERATION:
            return self._unsupported(f"uia_invalid_operation:{operation}"[:128])
        if hresult == _UIA_E_TIMEOUT:
            return WindowsUiaDeadlineExceeded()
        if hresult == _E_ACCESSDENIED:
            return WindowsUiaNativeError(
                code=AxWorkerErrorCode.PROVIDER_UNAVAILABLE,
                category=f"uia_access_denied:{operation}"[:128],
                message="Windows UI Automation cannot access the target process",
            )
        return WindowsUiaNativeError(
            code=AxWorkerErrorCode.NATIVE_ERROR,
            category=f"uia_native_error:{operation}"[:128],
            message="Windows UI Automation returned a native error",
        )

    def _require_process_identity(
        self, root: NativeRootLocator, deadline_ns: int
    ) -> None:
        self._check_deadline(deadline_ns)
        current = (
            None
            if isinstance(root.pid, UnsetType)
            else self._process_generation(root.pid)
        )
        self._check_deadline(deadline_ns)
        if (
            isinstance(root.pid, UnsetType)
            or isinstance(root.process_generation, UnsetType)
            or current != root.process_generation
        ):
            raise self._root_not_found("uia_process_generation_changed")

    def _require_owner_thread(self) -> None:
        if threading.get_ident() != self._owner_thread_id:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.NATIVE_ERROR,
                category="uia_com_apartment_mismatch",
                message="Windows UI Automation COM objects belong to another thread",
            )

    def _available(self) -> bool:
        return bool(
            not self._closed
            and not self._import_error
            and self._automation is not None
        )

    def _require_available(self, deadline_ns: int) -> None:
        self._require_owner_thread()
        self._check_deadline(deadline_ns)
        if not self._available():
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.PROVIDER_UNAVAILABLE,
                category="uia_binding_unavailable",
                message="Windows UI Automation COM bindings are unavailable",
            )

    def _check_deadline(self, deadline_ns: int) -> None:
        if self._monotonic_ns() >= deadline_ns:
            raise WindowsUiaDeadlineExceeded()

    @staticmethod
    def _root_not_found(category: str = "uia_root_not_found") -> WindowsUiaNativeError:
        return WindowsUiaNativeError(
            code=AxWorkerErrorCode.ROOT_NOT_FOUND,
            category=category,
            message="the requested Windows UI Automation root is unavailable",
        )

    @staticmethod
    def _unsupported(category: str) -> WindowsUiaNativeError:
        return WindowsUiaNativeError(
            code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
            category=category,
            message="the Windows UI Automation operation is unsupported",
        )


@dataclass(frozen=True)
class _LookElement:
    native: object
    locator: NativeElementLocator
    actions: tuple[SemanticActionName, ...]
    patterns: frozenset[UiaPattern]
    protected: bool


@dataclass(frozen=True)
class _LookRecord:
    look_id: str
    provider_generation: int
    elements: Mapping[str, _LookElement]


class _NativeLookTable:
    def __init__(self, maximum: int) -> None:
        if maximum < 1:
            raise ValueError("look maximum must be positive")
        self._maximum = maximum
        self._records: OrderedDict[str, _LookRecord] = OrderedDict()

    def insert(self, record: _LookRecord) -> None:
        self._records[record.look_id] = record
        while len(self._records) > self._maximum:
            self._records.popitem(last=False)

    def get(
        self,
        owner: NativeLookOwner,
        *,
        generation: int,
        slot_id: int,
    ) -> _LookRecord | None:
        record = self._records.get(owner.look_id)
        if (
            record is None
            or owner.owner_slot_id != slot_id
            or owner.owner_worker_generation != generation
            or owner.provider_generation != record.provider_generation
        ):
            return None
        return record

    def release(
        self,
        owner: NativeLookOwner,
        *,
        generation: int,
        slot_id: int,
    ) -> bool:
        if self.get(owner, generation=generation, slot_id=slot_id) is None:
            return False
        del self._records[owner.look_id]
        return True

    def clear(self) -> None:
        self._records.clear()


@dataclass
class _NodeDraft:
    native: object
    parent_index: int | None
    role: str
    name: SemanticFieldBoundedText4096
    description: SemanticFieldBoundedText65536
    value: SemanticFieldJsonSafeScalar
    text: SemanticFieldBoundedText65536
    states: list[str]
    actions: list[SemanticActionName]
    patterns: frozenset[UiaPattern]
    bounds: Rect | UnsetType
    children: list[int]
    protected: bool
    provider_identity: str
    token: str


class WindowsUiaSemanticWorker:
    """Single-loop worker handler with bounded immutable native looks."""

    slot_id = 0

    def __init__(
        self,
        *,
        generation: int,
        backend: WindowsUiaBackend,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
        looks_max: int = WINDOWS_UIA_LOOKS_MAX,
    ) -> None:
        self.generation = generation
        self._backend = backend
        self._monotonic_ns = monotonic_ns
        self._looks = _NativeLookTable(looks_max)
        self._closed = False

    def send(self, request: AxRequestEnvelope) -> AxResponseEnvelope:
        if request.worker_generation != self.generation:
            return self._error(
                request,
                WindowsUiaNativeError(
                    code=AxWorkerErrorCode.GENERATION_MISMATCH,
                    category="generation_mismatch",
                    message="request belongs to another worker generation",
                ),
            )
        if self._closed and request.command != AxCommand.SHUTDOWN:
            return self._error(
                request,
                WindowsUiaNativeError(
                    code=AxWorkerErrorCode.PROVIDER_UNAVAILABLE,
                    category="uia_worker_closed",
                    message="Windows UI Automation worker is closed",
                ),
            )
        if self._monotonic_ns() >= request.absolute_deadline_monotonic_ns:
            return self._error(request, WindowsUiaDeadlineExceeded())
        try:
            if request.command == AxCommand.PROBE:
                return self._probe(request)
            if request.command == AxCommand.SHUTDOWN:
                return self._shutdown(request)
            if request.command == AxCommand.RELEASE_LOOK:
                return self._release(request)
            if not self._backend.is_ready(request.absolute_deadline_monotonic_ns):
                raise WindowsUiaNativeError(
                    code=AxWorkerErrorCode.PROVIDER_UNAVAILABLE,
                    category="uia_session_unavailable",
                    message="Windows UI Automation is unavailable in this session",
                )
            if request.command == AxCommand.OBSERVE_SEMANTIC:
                return self._observe(request)
            if request.command == AxCommand.ENUMERATE_ROOTS:
                return self._enumerate_roots(request)
            if request.command == AxCommand.RESOLVE_TARGET:
                return self._resolve(request)
            if request.command == AxCommand.DISPATCH_SEMANTIC:
                return self._dispatch(request)
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                category="phase1_command_unsupported",
                message="the command is unsupported by the Phase 1 Windows provider",
            )
        except WindowsUiaNativeError as exc:
            return self._error(request, exc)
        except (TypeError, ValueError, OverflowError):
            return self._error(
                request,
                WindowsUiaNativeError(
                    code=AxWorkerErrorCode.NATIVE_ERROR,
                    category="uia_translation_error",
                    message="Windows UI Automation returned invalid bounded data",
                ),
            )
        except Exception:
            return self._error(
                request,
                WindowsUiaNativeError(
                    code=AxWorkerErrorCode.NATIVE_ERROR,
                    category="uia_native_exception",
                    message="Windows UI Automation raised an unexpected native error",
                ),
            )

    def __call__(self, request: AxRequestEnvelope) -> AxResponseEnvelope:
        return self.send(request)

    def close(self) -> None:
        if not self._closed:
            self._looks.clear()
            self._backend.close()
            self._closed = True

    def _probe(self, request: AxRequestEnvelope) -> AxResponseEnvelope:
        payload = request.payload
        assert isinstance(payload, AxProbePayload)
        matches = (
            isinstance(payload.provider, UnsetType)
            or payload.provider == WINDOWS_UIA_PROVIDER
        )
        ready = matches and self._backend.is_ready(request.absolute_deadline_monotonic_ns)
        if ready:
            try:
                self._backend.enumerate_roots(
                    pid=None, include_transient=False,
                    deadline_ns=request.absolute_deadline_monotonic_ns,
                )
            except WindowsUiaNativeError:
                ready = False
        return self._success(
            request,
            AxProbeResult(
                provider=WINDOWS_UIA_PROVIDER,
                ready=ready,
                capabilities=list(_PROVIDER_CAPABILITIES) if matches else [],
            ),
        )

    def _observe(self, request: AxRequestEnvelope) -> AxResponseEnvelope:
        payload = request.payload
        assert isinstance(payload, AxObserveSemanticPayload)
        self._require_provider_generation(payload.root)
        root = self._backend.resolve_root(
            payload.root,
            request.absolute_deadline_monotonic_ns,
        )
        # The common P1-07 normalizer owns view and filter projection. Return
        # the complete bounded tree so retained state stays queryable and the
        # common layer can preserve ancestor context consistently by platform.
        return self._success(
            request,
            self._collect_tree(root, payload, request.absolute_deadline_monotonic_ns),
        )

    def _enumerate_roots(self, request: AxRequestEnvelope) -> AxResponseEnvelope:
        payload = request.payload
        assert isinstance(payload, AxEnumerateRootsPayload)
        if payload.provider != WINDOWS_UIA_PROVIDER:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.ROOT_NOT_FOUND,
                category="uia_provider_mismatch",
                message="the requested root provider is not Windows UI Automation",
            )
        pid = None if isinstance(payload.pid, UnsetType) else payload.pid
        roots = self._backend.enumerate_roots(
            pid=pid,
            include_transient=payload.include_transient,
            deadline_ns=request.absolute_deadline_monotonic_ns,
        )
        return self._success(
            request,
            AxEnumerateRootsResult(
                provider_generation=self.generation,
                roots=list(roots),
            ),
        )

    def _require_provider_generation(self, root: NativeRootLocator) -> None:
        if root.provider_generation != self.generation:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.ROOT_NOT_FOUND,
                category="uia_provider_generation_changed",
                message="the Windows UI Automation provider generation changed",
            )

    def _collect_tree(
        self,
        root: object,
        payload: AxObserveSemanticPayload,
        deadline_ns: int,
    ) -> AxSemanticTreeResult:
        pending = deque([(root, None, 0, (0,))])
        drafts: list[_NodeDraft] = []
        frontier: set[int] = set()
        truncation: TruncationReason | None = None
        field_truncated = False
        while pending and len(drafts) < payload.max_nodes:
            if self._monotonic_ns() >= deadline_ns:
                truncation = TruncationReason.DEADLINE
                frontier.update(parent for _, parent, _, _ in pending if parent is not None)
                break
            native, parent, depth, path = pending.popleft()
            try:
                draft, was_field_truncated = self._read_node(
                    native, parent, path, payload, deadline_ns
                )
            except WindowsUiaNativeError as exc:
                if exc.code != AxWorkerErrorCode.DEADLINE_EXCEEDED or not drafts:
                    raise
                if parent is not None:
                    frontier.add(parent)
                truncation = TruncationReason.DEADLINE
                break
            index = len(drafts)
            drafts.append(draft)
            field_truncated = field_truncated or was_field_truncated
            if parent is not None:
                drafts[parent].children.append(index)
            remaining = payload.max_nodes - len(drafts) - len(pending)
            child_limit = max(0, remaining) if depth < payload.max_depth else 0
            try:
                children = self._backend.children(native, child_limit, deadline_ns)
            except WindowsUiaNativeError as exc:
                if exc.code == AxWorkerErrorCode.DEADLINE_EXCEEDED:
                    frontier.add(index)
                    truncation = TruncationReason.DEADLINE
                    break
                if exc.code in {
                    AxWorkerErrorCode.ELEMENT_NOT_FOUND,
                    AxWorkerErrorCode.PROVIDER_UNAVAILABLE,
                }:
                    raise
                children = UiaChildren((), 1, incomplete=True)
            if children.total_count and depth >= payload.max_depth:
                frontier.add(index)
                truncation = truncation or TruncationReason.DEPTH_LIMIT
                continue
            for offset, child in enumerate(children.values):
                pending.append((child, index, depth + 1, path + (offset,)))
            if children.total_count > len(children.values):
                frontier.add(index)
                truncation = truncation or (
                    TruncationReason.FIELD_LIMIT
                    if children.incomplete
                    else TruncationReason.NODE_LIMIT
                )
        if pending:
            frontier.update(parent for _, parent, _, _ in pending if parent is not None)
            truncation = truncation or TruncationReason.NODE_LIMIT
        if truncation is None and field_truncated:
            truncation = TruncationReason.FIELD_LIMIT

        look_id = f"look_win_{secrets.token_urlsafe(18)}" if payload.retain_look else None
        nodes = []
        elements: dict[str, _LookElement] = {}
        for draft in drafts:
            nodes.append(
                AxNormalizedNode(
                    provider_node_identity=draft.provider_identity,
                    native_element_token=(
                        draft.token if look_id is not None else UNSET
                    ),
                    parent_index=draft.parent_index if draft.parent_index is not None else UNSET,
                    role=draft.role,
                    name=draft.name,
                    description=draft.description,
                    value=draft.value,
                    text=draft.text,
                    states=draft.states,
                    actions=draft.actions,
                    bounds=draft.bounds,
                    child_indices=draft.children,
                    protected=draft.protected,
                )
            )
            if look_id is not None:
                locator = NativeElementLocator(
                    look_id=look_id,
                    native_element_token=draft.token,
                    provider_node_identity=draft.provider_identity,
                )
                elements[draft.token] = _LookElement(
                    native=draft.native,
                    locator=locator,
                    actions=tuple(draft.actions),
                    patterns=draft.patterns,
                    protected=draft.protected,
                )
        if look_id is not None:
            self._looks.insert(
                _LookRecord(
                    look_id=look_id,
                    provider_generation=payload.root.provider_generation,
                    elements=MappingProxyType(dict(elements)),
                )
            )
        return AxSemanticTreeResult(
            nodes=nodes,
            root_indices=[0] if nodes else [],
            truncated=truncation is not None,
            truncation_reason=truncation or UNSET,
            frontier_indices=sorted(frontier)[:200],
            look_id=look_id or UNSET,
        )

    def _read_node(
        self,
        native: object,
        parent: int | None,
        path: tuple[int, ...],
        payload: AxObserveSemanticPayload,
        deadline_ns: int,
    ) -> tuple[_NodeDraft, bool]:
        one_reading = getattr(self._backend, "one_reading", None)
        if one_reading is None:
            return self._read_node_fields(native, parent, path, payload, deadline_ns)
        with one_reading(native, deadline_ns, patterns=True):
            return self._read_node_fields(native, parent, path, payload, deadline_ns)

    def _read_node_fields(
        self,
        native: object,
        parent: int | None,
        path: tuple[int, ...],
        payload: AxObserveSemanticPayload,
        deadline_ns: int,
    ) -> tuple[_NodeDraft, bool]:
        info = self._backend.info(native, deadline_ns)
        patterns = self._optional(
            lambda: self._backend.patterns(native, deadline_ns), frozenset()
        )
        actions = self._actions(native, info, patterns, deadline_ns)
        protected = info.password
        if protected:
            actions = [
                action for action in actions
                if action not in _PROTECTED_VALUE_MUTATIONS
            ]
        text_value = (
            UiaTextValue(supported=False)
            if protected
            else self._optional(
                lambda: self._backend.text(native, payload.value_limit, deadline_ns),
                UiaTextValue(supported=False),
            )
        )
        native_value = (
            None
            if protected
            else self._optional(lambda: self._backend.value(native, deadline_ns), None)
        )
        name, name_cut = _text_field_4096(info.name, payload.name_limit)
        description, description_cut = _text_field_65536(
            info.description, payload.description_limit
        )
        value, value_cut = _scalar_field(
            native_value,
            payload.value_limit,
            protected=protected,
            supported=bool(
                patterns & {UiaPattern.VALUE, UiaPattern.RANGE_VALUE}
            ),
        )
        text, text_cut = _uia_text_field(text_value, protected=protected)
        bounds = _rect(info.bounds)
        states = self._states(native, info, patterns, actions, deadline_ns)
        hint = ":".join(str(item) for item in info.runtime_id) or info.automation_id or ""
        digest = hashlib.sha256(
            (
                f"{payload.root.provider_generation}:{payload.root.native_surface_identity}:"
                f"{path}:{info.control_type}:{hint}"
            ).encode("utf-8", errors="replace")
        ).hexdigest()
        return (
            _NodeDraft(
                native=native,
                parent_index=parent,
                role=_semantic_role(info.control_type),
                name=name,
                description=description,
                value=value,
                text=text,
                states=states,
                actions=actions,
                patterns=patterns,
                bounds=bounds,
                children=[],
                protected=protected,
                provider_identity=f"uia:{digest}",
                token=f"uin_{secrets.token_urlsafe(18)}",
            ),
            name_cut or description_cut or value_cut or text_cut,
        )

    def _actions(
        self,
        native: object,
        info: UiaElementInfo,
        patterns: frozenset[UiaPattern],
        deadline_ns: int,
    ) -> list[SemanticActionName]:
        actions: set[SemanticActionName] = set()
        if patterns & {
            UiaPattern.INVOKE,
            UiaPattern.TOGGLE,
            UiaPattern.SELECTION_ITEM,
        }:
            actions.add(SemanticActionName.PRESS)
        if UiaPattern.INVOKE in patterns:
            actions.add(SemanticActionName.INVOKE)
        if UiaPattern.SELECTION_ITEM in patterns:
            actions.add(SemanticActionName.SELECT)
        if UiaPattern.EXPAND_COLLAPSE in patterns:
            expand_state = self._optional(
                lambda: self._backend.pattern_state(
                    native, UiaPattern.EXPAND_COLLAPSE, deadline_ns
                ),
                None,
            )
            if expand_state != 3:  # ExpandCollapseState_LeafNode
                actions.update(
                    {
                        SemanticActionName.PRESS,
                        SemanticActionName.EXPAND,
                        SemanticActionName.COLLAPSE,
                    }
                )
        if UiaPattern.VALUE in patterns and not self._optional(
            lambda: self._backend.pattern_read_only(
                native, UiaPattern.VALUE, deadline_ns
            ),
            True,
        ):
            actions.add(SemanticActionName.SET_TEXT)
        if UiaPattern.RANGE_VALUE in patterns and not self._optional(
            lambda: self._backend.pattern_read_only(
                native, UiaPattern.RANGE_VALUE, deadline_ns
            ),
            True,
        ):
            actions.add(SemanticActionName.SET_VALUE)
            small_change = self._optional(
                lambda: self._backend.pattern_state(
                    native, UiaPattern.RANGE_VALUE, deadline_ns
                ),
                None,
            )
            if (
                isinstance(small_change, (int, float))
                and not isinstance(small_change, bool)
                and math.isfinite(float(small_change))
                and float(small_change) > 0
            ):
                actions.update(
                    {SemanticActionName.INCREMENT, SemanticActionName.DECREMENT}
                )
        if UiaPattern.SCROLL in patterns:
            horizontal, vertical = self._optional(
                lambda: self._backend.pattern_state(
                    native, UiaPattern.SCROLL, deadline_ns
                ),
                (False, False),
            )
            if vertical:
                actions.update(
                    {SemanticActionName.SCROLL_UP, SemanticActionName.SCROLL_DOWN}
                )
            if horizontal:
                actions.update(
                    {SemanticActionName.SCROLL_LEFT, SemanticActionName.SCROLL_RIGHT}
                )
        if info.focusable is True and info.enabled is True:
            actions.add(SemanticActionName.FOCUS)
        return sorted(actions, key=lambda item: item.value)

    def _states(
        self,
        native: object,
        info: UiaElementInfo,
        patterns: frozenset[UiaPattern],
        actions: Sequence[SemanticActionName],
        deadline_ns: int,
    ) -> list[str]:
        states = set()
        for value, positive, negative in (
            (info.enabled, "enabled", "disabled"),
            (info.focusable, "focusable", None),
            (info.focused, "focused", None),
            (info.offscreen, "offscreen", "visible"),
        ):
            if value is not None:
                states.add(positive if value else negative)
        if SemanticActionName.SET_TEXT in actions:
            states.add("editable")
        if UiaPattern.SELECTION_ITEM in patterns:
            state = self._optional(
                lambda: self._backend.pattern_state(
                    native, UiaPattern.SELECTION_ITEM, deadline_ns
                ),
                None,
            )
            if state in {True, 1}:
                states.add("selected")
        for pattern, names in (
            (UiaPattern.TOGGLE, _TOGGLE_STATES),
            (UiaPattern.EXPAND_COLLAPSE, _EXPAND_COLLAPSE_STATES),
        ):
            if pattern in patterns:
                state = self._optional(
                    lambda pattern=pattern: self._backend.pattern_state(
                        native, pattern, deadline_ns
                    ),
                    None,
                )
                name = names.get(state)
                if name is not None:
                    states.add(name)
        return sorted(item for item in states if item)

    def _resolve(self, request: AxRequestEnvelope) -> AxResponseEnvelope:
        payload = request.payload
        assert isinstance(payload, AxResolveTargetPayload)
        element = self._look_element(payload.owner, payload.element)
        if payload.required_action not in element.actions:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                category="uia_action_not_advertised",
                message="the target did not advertise the requested UIA operation",
            )
        return self._success(
            request,
            AxResolveTargetResult(
                resolved=True,
                element=element.locator,
                advertised_actions=list(element.actions),
                reresolved=False,
            ),
        )

    def _dispatch(self, request: AxRequestEnvelope) -> AxResponseEnvelope:
        payload = request.payload
        assert isinstance(payload, AxDispatchSemanticPayload)
        element = self._look_element(payload.owner, payload.element)
        operation = _dispatch_operation(payload, element.actions)
        if element.protected and operation in _PROTECTED_VALUE_MUTATIONS:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.PROTECTED_VALUE,
                category="protected_value",
                message="protected Windows UI Automation values cannot be changed",
            )
        if operation not in element.actions:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                category="uia_action_not_advertised",
                message="the target did not advertise the requested UIA operation",
            )
        pattern = _pattern_for_operation(operation, element.patterns)
        argument = _operation_argument(payload, operation)
        if operation == SemanticActionName.FOCUS:
            focus = self._backend.focus_state(
                element.native, request.absolute_deadline_monotonic_ns
            )
            if focus.focusable is not True or focus.enabled is not True:
                raise WindowsUiaNativeError(
                    code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                    category="uia_focus_not_authorized",
                    message="the target is not enabled and keyboard-focusable",
                )
        if operation in _PROTECTED_VALUE_MUTATIONS and self._backend.is_protected(
            element.native, request.absolute_deadline_monotonic_ns
        ):
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.PROTECTED_VALUE,
                category="protected_value",
                message="protected Windows UI Automation values cannot be changed",
            )
        try:
            self._backend.perform(
                element.native,
                pattern,
                operation,
                argument,
                request.absolute_deadline_monotonic_ns,
            )
        except WindowsUiaNativeError as exc:
            return self._error(
                request,
                exc,
                native_call_started=exc.native_call_started,
                native_call_completed=exc.native_call_completed,
            )
        except Exception:
            return self._error(
                request,
                WindowsUiaNativeError(
                    code=AxWorkerErrorCode.NATIVE_ERROR,
                    category="uia_native_exception",
                    message="Windows UI Automation raised an unexpected native error",
                    native_call_completed=False,
                ),
                native_call_started=True,
                native_call_completed=False,
            )
        try:
            readback = self._readback(
                element,
                operation,
                argument,
                request.absolute_deadline_monotonic_ns,
            )
        except WindowsUiaNativeError:
            readback = {"accepted": True}
        return self._success(
            request,
            AxDispatchResult(
                path_name=f"semantic_{operation.value}",
                provider_operation=operation,
                call_started=True,
                call_returned=True,
                provider_accepted=True,
                provider_readback=readback,
                cleanup_status=CleanupStatus.NOT_NEEDED,
            ),
            native_call_started=True,
            native_call_completed=True,
        )

    def _readback(
        self,
        element: _LookElement,
        operation: SemanticActionName,
        argument: object,
        deadline_ns: int,
    ) -> dict[str, object]:
        if element.protected:
            return {"redacted": True}
        pattern = _pattern_for_operation(operation, element.patterns)
        if operation == SemanticActionName.FOCUS:
            state = self._backend.focus_state(element.native, deadline_ns)
            return (
                {"accepted": True}
                if state.focused is None
                else {"accepted": True, "focused": state.focused}
            )
        if operation in {
            SemanticActionName.SCROLL_UP,
            SemanticActionName.SCROLL_DOWN,
            SemanticActionName.SCROLL_LEFT,
            SemanticActionName.SCROLL_RIGHT,
        }:
            units = int(argument)
            return {
                "accepted": True,
                "scroll_unit": "uia_large_increment",
                "requested_units": units,
                "completed_units": units,
            }
        if operation in {
            SemanticActionName.SET_TEXT,
            SemanticActionName.SET_VALUE,
            SemanticActionName.INCREMENT,
            SemanticActionName.DECREMENT,
        }:
            value = self._backend.value(element.native, deadline_ns)
            safe = _safe_scalar(value)
            return {"accepted": True} if safe is _NO_SCALAR else {"value": safe}
        if pattern in {
            UiaPattern.TOGGLE,
            UiaPattern.SELECTION_ITEM,
            UiaPattern.EXPAND_COLLAPSE,
        }:
            safe = _safe_scalar(
                self._backend.pattern_state(element.native, pattern, deadline_ns)
            )
            return {"accepted": True} if safe is _NO_SCALAR else {"state": safe}
        return {"accepted": True}

    def _release(self, request: AxRequestEnvelope) -> AxResponseEnvelope:
        payload = request.payload
        assert isinstance(payload, AxReleaseLookPayload)
        released = self._looks.release(
            payload.owner, generation=self.generation, slot_id=self.slot_id
        )
        return self._success(
            request,
            AxReleaseLookResult(released=released, already_absent=not released),
        )

    def _shutdown(self, request: AxRequestEnvelope) -> AxResponseEnvelope:
        self.close()
        return self._success(request, AxShutdownResult(acknowledged=True))

    def _look_element(
        self, owner: NativeLookOwner, locator: NativeElementLocator
    ) -> _LookElement:
        record = self._looks.get(
            owner, generation=self.generation, slot_id=self.slot_id
        )
        if record is None:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.LOOK_NOT_FOUND,
                category="look_not_found",
                message="the Windows UIA look is absent or stale",
            )
        if locator.look_id != owner.look_id:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.ELEMENT_NOT_FOUND,
                category="element_look_mismatch",
                message="the element does not belong to the supplied look",
            )
        element = record.elements.get(locator.native_element_token)
        if element is None or element.locator != locator:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.ELEMENT_NOT_FOUND,
                category="element_not_found",
                message="the exact Windows UI Automation element is unavailable",
            )
        return element

    def _optional(self, callback: Callable[[], Any], fallback: Any) -> Any:
        try:
            return callback()
        except WindowsUiaNativeError as exc:
            if exc.code in {
                AxWorkerErrorCode.DEADLINE_EXCEEDED,
                AxWorkerErrorCode.PROVIDER_UNAVAILABLE,
                AxWorkerErrorCode.ELEMENT_NOT_FOUND,
            }:
                raise
            return fallback

    def _success(
        self,
        request: AxRequestEnvelope,
        data: object,
        *,
        native_call_started: bool = False,
        native_call_completed: bool = False,
    ) -> AxResponseEnvelope:
        return AxResponseEnvelope(
            contract_version=CONTRACT_VERSION,
            request_id=request.request_id,
            command=request.command,
            ok=True,
            worker_generation=self.generation,
            data=data,
            native_call_started=native_call_started,
            native_call_completed=native_call_completed,
        )

    def _error(
        self,
        request: AxRequestEnvelope,
        error: WindowsUiaNativeError,
        *,
        native_call_started: bool = False,
        native_call_completed: bool = False,
    ) -> AxResponseEnvelope:
        return AxResponseEnvelope(
            contract_version=CONTRACT_VERSION,
            request_id=request.request_id,
            command=request.command,
            ok=False,
            worker_generation=self.generation,
            error=AxWorkerError(
                code=error.code,
                category=error.category,
                message=error.safe_message,
                retryable=error.retryable,
                safe_details=error.safe_details,
            ),
            native_call_started=native_call_started,
            native_call_completed=native_call_completed,
        )


def windows_uia_semantic_handler_factory(
    generation: int,
) -> WindowsUiaSemanticWorker:
    """Picklable production factory used inside the private UIA worker."""

    return WindowsUiaSemanticWorker(
        generation=generation,
        backend=ComtypesUiaBackend(),
    )


def _dispatch_operation(
    payload: AxDispatchSemanticPayload,
    advertised: Sequence[SemanticActionName],
) -> SemanticActionName:
    direct = {
        PressAction: SemanticActionName.PRESS,
        FocusAction: SemanticActionName.FOCUS,
        SetValueAction: SemanticActionName.SET_VALUE,
        SetTextAction: SemanticActionName.SET_TEXT,
        IncrementAction: SemanticActionName.INCREMENT,
        DecrementAction: SemanticActionName.DECREMENT,
        SelectAction: SemanticActionName.SELECT,
        ExpandAction: SemanticActionName.EXPAND,
        CollapseAction: SemanticActionName.COLLAPSE,
        InvokeAction: SemanticActionName.INVOKE,
    }
    for action_type, operation in direct.items():
        if isinstance(payload.action, action_type):
            return operation
    if isinstance(payload.action, ClickAction):
        if payload.action.count != 1 or payload.action.button != MouseButton.LEFT:
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                category="semantic_click_unsupported",
                message="Windows UIA supports only a single left semantic click",
            )
        if SemanticActionName.PRESS in advertised:
            return SemanticActionName.PRESS
        return SemanticActionName.INVOKE
    if isinstance(payload.action, ScrollAction):
        return {
            "up": SemanticActionName.SCROLL_UP,
            "down": SemanticActionName.SCROLL_DOWN,
            "left": SemanticActionName.SCROLL_LEFT,
            "right": SemanticActionName.SCROLL_RIGHT,
        }[payload.action.direction.value]
    raise WindowsUiaNativeError(
        code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
        category="semantic_action_unmapped",
        message="the semantic action has no safe Windows UIA mapping",
    )


def _pattern_for_operation(
    operation: SemanticActionName,
    patterns: frozenset[UiaPattern],
) -> UiaPattern | None:
    if operation == SemanticActionName.FOCUS:
        return None
    if operation == SemanticActionName.PRESS:
        return next(
            (
                pattern
                for pattern in (
                    UiaPattern.INVOKE,
                    UiaPattern.TOGGLE,
                    UiaPattern.SELECTION_ITEM,
                    UiaPattern.EXPAND_COLLAPSE,
                )
                if pattern in patterns
            ),
            None,
        )
    mapping = {
        SemanticActionName.INVOKE: UiaPattern.INVOKE,
        SemanticActionName.SELECT: UiaPattern.SELECTION_ITEM,
        SemanticActionName.EXPAND: UiaPattern.EXPAND_COLLAPSE,
        SemanticActionName.COLLAPSE: UiaPattern.EXPAND_COLLAPSE,
        SemanticActionName.SET_TEXT: UiaPattern.VALUE,
        SemanticActionName.SET_VALUE: UiaPattern.RANGE_VALUE,
        SemanticActionName.INCREMENT: UiaPattern.RANGE_VALUE,
        SemanticActionName.DECREMENT: UiaPattern.RANGE_VALUE,
        SemanticActionName.SCROLL_UP: UiaPattern.SCROLL,
        SemanticActionName.SCROLL_DOWN: UiaPattern.SCROLL,
        SemanticActionName.SCROLL_LEFT: UiaPattern.SCROLL,
        SemanticActionName.SCROLL_RIGHT: UiaPattern.SCROLL,
    }
    pattern = mapping.get(operation)
    return pattern if pattern in patterns else None


def _operation_argument(
    payload: AxDispatchSemanticPayload, operation: SemanticActionName
) -> object:
    action = payload.action
    if operation == SemanticActionName.SET_TEXT:
        assert isinstance(action, SetTextAction)
        return action.text
    if operation == SemanticActionName.SET_VALUE:
        assert isinstance(action, SetValueAction)
        if isinstance(action.value, bool) or not isinstance(action.value, (int, float)):
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                category="uia_range_value_requires_number",
                message="Windows UIA RangeValue requires a finite number",
            )
        value = float(action.value)
        if not math.isfinite(value):
            raise WindowsUiaNativeError(
                code=AxWorkerErrorCode.OPERATION_UNSUPPORTED,
                category="uia_range_value_requires_number",
                message="Windows UIA RangeValue requires a finite number",
            )
        return value
    if operation in {SemanticActionName.INCREMENT, SemanticActionName.DECREMENT}:
        assert isinstance(action, (IncrementAction, DecrementAction))
        return action.amount
    if operation in {
        SemanticActionName.SCROLL_UP,
        SemanticActionName.SCROLL_DOWN,
        SemanticActionName.SCROLL_LEFT,
        SemanticActionName.SCROLL_RIGHT,
    }:
        assert isinstance(action, ScrollAction)
        return action.amount
    return True


def _text_field_4096(
    value: str | None, limit: int
) -> tuple[SemanticFieldBoundedText4096, bool]:
    field, truncated = _bounded_text(value, min(limit, 4_096))
    return SemanticFieldBoundedText4096(**field), truncated


def _text_field_65536(
    value: str | None, limit: int
) -> tuple[SemanticFieldBoundedText65536, bool]:
    field, truncated = _bounded_text(value, min(limit, 65_536))
    return SemanticFieldBoundedText65536(**field), truncated


def _bounded_text(value: str | None, limit: int) -> tuple[dict[str, object], bool]:
    if value is None:
        return {"status": ProtectedFieldState.NOT_COLLECTED}, False
    truncated = len(value) > limit
    return (
        {
            "status": ProtectedFieldState.PRESENT,
            "value": value[:limit],
            "truncated": truncated,
            "original_length": len(value),
        },
        truncated,
    )


def _uia_text_field(
    value: UiaTextValue, *, protected: bool
) -> tuple[SemanticFieldBoundedText65536, bool]:
    if protected:
        return SemanticFieldBoundedText65536(status=ProtectedFieldState.REDACTED), False
    if not value.supported:
        return SemanticFieldBoundedText65536(status=ProtectedFieldState.NOT_SUPPORTED), False
    text = value.value or ""
    values: dict[str, object] = {
        "status": ProtectedFieldState.PRESENT,
        "value": text,
        "truncated": value.truncated,
    }
    if not value.truncated:
        values["original_length"] = len(text)
    return SemanticFieldBoundedText65536(**values), value.truncated


def _scalar_field(
    value: object,
    limit: int,
    *,
    protected: bool,
    supported: bool,
) -> tuple[SemanticFieldJsonSafeScalar, bool]:
    if protected:
        return SemanticFieldJsonSafeScalar(status=ProtectedFieldState.REDACTED), False
    if not supported:
        return SemanticFieldJsonSafeScalar(status=ProtectedFieldState.NOT_SUPPORTED), False
    if isinstance(value, str):
        maximum = min(limit, 65_536)
        truncated = len(value) > maximum
        return (
            SemanticFieldJsonSafeScalar(
                status=ProtectedFieldState.PRESENT,
                value=value[:maximum],
                truncated=truncated,
                original_length=len(value),
            ),
            truncated,
        )
    safe = _safe_scalar(value)
    if safe is _NO_SCALAR:
        return SemanticFieldJsonSafeScalar(status=ProtectedFieldState.NOT_SUPPORTED), False
    return SemanticFieldJsonSafeScalar(status=ProtectedFieldState.PRESENT, value=safe), False


_NO_SCALAR = object()


def _safe_scalar(value: object) -> object:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if abs(value) <= MAX_SAFE_JSON_INTEGER else _NO_SCALAR
    if isinstance(value, float):
        return value if math.isfinite(value) else _NO_SCALAR
    if isinstance(value, str):
        return value[:65_536]
    return _NO_SCALAR


def _rect(value: tuple[float, float, float, float] | None) -> Rect | UnsetType:
    if value is None:
        return UNSET
    try:
        x, y, width, height = value
        return Rect(x=x, y=y, width=width, height=height)
    except (TypeError, ValueError):
        return UNSET


def _bounds_tuple(value: object) -> tuple[float, float, float, float] | None:
    try:
        if all(hasattr(value, name) for name in ("left", "top", "right", "bottom")):
            left, top = float(value.left), float(value.top)
            return left, top, float(value.right) - left, float(value.bottom) - top
        if isinstance(value, Sequence) and len(value) == 4:
            x, y, width, height = (float(item) for item in value)
            return x, y, width, height
    except (TypeError, ValueError):
        return None
    return None


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _optional_positive_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _optional_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    return None


def _semantic_role(control_type: str) -> str:
    fallback = control_type.removeprefix("ControlType.").lower()[:128]
    return _ROLE_MAP.get(control_type, fallback or "unknown")


def _control_type_name(control_type: int) -> str:
    return _CONTROL_TYPE_NAMES.get(control_type, f"ControlType.{control_type}")


def _window_provider_identity(hwnd: int, runtime_id: Sequence[int]) -> str:
    evidence = f"{hwnd}:" + ",".join(str(item) for item in runtime_id)
    digest = hashlib.sha256(evidence.encode("ascii", errors="strict")).hexdigest()
    return f"uia:window:{digest}"


def _root_kind(class_name: str | None) -> tuple[RootKind, bool]:
    if class_name == "#32768":
        return RootKind.MENU, True
    if class_name == "#32770":
        return RootKind.DIALOG, True
    return RootKind.WINDOW, False


def _scroll_amounts(operation: SemanticActionName, module: object) -> tuple[int, int]:
    no_amount = getattr(module, "ScrollAmount_NoAmount")
    decrement = getattr(module, "ScrollAmount_LargeDecrement")
    increment = getattr(module, "ScrollAmount_LargeIncrement")
    return {
        SemanticActionName.SCROLL_UP: (no_amount, decrement),
        SemanticActionName.SCROLL_DOWN: (no_amount, increment),
        SemanticActionName.SCROLL_LEFT: (decrement, no_amount),
        SemanticActionName.SCROLL_RIGHT: (increment, no_amount),
    }[operation]


_CONTROL_TYPE_NAMES = {
    50000: "ControlType.Button",
    50001: "ControlType.Calendar",
    50002: "ControlType.CheckBox",
    50003: "ControlType.ComboBox",
    50004: "ControlType.Edit",
    50005: "ControlType.Hyperlink",
    50006: "ControlType.Image",
    50007: "ControlType.ListItem",
    50008: "ControlType.List",
    50009: "ControlType.Menu",
    50010: "ControlType.MenuBar",
    50011: "ControlType.MenuItem",
    50012: "ControlType.ProgressBar",
    50013: "ControlType.RadioButton",
    50014: "ControlType.ScrollBar",
    50015: "ControlType.Slider",
    50016: "ControlType.Spinner",
    50017: "ControlType.StatusBar",
    50018: "ControlType.Tab",
    50019: "ControlType.TabItem",
    50020: "ControlType.Text",
    50021: "ControlType.ToolBar",
    50022: "ControlType.ToolTip",
    50023: "ControlType.Tree",
    50024: "ControlType.TreeItem",
    50025: "ControlType.Custom",
    50026: "ControlType.Group",
    50027: "ControlType.Thumb",
    50028: "ControlType.DataGrid",
    50029: "ControlType.DataItem",
    50030: "ControlType.Document",
    50031: "ControlType.SplitButton",
    50032: "ControlType.Window",
    50033: "ControlType.Pane",
    50034: "ControlType.Header",
    50035: "ControlType.HeaderItem",
    50036: "ControlType.Table",
    50037: "ControlType.TitleBar",
    50038: "ControlType.Separator",
}


_ROLE_MAP = {
    "ControlType.Button": "button",
    "ControlType.CheckBox": "checkbox",
    "ControlType.ComboBox": "combobox",
    "ControlType.Edit": "textbox",
    "ControlType.Hyperlink": "link",
    "ControlType.Image": "image",
    "ControlType.ListItem": "list_item",
    "ControlType.List": "list",
    "ControlType.Menu": "menu",
    "ControlType.MenuBar": "menu_bar",
    "ControlType.MenuItem": "menu_item",
    "ControlType.ProgressBar": "progressbar",
    "ControlType.RadioButton": "radio_button",
    "ControlType.ScrollBar": "scrollbar",
    "ControlType.Slider": "slider",
    "ControlType.Spinner": "spinbutton",
    "ControlType.Tab": "tab_list",
    "ControlType.TabItem": "tab",
    "ControlType.Text": "text",
    "ControlType.ToolBar": "toolbar",
    "ControlType.Tree": "tree",
    "ControlType.TreeItem": "tree_item",
    "ControlType.Group": "group",
    "ControlType.DataGrid": "grid",
    "ControlType.DataItem": "cell",
    "ControlType.Document": "document",
    "ControlType.Window": "window",
    "ControlType.Pane": "pane",
    "ControlType.Table": "table",
}


_PROVIDER_CAPABILITIES = (
    "enumerate_roots",
    "observe_semantic",
    "resolve_target",
    "dispatch_semantic",
    "release_look",
    "uia_invoke",
    "uia_toggle",
    "uia_selection_item",
    "uia_expand_collapse",
    "uia_value",
    "uia_range_value",
    "uia_scroll",
    "uia_focus",
)

_ROOT_CAPABILITIES = (
    RootCapability.SEMANTIC_OBSERVE,
    RootCapability.SEMANTIC_ACTION,
)


__all__ = [
    "WINDOWS_UIA_PROVIDER",
    "WINDOWS_UIA_LOOKS_MAX",
    "ComtypesUiaBackend",
    "UiaChildren",
    "UiaElementInfo",
    "UiaFocusState",
    "UiaPattern",
    "UiaTextValue",
    "WindowsUiaBackend",
    "WindowsUiaDeadlineExceeded",
    "WindowsUiaNativeError",
    "WindowsUiaSemanticWorker",
    "windows_uia_semantic_handler_factory",
]
