"""Host Viola's YouTube player page in Microsoft Edge WebView2 (Windows only).

Since 2026-12-02 YouTube stops an embedded video after about 45 seconds
(IFrame API ``onError`` 5) in the QtWebEngine browser the rest of Viola's
window runs on, whichever QtWebEngine version is used and however it
identifies itself. YouTube's rules for desktop apps ask for the web view the
operating system provides, and the same page plays through there. So on
Windows the player page runs in WebView2; everything else stays in Qt.

The control is attached to Viola's top-level window, not to a Qt child widget:
asking a child widget for a native handle turns every sibling into a native
window with its own swap chain (see ``show_browser_overlay``).

The COM calls are made directly through ctypes. Slot numbers and interface ids
come from Microsoft's WebView2 SDK interface definitions and never change once
published. Everything here runs on the Qt GUI thread; WebView2 calls back on
the thread that created it.
"""

from __future__ import annotations

import ctypes
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QRect, QTimer, Signal

logger = logging.getLogger("viola.ui.qt_native.webview2_player")

LOADER_NAME = "WebView2Loader.dll"
# Music must be able to start from a spoken request, without a click.
_BROWSER_ARGUMENTS = "--autoplay-policy=no-user-gesture-required"
# Oldest WebView2 runtime with every interface used here (ICoreWebView2_14).
_MIN_RUNTIME = "104.0.1293.44"
_CREATE_TIMEOUT_MS = 15_000

_S_OK = 0
_E_NOINTERFACE = 0x80004002
_E_POINTER = 0x80004003
_NOT_INSTALLED = 0x80070002  # ERROR_FILE_NOT_FOUND from the version query

_IID_IUNKNOWN = "{00000000-0000-0000-C000-000000000046}"
_IID_OPTIONS = "{2FDE08A8-1E9A-4766-8C05-95A9CEB9D1C5}"
_IID_ENVIRONMENT_COMPLETED = "{4E8A3389-C9D8-4BD2-B6B5-124FEE6CC14D}"
_IID_CONTROLLER_COMPLETED = "{6C4819F3-C9B7-4260-8127-C9F5BDE7F68C}"
_IID_MESSAGE_HANDLER = "{57213F19-00E6-49FA-8E07-898EA01ECBD2}"
_IID_NAVIGATION_HANDLER = "{9ADBE429-F36D-432B-9DDC-F8881FBD76E3}"
_IID_NEW_WINDOW_HANDLER = "{D4C185FE-C81C-4989-97AF-2D3FA7AB5651}"
_IID_PERMISSION_HANDLER = "{15E1C6A3-C72A-4DF3-91D7-D097FBEC6BFD}"
_IID_PROCESS_FAILED_HANDLER = "{79E0AEA4-990B-42D9-AA1D-0FCC2E5BC7F1}"
_IID_FULLSCREEN_HANDLER = "{E45D98B1-AFEF-45BE-8BAF-6C7728867F73}"
_IID_CERTIFICATE_HANDLER = "{969B3A26-D85E-4795-8199-FEF57344DA22}"
_IID_ACCELERATOR_HANDLER = "{B29C7E28-FA79-41A8-8E44-65811C76DCB2}"
_IID_WEBVIEW_14 = "{6DAA4F10-4A90-4753-8898-77C5DF534165}"
_IID_CONTROLLER_2 = "{C979903E-D4CA-4228-92EB-47EE3FA96EAB}"
_IID_CONTROLLER_4 = "{97D418D5-A426-4E49-A151-E1A10F327D9E}"

# Vtable slots (IUnknown takes 0 to 2).
_ENV_CREATE_CONTROLLER = 3
_CTRL_PUT_BOUNDS = 6
_CTRL_ADD_ACCELERATOR = 19
_CTRL_PUT_PARENT = 22
_CTRL_NOTIFY_MOVED = 23
_CTRL_CLOSE = 24
_CTRL_GET_WEBVIEW = 25
_CTRL2_PUT_BACKGROUND = 27
_CTRL4_PUT_EXTERNAL_DROP = 37
_WV_GET_SETTINGS = 3
_WV_NAVIGATE = 5
_WV_ADD_NAVIGATION_STARTING = 7
_WV_ADD_PERMISSION_REQUESTED = 23
_WV_ADD_PROCESS_FAILED = 25
_WV_POST_JSON = 32
_WV_ADD_MESSAGE_RECEIVED = 34
_WV_GET_BROWSER_PID = 37
_WV_ADD_NEW_WINDOW = 44
_WV_ADD_FULLSCREEN_CHANGED = 52
_WV_GET_FULLSCREEN = 54
_WV14_ADD_CERTIFICATE_ERROR = 106
_SETTINGS_PUT_STATUS_BAR = 10
_SETTINGS_PUT_DEV_TOOLS = 12
_SETTINGS_PUT_CONTEXT_MENUS = 14
_SETTINGS_PUT_HOST_OBJECTS = 16
_SETTINGS_PUT_ZOOM_CONTROL = 18

_PERMISSION_DENY = 2
_CERTIFICATE_ALWAYS_ALLOW = 0
_CERTIFICATE_CANCEL = 1
# The whole browser went away, or the page's own process did.
_FATAL_PROCESS_KINDS = {0: "browser_exited", 1: "page_exited"}
_VK_ESCAPE = 0x1B
_VK_K = 0x4B
_VK_CONTROL = 0x11


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_int32),
        ("top", ctypes.c_int32),
        ("right", ctypes.c_int32),
        ("bottom", ctypes.c_int32),
    ]


class _COLOR(ctypes.Structure):
    _fields_ = [("A", ctypes.c_ubyte), ("R", ctypes.c_ubyte), ("G", ctypes.c_ubyte), ("B", ctypes.c_ubyte)]


def _guid(text: str) -> _GUID:
    import uuid

    return _GUID.from_buffer_copy(uuid.UUID(text).bytes_le)


def _call(pointer: int, slot: int, *typed_args: tuple[object, object]) -> int:
    """Call one COM method: ``_call(ptr, slot, (ctype, value), ...)`` -> HRESULT."""
    vtable = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    prototype = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, *(kind for kind, _ in typed_args))
    return int(prototype(vtable[slot])(pointer, *(value for _, value in typed_args)))


def _check(result: int, what: str) -> None:
    if result & 0x80000000:
        raise OSError(f"{what} failed: 0x{result:08X}")


def _add_ref(pointer: int) -> None:
    _call(pointer, 1)


def _release(pointer: int | None) -> None:
    if pointer:
        _call(pointer, 2)


def _query(pointer: int, iid: str) -> int | None:
    out = ctypes.c_void_p()
    wanted = _guid(iid)
    result = _call(pointer, 0, (ctypes.c_void_p, ctypes.addressof(wanted)), (ctypes.c_void_p, ctypes.addressof(out)))
    return out.value if result == _S_OK else None


def _get_pointer(pointer: int, slot: int, what: str) -> int:
    out = ctypes.c_void_p()
    _check(_call(pointer, slot, (ctypes.c_void_p, ctypes.addressof(out))), what)
    if not out.value:
        raise OSError(f"{what} returned nothing")
    return out.value


def _get_int(pointer: int, slot: int) -> int:
    out = ctypes.c_int32()
    _check(_call(pointer, slot, (ctypes.c_void_p, ctypes.addressof(out))), f"get slot {slot}")
    return out.value


def _get_string(pointer: int, slot: int) -> str:
    out = ctypes.c_void_p()
    _check(_call(pointer, slot, (ctypes.c_void_p, ctypes.addressof(out))), f"get slot {slot}")
    return _take_string(out)


def _take_string(out: ctypes.c_void_p) -> str:
    if not out.value:
        return ""
    try:
        return ctypes.wstring_at(out.value)
    finally:
        free = ctypes.windll.ole32.CoTaskMemFree
        free.argtypes = [ctypes.c_void_p]
        free.restype = None
        free(out)


def _put_int(pointer: int, slot: int, value: int) -> None:
    _check(_call(pointer, slot, (ctypes.c_int32, value)), f"put slot {slot}")


class _ComObject:
    """A COM object implemented in Python: IUnknown plus the given methods.

    WebView2 calls it only while the player holds a reference to it, so the
    count is kept for the caller's sake and never frees anything.
    """

    def __init__(self, iid: str, methods: list[tuple[object, Callable[..., int | None]]]) -> None:
        self._iids = {bytes(_guid(iid)), bytes(_guid(_IID_IUNKNOWN))}
        self._count = 1
        query_type = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        count_type = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)
        self._thunks = [query_type(self._query_interface), count_type(self._add), count_type(self._remove)]
        self._thunks += [prototype(self._guarded(method)) for prototype, method in methods]
        self._vtable = (ctypes.c_void_p * len(self._thunks))(
            *(ctypes.cast(thunk, ctypes.c_void_p).value for thunk in self._thunks)
        )
        self._instance = ctypes.c_void_p(ctypes.addressof(self._vtable))
        self.pointer = ctypes.addressof(self._instance)

    def _query_interface(self, _this: int, iid: int, out: int) -> int:
        if not out:
            return _E_POINTER
        target = ctypes.c_void_p.from_address(out)
        if ctypes.string_at(iid, 16) in self._iids:
            self._count += 1
            target.value = self.pointer
            return _S_OK
        target.value = None
        return _E_NOINTERFACE

    def _add(self, _this: int) -> int:
        self._count += 1
        return self._count

    def _remove(self, _this: int) -> int:
        self._count = max(0, self._count - 1)
        return self._count

    @staticmethod
    def _guarded(method: Callable[..., int | None]) -> Callable[..., int]:
        def run(_this: int, *args: object) -> int:
            try:
                return int(method(*args) or _S_OK)
            except Exception:
                logger.exception("WebView2 callback failed")
                return _S_OK

        return run


def _completed_handler(iid: str, method: Callable[[int, int | None], None]) -> _ComObject:
    prototype = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p)
    return _ComObject(iid, [(prototype, method)])


def _event_handler(iid: str, method: Callable[[int, int], None]) -> _ComObject:
    prototype = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    return _ComObject(iid, [(prototype, method)])


def _environment_options() -> _ComObject:
    """ICoreWebView2EnvironmentOptions with only the autoplay argument set."""
    prototype = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p)

    def give_string(text: str) -> Callable[[int], int]:
        def getter(out: int) -> int:
            data = ctypes.create_unicode_buffer(text)
            size = ctypes.sizeof(data)
            allocate = ctypes.windll.ole32.CoTaskMemAlloc
            allocate.argtypes = [ctypes.c_size_t]
            allocate.restype = ctypes.c_void_p
            block = allocate(size)
            ctypes.memmove(block, data, size)
            ctypes.c_void_p.from_address(out).value = block
            return _S_OK

        return getter

    def give_false(out: int) -> int:
        ctypes.c_int32.from_address(out).value = 0
        return _S_OK

    def ignore(_value: int) -> int:
        return _S_OK

    return _ComObject(
        _IID_OPTIONS,
        [
            (prototype, give_string(_BROWSER_ARGUMENTS)),
            (prototype, ignore),
            (prototype, give_string("")),
            (prototype, ignore),
            (prototype, give_string(_MIN_RUNTIME)),
            (prototype, ignore),
            (prototype, give_false),
            (prototype, ignore),
        ],
    )


def loader_path() -> Path:
    """Where WebView2Loader.dll sits, both from source and in the built app."""
    return Path(__file__).resolve().parent / "webview2" / LOADER_NAME


def _version_tuple(text: str) -> tuple[int, ...]:
    parts = []
    for part in text.split(" ")[0].split("."):
        if not part.isdigit():
            break
        parts.append(int(part))
    return tuple(parts)


def _runtime_status() -> tuple[str | None, str]:
    """``(version, "")`` when the player can run here, else ``(None, problem)``.

    The problem is ``"missing"`` or ``"outdated"`` when that is what Windows
    says about the WebView2 runtime, and ``""`` for every other reason: the
    user is only told to install something when that is what is wrong.
    """
    if sys.platform != "win32":
        return None, ""
    path = loader_path()
    if not path.is_file():
        logger.info("WebView2 loader is not present; using the built-in player")
        return None, ""
    try:
        out = ctypes.c_void_p()
        query = ctypes.WinDLL(str(path)).GetAvailableCoreWebView2BrowserVersionString
        query.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p]
        query.restype = ctypes.c_uint32
        result = query(None, ctypes.addressof(out))
        if result != _S_OK:
            logger.info("No WebView2 runtime on this PC (0x%08X); using the built-in player", result)
            return None, "missing" if result == _NOT_INSTALLED else ""
        version = _take_string(out)
    except (AttributeError, OSError):
        logger.warning("WebView2 runtime check failed; using the built-in player", exc_info=True)
        return None, ""
    if _version_tuple(version) < _version_tuple(_MIN_RUNTIME):
        logger.info("WebView2 runtime %s is too old; using the built-in player", version)
        return None, "outdated" if version else "missing"
    return version, ""


def runtime_version() -> str | None:
    """The installed WebView2 runtime's version, or None when it cannot be used."""
    return _runtime_status()[0]


def runtime_problem() -> str:
    """``"missing"`` or ``"outdated"`` when the WebView2 runtime is, else ``""``."""
    return _runtime_status()[1]


class WebView2Player(QObject):
    """One WebView2 control showing Viola's player page over the window.

    ``is_allowed_url`` decides which addresses the page itself may go to (only
    Viola's own player page). ``open_external`` gets links the user clicks in
    the video, such as the YouTube logo.
    """

    ready = Signal()
    message = Signal(str)
    failed = Signal(str)
    fullscreen_changed = Signal(bool)
    escape_pressed = Signal()
    palette_requested = Signal()

    def __init__(
        self,
        parent_hwnd: int,
        user_data_dir: Path,
        *,
        is_allowed_url: Callable[[str], bool],
        is_local_certificate_url: Callable[[str], bool],
        open_external: Callable[[str], None],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._hwnd = parent_hwnd
        self._user_data_dir = user_data_dir
        self._is_allowed_url = is_allowed_url
        self._is_local_certificate_url = is_local_certificate_url
        self._open_external = open_external
        self._environment: int | None = None
        self._controller: int | None = None
        self._webview: int | None = None
        self._loader: ctypes.WinDLL | None = None
        self._handlers: list[_ComObject] = []
        self._pending_url: str | None = None
        self._pending_messages: list[str] = []
        self._rect: QRect | None = None
        self._on_screen = False
        self._closed = False
        self._timeout = QTimer(self)
        self._timeout.setSingleShot(True)
        self._timeout.setInterval(_CREATE_TIMEOUT_MS)
        self._timeout.timeout.connect(lambda: self._fail("start_timeout"))

    # ---- lifecycle ----

    def start(self) -> None:
        """Begin creating the control; ``failed`` fires if it cannot start."""
        try:
            self._user_data_dir.mkdir(parents=True, exist_ok=True)
            self._loader = ctypes.WinDLL(str(loader_path()))
            create = self._loader.CreateCoreWebView2EnvironmentWithOptions
            create.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_void_p]
            create.restype = ctypes.c_uint32
            options = self._keep(_environment_options())
            handler = self._keep(_completed_handler(_IID_ENVIRONMENT_COMPLETED, self._on_environment))
            self._timeout.start()
            _check(
                create(None, str(self._user_data_dir), options.pointer, handler.pointer),
                "CreateCoreWebView2EnvironmentWithOptions",
            )
        except (AttributeError, OSError) as exc:
            logger.warning("WebView2 player could not start: %s", exc)
            self._fail("start_failed")

    def close(self) -> None:
        """Stop playback and let the WebView2 processes exit."""
        if self._closed:
            return
        self._closed = True
        self._timeout.stop()
        controller, webview, environment = self._controller, self._webview, self._environment
        self._controller = self._webview = self._environment = None
        try:
            if controller:
                _call(controller, _CTRL_CLOSE)
            _release(webview)
            _release(controller)
            _release(environment)
        except OSError:
            logger.warning("WebView2 player did not close cleanly", exc_info=True)

    @property
    def is_ready(self) -> bool:
        return self._webview is not None

    def browser_process_id(self) -> int | None:
        return _get_int(self._webview, _WV_GET_BROWSER_PID) if self._webview else None

    # ---- used by the window ----

    def navigate(self, url: str) -> None:
        self._pending_messages.clear()
        if not self._webview:
            self._pending_url = url
            return
        _check(_call(self._webview, _WV_NAVIGATE, (ctypes.c_wchar_p, url)), "Navigate")

    def post_json(self, message: str) -> None:
        """Deliver a JSON object to the page as a ``chrome.webview`` message."""
        if not self._webview:
            self._pending_messages.append(message)
            return
        _check(_call(self._webview, _WV_POST_JSON, (ctypes.c_wchar_p, message)), "PostWebMessageAsJson")

    def set_rect(self, rect: QRect, on_screen: bool) -> None:
        """Place the control at ``rect`` (physical pixels in the parent window).

        Off screen it keeps its size and keeps playing, just left of the window.
        """
        self._rect = QRect(rect)
        self._on_screen = on_screen
        self._apply_rect()

    def set_parent_window(self, hwnd: int) -> None:
        self._hwnd = hwnd
        if self._controller:
            _check(_call(self._controller, _CTRL_PUT_PARENT, (ctypes.c_void_p, hwnd)), "put_ParentWindow")

    def parent_moved(self) -> None:
        if self._controller:
            _call(self._controller, _CTRL_NOTIFY_MOVED)

    # ---- internals ----

    def _keep(self, handler: _ComObject) -> _ComObject:
        self._handlers.append(handler)
        return handler

    def _fail(self, reason: str) -> None:
        if self._closed:
            return
        logger.warning("WebView2 player unavailable: %s", reason)
        self.close()
        # Not from inside a WebView2 callback: the listener tears things down.
        QTimer.singleShot(0, lambda: self.failed.emit(reason))

    def _on_environment(self, result: int, environment: int | None) -> None:
        if self._closed:
            return
        if result & 0x80000000 or not environment:
            logger.warning("WebView2 environment failed: 0x%08X", result)
            self._fail("environment_failed")
            return
        _add_ref(environment)
        self._environment = environment
        handler = self._keep(_completed_handler(_IID_CONTROLLER_COMPLETED, self._on_controller))
        started = _call(
            environment,
            _ENV_CREATE_CONTROLLER,
            (ctypes.c_void_p, self._hwnd),
            (ctypes.c_void_p, handler.pointer),
        )
        if started & 0x80000000:
            logger.warning("WebView2 controller request failed: 0x%08X", started)
            self._fail("controller_failed")

    def _on_controller(self, result: int, controller: int | None) -> None:
        if result & 0x80000000 or not controller:
            logger.warning("WebView2 controller failed: 0x%08X", result)
            self._fail("controller_failed")
            return
        if self._closed:
            _call(controller, _CTRL_CLOSE)
            return
        _add_ref(controller)
        self._controller = controller
        try:
            self._webview = _get_pointer(controller, _CTRL_GET_WEBVIEW, "get_CoreWebView2")
            self._configure()
            self._timeout.stop()
            self._apply_rect()
            if self._pending_url:
                url, self._pending_url = self._pending_url, None
                messages, self._pending_messages = self._pending_messages, []
                self.navigate(url)
                self._pending_messages = messages
            logger.info("WebView2 player ready (browser process %s)", self.browser_process_id())
            self.ready.emit()
        except OSError as exc:
            logger.warning("WebView2 player setup failed: %s", exc)
            self._fail("setup_failed")

    def _configure(self) -> None:
        webview, controller = self._webview, self._controller
        settings = _get_pointer(webview, _WV_GET_SETTINGS, "get_Settings")
        try:
            for slot in (
                _SETTINGS_PUT_STATUS_BAR,
                _SETTINGS_PUT_DEV_TOOLS,
                _SETTINGS_PUT_CONTEXT_MENUS,
                _SETTINGS_PUT_HOST_OBJECTS,
                _SETTINGS_PUT_ZOOM_CONTROL,
            ):
                _put_int(settings, slot, 0)
        finally:
            _release(settings)

        controller2 = _query(controller, _IID_CONTROLLER_2)
        if controller2:
            _call(controller2, _CTRL2_PUT_BACKGROUND, (_COLOR, _COLOR(255, 0, 0, 0)))
            _release(controller2)
        controller4 = _query(controller, _IID_CONTROLLER_4)
        if controller4:
            _put_int(controller4, _CTRL4_PUT_EXTERNAL_DROP, 0)  # files are for the page, not the video
            _release(controller4)

        self._listen(webview, _WV_ADD_MESSAGE_RECEIVED, _IID_MESSAGE_HANDLER, self._on_message)
        self._listen(webview, _WV_ADD_NAVIGATION_STARTING, _IID_NAVIGATION_HANDLER, self._on_navigation)
        self._listen(webview, _WV_ADD_NEW_WINDOW, _IID_NEW_WINDOW_HANDLER, self._on_new_window)
        self._listen(webview, _WV_ADD_PERMISSION_REQUESTED, _IID_PERMISSION_HANDLER, self._on_permission)
        self._listen(webview, _WV_ADD_PROCESS_FAILED, _IID_PROCESS_FAILED_HANDLER, self._on_process_failed)
        self._listen(webview, _WV_ADD_FULLSCREEN_CHANGED, _IID_FULLSCREEN_HANDLER, self._on_fullscreen)
        self._listen(controller, _CTRL_ADD_ACCELERATOR, _IID_ACCELERATOR_HANDLER, self._on_accelerator)
        webview14 = _query(webview, _IID_WEBVIEW_14)
        if webview14:
            self._listen(webview14, _WV14_ADD_CERTIFICATE_ERROR, _IID_CERTIFICATE_HANDLER, self._on_certificate)
            _release(webview14)

    def _listen(self, source: int, slot: int, iid: str, method: Callable[[int, int], None]) -> None:
        handler = self._keep(_event_handler(iid, method))
        token = ctypes.c_int64()
        _check(
            _call(
                source,
                slot,
                (ctypes.c_void_p, handler.pointer),
                (ctypes.c_void_p, ctypes.addressof(token)),
            ),
            f"add event {iid}",
        )

    def _apply_rect(self) -> None:
        if not self._controller or self._rect is None:
            return
        rect = self._rect
        width, height = max(1, rect.width()), max(1, rect.height())
        left, top = (rect.x(), rect.y()) if self._on_screen else (-width - 64, 0)
        _check(
            _call(self._controller, _CTRL_PUT_BOUNDS, (_RECT, _RECT(left, top, left + width, top + height))),
            "put_Bounds",
        )

    def _on_message(self, _sender: int, args: int) -> None:
        # Slot 3 is the sending page's address: only the player page is heard,
        # never a frame or a page the video managed to open.
        if not self._is_allowed_url(_get_string(args, 3)):
            logger.warning("WebView2 player: message from an unexpected page ignored")
            return
        text = _get_string(args, 4)
        try:
            is_object = isinstance(json.loads(text), dict)
        except ValueError:
            is_object = False
        if not is_object:
            return
        if self._pending_messages:
            messages, self._pending_messages = self._pending_messages, []
            for pending in messages:
                self.post_json(pending)
        self.message.emit(text)

    def _on_navigation(self, _sender: int, args: int) -> None:
        url = _get_string(args, 3)
        if url != "about:blank" and not self._is_allowed_url(url):
            logger.warning("WebView2 player: navigation away from the player page refused")
            _put_int(args, 8, 1)

    def _on_new_window(self, _sender: int, args: int) -> None:
        url = _get_string(args, 3)
        _put_int(args, 6, 1)  # handled: never a bare WebView2 pop-up
        if _get_int(args, 8):  # the user clicked it
            QTimer.singleShot(0, lambda: self._open_external(url))

    def _on_permission(self, _sender: int, args: int) -> None:
        _put_int(args, 7, _PERMISSION_DENY)

    def _on_certificate(self, _sender: int, args: int) -> None:
        allowed = self._is_local_certificate_url(_get_string(args, 4))
        _put_int(args, 7, _CERTIFICATE_ALWAYS_ALLOW if allowed else _CERTIFICATE_CANCEL)

    def _on_process_failed(self, _sender: int, args: int) -> None:
        reason = _FATAL_PROCESS_KINDS.get(_get_int(args, 3))
        if reason:
            self._fail(reason)

    def _on_fullscreen(self, _sender: int, _args: int) -> None:
        if self._webview:
            active = bool(_get_int(self._webview, _WV_GET_FULLSCREEN))
            QTimer.singleShot(0, lambda: self.fullscreen_changed.emit(active))

    def _on_accelerator(self, _sender: int, args: int) -> None:
        """Keys pressed while the video has focus never reach React."""
        if _get_int(args, 3) not in (0, 2):  # key down only
            return
        key = _get_int(args, 4)
        if key == _VK_ESCAPE:
            QTimer.singleShot(0, self.escape_pressed.emit)
        elif key == _VK_K and ctypes.windll.user32.GetKeyState(_VK_CONTROL) & 0x8000:
            _put_int(args, 8, 1)
            QTimer.singleShot(0, self.palette_requested.emit)
