#!/usr/bin/env python
"""Tests for OpenGL capability probing, startup preference, settings normalization, and PyOpenGL removal."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib

import NepTrainKit.ui.canvas.gl_probe as gl_probe
import NepTrainKit.ui.pages.settings as settings_module
from NepTrainKit.config import Config
from NepTrainKit.core.types import CanvasMode
from NepTrainKit.ui.pages.settings import SettingsWidget

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _solid_image(r: int, g: int, b: int, a: int = 255, size: int = 16) -> QImage:
    image = QImage(size, size, QImage.Format.Format_RGBA8888)
    image.fill(QColor(r, g, b, a))
    return image


class _FakeSurfaceFormat:
    def __init__(self, major: int = 2, minor: int = 1) -> None:
        self._major = major
        self._minor = minor

    def majorVersion(self) -> int:
        return self._major

    def minorVersion(self) -> int:
        return self._minor


class _FakeGLFunctions:
    def __init__(self, version: object, renderer: object) -> None:
        self._version = version
        self._renderer = renderer
        self.initialized = False
        self.cleared = False
        self.finished = False

    def initializeOpenGLFunctions(self) -> None:
        self.initialized = True

    def glGetString(self, name: int) -> object:
        if name == gl_probe._GL_VERSION:
            return self._version
        if name == gl_probe._GL_RENDERER:
            return self._renderer
        return ""

    def glViewport(self, *_args) -> None:
        return None

    def glClearColor(self, *_args) -> None:
        return None

    def glClear(self, _mask: int) -> None:
        self.cleared = True

    def glFinish(self) -> None:
        self.finished = True


class _FakeContext:
    def __init__(
        self,
        *,
        create_ok: bool = True,
        valid: bool = True,
        make_current_ok: bool = True,
        functions: object | None = None,
        fmt: _FakeSurfaceFormat | None = None,
    ) -> None:
        self._create_ok = create_ok
        self._valid = valid
        self._make_current_ok = make_current_ok
        self._functions = functions
        self._format = fmt or _FakeSurfaceFormat()
        self.done_current_called = False

    @staticmethod
    def currentContext():
        return None

    def setFormat(self, _fmt) -> None:
        return None

    def format(self):
        return self._format

    def create(self) -> bool:
        return self._create_ok

    def isValid(self) -> bool:
        return self._valid

    def makeCurrent(self, _surface) -> bool:
        return self._make_current_ok

    def doneCurrent(self) -> None:
        self.done_current_called = True

    def functions(self):
        return self._functions


class _FakeOffscreenSurface:
    def __init__(self, *, valid: bool = True) -> None:
        self._valid = valid
        self.destroyed = False

    def setFormat(self, _fmt) -> None:
        return None

    def create(self) -> None:
        return None

    def isValid(self) -> bool:
        return self._valid

    def destroy(self) -> None:
        self.destroyed = True


class _FakeFBO:
    def __init__(
        self,
        *,
        valid: bool = True,
        bind_ok: bool = True,
        image: QImage | None = None,
    ) -> None:
        self._valid = valid
        self._bind_ok = bind_ok
        self._image = _solid_image(64, 128, 191, 255) if image is None else image
        self.released = False

    def isValid(self) -> bool:
        return self._valid

    def bind(self) -> bool:
        return self._bind_ok

    def toImage(self) -> QImage:
        return self._image

    def release(self) -> None:
        self.released = True


@pytest.fixture(autouse=True)
def _reset_gl_probe_cache():
    gl_probe.clear_gl_probe_cache()
    yield
    gl_probe.clear_gl_probe_cache()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2.1 Metal - 90.5", (2, 1)),
        ("4.6.0 NVIDIA 550.54", (4, 6)),
        ("OpenGL ES 3.0 Mesa 23.2", (3, 0)),
        ("1.1.0", (1, 1)),
        (b"3.3 (Core Profile) Mesa 24.0", (3, 3)),
        ("", None),
        (None, None),
        ("not-a-version", None),
    ],
)
def test_parse_gl_version(raw, expected):
    assert gl_probe.parse_gl_version(raw) == expected


@pytest.mark.parametrize(
    ("renderer", "expected"),
    [
        ("llvmpipe (LLVM 15.0.7, 256 bits)", True),
        ("softpipe", True),
        ("GDI Generic", True),
        ("Google SwiftShader", True),
        ("SwiftShader Device (Subzero)", True),
        ("Apple M5", False),
        ("NVIDIA GeForce RTX 4070/PCIe/SSE2", False),
        ("", False),
        (None, False),
    ],
)
def test_is_software_renderer(renderer, expected):
    assert gl_probe.is_software_renderer(renderer) is expected


@pytest.mark.parametrize("platform", ["offscreen", "minimal"])
def test_probe_opengl_handles_headless_qpa_without_crashing(monkeypatch, platform):
    monkeypatch.setenv("QT_QPA_PLATFORM", platform)
    with patch.object(gl_probe, "QOpenGLContext", side_effect=AssertionError("must not construct context")):
        result = gl_probe.probe_opengl(force_refresh=True)

    assert isinstance(result, gl_probe.GLProbeResult)
    assert result.available is False
    assert result.fbo_ok is False
    assert result.is_software is False
    assert platform in result.reason.lower()


def test_probe_opengl_classifies_hardware_renderer_with_valid_fbo(monkeypatch):
    _ensure_app()
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    funcs = _FakeGLFunctions("4.6.0 NVIDIA 550.54", "NVIDIA GeForce RTX 4070")
    fake_ctx = _FakeContext(functions=funcs)
    fake_surface = _FakeOffscreenSurface()
    fake_fbo = _FakeFBO()

    with (
        patch.object(gl_probe, "QOpenGLContext", return_value=fake_ctx) as ctx_cls,
        patch.object(gl_probe, "QOffscreenSurface", return_value=fake_surface),
        patch.object(gl_probe, "QOpenGLFramebufferObject", return_value=fake_fbo),
    ):
        ctx_cls.currentContext = staticmethod(lambda: None)
        result = gl_probe.probe_opengl(force_refresh=True)

    assert result.available is True
    assert result.version == "4.6.0 NVIDIA 550.54"
    assert result.version_tuple == (4, 6)
    assert result.renderer == "NVIDIA GeForce RTX 4070"
    assert result.is_software is False
    assert result.fbo_ok is True
    assert fake_ctx.done_current_called is True
    assert fake_surface.destroyed is True
    assert fake_fbo.released is True
    assert funcs.initialized and funcs.cleared and funcs.finished


@pytest.mark.parametrize(
    "renderer",
    [
        "llvmpipe (LLVM 15.0.7, 256 bits)",
        "softpipe",
        "Google SwiftShader",
    ],
)
def test_probe_opengl_classifies_software_renderer_when_version_and_fbo_pass(monkeypatch, renderer):
    _ensure_app()
    monkeypatch.setenv("QT_QPA_PLATFORM", "xcb")
    funcs = _FakeGLFunctions("3.3 (Core Profile) Mesa 23.2.1", renderer)
    fake_ctx = _FakeContext(functions=funcs)
    fake_surface = _FakeOffscreenSurface()
    fake_fbo = _FakeFBO()

    with (
        patch.object(gl_probe, "QOpenGLContext", return_value=fake_ctx) as ctx_cls,
        patch.object(gl_probe, "QOffscreenSurface", return_value=fake_surface),
        patch.object(gl_probe, "QOpenGLFramebufferObject", return_value=fake_fbo),
    ):
        ctx_cls.currentContext = staticmethod(lambda: None)
        result = gl_probe.probe_opengl(force_refresh=True)

    assert result.available is True
    assert result.is_software is True
    assert result.fbo_ok is True
    assert result.renderer == renderer


@pytest.mark.parametrize(
    ("version", "renderer", "expected_software"),
    [
        ("1.1.0", "GDI Generic", True),
        ("2.0 Mesa 22.0", "Intel HD Graphics", False),
    ],
)
def test_probe_opengl_rejects_version_below_2_1(monkeypatch, version, renderer, expected_software):
    _ensure_app()
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    funcs = _FakeGLFunctions(version, renderer)
    fake_ctx = _FakeContext(functions=funcs)
    fake_surface = _FakeOffscreenSurface()

    with (
        patch.object(gl_probe, "QOpenGLContext", return_value=fake_ctx) as ctx_cls,
        patch.object(gl_probe, "QOffscreenSurface", return_value=fake_surface),
        patch.object(gl_probe, "QOpenGLFramebufferObject", side_effect=AssertionError("should skip FBO")),
    ):
        ctx_cls.currentContext = staticmethod(lambda: None)
        result = gl_probe.probe_opengl(force_refresh=True)

    assert result.available is False
    assert result.is_software is expected_software
    assert result.fbo_ok is False
    assert "2.1" in result.reason


@pytest.mark.parametrize(
    ("fbo_kwargs", "reason_fragment"),
    [
        ({"valid": False}, "valid"),
        ({"bind_ok": False}, "bind"),
        ({"image": QImage()}, "empty"),
        ({"image": _solid_image(0, 0, 0, 255)}, "mismatch"),
    ],
)
def test_probe_opengl_reports_fbo_failures(monkeypatch, fbo_kwargs, reason_fragment):
    _ensure_app()
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    funcs = _FakeGLFunctions("3.3 Core", "Apple M5")
    fake_ctx = _FakeContext(functions=funcs)
    fake_surface = _FakeOffscreenSurface()
    fake_fbo = _FakeFBO(**fbo_kwargs)

    with (
        patch.object(gl_probe, "QOpenGLContext", return_value=fake_ctx) as ctx_cls,
        patch.object(gl_probe, "QOffscreenSurface", return_value=fake_surface),
        patch.object(gl_probe, "QOpenGLFramebufferObject", return_value=fake_fbo),
    ):
        ctx_cls.currentContext = staticmethod(lambda: None)
        result = gl_probe.probe_opengl(force_refresh=True)

    assert result.available is False
    assert result.fbo_ok is False
    assert result.version == "3.3 Core"
    assert result.renderer == "Apple M5"
    assert reason_fragment in result.reason.lower()


def test_probe_opengl_caches_result_until_force_refresh(monkeypatch):
    _ensure_app()
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    first = gl_probe.GLProbeResult(True, "4.1", "GPU-A", False, True, "ok")
    second = gl_probe.GLProbeResult(True, "4.5", "GPU-B", False, True, "ok")

    with patch.object(
        gl_probe, "_run_opengl_probe", side_effect=[(first, True), (second, True)]
    ) as runner:
        res1 = gl_probe.probe_opengl()
        res2 = gl_probe.probe_opengl()
        res3 = gl_probe.probe_opengl(force_refresh=True)

    assert res1 == first
    assert res2 == first
    assert res3 == second
    assert runner.call_count == 2


def test_probe_opengl_without_qgui_application_returns_safely_and_does_not_cache(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    with patch.object(gl_probe.QGuiApplication, "instance", return_value=None):
        result = gl_probe.probe_opengl()

    assert result.available is False
    assert "QGuiApplication" in result.reason
    assert gl_probe._CACHED_PROBE_RESULT is None


def test_apply_startup_opengl_preference_is_noop_in_offscreen(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.delenv("QT_OPENGL", raising=False)
    fake_cfg = SimpleNamespace(get=lambda *_args: "True")

    with patch.object(gl_probe.QCoreApplication, "setAttribute") as set_attr:
        enabled = gl_probe.apply_startup_opengl_preference(config=fake_cfg)

    assert enabled is False
    assert "QT_OPENGL" not in gl_probe.os.environ
    set_attr.assert_not_called()


def test_apply_startup_opengl_preference_reads_config_and_sets_qt_attributes(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    monkeypatch.delenv("QT_OPENGL", raising=False)
    monkeypatch.delenv("NEPTRAINKIT_OPENGL_SOFTWARE", raising=False)
    fake_cfg = SimpleNamespace(
        get=lambda section, option: (
            "True" if (section, option) == ("widget", "opengl_software") else None
        )
    )

    with (
        patch.object(gl_probe.QCoreApplication, "instance", return_value=None),
        patch.object(gl_probe.QCoreApplication, "setAttribute") as set_attr,
    ):
        enabled = gl_probe.apply_startup_opengl_preference(config=fake_cfg)

    assert enabled is True
    assert gl_probe.os.environ.get("QT_OPENGL") == "software"
    called_attrs = [call.args for call in set_attr.call_args_list]
    assert (Qt.ApplicationAttribute.AA_UseSoftwareOpenGL, True) in called_attrs
    assert (Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True) in called_attrs


def test_apply_startup_opengl_preference_respects_explicit_qt_opengl_env(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    monkeypatch.setenv("QT_OPENGL", "desktop")
    fake_cfg = SimpleNamespace(get=lambda *_args: "True")

    with (
        patch.object(gl_probe.QCoreApplication, "instance", return_value=None),
        patch.object(gl_probe.QCoreApplication, "setAttribute") as set_attr,
    ):
        enabled = gl_probe.apply_startup_opengl_preference(config=fake_cfg)

    assert enabled is False
    assert gl_probe.os.environ.get("QT_OPENGL") == "desktop"
    called_attrs = [call.args for call in set_attr.call_args_list]
    assert (Qt.ApplicationAttribute.AA_UseSoftwareOpenGL, True) not in called_attrs
    assert (Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True) in called_attrs


def test_main_create_app_applies_startup_opengl_preference_before_qapplication():
    import NepTrainKit.main as main_module

    events: list[str] = []
    fake_app = MagicMock()

    def _record_pref(*_args, **_kwargs):
        events.append("apply_startup_opengl_preference")
        return False

    def _record_qapp(*_args, **_kwargs):
        events.append("QApplication")
        return fake_app

    with (
        patch.object(main_module, "apply_startup_opengl_preference", side_effect=_record_pref),
        patch.object(main_module, "setTheme"),
        patch.object(main_module, "setThemeColor"),
        patch.object(main_module, "configure_app"),
        patch.object(main_module, "QApplication", side_effect=_record_qapp) as qapp_cls,
    ):
        qapp_cls.instance = staticmethod(lambda: None)
        app = main_module.create_app([])

    assert app is fake_app
    assert events == ["apply_startup_opengl_preference", "QApplication"]


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("CanvasMode.PYQTGRAPH", CanvasMode.VISPY.value),
        ("CanvasMode.VISPY", CanvasMode.VISPY.value),
        ("CanvasMode.AUTO", CanvasMode.VISPY.value),
        ("  VISPY ", CanvasMode.VISPY.value),
        ("Auto", CanvasMode.VISPY.value),
        ("", CanvasMode.VISPY.value),
        ("corrupt-value", CanvasMode.VISPY.value),
        ("opengl", CanvasMode.VISPY.value),
    ],
)
def test_settings_widget_normalizes_dirty_canvas_type_without_value_error(raw_value, expected):
    _ensure_app()
    previous = Config.get("widget", "canvas_type", CanvasMode.VISPY.value)
    try:
        Config.set("widget", "canvas_type", raw_value)
        fake_health = SimpleNamespace(
            native=(),
            native_available_count=0,
            native_complete=True,
            adapters_version="1.0.3",
            cpu=SimpleNamespace(available=True),
            cuda=SimpleNamespace(available=False),
        )
        with patch.object(settings_module, "inspect_runtime_health", return_value=fake_health):
            widget = SettingsWidget(None)
        try:
            assert not hasattr(widget, "canvas_card")
            assert not hasattr(widget, "pg_size_card")
            assert Config.get("widget", "canvas_type") == expected
        finally:
            widget.close()
            widget.deleteLater()
    finally:
        Config.set("widget", "canvas_type", previous)


def test_src_has_zero_pyqtgraph_opengl_or_pyopengl_imports_and_pyproject_drops_pyopengl():
    forbidden_prefixes = (
        "pyqtgraph",
        "OpenGL",
        "PyOpenGL",
        "NepTrainKit.ui.canvas.pyqtgraph",
    )
    violations: list[str] = []

    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        rel = py_file.relative_to(ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    targets.append(node.module)
                    for alias in node.names:
                        if alias.name != "*":
                            targets.append(f"{node.module}.{alias.name}")
            for target in targets:
                if any(target == prefix or target.startswith(prefix + ".") for prefix in forbidden_prefixes):
                    violations.append(f"{rel}:{node.lineno}: forbidden import '{target}'")

    assert not violations, "Forbidden PyQtGraph / OpenGL imports found:\n" + "\n".join(violations)
    assert not (SRC_ROOT / "NepTrainKit" / "ui" / "canvas" / "pyqtgraph").exists()

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    assert not any(dep.lower().startswith("pyopengl") for dep in deps)
    assert not any(dep.lower().startswith("pyqtgraph") for dep in deps)


def test_get_cached_opengl_probe_delegates_and_caches_once_per_session(monkeypatch):
    _ensure_app()
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    first = gl_probe.GLProbeResult(True, "4.6", "GPU-A", False, True, "ok")
    second = gl_probe.GLProbeResult(True, "3.3", "llvmpipe", True, True, "ok")

    with patch.object(
        gl_probe, "_run_opengl_probe", side_effect=[(first, True), (second, True)]
    ) as runner:
        res1 = gl_probe.get_cached_opengl_probe()
        res2 = gl_probe.get_cached_opengl_probe()
        res3 = gl_probe.get_cached_opengl_probe(force_refresh=True)

    assert res1 == first
    assert res2 == first
    assert res3 == second
    assert runner.call_count == 2

    # Patching probe_opengl directly must not be bypassed by get_cached_opengl_probe.
    mocked = gl_probe.GLProbeResult(False, "1.1", "GDI Generic", True, False, "too old")
    with patch.object(gl_probe, "probe_opengl", return_value=mocked) as mocked_probe:
        assert gl_probe.get_cached_opengl_probe() == mocked
    mocked_probe.assert_called_once_with(force_refresh=False)


def test_probe_opengl_sets_is_headless_flag_for_headless_platforms(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    headless = gl_probe.probe_opengl(force_refresh=True)
    assert headless.is_headless is True
    assert headless.available is False

    _ensure_app()
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    funcs = _FakeGLFunctions("4.6.0 NVIDIA", "RTX 4070")
    fake_ctx = _FakeContext(functions=funcs)
    fake_surface = _FakeOffscreenSurface()
    fake_fbo = _FakeFBO()
    with (
        patch.object(gl_probe, "QOpenGLContext", return_value=fake_ctx) as ctx_cls,
        patch.object(gl_probe, "QOffscreenSurface", return_value=fake_surface),
        patch.object(gl_probe, "QOpenGLFramebufferObject", return_value=fake_fbo),
    ):
        ctx_cls.currentContext = staticmethod(lambda: None)
        desktop = gl_probe.probe_opengl(force_refresh=True)
    assert desktop.is_headless is False
    assert desktop.available is True


def test_settings_widget_displays_opengl_probe_diagnostics_and_refreshes():
    _ensure_app()
    fake_health = SimpleNamespace(
        native=(),
        native_available_count=0,
        native_complete=True,
        adapters_version="1.0.3",
        cpu=SimpleNamespace(available=True),
        cuda=SimpleNamespace(available=False),
    )
    hw_probe = gl_probe.GLProbeResult(
        available=True,
        version="4.6.0 NVIDIA 550.54",
        renderer="NVIDIA GeForce RTX 4070",
        is_software=False,
        fbo_ok=True,
        reason="Hardware OpenGL renderer available.",
    )
    sw_probe = gl_probe.GLProbeResult(
        available=True,
        version="3.3 Mesa 23.2",
        renderer="llvmpipe",
        is_software=True,
        fbo_ok=True,
        reason="Software OpenGL renderer active.",
    )
    broken_probe = gl_probe.GLProbeResult(
        available=False,
        version="1.1.0",
        renderer="GDI Generic",
        is_software=True,
        fbo_ok=False,
        reason="OpenGL version 1.1 is below required 2.1.",
    )

    with (
        patch.object(settings_module, "inspect_runtime_health", return_value=fake_health),
        patch.object(gl_probe, "probe_opengl", return_value=hw_probe),
    ):
        widget = SettingsWidget(None)
    try:
        card_text = widget.opengl_software_card.contentLabel.text()
        assert "NVIDIA GeForce RTX 4070" in card_text
        assert "4.6.0 NVIDIA 550.54" in card_text
        assert "hardware" in card_text.lower()
        assert "OpenGL:" in widget.runtime_health_card.contentLabel.text()

        with (
            patch.object(settings_module, "inspect_runtime_health", return_value=fake_health),
            patch.object(gl_probe, "probe_opengl", return_value=sw_probe) as refreshed_probe,
            patch.object(settings_module.MessageManager, "send_info_message"),
        ):
            widget.refresh_runtime_health()
        refreshed_probe.assert_called_once_with(force_refresh=True)
        sw_text = widget.opengl_software_card.contentLabel.text()
        assert "llvmpipe" in sw_text
        assert "software fallback" in sw_text.lower()

        with patch.object(gl_probe, "probe_opengl", return_value=broken_probe):
            widget._refresh_opengl_status_content(force_refresh=True)
        broken_text = widget.opengl_software_card.contentLabel.text()
        assert "OpenGL unavailable" in broken_text
        assert "GDI Generic" in broken_text
        assert "2.1" in broken_text
    finally:
        widget.close()
        widget.deleteLater()
