#!/usr/bin/env python
"""OpenGL capability probe and startup software-rendering bootstrap."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from PySide6.QtCore import QCoreApplication, QSize, Qt
from PySide6.QtGui import (
    QGuiApplication,
    QOffscreenSurface,
    QOpenGLContext,
    QSurfaceFormat,
)
from PySide6.QtOpenGL import QOpenGLFramebufferObject

MIN_OPENGL_VERSION: tuple[int, int] = (2, 1)

_HEADLESS_QPA_PLATFORMS = frozenset({"offscreen", "minimal"})
_SOFTWARE_RENDERER_MARKERS = (
    "llvmpipe",
    "softpipe",
    "gdi generic",
    "swiftshader",
    "swrast",
    "microsoft basic render",
)

_GL_RENDERER = 0x1F01
_GL_VERSION = 0x1F02
_GL_COLOR_BUFFER_BIT = 0x00004000

_FBO_PROBE_SIZE = 16
_FBO_CLEAR_COLOR = (0.25, 0.5, 0.75, 1.0)
_FBO_EXPECTED_RGB = (64, 128, 191)
_FBO_COLOR_TOLERANCE = 16

_VERSION_RE = re.compile(r"(\d+)\.(\d+)")


@dataclass(frozen=True)
class GLProbeResult:
    """Structured result of an offscreen OpenGL capability probe."""

    available: bool
    version: str = ""
    renderer: str = ""
    is_software: bool = False
    fbo_ok: bool = False
    reason: str = ""
    is_headless: bool = False

    @property
    def version_tuple(self) -> tuple[int, int] | None:
        """Return parsed ``(major, minor)`` version tuple when parseable."""
        return parse_gl_version(self.version)


_CACHED_PROBE_RESULT: GLProbeResult | None = None
_CACHED_PROBE_PLATFORM: str | None = None


def _decode_gl_string(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, memoryview):
        return value.tobytes().decode("utf-8", errors="replace").strip()
    return str(value).strip()


def parse_gl_version(version_text: object) -> tuple[int, int] | None:
    """Extract ``(major, minor)`` from a ``GL_VERSION`` string."""
    text = _decode_gl_string(version_text)
    if not text:
        return None
    match = _VERSION_RE.search(text)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def is_software_renderer(renderer: object) -> bool:
    """Return ``True`` when ``GL_RENDERER`` indicates a software rasterizer."""
    text = _decode_gl_string(renderer).lower()
    if not text:
        return False
    return any(marker in text for marker in _SOFTWARE_RENDERER_MARKERS)


def _parse_bool(value: object, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _current_qpa_platform() -> str:
    env_platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if env_platform:
        return env_platform
    app = QCoreApplication.instance()
    if app is not None and hasattr(app, "platformName"):
        try:
            return str(app.platformName()).strip().lower()
        except Exception:
            return ""
    return ""


def _probe_fbo_readback(functions: object) -> tuple[bool, str]:
    """Create a small offscreen FBO, clear with a sentinel color, and verify readback."""
    try:
        fbo = QOpenGLFramebufferObject(QSize(_FBO_PROBE_SIZE, _FBO_PROBE_SIZE))
        if not fbo.isValid():
            return False, "Failed to create a valid QOpenGLFramebufferObject."
        if not fbo.bind():
            return False, "Failed to bind QOpenGLFramebufferObject."
        try:
            functions.glViewport(0, 0, _FBO_PROBE_SIZE, _FBO_PROBE_SIZE)
            functions.glClearColor(*_FBO_CLEAR_COLOR)
            functions.glClear(_GL_COLOR_BUFFER_BIT)
            if hasattr(functions, "glFinish"):
                functions.glFinish()
            image = fbo.toImage()
        finally:
            try:
                fbo.release()
            except Exception:
                pass
    except Exception as exc:
        return False, f"FBO draw/readback failed: {type(exc).__name__}: {exc}"

    if image is None or image.isNull() or image.width() <= 0 or image.height() <= 0:
        return False, "FBO readback returned an empty image."

    pixel = image.pixelColor(image.width() // 2, image.height() // 2)
    observed = (pixel.red(), pixel.green(), pixel.blue())
    if (
        any(abs(obs - exp) > _FBO_COLOR_TOLERANCE for obs, exp in zip(observed, _FBO_EXPECTED_RGB))
        or pixel.alpha() < 240
    ):
        return (
            False,
            f"FBO readback pixel mismatch: expected ~{_FBO_EXPECTED_RGB}, "
            f"got ({pixel.red()}, {pixel.green()}, {pixel.blue()}, {pixel.alpha()}).",
        )
    return True, ""


def _run_opengl_probe(*, platform_name: str) -> tuple[GLProbeResult, bool]:
    if platform_name in _HEADLESS_QPA_PLATFORMS:
        return (
            GLProbeResult(
                available=False,
                version="",
                renderer="",
                is_software=False,
                fbo_ok=False,
                reason=f"Headless Qt platform '{platform_name}' does not provide OpenGL.",
                is_headless=True,
            ),
            True,
        )

    if QGuiApplication.instance() is None:
        return (
            GLProbeResult(
                available=False,
                version="",
                renderer="",
                is_software=False,
                fbo_ok=False,
                reason="QGuiApplication is not initialized.",
            ),
            False,
        )

    context = QOpenGLContext()
    context.setFormat(QSurfaceFormat.defaultFormat())
    if not context.create() or not context.isValid():
        return (
            GLProbeResult(
                available=False,
                version="",
                renderer="",
                is_software=False,
                fbo_ok=False,
                reason="Failed to create QOpenGLContext.",
            ),
            True,
        )

    surface = QOffscreenSurface()
    surface.setFormat(context.format())
    surface.create()
    if not surface.isValid():
        try:
            surface.destroy()
        except Exception:
            pass
        return (
            GLProbeResult(
                available=False,
                version="",
                renderer="",
                is_software=False,
                fbo_ok=False,
                reason="Failed to create QOffscreenSurface.",
            ),
            True,
        )

    previous_context = QOpenGLContext.currentContext()
    previous_surface = previous_context.surface() if previous_context is not None else None
    made_current = False
    try:
        made_current = bool(context.makeCurrent(surface))
        if not made_current:
            return (
                GLProbeResult(
                    available=False,
                    version="",
                    renderer="",
                    is_software=False,
                    fbo_ok=False,
                    reason="Failed to make QOpenGLContext current on QOffscreenSurface.",
                ),
                True,
            )

        functions = context.functions()
        if functions is None:
            return (
                GLProbeResult(
                    available=False,
                    version="",
                    renderer="",
                    is_software=False,
                    fbo_ok=False,
                    reason="QOpenGLContext returned no QOpenGLFunctions.",
                ),
                True,
            )
        if hasattr(functions, "initializeOpenGLFunctions"):
            functions.initializeOpenGLFunctions()

        version = _decode_gl_string(functions.glGetString(_GL_VERSION))
        if not version:
            fmt = context.format()
            if fmt.majorVersion() > 0:
                version = f"{fmt.majorVersion()}.{fmt.minorVersion()}"
        renderer = _decode_gl_string(functions.glGetString(_GL_RENDERER))
        software = is_software_renderer(renderer)

        parsed_version = parse_gl_version(version)
        if parsed_version is None:
            return (
                GLProbeResult(
                    available=False,
                    version=version,
                    renderer=renderer,
                    is_software=software,
                    fbo_ok=False,
                    reason=f"Unrecognized OpenGL version string '{version}'.",
                ),
                True,
            )

        if parsed_version < MIN_OPENGL_VERSION:
            return (
                GLProbeResult(
                    available=False,
                    version=version,
                    renderer=renderer,
                    is_software=software,
                    fbo_ok=False,
                    reason=(
                        f"OpenGL version {parsed_version[0]}.{parsed_version[1]} is below "
                        f"required {MIN_OPENGL_VERSION[0]}.{MIN_OPENGL_VERSION[1]}."
                    ),
                ),
                True,
            )

        fbo_ok, fbo_reason = _probe_fbo_readback(functions)
        if not fbo_ok:
            return (
                GLProbeResult(
                    available=False,
                    version=version,
                    renderer=renderer,
                    is_software=software,
                    fbo_ok=False,
                    reason=fbo_reason,
                ),
                True,
            )

        reason = "Software OpenGL renderer active." if software else "Hardware OpenGL renderer available."
        return (
            GLProbeResult(
                available=True,
                version=version,
                renderer=renderer,
                is_software=software,
                fbo_ok=True,
                reason=reason,
            ),
            True,
        )
    finally:
        if made_current:
            try:
                context.doneCurrent()
            except Exception:
                pass
            if previous_context is not None and previous_surface is not None:
                try:
                    previous_context.makeCurrent(previous_surface)
                except Exception:
                    pass
        try:
            surface.destroy()
        except Exception:
            pass


def clear_gl_probe_cache() -> None:
    """Clear the cached :func:`probe_opengl` result."""
    global _CACHED_PROBE_RESULT, _CACHED_PROBE_PLATFORM
    _CACHED_PROBE_RESULT = None
    _CACHED_PROBE_PLATFORM = None


def probe_opengl(*, force_refresh: bool = False) -> GLProbeResult:
    """Probe OpenGL context availability, version (>= 2.1), renderer, and FBO readback.

    Parameters
    ----------
    force_refresh : bool, default=False
        Bypass the cached result and run a fresh probe.

    Returns
    -------
    GLProbeResult
        Structured probe outcome. Never raises on missing or broken OpenGL.

    """
    global _CACHED_PROBE_RESULT, _CACHED_PROBE_PLATFORM
    platform_name = _current_qpa_platform()
    if (
        not force_refresh
        and _CACHED_PROBE_RESULT is not None
        and (_CACHED_PROBE_PLATFORM is None or _CACHED_PROBE_PLATFORM == platform_name)
    ):
        return _CACHED_PROBE_RESULT

    try:
        result, cacheable = _run_opengl_probe(platform_name=platform_name)
    except Exception as exc:
        result = GLProbeResult(
            available=False,
            version="",
            renderer="",
            is_software=False,
            fbo_ok=False,
            reason=f"OpenGL probe failed: {type(exc).__name__}: {exc}",
        )
        cacheable = platform_name in _HEADLESS_QPA_PLATFORMS or QGuiApplication.instance() is not None

    if cacheable:
        _CACHED_PROBE_RESULT = result
        _CACHED_PROBE_PLATFORM = platform_name
    return result


def get_cached_opengl_probe(*, force_refresh: bool = False) -> GLProbeResult:
    """Return the session-cached OpenGL capability probe result.

    Delegates to :func:`probe_opengl` so the offscreen FBO readback runs at
    most once per process while preserving test patches on :func:`probe_opengl`.
    """
    return probe_opengl(force_refresh=force_refresh)


def _resolve_software_opengl_preference(*, config: object | None = None) -> bool:
    qt_opengl = os.environ.get("QT_OPENGL", "").strip().lower()
    if qt_opengl:
        return qt_opengl == "software"

    env_override = os.environ.get("NEPTRAINKIT_OPENGL_SOFTWARE", "").strip()
    if env_override:
        return _parse_bool(env_override, default=False)

    cfg = config
    if cfg is None:
        try:
            from NepTrainKit.config import Config as _Config

            cfg = _Config
        except Exception:
            return False

    try:
        raw = cfg.get("widget", "opengl_software")
    except Exception:
        return False
    return _parse_bool(raw, default=False)


def apply_startup_opengl_preference(
    *,
    share_contexts: bool = True,
    config: object | None = None,
) -> bool:
    """Configure Qt OpenGL startup preferences before constructing ``QApplication``.

    Reads explicit ``QT_OPENGL`` / ``NEPTRAINKIT_OPENGL_SOFTWARE`` environment
    variables and the persisted ``widget/opengl_software`` setting. In headless
    ``offscreen`` or ``minimal`` Qt environments this function exits safely
    without modifying Qt application attributes so headless tests are unaffected.

    Returns
    -------
    bool
        ``True`` if software OpenGL mode is requested/enabled, ``False`` otherwise.

    """
    if _current_qpa_platform() in _HEADLESS_QPA_PLATFORMS:
        return False

    use_software = _resolve_software_opengl_preference(config=config)
    if use_software and not os.environ.get("QT_OPENGL", "").strip():
        os.environ["QT_OPENGL"] = "software"

    if QCoreApplication.instance() is None:
        if use_software:
            QCoreApplication.setAttribute(
                Qt.ApplicationAttribute.AA_UseSoftwareOpenGL,
                True,
            )
        if share_contexts:
            QCoreApplication.setAttribute(
                Qt.ApplicationAttribute.AA_ShareOpenGLContexts,
                True,
            )

    return use_software


__all__ = [
    "GLProbeResult",
    "MIN_OPENGL_VERSION",
    "apply_startup_opengl_preference",
    "clear_gl_probe_cache",
    "get_cached_opengl_probe",
    "is_software_renderer",
    "parse_gl_version",
    "probe_opengl",
]
