"""Console entry point that dispatches CLI subcommands before importing Qt.

``NepTrainKit.main`` imports PySide6 at module scope, so CLI subcommands,
top-level help/version queries, and unknown command typos must be handled
before that import happens. Bare invocation (``nepkit`` / ``NepTrainKit``),
opening an existing path (``nepkit /path/to/dataset``), and Qt GUI flags
continue launching the desktop application.
"""

from __future__ import annotations

import sys
from pathlib import Path

__all__ = ["main", "CLI_SUBCOMMANDS"]

#: First arguments handled by :mod:`NepTrainKit.cli` instead of the GUI.
CLI_SUBCOMMANDS = frozenset({"workflow", "audit", "cards", "mcp"})

_TOP_LEVEL_CLI_FLAGS = frozenset({"-h", "--help", "-V", "--version"})
_QT_GUI_FLAGS = frozenset(
    {
        "-display",
        "-geometry",
        "-name",
        "-ncols",
        "-platform",
        "--platform",
        "-platformpluginpath",
        "-platformtheme",
        "-qmljsdebugger",
        "-qwindowgeometry",
        "-qwindowicon",
        "-qwindowtitle",
        "-reverse",
        "-session",
        "-style",
        "--style",
        "-stylesheet",
        "--stylesheet",
        "-title",
        "-visual",
        "-widgetcount",
    }
)
_QT_GUI_PREFIXES = (
    "-platform=",
    "--platform=",
    "-style=",
    "--style=",
    "-stylesheet=",
    "--stylesheet=",
    "-qmljsdebugger=",
)


def _should_launch_gui(argv: list[str]) -> bool:
    """Return True when ``argv`` targets the desktop GUI instead of the CLI."""
    if not argv:
        return True
    first = argv[0]
    if first in CLI_SUBCOMMANDS or first in _TOP_LEVEL_CLI_FLAGS:
        return False
    if first in _QT_GUI_FLAGS or first.startswith(_QT_GUI_PREFIXES):
        return True
    if len(argv) == 1 and not first.startswith("-"):
        try:
            return Path(first).expanduser().exists()
        except OSError:
            return False
    return False


def main() -> None:
    """Run a CLI subcommand, or launch the GUI when invoked without one."""
    argv = sys.argv[1:]
    if not _should_launch_gui(argv):
        from NepTrainKit.cli import run_cli

        raise SystemExit(run_cli(argv))

    from NepTrainKit.main import main as run_gui

    run_gui()


if __name__ == "__main__":
    main()
