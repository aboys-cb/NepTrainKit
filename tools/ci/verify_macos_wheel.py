#!/usr/bin/env python
"""Reject macOS wheels that retain local package-manager or unexpected OpenMP paths."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import zipfile
from pathlib import Path

from normalize_macos_openmp import verify_tree

FORBIDDEN_PREFIXES = ("/opt/homebrew/", "/usr/local/opt/", "/opt/local/")


def _linked_libraries(binary: Path) -> list[str]:
    result = subprocess.run(
        ["otool", "-L", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    return [
        line.strip().split(" ", 1)[0]
        for line in result.stdout.splitlines()[1:]
        if line.strip()
    ]


def verify_wheel(wheel: Path, *, expect_openmp: bool = False) -> None:
    with tempfile.TemporaryDirectory(prefix="neptrainkit-wheel-check-") as tmp_dir:
        root = Path(tmp_dir)
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(root)

        extensions = sorted((root / "NepTrainKit" / "_native").glob("*.so"))
        if not extensions:
            raise RuntimeError(f"{wheel.name} contains no macOS native extensions")

        if expect_openmp:
            verify_tree(root)
        else:
            bundled_omp = sorted(root.rglob("libomp*.dylib"))
            if bundled_omp:
                names = ", ".join(str(p.relative_to(root)) for p in bundled_omp)
                raise RuntimeError(
                    f"{wheel.name} unexpectedly bundles OpenMP runtime(s): {names}"
                )

        failures: list[str] = []
        for extension in extensions:
            for dependency_path in _linked_libraries(extension):
                if dependency_path.startswith(FORBIDDEN_PREFIXES):
                    failures.append(f"{extension.name}: {dependency_path}")
                elif not expect_openmp and "libomp" in Path(dependency_path).name:
                    failures.append(f"{extension.name}: unexpected OpenMP link {dependency_path}")

        if failures:
            joined = "\n".join(failures)
            raise RuntimeError(
                f"{wheel.name} retains non-portable or unexpected library paths:\n{joined}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wheels", nargs="+", type=Path)
    parser.add_argument(
        "--expect-openmp",
        action="store_true",
        help="require a single normalized @rpath/libomp.dylib runtime instead of std::thread-only builds",
    )
    args = parser.parse_args()
    for wheel in args.wheels:
        verify_wheel(wheel, expect_openmp=args.expect_openmp)
        print(f"PASS: {wheel}")


if __name__ == "__main__":
    main()
