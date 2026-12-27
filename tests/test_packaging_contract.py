import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_packaging_tests_declare_the_build_tools_they_import():
    from packaging.requirements import Requirement

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    test_requirements = {
        Requirement(value).name: Requirement(value)
        for value in data["project"]["optional-dependencies"]["test"]
    }
    build_requirements = {
        Requirement(value).name: Requirement(value)
        for value in data["build-system"]["requires"]
    }
    # Isolated PEP 517 build dependencies are not installed in the pytest env.
    for name in ("setuptools", "pybind11"):
        assert name in test_requirements
        assert test_requirements[name].specifier == build_requirements[name].specifier


def test_pyproject_declares_nep_adapters_runtime_dependency():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = data["project"]["dependencies"]

    assert data["project"]["requires-python"] == ">=3.10,<3.14"
    assert "Programming Language :: Python :: 3.13" in data["project"]["classifiers"]
    assert "nep-adapters>=1.0.3" in dependencies
    assert not any(
        requirement.startswith("nep-adapters") and "<" in requirement
        for requirement in dependencies
    )
    assert "packaging>=24.0" in dependencies


def test_wheel_metadata_declares_license_and_third_party_notices():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert data["project"]["license"] == "GPL-3.0-or-later"
    assert data["project"]["license-files"] == [
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
    ]
    assert "setuptools>=77.0.0" in data["build-system"]["requires"]
    assert (ROOT / "LICENSE").is_file()
    assert (ROOT / "THIRD_PARTY_NOTICES.md").is_file()


def test_development_requirements_match_nep_adapters_contract():
    requirements = {
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert "nep-adapters>=1.0.3" in requirements
    assert not any(
        requirement.startswith("nep-adapters") and "<" in requirement
        for requirement in requirements
    )
    assert "packaging>=24.0" in requirements


def test_nuitka_build_keeps_nep_adapters_outside_the_executable():
    workflow = (
        ROOT / ".github" / "workflows" / "Build-with-Nuitka.yml"
    ).read_text(encoding="utf-8")

    assert "include-package: NepTrainKit,nep_adapters" not in workflow
    assert "runtime/nep-adapters/versions" in workflow
    assert "--neptrainkit-runtime-health-check" in workflow


def test_nuitka_build_compiles_and_verifies_native_helpers():
    workflow = (
        ROOT / ".github" / "workflows" / "Build-with-Nuitka.yml"
    ).read_text(encoding="utf-8")

    assert "python setup.py build_ext --inplace" in workflow
    assert "setuptools-scm pybind11 -U" in workflow
    assert "PYTHONPATH: ${{ github.workspace }}/src" in workflow
    assert "Building NepTrainKit native helpers failed" in workflow
    for module in ("_io", "_dump", "_audit", "_phase", "_magnetism", "_sampling"):
        assert f"NepTrainKit._native.{module}" in workflow
    assert "--neptrainkit-native-health-check" in workflow


def test_nuitka_build_generates_qt_resources_and_copies_chinese_translation_catalog():
    workflow = (
        ROOT / ".github" / "workflows" / "Build-with-Nuitka.yml"
    ).read_text(encoding="utf-8")
    assert workflow.index("pyside6-rcc src/NepTrainKit/src.qrc -o src/NepTrainKit/src_rc.py") < workflow.index(
        "name: Build with Nuitka"
    )
    assert "QFile.exists(':/images/src/images/logo.png')" in workflow
    assert workflow.index("python tools/update_translations.py --no-lupdate") < workflow.index("name: Build with Nuitka")

    assert "src/NepTrainKit/translations" in workflow
    assert '$dist/translations/neptrainkit_zh_CN.qm' in workflow
    assert "Chinese translation catalog is missing" in workflow


def test_built_in_workflow_templates_are_packaged_for_wheels_and_nuitka():
    workflow = (
        ROOT / ".github" / "workflows" / "Build-with-Nuitka.yml"
    ).read_text(encoding="utf-8")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = data["tool"]["setuptools"]["package-data"]

    assert package_data["NepTrainKit.workflow_templates"] == ["*.json"]
    assert "src/NepTrainKit/workflow_templates" in workflow
    assert 'Get-ChildItem -LiteralPath $templateSource -Filter "*.json" -File' in workflow
    assert 'Get-ChildItem -LiteralPath $templateDestination -Filter "*.json" -File' in workflow
    assert "Compare-Object" in workflow
    assert "-ReferenceObject $sourceTemplates" in workflow
    assert "-DifferenceObject $packagedTemplates" in workflow
    assert "Built-in workflow templates differ" in workflow
    assert not re.findall(
        r"workflow_templates[/\\][^\"'\s]+\.json",
        workflow,
    )


def test_nuitka_build_validates_flat_standalone_layout():
    workflow = (
        ROOT / ".github" / "workflows" / "Build-with-Nuitka.yml"
    ).read_text(encoding="utf-8")

    assert (
        'Test-Path -LiteralPath "$dist/NepTrainKit.exe" -PathType Leaf'
        in workflow
    )
    assert 'Remove-Item -Path "$dist/NepTrainKit"' not in workflow


def test_nuitka_preserves_compiler_cache_when_gui_verification_fails():
    workflow = (ROOT / ".github/workflows/Build-with-Nuitka.yml").read_text()

    assert "actions/cache/restore@" in workflow
    assert "actions/cache/save@" in workflow
    save = workflow.index("name: Save compiler cache before package verification")
    verify = workflow.index("name: Verify packaged GUI startup")
    assert workflow.index("name: Build with Nuitka") < save < verify
    assert "!cancelled() && steps.nuitka.outcome == 'success'" in workflow[save:verify]
    assert "key: ${{ steps.nuitka-cache.outputs.cache-primary-key }}" in workflow[save:verify]
    assert "${{ github.run_id }}-${{ github.run_attempt }}" in workflow[:save]


def test_nuitka_release_dispatches_tag_build_into_default_branch_cache_scope():
    workflow = (ROOT / ".github/workflows/Build-with-Nuitka.yml").read_text()
    dispatch, build = workflow.split("\n  build:\n", 1)

    assert "release:\n    types: [published]" in dispatch
    assert "if: github.event_name == 'release'" in dispatch
    assert "actions: write" in dispatch
    assert 'DEFAULT_BRANCH: ${{ github.event.repository.default_branch }}' in dispatch
    assert 'RELEASE_TAG: ${{ github.event.release.tag_name }}' in dispatch
    assert '--ref "$DEFAULT_BRANCH"' in dispatch
    assert '-f "ref_name=refs/tags/$RELEASE_TAG"' in dispatch
    assert '-f "release_tag=$RELEASE_TAG"' in dispatch
    assert '-F publish_release=true' in dispatch
    assert "if: github.event_name == 'workflow_dispatch'" in build
    assert "git merge-base --is-ancestor $tagCommit $headCommit" in build


def test_nuitka_ships_and_exercises_software_opengl_fallback():
    workflow = (ROOT / ".github/workflows/Build-with-Nuitka.yml").read_text()
    assert 'python tools/ci/find_qt_software_opengl.py' in workflow
    assert '"QT_SOFTWARE_OPENGL_DLL=$qtOpenGl" >> $env:GITHUB_ENV' in workflow
    assert 'Copy-Item -LiteralPath $env:QT_SOFTWARE_OPENGL_DLL -Destination "$dist/opengl32sw.dll"' in workflow
    assert "ctypes.WinDLL(sys.argv[1])" in workflow
    assert "QT_OPENGL: software" in workflow
    assert "name: Upload startup diagnostics" in workflow


def test_windows_standalone_name_matches_verified_x86_64_architecture():
    workflow = (
        ROOT / ".github" / "workflows" / "Build-with-Nuitka.yml"
    ).read_text(encoding="utf-8")

    assert "struct.calcsize('P') * 8 == 64" in workflow
    assert "NepTrainKit.windows-x86_64.zip" in workflow
    assert "NepTrainKit.win32.zip" not in workflow


def test_release_workflows_target_x86_64_windows_runtime():
    publish_workflow = (
        ROOT / ".github" / "workflows" / "python-publish.yml"
    ).read_text(encoding="utf-8")
    nuitka_workflow = (
        ROOT / ".github" / "workflows" / "Build-with-Nuitka.yml"
    ).read_text(encoding="utf-8")

    assert "- [windows-2022, win_amd64" in publish_workflow
    assert "win32" not in publish_workflow
    assert "ref: ${{ inputs.ref_name }}" in nuitka_workflow
    assert '--constraint ">=1.0.3"' in nuitka_workflow


def test_nuitka_branch_build_always_uploads_archive_and_release_is_optional():
    workflow = (
        ROOT / ".github" / "workflows" / "Build-with-Nuitka.yml"
    ).read_text(encoding="utf-8")

    assert "Branch, tag, or commit to build" in workflow
    assert "type: boolean" in workflow
    assert "default: false" in workflow
    assert "name: Upload packaged archive" in workflow
    assert "path: ${{ github.workspace }}/NepTrainKit.windows-x86_64.zip" in workflow
    assert "if: ${{ inputs.publish_release }}" in workflow
    assert 'SOURCE_REF: ${{ inputs.ref_name }}' in workflow
    assert 'refs/tags/$releaseTag' in workflow


def test_nuitka_runtime_resources_are_resolved_from_binary_directory():
    package_init = (
        ROOT / "src" / "NepTrainKit" / "__init__.py"
    ).read_text(encoding="utf-8")
    i18n_source = (
        ROOT / "src" / "NepTrainKit" / "i18n.py"
    ).read_text(encoding="utf-8")

    assert "_nuitka_binary_dir = Path(str(__nuitka_binary_dir)).resolve()" in package_init
    assert "module_path = _nuitka_binary_dir" in package_init
    assert 'module_path / "translations"' in i18n_source


def test_macos_wheels_use_std_thread_and_portability_gate():
    setup_source = (ROOT / "setup.py").read_text(encoding="utf-8")
    workflow = (
        ROOT / ".github" / "workflows" / "python-publish.yml"
    ).read_text(encoding="utf-8")

    assert 'default_omp_mode = "0" if sys.platform == "darwin" else "auto"' in setup_source
    assert "brew install libomp" not in workflow
    assert "NEPKIT_OPENMP=0" in workflow
    assert 'echo "NEPKIT_OPENMP=1"' not in workflow
    assert "fail-fast: false" in workflow
    assert "python: [" not in workflow
    assert '- [macos-15, macosx_arm64, ""]' in workflow
    assert "- [macos-latest, macosx_arm64" not in workflow
    assert "CIBW_REPAIR_WHEEL_COMMAND_MACOS" in workflow
    assert "delocate-wheel --require-archs" in workflow
    assert "verify_macos_wheel.py wheelhouse/*.whl" in workflow


def test_verify_macos_wheel_rejects_homebrew_and_unexpected_openmp(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import zipfile

    ci_dir = ROOT / "tools" / "ci"
    monkeypatch.syspath_prepend(str(ci_dir))
    spec = importlib.util.spec_from_file_location("verify_macos_wheel", ci_dir / "verify_macos_wheel.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify_macos_wheel"] = module
    spec.loader.exec_module(module)

    clean_whl = tmp_path / "clean.whl"
    with zipfile.ZipFile(clean_whl, "w") as archive:
        archive.writestr("NepTrainKit/_native/_audit.cpython-310-darwin.so", b"stub")

    monkeypatch.setattr(
        module,
        "_linked_libraries",
        lambda _path: ["/usr/lib/libc++.1.dylib", "/usr/lib/libSystem.B.dylib"],
    )
    module.verify_wheel(clean_whl)

    monkeypatch.setattr(
        module,
        "_linked_libraries",
        lambda _path: ["/opt/homebrew/opt/libomp/lib/libomp.dylib", "/usr/lib/libSystem.B.dylib"],
    )
    try:
        module.verify_wheel(clean_whl)
    except RuntimeError as exc:
        assert "libomp.dylib" in str(exc)
    else:
        raise AssertionError("expected RuntimeError for Homebrew path")

    monkeypatch.setattr(
        module,
        "_linked_libraries",
        lambda _path: ["@rpath/libomp.dylib", "/usr/lib/libSystem.B.dylib"],
    )
    try:
        module.verify_wheel(clean_whl)
    except RuntimeError as exc:
        assert "unexpected OpenMP link" in str(exc)
    else:
        raise AssertionError("expected RuntimeError for unexpected OpenMP link")

    omp_whl = tmp_path / "bundled_omp.whl"
    with zipfile.ZipFile(omp_whl, "w") as archive:
        archive.writestr("NepTrainKit/_native/_audit.cpython-310-darwin.so", b"stub")
        archive.writestr("NepTrainKit/.dylibs/libomp.dylib", b"stub")
    monkeypatch.setattr(
        module,
        "_linked_libraries",
        lambda _path: ["/usr/lib/libSystem.B.dylib"],
    )
    try:
        module.verify_wheel(omp_whl)
    except RuntimeError as exc:
        assert "unexpectedly bundles OpenMP" in str(exc)
    else:
        raise AssertionError("expected RuntimeError for bundled libomp.dylib")


def test_release_assets_are_uploaded_without_updating_release_metadata():
    publish_workflow = (
        ROOT / ".github" / "workflows" / "python-publish.yml"
    ).read_text(encoding="utf-8")
    nuitka_workflow = (
        ROOT / ".github" / "workflows" / "Build-with-Nuitka.yml"
    ).read_text(encoding="utf-8")

    assert "softprops/action-gh-release" not in publish_workflow
    assert 'gh release upload "$RELEASE_TAG" dist/*' in publish_workflow
    assert '--repo "$GITHUB_REPOSITORY" --clobber' in publish_workflow
    assert "softprops/action-gh-release" not in nuitka_workflow
    assert 'RELEASE_TAG: ${{ inputs.release_tag || inputs.ref_name }}' in nuitka_workflow
    assert 'gh release upload "$env:RELEASE_TAG"' in nuitka_workflow
    assert '--repo "$env:GITHUB_REPOSITORY" --clobber' in nuitka_workflow


def test_test_and_wheel_matrices_cover_documented_python_versions():
    test_workflow = (
        ROOT / ".github" / "workflows" / "pytest.yml"
    ).read_text(encoding="utf-8")
    publish_workflow = (
        ROOT / ".github" / "workflows" / "python-publish.yml"
    ).read_text(encoding="utf-8")
    quickstart = (ROOT / "docs" / "source" / "quickstart.md").read_text(
        encoding="utf-8"
    )

    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f'python: "{version}"' in test_workflow
    assert "Python 版本用 3.10 到 3.13" in quickstart
    for tag in ("cp310", "cp311", "cp312", "cp313"):
        assert tag in publish_workflow


def test_test_ci_installs_qt_runtime_and_uses_repository_import_path():
    workflow = (
        ROOT / ".github" / "workflows" / "pytest.yml"
    ).read_text(encoding="utf-8")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert "sudo apt-get install -y libegl1" in workflow
    assert "python -m pytest tests/" in workflow
    assert any(
        requirement.startswith("scikit-learn")
        for requirement in project["project"]["optional-dependencies"]["test"]
    )
    assert all(
        not requirement.startswith("scikit-learn")
        for requirement in project["project"]["dependencies"]
    )


def test_runtime_delivery_ci_covers_pip_real_pypi_dialog_and_nuitka():
    workflow = (
        ROOT / ".github" / "workflows" / "pytest.yml"
    ).read_text(encoding="utf-8")
    probe = (
        ROOT / "tools" / "ci" / "runtime_package_requests_ui_e2e.py"
    ).read_text(encoding="utf-8")

    assert "runtime_package_e2e.py" in workflow
    assert "runtime_package_requests_ui_e2e.py" in workflow
    assert "requests-runtime-update-dialog.png" in workflow
    assert "python -m nuitka" in workflow
    assert "Get-ChildItem dist/*.whl" in workflow
    assert "json.dumps(result, ensure_ascii=True" in probe


def test_legacy_nep_data_catalog_is_removed():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = data["tool"]["setuptools"]["package-data"]

    assert "NepTrainKit.core.dataset" not in package_data
    assert not (
        ROOT
        / "src"
        / "NepTrainKit"
        / "core"
        / "dataset"
        / "catalogs"
        / "nep_data.v1.json"
    ).exists()
