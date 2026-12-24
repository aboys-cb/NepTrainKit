import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from NepTrainKit.core.io import load_result_data
from NepTrainKit.core.io import registry as result_registry
from NepTrainKit.core.io.lammps_dump import LammpsDumpError

ROOT = Path(__file__).resolve().parents[1]


def test_result_loader_propagates_failure_after_matching(
    monkeypatch, tmp_path: Path
):
    class FailingLoader:
        name = "failing"

        def matches(self, _path):
            return True

        def load(self, _path):
            raise RuntimeError("unsupported model format")

    monkeypatch.setattr(result_registry, "_RESULT_LOADERS", [FailingLoader()])

    with pytest.raises(RuntimeError, match="unsupported model format"):
        load_result_data(tmp_path / "train.xyz")


def test_other_loader_has_diagnostic_name():
    assert result_registry.OtherLoader.name == "other"


def test_xyz_potential_picker_runs_only_for_standard_nep_data(monkeypatch, tmp_path):
    path = tmp_path / "train.xyz"
    path.write_text("1\nProperties=species:S:1:pos:R:3\nSi 0 0 0\n")
    potential = tmp_path / "chosen.txt"
    choose = Mock(return_value={"nep_txt_path": potential})
    load = Mock()
    monkeypatch.setattr(result_registry.NepTrainResultData, "from_path", load)
    assert load_result_data(path, nep_model_options=choose) is load.return_value
    choose.assert_called_once_with(path)
    load.assert_called_once_with(str(path), model_type=0, nep_txt_path=potential)

    from NepTrainKit.core.io.tace import TaceResultData

    path.write_text("1\nTACE_energy=1\nSi 0 0 0\n")
    choose.reset_mock()
    monkeypatch.setattr(TaceResultData, "from_path", load)
    load_result_data(path, nep_model_options=choose)
    choose.assert_not_called()


def test_associated_model_keeps_official_outputs_without_weights(tmp_path):
    from NepTrainKit.core.io.nep import associated_nep_model

    path = tmp_path / "train.xyz"
    assert associated_nep_model(path) is None
    for name in ("energy", "force", "virial", "stress"):
        (tmp_path / f"{name}_train.out").touch()
    assert associated_nep_model(path) == tmp_path / "nep.txt"


def _write_unmapped_dump(path: Path) -> Path:
    path.write_text(
        "ITEM: TIMESTEP\n"
        "0\n"
        "ITEM: NUMBER OF ATOMS\n"
        "1\n"
        "ITEM: BOX BOUNDS pp pp pp\n"
        "0 5\n"
        "0 5\n"
        "0 5\n"
        "ITEM: ATOMS id type x y z\n"
        "1 1 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    return path


def test_dump_import_prompt_handler_registration_round_trip():
    previous = result_registry.get_dump_import_prompt_handler()
    sentinel = lambda suggestion, overrides=None: None
    try:
        result_registry.set_dump_import_prompt_handler(None)
        assert result_registry.get_dump_import_prompt_handler() is None

        result_registry.set_dump_import_prompt_handler(sentinel)
        assert result_registry.get_dump_import_prompt_handler() is sentinel
    finally:
        result_registry.set_dump_import_prompt_handler(previous)


def test_other_loader_invokes_registered_prompt_handler(monkeypatch, tmp_path):
    dump_path = _write_unmapped_dump(tmp_path / "typed.dump")
    seen = []
    answer = SimpleNamespace(
        element_map={1: "Fe"},
        overrides=None,
        unwrap=False,
        keep_extra=True,
        strict=False,
        remember=False,
    )

    def fake_handler(suggestion, overrides=None):
        seen.append((suggestion.missing, overrides))
        return answer

    previous = result_registry.get_dump_import_prompt_handler()
    monkeypatch.setattr(
        "NepTrainKit.core.io.lammps_dump.remembered_dump_settings",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        result_registry.NepTrainResultData,
        "from_path",
        staticmethod(lambda _path: SimpleNamespace()),
    )
    try:
        result_registry.set_dump_import_prompt_handler(fake_handler)
        instance = result_registry.OtherLoader().load(dump_path)
    finally:
        result_registry.set_dump_import_prompt_handler(previous)

    assert seen == [((1,), None)]
    assert instance._import_options["element_map"] == {1: "Fe"}


def test_other_loader_headless_raises_lammps_dump_error_without_ui_import(
    monkeypatch, tmp_path
):
    dump_path = _write_unmapped_dump(tmp_path / "headless.dump")
    previous = result_registry.get_dump_import_prompt_handler()
    monkeypatch.setattr(
        "NepTrainKit.core.io.lammps_dump.remembered_dump_settings",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        result_registry.NepTrainResultData,
        "from_path",
        staticmethod(lambda _path: SimpleNamespace()),
    )
    try:
        result_registry.set_dump_import_prompt_handler(None)
        with pytest.raises(LammpsDumpError, match="element_map"):
            result_registry.OtherLoader().load(dump_path)
    finally:
        result_registry.set_dump_import_prompt_handler(previous)


def test_headless_dump_load_in_isolated_subprocess_does_not_import_ui(tmp_path):
    dump_path = _write_unmapped_dump(tmp_path / "isolated.dump")
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT / "src"),
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "LOCALAPPDATA": str(tmp_path / "localappdata"),
            "NEPTRAINKIT_LIBRARY": str(tmp_path / "library"),
            "NEPTRAINKIT_RUNTIME_ROOT": str(tmp_path / "runtime"),
        }
    )
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "from NepTrainKit.core.io import registry\n"
        "from NepTrainKit.core.io.lammps_dump import LammpsDumpError\n"
        "assert registry.get_dump_import_prompt_handler() is None\n"
        "registry.NepTrainResultData.from_path = staticmethod(lambda _p: SimpleNamespace())\n"
        "try:\n"
        "    registry.OtherLoader().load(Path(sys.argv[1]))\n"
        "except LammpsDumpError as exc:\n"
        "    err = str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected LammpsDumpError in headless mode')\n"
        "loaded = {\n"
        "    'error': err,\n"
        "    'ui_loaded': any(m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.') for m in sys.modules),\n"
        "    'qtgui_loaded': 'PySide6.QtGui' in sys.modules,\n"
        "    'qtwidgets_loaded': 'PySide6.QtWidgets' in sys.modules,\n"
        "    'src_rc_loaded': 'NepTrainKit.src_rc' in sys.modules,\n"
        "}\n"
        "print(json.dumps(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(dump_path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert "element_map" in payload["error"]
    assert payload["ui_loaded"] is False
    assert payload["qtgui_loaded"] is False
    assert payload["qtwidgets_loaded"] is False
    assert payload["src_rc_loaded"] is False
