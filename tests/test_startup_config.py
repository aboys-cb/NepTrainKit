from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_test_session_isolates_persistent_config_and_runtime():
    from NepTrainKit.config import Config
    from NepTrainKit.paths import get_user_config_path

    root = Path(os.environ["NEPTRAINKIT_LIBRARY"]).parent
    assert get_user_config_path() == root / "config"
    assert Path(Config._instance.engine.url.database).parent == root / "config"
    assert Path(os.environ["NEPTRAINKIT_RUNTIME_ROOT"]) == root / "runtime"


def test_headless_session_has_explicit_vispy_dpi():
    from vispy import config

    if os.environ.get("QT_QPA_PLATFORM") in {"offscreen", "minimal"}:
        assert config["dpi"] == 96


def test_unusable_config_directory_stops_startup_with_actionable_error(
    tmp_path: Path,
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    env = os.environ.copy()
    env.pop("NEPTRAINKIT_CONFIG_DIR", None)
    env.pop("XDG_CONFIG_HOME", None)
    if os.name == "nt":
        blocked_parent = fake_home / "LocalAppData"
        blocked_parent.write_text("not a directory", encoding="utf-8")
        env["LOCALAPPDATA"] = str(blocked_parent)
        expected_path = blocked_parent / "NepTrainKit"
    else:
        blocked_parent = fake_home / ".config"
        blocked_parent.write_text("not a directory", encoding="utf-8")
        env["HOME"] = str(fake_home)
        expected_path = blocked_parent / "NepTrainKit"
    env.update(
        {
            "QT_QPA_PLATFORM": "offscreen",
            "PYTHONPATH": str(ROOT / "src"),
        }
    )

    result = subprocess.run(
        [sys.executable, "-c", "import NepTrainKit.main"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "Configuration storage is unavailable" in result.stderr
    assert str(expected_path) in result.stderr
    assert "No temporary configuration was used" in result.stderr
    assert "Details:" in result.stderr
    assert "Traceback" not in result.stderr


def test_get_user_config_path_honors_env_overrides(tmp_path: Path, monkeypatch) -> None:
    import platform as platform_mod
    import NepTrainKit.paths as paths_mod

    # Restore real implementation from conftest's session patch for this unit test.
    # Re-evaluate using source function semantics via a subprocess so conftest's
    # global patch on NepTrainKit.paths stays untouched for other tests.
    del platform_mod, paths_mod

    script = (
        "import json, os, platform\n"
        "from pathlib import Path\n"
        "from NepTrainKit.paths import get_user_config_path\n"
        "results = {}\n"
        "os.environ['NEPTRAINKIT_CONFIG_DIR'] = os.environ['TEST_EXPLICIT']\n"
        "os.environ['XDG_CONFIG_HOME'] = os.environ['TEST_XDG']\n"
        "results['explicit'] = str(get_user_config_path(create=False))\n"
        "os.environ.pop('NEPTRAINKIT_CONFIG_DIR')\n"
        "platform.system = lambda: 'Linux'\n"
        "results['xdg'] = str(get_user_config_path(create=False))\n"
        "os.environ.pop('XDG_CONFIG_HOME')\n"
        "os.environ['HOME'] = os.environ['USERPROFILE'] = os.environ['TEST_HOME']\n"
        "results['home_fallback'] = str(get_user_config_path(create=False))\n"
        "platform.system = lambda: 'Windows'\n"
        "os.environ['LOCALAPPDATA'] = os.environ['TEST_LOCALAPPDATA']\n"
        "results['windows'] = str(get_user_config_path(create=False))\n"
        "print(json.dumps(results))\n"
    )
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT / "src"),
            "TEST_EXPLICIT": str(tmp_path / "explicit_cfg"),
            "TEST_XDG": str(tmp_path / "xdg_root"),
            "TEST_HOME": str(tmp_path / "fake_home"),
            "TEST_LOCALAPPDATA": str(tmp_path / "win_local"),
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    import json

    results = json.loads(proc.stdout.strip().splitlines()[-1])
    assert Path(results["explicit"]) == tmp_path / "explicit_cfg"
    assert Path(results["xdg"]) == tmp_path / "xdg_root" / "NepTrainKit"
    assert Path(results["home_fallback"]) == tmp_path / "fake_home" / ".config" / "NepTrainKit"
    assert Path(results["windows"]) == tmp_path / "win_local" / "NepTrainKit"


def test_config_import_is_lazy_read_only_get_wal_and_thread_safe(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "lazy_cfg"
    script = (
        "import json, sqlite3, threading\n"
        "from pathlib import Path\n"
        "import NepTrainKit.config as cfg_mod\n"
        "from NepTrainKit.config import Config\n"
        "cfg_dir = Path(cfg_mod.get_user_config_path(create=False))\n"
        "report = {\n"
        "    'dir_exists_after_import': cfg_dir.exists(),\n"
        "    'instance_is_none_after_import': Config._instance is None,\n"
        "}\n"
        "report['bundled_canvas'] = Config.get('widget', 'canvas_type')\n"
        "db_file = cfg_dir / 'config.sqlite'\n"
        "report['db_exists_after_get'] = db_file.is_file()\n"
        "report['fallback_1'] = Config.get('probe_sec', 'missing_opt', 'alpha')\n"
        "report['fallback_2'] = Config.get('probe_sec', 'missing_opt', 'beta')\n"
        "report['missing_none'] = Config.get('probe_sec', 'missing_opt')\n"
        "report['has_option_after_get'] = Config.has_option('probe_sec', 'missing_opt')\n"
        "conn = sqlite3.connect(str(db_file))\n"
        "report['rows_after_get'] = conn.execute(\"SELECT count(*) FROM config WHERE section='probe_sec'\").fetchone()[0]\n"
        "report['journal_mode'] = conn.execute('PRAGMA journal_mode').fetchone()[0]\n"
        "conn.close()\n"
        "Config.set('probe_sec', 'missing_opt', 'saved')\n"
        "report['after_set'] = Config.get('probe_sec', 'missing_opt', 'alpha')\n"
        "errors = []\n"
        "def worker(idx):\n"
        "    try:\n"
        "        for step in range(10):\n"
        "            Config.set('thread_sec', f'k_{idx}', f'{step}')\n"
        "            assert Config.get('thread_sec', f'k_{idx}') == f'{step}'\n"
        "            assert Config.get('thread_sec', 'never_exists', 'fb') == 'fb'\n"
        "    except BaseException as exc:\n"
        "        errors.append(repr(exc))\n"
        "threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]\n"
        "for t in threads: t.start()\n"
        "for t in threads: t.join(10)\n"
        "report['thread_errors'] = errors\n"
        "report['leftover_tmp'] = [p.name for p in cfg_dir.glob('*.tmp')]\n"
        "print(json.dumps(report))\n"
    )
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT / "src"),
            "NEPTRAINKIT_CONFIG_DIR": str(cfg_dir),
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    import json

    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["dir_exists_after_import"] is False
    assert report["instance_is_none_after_import"] is True
    assert report["bundled_canvas"] == "vispy"
    assert report["db_exists_after_get"] is True
    assert report["fallback_1"] == "alpha"
    assert report["fallback_2"] == "beta"
    assert report["missing_none"] is None
    assert report["has_option_after_get"] is False
    assert report["rows_after_get"] == 0
    assert str(report["journal_mode"]).lower() == "wal"
    assert report["after_set"] == "saved"
    assert report["thread_errors"] == []
    assert report["leftover_tmp"] == []


def test_config_readonly_environment_falls_back_to_bundled_defaults(tmp_path: Path) -> None:
    blocked_parent = tmp_path / "blocked_parent"
    blocked_parent.write_text("cannot mkdir beneath a file", encoding="utf-8")
    unwritable_cfg = blocked_parent / "NepTrainKit"

    script = (
        "import json\n"
        "from NepTrainKit.config import Config\n"
        "report = {\n"
        "    'canvas': Config.get('widget', 'canvas_type'),\n"
        "    'fallback': Config.get('missing', 'key', 'default_val'),\n"
        "    'is_fallback_mode': bool(Config._instance._read_only_fallback),\n"
        "    'has_missing': Config.has_option('missing', 'key'),\n"
        "}\n"
        "Config.set('missing', 'key', 'in_mem')\n"
        "report['after_mem_set'] = Config.get('missing', 'key')\n"
        "print(json.dumps(report))\n"
    )
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT / "src"),
            "NEPTRAINKIT_CONFIG_DIR": str(unwritable_cfg),
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    import json

    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["is_fallback_mode"] is True
    assert report["canvas"] == "vispy"
    assert report["fallback"] == "default_val"
    assert report["has_missing"] is False
    assert report["after_mem_set"] == "in_mem"
