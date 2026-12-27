"""Tests for Wave 5 Track 3: ResultData pure-Python split and nep.py QtCore removal."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from NepTrainKit.core.io import base as io_base
from NepTrainKit.core.io import descriptor_cache, exporter, selection
from NepTrainKit.core.structure import Structure

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
CORE_IO_ROOT = SRC_ROOT / "NepTrainKit" / "core" / "io"


def _make_structure(
    species: list[str],
    *,
    tag: str = "cfg",
    cell_diag: tuple[float, float, float] = (3.0, 4.0, 5.0),
    energy: float = -1.5,
) -> Structure:
    n = len(species)
    lattice = np.diag(np.asarray(cell_diag, dtype=np.float32))
    pos = (np.arange(n * 3, dtype=np.float32).reshape(n, 3) + 0.123456) * 0.25
    atomic_properties = {
        "species": np.asarray(species, dtype=object),
        "pos": pos,
        "forces": np.full((n, 3), 0.25, dtype=np.float32),
    }
    properties = [
        {"name": "species", "type": "S", "count": 1},
        {"name": "pos", "type": "R", "count": 3},
        {"name": "forces", "type": "R", "count": 3},
    ]
    additional_fields = {"Config_type": tag, "energy": float(energy)}
    return Structure(lattice, atomic_properties, properties, additional_fields)


def _static_imports(file_path: Path) -> list[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8-sig"), filename=str(file_path))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                imported.append(mod)
            for alias in node.names:
                if alias.name != "*":
                    imported.append(f"{mod}.{alias.name}" if mod else alias.name)
    return imported


@pytest.mark.parametrize(
    "rel_path",
    [
        "base.py",
        "selection.py",
        "exporter.py",
        "descriptor_cache.py",
        "nep.py",
        "deepmd.py",
        "registry.py",
    ],
)
def test_split_modules_and_nep_have_zero_pyside6_or_ui_static_imports(rel_path: str):
    path = CORE_IO_ROOT / rel_path
    assert path.is_file()
    forbidden = ("PySide6", "qfluentwidgets", "NepTrainKit.ui")
    violations = [
        target
        for target in _static_imports(path)
        if any(target == prefix or target.startswith(prefix + ".") for prefix in forbidden)
    ]
    assert violations == [], f"Disallowed imports in {rel_path}: {violations}"


def test_core_io_base_line_count_converged_and_reexports_preserved():
    base_lines = (CORE_IO_ROOT / "base.py").read_text(encoding="utf-8-sig").splitlines()
    assert len(base_lines) < 2000, f"Expected core/io/base.py < 2000 lines, got {len(base_lines)}"

    assert io_base.DataBase is selection.DataBase
    assert io_base.NepData is selection.NepData
    assert io_base.NepPlotData is selection.NepPlotData
    assert io_base.DPPlotData is selection.DPPlotData
    assert io_base.StructureData is selection.StructureData
    assert io_base.plot_x_coordinates is selection.plot_x_coordinates
    assert io_base.ResultData._DESCRIPTOR_PCA_CACHE_VERSION == descriptor_cache.DESCRIPTOR_PCA_CACHE_VERSION


def test_core_boundaries_allowlist_ratcheted_to_zero():
    import test_core_boundaries

    assert test_core_boundaries.ALLOWED_CORE_QTCORE_FILES == frozenset()


def test_signal_hook_connect_disconnect_and_thread_safety():
    import threading

    hook = io_base.SignalHook()
    seen: list[object] = []

    def slot(value: object) -> None:
        seen.append(value)

    hook.connect(slot)
    hook.connect(slot)  # deduplicated
    assert len(hook) == 1
    hook.emit("a")
    assert seen == ["a"]

    hook.disconnect(slot)
    hook.disconnect(slot)  # safe no-op
    assert len(hook) == 0
    hook.emit("b")
    assert seen == ["a"]

    # Disconnect all
    hook.connect(slot)
    hook.connect(lambda v: seen.append(("extra", v)))
    hook.disconnect()
    assert len(hook) == 0

    with pytest.raises(TypeError):
        hook.connect("not_callable")  # type: ignore[arg-type]

    # Concurrent emit + connect/disconnect must not raise
    counts: list[int] = []
    lock = threading.Lock()

    def counter(val: int) -> None:
        with lock:
            counts.append(val)

    hook.connect(counter)
    errors: list[Exception] = []

    def worker(offset: int) -> None:
        try:
            for i in range(50):
                cb = lambda _v: None
                hook.connect(cb)
                hook.emit(offset + i)
                hook.disconnect(cb)
        except Exception as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(k * 100,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert not errors
    assert len(counts) == 200


def test_result_data_and_io_stack_run_with_pyside6_blocked(tmp_path: Path):
    """Verify full core.io stack (ResultData, nep, deepmd, registry) runs with PySide6 blocked."""
    script = r"""
import importlib
import json
import sys
from pathlib import Path

class _BlockQt:
    def find_spec(self, fullname, path, target=None):
        for prefix in ("PySide6", "qfluentwidgets", "NepTrainKit.ui"):
            if fullname == prefix or fullname.startswith(prefix + "."):
                raise ImportError(f"Blocked in zero-Qt test: {fullname}")
        return None

sys.meta_path.insert(0, _BlockQt())

io_base = importlib.import_module("NepTrainKit.core.io.base")
io_nep = importlib.import_module("NepTrainKit.core.io.nep")
io_deepmd = importlib.import_module("NepTrainKit.core.io.deepmd")
io_reg = importlib.import_module("NepTrainKit.core.io.registry")
struct_mod = importlib.import_module("NepTrainKit.core.structure")
np = importlib.import_module("numpy")

workdir = Path(sys.argv[1])
s0 = struct_mod.Structure(
    np.diag([3.0, 3.0, 3.0]).astype(np.float32),
    {"species": np.asarray(["Fe", "O"], dtype=object), "pos": np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)},
    [{"name": "species", "type": "S", "count": 1}, {"name": "pos", "type": "R", "count": 3}],
    {"Config_type": "oxide", "energy": -2.0},
)
res = io_base.ResultData(workdir / "nep.txt", workdir / "train.xyz", workdir / "descriptor.out")
res.set_structures([s0])
res.load_structures()
events = []
res.updateInfoSignal.connect(lambda: events.append("info"))
res.select([0])
assert events == ["info"]
assert io_base.ResultData.tr("Hello") == "Hello"
assert io_nep.NepTrainResultData._format_output_order_mismatch_warning("reason").startswith("Existing NEP outputs")
assert io_deepmd.is_deepmd_path(workdir) is False
assert io_reg.matches_result_loader(workdir / "train.xyz") is True
assert io_reg.matches_result_loader(workdir / "unknown.bin") is False

payload = {
    "pyside6": [m for m in sys.modules if m == "PySide6" or m.startswith("PySide6.")],
    "ui": [m for m in sys.modules if m == "NepTrainKit.ui" or m.startswith("NepTrainKit.ui.")],
    "src_rc": "NepTrainKit.src_rc" in sys.modules,
}
print(json.dumps(payload))
"""
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SRC_ROOT),
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "LOCALAPPDATA": str(tmp_path / "localappdata"),
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["pyside6"] == []
    assert payload["ui"] == []
    assert payload["src_rc"] is False


def test_split_modules_import_and_run_in_isolated_zero_qt_subprocess(tmp_path: Path):
    """Verify selection, exporter, and descriptor_cache work with PySide6 completely blocked."""
    script = r"""
import importlib
import json
import sys
import types
from pathlib import Path

class _BlockQt:
    def find_spec(self, fullname, path, target=None):
        for prefix in ("PySide6", "qfluentwidgets", "NepTrainKit.ui"):
            if fullname == prefix or fullname.startswith(prefix + "."):
                raise ImportError(f"Blocked in zero-Qt test: {fullname}")
        return None

sys.meta_path.insert(0, _BlockQt())

import NepTrainKit.core

io_pkg = types.ModuleType("NepTrainKit.core.io")
io_pkg.__path__ = [str(Path(sys.argv[1]).resolve())]
io_pkg.__package__ = "NepTrainKit.core.io"
sys.modules["NepTrainKit.core.io"] = io_pkg

sel = importlib.import_module("NepTrainKit.core.io.selection")
exp = importlib.import_module("NepTrainKit.core.io.exporter")
dcache = importlib.import_module("NepTrainKit.core.io.descriptor_cache")
struct_mod = importlib.import_module("NepTrainKit.core.structure")
np = importlib.import_module("numpy")

workdir = Path(sys.argv[2])

# 1. Exercise selection & masking without Qt
s0 = struct_mod.Structure(
    np.diag([3.0, 3.0, 3.0]).astype(np.float32),
    {"species": np.asarray(["Fe", "O"], dtype=object), "pos": np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)},
    [{"name": "species", "type": "S", "count": 1}, {"name": "pos", "type": "R", "count": 3}],
    {"Config_type": "oxide", "energy": -2.0},
)
s1 = struct_mod.Structure(
    np.diag([4.0, 4.0, 4.0]).astype(np.float32),
    {"species": np.asarray(["H", "O"], dtype=object), "pos": np.array([[0, 0, 0], [0, 1, 0]], dtype=np.float32)},
    [{"name": "species", "type": "S", "count": 1}, {"name": "pos", "type": "R", "count": 3}],
    {"Config_type": "water", "energy": -1.0},
)
sd = sel.StructureData([s0, s1])
state = sel.SelectionState()
assert state.select([0], sd.data.mask_array, len(sd.all_data)) is True
assert state.inverse(sd.data.now_indices, sd.data.mask_array, len(sd.all_data)) is True
assert state.select_index == {1}
assert state.undo(sd.data.mask_array, len(sd.all_data)) is True
assert state.select_index == {0}

# 2. Exercise atomic EXTXYZ export without Qt
out_xyz = workdir / "subset.xyz"
written = exp.export_structures_by_indices(sd, [1], out_xyz, notify=False)
assert len(written) == 1
reread = struct_mod.Structure.read_multiple(str(out_xyz))
assert len(reread) == 1 and reread[0].tag == "water"

# 3. Exercise descriptor PCA cache v2 without Qt
desc_path = workdir / "descriptor.out"
model_path = workdir / "nep.txt"
model_path.write_text("nep4 weights\n", encoding="utf8")
desc = np.arange(24, dtype=np.float32).reshape(4, 6)
np.savetxt(desc_path, desc, fmt="%.6g")
atoms_num = np.array([2, 2, 2, 2], dtype=np.int64)
calls = []
def _fake_pca(arr, n_comp):
    calls.append(arr.shape)
    return np.ones((arr.shape[0], n_comp), dtype=np.float32)

first = dcache.load_or_compute_descriptor_pca(
    desc_path, desc, atoms_num, nep_txt_path=model_path, pca_fn=_fake_pca
)
second = dcache.load_or_compute_descriptor_pca(
    desc_path, desc, atoms_num, nep_txt_path=model_path, pca_fn=_fake_pca
)
assert len(calls) == 1
assert first.shape == (4, 2) and second.shape == (4, 2)

payload = {
    "pyside6": [m for m in sys.modules if m == "PySide6" or m.startswith("PySide6.")],
    "ui": [m for m in sys.modules if m == "NepTrainKit.ui" or m.startswith("NepTrainKit.ui.")],
    "src_rc": "NepTrainKit.src_rc" in sys.modules,
}
print(json.dumps(payload))
"""
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SRC_ROOT),
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "LOCALAPPDATA": str(tmp_path / "localappdata"),
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(CORE_IO_ROOT), str(tmp_path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["pyside6"] == []
    assert payload["ui"] == []
    assert payload["src_rc"] is False


def test_selection_state_history_undo_modes_and_filtering():
    structures = [
        _make_structure(["Fe", "O"], tag="oxide_0", cell_diag=(3.0, 3.0, 3.0), energy=-4.0),
        _make_structure(["H", "O"], tag="water_1", cell_diag=(5.0, 5.0, 5.0), energy=-2.0),
        _make_structure(["Ni", "Fe"], tag="alloy_2", cell_diag=(7.0, 7.0, 7.0), energy=-6.0),
    ]
    sd = selection.StructureData(structures)
    plot = selection.NepPlotData(
        np.array([[1.0, 1.0], [5.0, 5.0], [9.0, 9.0]], dtype=np.float32),
        title="energy",
    )
    state = selection.SelectionState()
    mask, total = sd.data.mask_array, len(sd.all_data)

    # Ignore out-of-range indices and avoid duplicate no-op undo entries
    assert state.select([0, 2, -1, 99], mask, total) is True
    assert state.select_index == {0, 2}
    assert state.select([0], mask, total) is False
    assert len(state.history) == 1

    assert state.uncheck(0, mask, total) is True
    assert state.select_index == {2}
    assert state.inverse(sd.data.now_indices, mask, total) is True
    assert state.select_index == {0, 1}
    assert state.apply([1, 2], "remove", mask, total) is True
    assert state.select_index == {0}
    assert state.apply([2], "add", mask, total) is True
    assert state.select_index == {0, 2}
    assert state.apply([1], "replace", mask, total) is True
    assert state.select_index == {1}
    assert state.apply([], "clear", mask, total) is True
    assert state.select_index == set()

    with pytest.raises(ValueError, match="Unsupported selection mode: bogus"):
        state.apply([0], "bogus", mask, total)

    # Undo walks back step by step
    assert state.undo(mask, total) is True
    assert state.select_index == {1}
    assert state.undo(mask, total) is True
    assert state.select_index == {0, 2}

    # Range, index, and lattice filters
    assert selection.select_structures_by_range(plot, 0.0, 6.0, 0.0, 6.0, use_and=True) == [0, 1]
    assert selection.select_structures_by_range(plot, 0.0, 2.0, 8.0, 10.0, use_and=False) == [0, 2]

    abcs = np.array([s.abc for s in structures], dtype=np.float32)
    angles = np.array([s.angles for s in structures], dtype=np.float32)
    assert selection.select_structures_by_lattice_range(
        sd.now_indices,
        sd.group_array.now_data,
        abcs,
        angles,
        (4.5, 5.5),
        (4.5, 5.5),
        (4.5, 5.5),
        (89.0, 91.0),
        (89.0, 91.0),
        (89.0, 91.0),
    ) == [1]

    # Remove structure 1 and verify relative vs origin index mapping + revoke
    selection.remove_across_datasets(sd, [plot], 1)
    assert selection.select_structures_by_index(sd, "1", use_origin=False) == [2]
    assert selection.select_structures_by_index(sd, "1", use_origin=True) == [1]
    assert plot.num == 2

    selection.revoke_across_datasets(sd, [plot])
    assert sd.num == 3
    assert plot.num == 3

    # delete_selected clears both selection and undo history
    state.select([0, 2], sd.data.mask_array, len(sd.all_data))
    selection.delete_selected_across_datasets(sd, [plot], state.select_index, state.history)
    assert sd.num == 1
    assert plot.num == 1
    assert state.select_index == set()
    assert state.can_undo is False


def test_exporter_atomic_extxyz_precision_atom_order_and_failure_safety(tmp_path: Path):
    s0 = _make_structure(["Fe", "O", "H"], tag="first", energy=-3.25)
    s1 = _make_structure(["Ni", "Cu"], tag="second", energy=-1.75)
    sd = selection.StructureData([s0, s1])

    # Custom index export preserves species order, coordinates precision, and leaves no temp files
    custom_path = tmp_path / "custom.xyz"
    exporter.export_structures_by_indices(sd, [1, 0], custom_path, atomic_float_digits=10, notify=False)
    loaded = Structure.read_multiple(str(custom_path))
    assert [s.tag for s in loaded] == ["first", "second"]
    assert list(loaded[0].elements) == ["Fe", "O", "H"]
    np.testing.assert_allclose(loaded[0].positions, s0.positions, rtol=1e-6, atol=1e-6)
    assert list(tmp_path.glob("*.tmp*")) == []

    # Model extxyz export writes both active and removed files atomically
    sd.remove(1)
    model_dir = tmp_path / "model_export"
    model_dir.mkdir()
    exporter.export_model_extxyz(sd.now_data, sd.remove_data, model_dir)
    good = Structure.read_multiple(str(model_dir / "export_good_model.xyz"))
    removed = Structure.read_multiple(str(model_dir / "export_remove_model.xyz"))
    assert [s.tag for s in good] == ["first"]
    assert [s.tag for s in removed] == ["second"]

    # Pre-existing target remains intact if atomic writer raises mid-export
    sentinel = tmp_path / "existing.xyz"
    sentinel.write_text("KEEP_ME\n", encoding="utf8")

    def _failing_writer(_path, _structures, **_kwargs):
        raise OSError("simulated write error")

    with pytest.raises(OSError, match="simulated write error"):
        exporter.export_structures_extxyz(sentinel, [s0], extxyz_writer=_failing_writer, notify=False)
    assert sentinel.read_text(encoding="utf8") == "KEEP_ME\n"


def test_exporter_descriptor_data_writes_selected_rows_with_energy(tmp_path: Path):
    desc = selection.NepPlotData(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32), title="descriptor")
    energy = selection.NepPlotData(np.array([[-1.0, -1.1], [-2.0, -2.2], [-3.0, -3.3]], dtype=np.float32), title="energy")
    out = tmp_path / "desc_sel.out"

    exporter.export_descriptor_data({0, 2}, desc, out, energy=energy)
    matrix = np.loadtxt(out, delimiter="\t")
    np.testing.assert_allclose(matrix, np.array([[1.0, 2.0, -1.1], [5.0, 6.0, -3.3]], dtype=np.float32), rtol=1e-5)


def test_resultdata_prepare_export_isolates_mutations_and_rejects_bad_scope(tmp_path: Path):
    s0 = _make_structure(["Fe", "O"], tag="orig_0", energy=-2.0)
    s1 = _make_structure(["H", "O"], tag="orig_1", energy=-1.0)
    res = io_base.ResultData(tmp_path / "nep.txt", tmp_path / "train.xyz", tmp_path / "descriptor.out")
    res.set_structures([s0, s1])
    res.load_structures()
    res.select([0])

    writer = res.prepare_export("selected", npy=False)
    # Mutate in-memory structure after snapshot; exported file must reflect snapshot
    res.structure.all_data[0].additional_fields["Config_type"] = "mutated_after_prepare"
    res.select_index.clear()

    out = tmp_path / "snap_selected.xyz"
    writer(out)
    loaded = Structure.read_multiple(str(out))
    assert len(loaded) == 1
    assert loaded[0].tag == "orig_0"

    with pytest.raises(ValueError, match="Unsupported export scope: bogus"):
        res.prepare_export("bogus")


def test_descriptor_cache_v2_identity_hashing_and_memory_origin_isolation(tmp_path: Path):
    # -0.0 normalization and dtype canonicalization
    pos_zero = np.array([[0.0, 1.5], [2.5, 3.5]], dtype=np.float32)
    neg_zero = np.array([[-0.0, 1.5], [2.5, 3.5]], dtype=np.float64)
    changed = np.array([[0.0, 1.5], [2.5, 3.6]], dtype=np.float32)
    assert descriptor_cache.descriptor_content_hash(pos_zero) == descriptor_cache.descriptor_content_hash(neg_zero)
    assert descriptor_cache.descriptor_content_hash(pos_zero) != descriptor_cache.descriptor_content_hash(changed)

    # Model identity precedence
    model_a = tmp_path / "nep_a.txt"
    model_b = tmp_path / "nep_b.txt"
    model_a.write_text("nep4 model A\n", encoding="utf8")
    model_b.write_text("nep4 model B\n", encoding="utf8")
    calc_stub = SimpleNamespace(model_info=SimpleNamespace(sha256="deadbeef"))
    assert descriptor_cache.descriptor_model_identity(nep_calc=calc_stub, nep_txt_path=model_a) == "sha256:deadbeef"
    id_a = descriptor_cache.descriptor_model_identity(nep_txt_path=model_a)
    id_b = descriptor_cache.descriptor_model_identity(nep_txt_path=model_b)
    assert id_a.startswith("sha256:") and id_b.startswith("sha256:") and id_a != id_b
    assert descriptor_cache.descriptor_model_identity(loaded_model_hash="cafebabe") == "sha256:cafebabe"
    missing_path = tmp_path / "missing.txt"
    assert descriptor_cache.descriptor_model_identity(nep_txt_path=missing_path) == f"path:{missing_path.as_posix()}"
    assert descriptor_cache.descriptor_model_identity() == "none"

    # Disk roundtrip, model switch invalidation, and strict memory-origin isolation
    desc_path = tmp_path / "descriptor.out"
    desc_arr = np.arange(18, dtype=np.float32).reshape(3, 6)
    np.savetxt(desc_path, desc_arr, fmt="%.6g")
    atoms = np.array([2, 2, 2], dtype=np.int64)

    calls = []
    def _pca_counter(arr, n_comp):
        calls.append(len(calls))
        return np.full((arr.shape[0], n_comp), float(len(calls)), dtype=np.float32)

    r1 = descriptor_cache.load_or_compute_descriptor_pca(
        desc_path, desc_arr, atoms, nep_txt_path=model_a, pca_fn=_pca_counter
    )
    r2 = descriptor_cache.load_or_compute_descriptor_pca(
        desc_path, desc_arr, atoms, nep_txt_path=model_a, pca_fn=_pca_counter
    )
    assert len(calls) == 1
    np.testing.assert_allclose(r1, r2)

    cache_path, meta_path = descriptor_cache.descriptor_pca_cache_paths(desc_path)
    saved_cache_bytes = cache_path.read_bytes()
    saved_meta_bytes = meta_path.read_bytes()

    # Memory-origin recompute must neither read stale disk PCA nor overwrite disk sidecars
    mem_res = descriptor_cache.load_or_compute_descriptor_pca(
        desc_path,
        desc_arr,
        atoms,
        descriptor_origin="memory",
        nep_txt_path=model_a,
        pca_fn=_pca_counter,
    )
    assert len(calls) == 2
    np.testing.assert_allclose(mem_res, np.full((3, 2), 2.0, dtype=np.float32))
    assert cache_path.read_bytes() == saved_cache_bytes
    assert meta_path.read_bytes() == saved_meta_bytes

    # Switching models invalidates disk cache and recomputes
    r_switched = descriptor_cache.load_or_compute_descriptor_pca(
        desc_path, desc_arr, atoms, nep_txt_path=model_b, pca_fn=_pca_counter
    )
    assert len(calls) == 3
    np.testing.assert_allclose(r_switched, np.full((3, 2), 3.0, dtype=np.float32))

    # load_descriptor_arrays per-atom aggregation and read-only disk fallback
    per_atom_path = tmp_path / "per_atom.out"
    per_atom = np.arange(24, dtype=np.float32).reshape(6, 4)
    np.savetxt(per_atom_path, per_atom, fmt="%.6g")
    loaded = descriptor_cache.load_descriptor_arrays(per_atom_path, atoms)
    assert loaded.source == "disk"
    assert loaded.origin == "disk"
    assert loaded.raw_all.shape == (3, 4)
    assert loaded.atom_all.shape == (6, 4)

    ro_loaded = descriptor_cache.load_descriptor_arrays(
        tmp_path / "missing_desc.out",
        atoms,
        generate_missing_descriptors=lambda: desc_arr,
        savetxt_fn=lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("read-only")),
    )
    assert ro_loaded.source == "nep"
    assert ro_loaded.origin == "memory"
    assert ro_loaded.wrote_to_disk is False


def test_nep_response_messages_preserve_chinese_translation_without_qtcore_import(tmp_path: Path):
    from PySide6.QtWidgets import QApplication
    from NepTrainKit import i18n
    from NepTrainKit.core import MessageManager
    from NepTrainKit.core.io.nep import NepDipoleResultData, NepTrainResultData
    from NepTrainKit.ui.messages import translate_runtime_message

    app = QApplication.instance() or QApplication([])
    try:
        i18n.install_translator(app, "zh_CN")

        # 1. Mismatch warning formatted via NepTrainResultData context translates cleanly
        warning_zh = NepTrainResultData._format_output_order_mismatch_warning("shape mismatch")
        assert warning_zh == "已有 NEP 输出与当前结构顺序不匹配（shape mismatch）。NepTrainKit 将重新计算。"

        # 2. _NepResponseResultData._load_response raises pure English ValueError that UI translates
        s0 = _make_structure(["Fe", "O"], tag="dip")
        s0.additional_fields["dipole"] = "1.0 2.0 3.0"
        res = NepDipoleResultData(
            tmp_path / "nep.txt",
            tmp_path / "train.xyz",
            tmp_path / "dipole_train.out",
            tmp_path / "descriptor.out",
        )
        res.set_structures([s0])
        res.load_structures()
        res.nep_calc = SimpleNamespace(dipoles=lambda _frames: np.zeros((1, 2), dtype=np.float64))

        with pytest.raises(ValueError) as exc_info:
            res._load_response()
        raw_error = str(exc_info.value)
        assert raw_error == "dipole_train.out has shape (1, 2); expected (1, 3)."
        assert translate_runtime_message(raw_error) == "dipole_train.out 的形状为 (1, 2)；应为 (1, 3)。"

        # 3. Cached response mismatch triggers Chinese warning through MessageManager
        (tmp_path / "dipole_train.out").write_text("0 0 0 0 0 0\n0 0 0 0 0 0\n", encoding="utf8")
        res._force_recalculate_outputs = False
        warnings: list[str] = []
        with patch.object(MessageManager, "send_warning_message", side_effect=warnings.append):
            assert res._read_cached_response() is None
        assert len(warnings) == 1
        assert warnings[0].startswith("已有 NEP 输出与当前结构顺序不匹配（")

        i18n.install_translator(app, "en_US")
        assert translate_runtime_message(raw_error) == raw_error
        assert NepTrainResultData._format_output_order_mismatch_warning("reason").startswith(
            "Existing NEP outputs do not match the loaded structure order"
        )
    finally:
        i18n.install_translator(app, "en_US")
