"""Unit tests for tools/migrate_ts_context.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "migrate_ts_context.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("migrate_ts_context", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


migrate = _load_module()


SAMPLE_TS = """<?xml version='1.0' encoding='utf-8'?>
<!DOCTYPE TS>
<TS version="2.1" language="zh_CN">
<!-- File-level comment -->
<context>
    <name>TrainingSetAuditWidget</name>
    <!-- Context-level comment -->
    <message numerus="yes" id="audit.items">
        <location filename="../ui/pages/audit_overview.py" line="10" />
        <source>%n item(s)</source>
        <comment>overview count</comment>
        <extracomment>Displayed in summary header</extracomment>
        <translatorcomment>Keep plural form</translatorcomment>
        <translation variants="yes">
            <numerusform>%n 个项目</numerusform>
        </translation>
    </message>
    <message>
        <location filename="../ui/pages/audit_overview.py" line="42" />
        <location filename="../ui/pages/training_set_audit.py" line="100" />
        <source>Shared label</source>
        <translation>共享标签</translation>
    </message>
    <message>
        <location filename="../ui/pages/training_set_audit.py" line="200" />
        <source>Still in main widget</source>
        <translation>仍在主界面</translation>
    </message>
    <message>
        <source>Vanished entry</source>
        <translation type="vanished">已消失但保留的译文</translation>
    </message>
    <message>
        <source>Obsolete entry</source>
        <translation type="obsolete">废弃旧译文</translation>
    </message>
    <message>
        <location filename="../ui/pages/training_set_audit.py" line="250" />
        <source>Pending string</source>
        <translation type="unfinished" />
    </message>
</context>
<context>
    <name>ExistingPanel</name>
    <message>
        <location filename="../ui/pages/audit_overview.py" line="88" />
        <source>Shared label</source>
        <translation type="unfinished" />
    </message>
</context>
</TS>
"""


def _write_sample(tmp_path: Path, content: str = SAMPLE_TS) -> Path:
    path = tmp_path / "sample.ts"
    path.write_text(content, encoding="utf-8")
    return path


def test_check_and_dry_run_report_counts_without_modifying_file(tmp_path, capsys):
    path = _write_sample(tmp_path)
    before = path.read_bytes()

    rc = migrate.main([str(path), "--check"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "TrainingSetAuditWidget" in out
    assert "ExistingPanel" in out
    assert "TOTAL" in out
    assert path.read_bytes() == before

    rc = migrate.main([str(path), "--check", "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] is True
    by_name = {ctx["name"]: ctx for ctx in report["contexts"]}
    assert by_name["TrainingSetAuditWidget"] == {
        "name": "TrainingSetAuditWidget",
        "active": 3,
        "unfinished": 1,
        "vanished": 1,
        "obsolete": 1,
        "total": 6,
    }
    assert by_name["ExistingPanel"] == {
        "name": "ExistingPanel",
        "active": 0,
        "unfinished": 1,
        "vanished": 0,
        "obsolete": 0,
        "total": 1,
    }
    assert report["totals"] == {
        "active": 3,
        "unfinished": 2,
        "vanished": 1,
        "obsolete": 1,
        "total": 7,
    }


def test_rename_context_preserves_comments_locations_and_translation_attributes(tmp_path):
    path = _write_sample(tmp_path)
    out_path = tmp_path / "renamed.ts"

    rc = migrate.main([
        str(path),
        "--rename-context",
        "TrainingSetAuditWidget",
        "AuditMainWidget",
        "--output",
        str(out_path),
    ])
    assert rc == 0

    text = out_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE TS>" in text
    assert "<!-- File-level comment -->" in text
    assert "<!-- Context-level comment -->" in text

    tree, _ = migrate.parse_ts(out_path)
    root = tree.getroot()
    names = [ctx.findtext("name") for ctx in root.findall("context")]
    assert "TrainingSetAuditWidget" not in names
    assert "AuditMainWidget" in names

    ctx = migrate._find_context(root, "AuditMainWidget")
    assert ctx is not None
    msg = ctx.findall("message")[0]
    assert msg.get("numerus") == "yes"
    assert msg.get("id") == "audit.items"
    assert msg.find("location").attrib == {
        "filename": "../ui/pages/audit_overview.py",
        "line": "10",
    }
    assert msg.findtext("comment") == "overview count"
    assert msg.findtext("extracomment") == "Displayed in summary header"
    assert msg.findtext("translatorcomment") == "Keep plural form"
    translation = msg.find("translation")
    assert translation is not None
    assert translation.get("variants") == "yes"
    assert [f.text for f in translation.findall("numerusform")] == ["%n 个项目"]


def test_rename_context_copy_mode_keeps_old_and_merges_existing_target(tmp_path):
    path = _write_sample(tmp_path)

    rc = migrate.main([
        str(path),
        "--rename-context",
        "TrainingSetAuditWidget",
        "ExistingPanel",
        "--copy",
    ])
    assert rc == 0

    tree, _ = migrate.parse_ts(path)
    root = tree.getroot()
    old_ctx = migrate._find_context(root, "TrainingSetAuditWidget")
    new_ctx = migrate._find_context(root, "ExistingPanel")
    assert old_ctx is not None and new_ctx is not None
    assert len(old_ctx.findall("message")) == 6

    shared = next(m for m in new_ctx.findall("message") if m.findtext("source") == "Shared label")
    tr = shared.find("translation")
    assert tr is not None and tr.text == "共享标签" and tr.get("type") is None
    lines = {(loc.get("filename"), loc.get("line")) for loc in shared.findall("location")}
    assert ("../ui/pages/audit_overview.py", "88") in lines
    assert ("../ui/pages/audit_overview.py", "42") in lines
    assert ("../ui/pages/training_set_audit.py", "100") in lines


def test_move_source_splits_shared_locations_and_matches_normalized_paths(tmp_path):
    path = _write_sample(tmp_path)

    rc = migrate.main([
        str(path),
        "--move-source",
        "TrainingSetAuditWidget",
        "AuditOverviewPanel",
        "--source-file",
        "src/NepTrainKit/ui/pages/audit_overview.py",
    ])
    assert rc == 0

    tree, _ = migrate.parse_ts(path)
    root = tree.getroot()
    old_ctx = migrate._find_context(root, "TrainingSetAuditWidget")
    new_ctx = migrate._find_context(root, "AuditOverviewPanel")
    assert old_ctx is not None and new_ctx is not None

    # Exclusively matched message moved completely with all metadata intact.
    new_sources = {m.findtext("source"): m for m in new_ctx.findall("message")}
    old_sources = {m.findtext("source"): m for m in old_ctx.findall("message")}
    assert "%n item(s)" in new_sources and "%n item(s)" not in old_sources
    assert new_sources["%n item(s)"].findtext("extracomment") == "Displayed in summary header"

    # Shared message split cleanly across both contexts by location.
    assert "Shared label" in new_sources and "Shared label" in old_sources
    assert [loc.get("filename") for loc in new_sources["Shared label"].findall("location")] == [
        "../ui/pages/audit_overview.py"
    ]
    assert [loc.get("filename") for loc in old_sources["Shared label"].findall("location")] == [
        "../ui/pages/training_set_audit.py"
    ]
    assert new_sources["Shared label"].findtext("translation") == "共享标签"
    assert old_sources["Shared label"].findtext("translation") == "共享标签"

    # Non-matching and locationless entries remain in old context.
    assert "Still in main widget" in old_sources
    assert "Vanished entry" in old_sources
    assert "Obsolete entry" in old_sources


def test_move_source_does_not_match_partial_filename_suffix(tmp_path):
    xml = """<?xml version='1.0' encoding='utf-8'?>
<TS version="2.1" language="zh_CN">
<context>
    <name>Old</name>
    <message>
        <location filename="../ui/pages/my_overview.py" line="1" />
        <source>Should stay</source>
        <translation>保留</translation>
    </message>
    <message>
        <location filename="../ui/pages/overview.py" line="2" />
        <source>Should move</source>
        <translation>迁移</translation>
    </message>
</context>
</TS>
"""
    path = _write_sample(tmp_path, xml)
    assert migrate.main([str(path), "--move-source", "Old", "New", "--source-file", "overview.py"]) == 0

    tree, _ = migrate.parse_ts(path)
    root = tree.getroot()
    assert [m.findtext("source") for m in migrate._find_context(root, "Old").findall("message")] == ["Should stay"]
    assert [m.findtext("source") for m in migrate._find_context(root, "New").findall("message")] == ["Should move"]


def test_prune_obsolete_keeps_vanished_by_default_and_prunes_vanished_only_when_explicit(tmp_path):
    path = _write_sample(tmp_path)
    out_obsolete = tmp_path / "pruned_obsolete.ts"

    rc = migrate.main([str(path), "--prune-obsolete", "--output", str(out_obsolete)])
    assert rc == 0

    tree, _ = migrate.parse_ts(out_obsolete)
    ctx = migrate._find_context(tree.getroot(), "TrainingSetAuditWidget")
    sources = {m.findtext("source") for m in ctx.findall("message")}
    assert "Obsolete entry" not in sources
    assert "Vanished entry" in sources  # vanished is preserved by default

    out_both = tmp_path / "pruned_both.ts"
    rc = migrate.main([str(path), "--prune-obsolete", "--prune-vanished", "--output", str(out_both)])
    assert rc == 0

    tree_both, _ = migrate.parse_ts(out_both)
    ctx_both = migrate._find_context(tree_both.getroot(), "TrainingSetAuditWidget")
    sources_both = {m.findtext("source") for m in ctx_both.findall("message")}
    assert "Obsolete entry" not in sources_both
    assert "Vanished entry" not in sources_both
    assert "Still in main widget" in sources_both


def test_dry_run_mutation_does_not_modify_file(tmp_path, capsys):
    path = _write_sample(tmp_path)
    before = path.read_bytes()

    rc = migrate.main([
        str(path),
        "--rename-context",
        "TrainingSetAuditWidget",
        "AuditMainWidget",
        "--prune-obsolete",
        "--dry-run",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Changes:" in out
    assert "contexts_renamed=1" in out
    assert "obsolete_pruned=1" in out
    assert "AuditMainWidget" in out
    assert path.read_bytes() == before


def test_error_handling_for_missing_context_and_invalid_cli_args(tmp_path, capsys):
    path = _write_sample(tmp_path)

    rc = migrate.main([str(path), "--rename-context", "NoSuchContext", "NewContext"])
    assert rc == 1
    assert "Context not found" in capsys.readouterr().err

    with pytest.raises(SystemExit) as excinfo:
        migrate.main([str(path), "--move-source", "TrainingSetAuditWidget", "NewContext"])
    assert excinfo.value.code == 2


def test_check_works_on_repository_zh_cn_catalog(capsys):
    repo_ts = ROOT / "src" / "NepTrainKit" / "translations" / "neptrainkit_zh_CN.ts"
    rc = migrate.main([str(repo_ts), "--check", "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["totals"]["active"] > 0
    assert any(ctx["name"] == "TrainingSetAuditWidget" for ctx in report["contexts"])


def test_move_source_copy_preserves_old_locations_and_supports_multiple_files(tmp_path):
    xml = """<?xml version='1.0' encoding='utf-8'?>
<TS version="2.1" language="zh_CN">
<context>
    <name>BigWidget</name>
    <message>
        <location filename="../ui/pages/part_a.py" line="10" />
        <location filename="../ui/pages/main.py" line="20" />
        <source>Shared</source>
        <translation>共享</translation>
    </message>
    <message>
        <location filename="../ui/pages/part_b.py" line="30" />
        <source>Only B</source>
        <translation>仅 B</translation>
    </message>
</context>
</TS>
"""
    path = _write_sample(tmp_path, xml)
    rc = migrate.main([
        str(path),
        "--move-source",
        "BigWidget",
        "SubPanel",
        "--source-file",
        "ui/pages/part_a.py",
        "ui/pages/part_b.py",
        "--copy",
    ])
    assert rc == 0
    tree, _ = migrate.parse_ts(path)
    root = tree.getroot()
    old_ctx = migrate._find_context(root, "BigWidget")
    new_ctx = migrate._find_context(root, "SubPanel")
    assert old_ctx is not None and new_ctx is not None
    # In --copy mode, old context keeps all messages and all original locations intact.
    assert [m.findtext("source") for m in old_ctx.findall("message")] == ["Shared", "Only B"]
    assert len(old_ctx.findall("message")[0].findall("location")) == 2
    assert [m.findtext("source") for m in new_ctx.findall("message")] == ["Shared", "Only B"]
    assert [loc.get("filename") for loc in new_ctx.findall("message")[0].findall("location")] == [
        "../ui/pages/part_a.py"
    ]


def test_prune_removes_empty_context_and_merge_revives_vanished_translation(tmp_path):
    xml = """<?xml version='1.0' encoding='utf-8'?>
<TS version="2.1" language="zh_CN">
<context>
    <name>OnlyObsolete</name>
    <message>
        <source>Dead</source>
        <translation type="obsolete">废弃</translation>
    </message>
</context>
<context>
    <name>OldWidget</name>
    <message>
        <source>Title</source>
        <translation type="vanished">标题</translation>
    </message>
</context>
<context>
    <name>NewWidget</name>
    <message>
        <location filename="../ui/new_widget.py" line="5" />
        <source>Title</source>
        <translation type="unfinished" />
    </message>
</context>
</TS>
"""
    path = _write_sample(tmp_path, xml)
    rc = migrate.main([
        str(path),
        "--rename-context",
        "OldWidget",
        "NewWidget",
        "--prune-obsolete",
    ])
    assert rc == 0
    tree, _ = migrate.parse_ts(path)
    root = tree.getroot()
    assert migrate._find_context(root, "OnlyObsolete") is None
    assert migrate._find_context(root, "OldWidget") is None
    new_ctx = migrate._find_context(root, "NewWidget")
    assert new_ctx is not None
    msg = new_ctx.findall("message")[0]
    tr = msg.find("translation")
    assert tr is not None and tr.text == "标题" and tr.get("type") is None
