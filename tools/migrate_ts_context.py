#!/usr/bin/env python
"""Safe, lossless Qt ``.ts`` context migration and catalog inspection CLI.

Prepared for incremental refactoring of large Qt widgets (such as splitting
``TrainingSetAuditWidget`` or ``ValidationWorkspace`` / ``ModelLibraryWidget``)
without losing existing translations, comments, locations, or attributes.

Examples
--------
Report per-context active / unfinished / vanished / obsolete counts::

    python tools/migrate_ts_context.py src/NepTrainKit/translations/neptrainkit_zh_CN.ts --check

Rename a context without writing (dry run)::

    python tools/migrate_ts_context.py catalog.ts --rename-context OldWidget NewWidget --dry-run

Move entries originating from split source files into a new context::

    python tools/migrate_ts_context.py catalog.ts \\
        --move-source TrainingSetAuditWidget AuditOverviewPanel \\
        --source-file ui/pages/audit_overview.py

Prune ``type="obsolete"`` entries while keeping ``type="vanished"`` intact::

    python tools/migrate_ts_context.py catalog.ts --prune-obsolete
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TS = ROOT / "src" / "NepTrainKit" / "translations" / "neptrainkit_zh_CN.ts"

_DOCTYPE_RE = re.compile(r"<!DOCTYPE\s+[^>]+>")


@dataclass(frozen=True)
class ContextStats:
    """Message counts for a single ``<context>``."""

    name: str
    active: int = 0
    unfinished: int = 0
    vanished: int = 0
    obsolete: int = 0

    @property
    def total(self) -> int:
        return self.active + self.unfinished + self.vanished + self.obsolete


@dataclass
class MigrationSummary:
    """Operation counts collected while applying requested transformations."""

    contexts_renamed: int = 0
    contexts_copied: int = 0
    messages_moved: int = 0
    messages_copied: int = 0
    messages_merged: int = 0
    messages_split: int = 0
    obsolete_pruned: int = 0
    vanished_pruned: int = 0
    empty_contexts_removed: int = 0


def parse_ts(path: Path) -> tuple[ET.ElementTree, str | None]:
    """Parse a Qt ``.ts`` file while preserving XML comments and any DOCTYPE."""
    raw = path.read_text(encoding="utf-8-sig")
    doctype_match = _DOCTYPE_RE.search(raw)
    doctype = doctype_match.group(0) if doctype_match else None
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    parser.feed(raw)
    root = parser.close()
    return ET.ElementTree(root), doctype


def write_ts(tree: ET.ElementTree, path: Path, *, doctype: str | None = None) -> None:
    """Atomically write a Qt ``.ts`` XML tree with UTF-8 declaration."""
    root = tree.getroot()
    ET.indent(root, space="    ")
    body = ET.tostring(root, encoding="unicode")
    lines = ["<?xml version='1.0' encoding='utf-8'?>"]
    if doctype:
        lines.append(doctype)
    lines.append(body)
    payload = "\n".join(lines) + "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
        handle.write(payload)
    try:
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def classify_message(message: ET.Element) -> str:
    """Classify a ``<message>`` as active, unfinished, vanished, or obsolete."""
    translation = message.find("translation")
    if translation is None:
        return "unfinished"
    status = translation.get("type")
    if status == "obsolete":
        return "obsolete"
    if status == "vanished":
        return "vanished"
    if status == "unfinished":
        return "unfinished"
    numerus_forms = translation.findall("numerusform")
    if numerus_forms:
        if any(not (form.text or "").strip() for form in numerus_forms):
            return "unfinished"
        return "active"
    if not (translation.text or "").strip():
        return "unfinished"
    return "active"


def collect_context_stats(root: ET.Element) -> list[ContextStats]:
    """Return per-context message statistics in document order."""
    stats: list[ContextStats] = []
    for context in root.findall("context"):
        name = context.findtext("name") or ""
        counts = {"active": 0, "unfinished": 0, "vanished": 0, "obsolete": 0}
        for message in context.findall("message"):
            counts[classify_message(message)] += 1
        stats.append(ContextStats(name=name, **counts))
    return stats


def _message_key(message: ET.Element) -> tuple[str | None, str, str]:
    """Return the Qt identity key ``(id, source, comment)`` for a message."""
    return (
        message.get("id"),
        message.findtext("source") or "",
        message.findtext("comment") or "",
    )


def _has_populated_translation(message: ET.Element) -> bool:
    translation = message.find("translation")
    if translation is None:
        return False
    numerus_forms = translation.findall("numerusform")
    if numerus_forms:
        return all(bool((form.text or "").strip()) for form in numerus_forms)
    return bool((translation.text or "").strip())


def _merge_locations(target: ET.Element, donor: ET.Element) -> None:
    """Append missing ``<location>`` elements from *donor* into *target*."""
    existing = [
        (loc.get("filename"), loc.get("line"))
        for loc in target.findall("location")
    ]
    insert_at = 0
    for idx, child in enumerate(list(target)):
        if child.tag == "location":
            insert_at = idx + 1
    for loc in donor.findall("location"):
        pair = (loc.get("filename"), loc.get("line"))
        if pair not in existing:
            target.insert(insert_at, copy.deepcopy(loc))
            insert_at += 1
            existing.append(pair)


def _merge_message_into_context(
    target_context: ET.Element,
    incoming: ET.Element,
    summary: MigrationSummary,
) -> bool:
    """Insert or merge *incoming* into *target_context*.

    Returns ``True`` if merged with an existing message, ``False`` if appended.
    """
    key = _message_key(incoming)
    existing_matches = [
        msg for msg in target_context.findall("message") if _message_key(msg) == key
    ]
    if not existing_matches:
        target_context.append(copy.deepcopy(incoming))
        return False

    # Prefer an active existing entry as the merge target, falling back to the first match.
    target = next(
        (msg for msg in existing_matches if classify_message(msg) == "active"),
        existing_matches[0],
    )
    _merge_locations(target, incoming)

    target_status = classify_message(target)
    incoming_status = classify_message(incoming)
    if target_status != "active" and _has_populated_translation(incoming):
        incoming_translation = incoming.find("translation")
        target_translation = target.find("translation")
        if incoming_translation is not None:
            replacement = copy.deepcopy(incoming_translation)
            # If the target was unfinished (live source) and donor had a populated
            # translation (even if vanished), revive it as active.
            if target_status == "unfinished" and incoming_status in {"active", "vanished", "obsolete"}:
                replacement.attrib.pop("type", None)
            if target_translation is not None:
                index = list(target).index(target_translation)
                target.remove(target_translation)
                target.insert(index, replacement)
            else:
                target.append(replacement)

    # Preserve extra metadata comments if absent on target.
    for tag in ("extracomment", "translatorcomment", "oldsource", "oldcomment"):
        if target.find(tag) is None:
            donor_tag = incoming.find(tag)
            if donor_tag is not None:
                target.append(copy.deepcopy(donor_tag))

    summary.messages_merged += 1
    return True


def _find_context(root: ET.Element, name: str) -> ET.Element | None:
    for context in root.findall("context"):
        if (context.findtext("name") or "") == name:
            return context
    return None


def _find_or_create_context(root: ET.Element, name: str) -> ET.Element:
    existing = _find_context(root, name)
    if existing is not None:
        return existing
    context = ET.SubElement(root, "context")
    name_elem = ET.SubElement(context, "name")
    name_elem.text = name
    return context


def normalize_source_path(value: str) -> str:
    """Normalize a ``<location filename>`` or CLI path for segment-safe matching."""
    text = value.strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    while text.startswith("../"):
        text = text[3:]
    for prefix in ("src/NepTrainKit/", "NepTrainKit/"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text.strip("/")


def location_matches_any(filename: str, patterns: list[str]) -> bool:
    """Return True if *filename* matches any normalized source-file pattern on a path boundary."""
    normalized = normalize_source_path(filename)
    if not normalized:
        return False
    for pattern in patterns:
        norm_pattern = normalize_source_path(pattern)
        if not norm_pattern:
            continue
        if normalized == norm_pattern or normalized.endswith("/" + norm_pattern):
            return True
    return False


def rename_context(
    root: ET.Element,
    old_name: str,
    new_name: str,
    *,
    copy_only: bool = False,
    summary: MigrationSummary | None = None,
) -> MigrationSummary:
    """Rename or copy *old_name* context to *new_name* losslessly."""
    if old_name == new_name:
        raise ValueError(f"Source and target context names are identical: {old_name!r}")
    summary = summary if summary is not None else MigrationSummary()
    old_context = _find_context(root, old_name)
    if old_context is None:
        raise ValueError(f"Context not found in catalog: {old_name!r}")

    existing_target = _find_context(root, new_name)
    messages = old_context.findall("message")

    if existing_target is None and not copy_only:
        name_elem = old_context.find("name")
        if name_elem is None:
            name_elem = ET.Element("name")
            old_context.insert(0, name_elem)
        name_elem.text = new_name
        summary.contexts_renamed += 1
        summary.messages_moved += len(messages)
        return summary

    if existing_target is None and copy_only:
        cloned = copy.deepcopy(old_context)
        name_elem = cloned.find("name")
        if name_elem is None:
            name_elem = ET.Element("name")
            cloned.insert(0, name_elem)
        name_elem.text = new_name
        root.append(cloned)
        summary.contexts_copied += 1
        summary.messages_copied += len(messages)
        return summary

    assert existing_target is not None
    for message in list(messages):
        merged = _merge_message_into_context(existing_target, message, summary)
        if not merged:
            if copy_only:
                summary.messages_copied += 1
            else:
                summary.messages_moved += 1
        if not copy_only:
            old_context.remove(message)

    if copy_only:
        summary.contexts_copied += 1
    else:
        summary.contexts_renamed += 1
        if not old_context.findall("message"):
            root.remove(old_context)
            summary.empty_contexts_removed += 1
    return summary


def move_source_entries(
    root: ET.Element,
    old_context_name: str,
    new_context_name: str,
    source_files: list[str],
    *,
    copy_only: bool = False,
    summary: MigrationSummary | None = None,
) -> MigrationSummary:
    """Move or copy messages from *old_context_name* whose locations match *source_files*.

    Messages whose ``<location>`` elements span both matching and non-matching files
    are split cleanly: matching locations move to *new_context_name* while non-matching
    locations remain in *old_context_name* (preserving all comments and translations).
    """
    if old_context_name == new_context_name:
        raise ValueError(f"Source and target context names are identical: {old_context_name!r}")
    if not source_files:
        raise ValueError("--move-source requires at least one --source-file value.")
    summary = summary if summary is not None else MigrationSummary()
    old_context = _find_context(root, old_context_name)
    if old_context is None:
        raise ValueError(f"Context not found in catalog: {old_context_name!r}")

    target_context: ET.Element | None = None
    for message in list(old_context.findall("message")):
        locations = message.findall("location")
        if not locations:
            continue
        matching = [
            loc for loc in locations if location_matches_any(loc.get("filename", ""), source_files)
        ]
        if not matching:
            continue
        non_matching = [loc for loc in locations if loc not in matching]

        if target_context is None:
            target_context = _find_or_create_context(root, new_context_name)

        if not non_matching:
            merged = _merge_message_into_context(target_context, message, summary)
            if not merged:
                if copy_only:
                    summary.messages_copied += 1
                else:
                    summary.messages_moved += 1
            if not copy_only:
                old_context.remove(message)
        else:
            # Shared message across old and newly split source files.
            moved_copy = copy.deepcopy(message)
            for loc in list(moved_copy.findall("location")):
                if not location_matches_any(loc.get("filename", ""), source_files):
                    moved_copy.remove(loc)
            merged = _merge_message_into_context(target_context, moved_copy, summary)
            if not merged:
                summary.messages_split += 1
                if copy_only:
                    summary.messages_copied += 1
                else:
                    summary.messages_moved += 1
            if not copy_only:
                for loc in matching:
                    message.remove(loc)

    if not copy_only and not old_context.findall("message"):
        root.remove(old_context)
        summary.empty_contexts_removed += 1
    return summary


def prune_entries(
    root: ET.Element,
    *,
    prune_obsolete: bool = False,
    prune_vanished: bool = False,
    summary: MigrationSummary | None = None,
) -> MigrationSummary:
    """Remove obsolete (and optionally vanished) entries from the catalog.

    By default ``type="vanished"`` entries are preserved so they remain available
    as translation sources during refactoring migrations.
    """
    summary = summary if summary is not None else MigrationSummary()
    if not prune_obsolete and not prune_vanished:
        return summary

    for context in list(root.findall("context")):
        for message in list(context.findall("message")):
            status = classify_message(message)
            if status == "obsolete" and prune_obsolete:
                context.remove(message)
                summary.obsolete_pruned += 1
            elif status == "vanished" and prune_vanished:
                context.remove(message)
                summary.vanished_pruned += 1
        if not context.findall("message"):
            root.remove(context)
            summary.empty_contexts_removed += 1
    return summary


def format_stats_report(
    stats: list[ContextStats],
    *,
    summary: MigrationSummary | None = None,
) -> str:
    """Format a human-readable per-context status report."""
    lines: list[str] = []
    if summary is not None and any(asdict(summary).values()):
        parts = []
        if summary.contexts_renamed:
            parts.append(f"contexts_renamed={summary.contexts_renamed}")
        if summary.contexts_copied:
            parts.append(f"contexts_copied={summary.contexts_copied}")
        if summary.messages_moved:
            parts.append(f"messages_moved={summary.messages_moved}")
        if summary.messages_copied:
            parts.append(f"messages_copied={summary.messages_copied}")
        if summary.messages_merged:
            parts.append(f"messages_merged={summary.messages_merged}")
        if summary.messages_split:
            parts.append(f"messages_split={summary.messages_split}")
        if summary.obsolete_pruned:
            parts.append(f"obsolete_pruned={summary.obsolete_pruned}")
        if summary.vanished_pruned:
            parts.append(f"vanished_pruned={summary.vanished_pruned}")
        if summary.empty_contexts_removed:
            parts.append(f"empty_contexts_removed={summary.empty_contexts_removed}")
        lines.append("Changes: " + ", ".join(parts))

    name_width = max([len("Context"), len("TOTAL"), *(len(item.name or "<empty>") for item in stats)])
    header = (
        f"{'Context':<{name_width}}  {'active':>8}  {'unfinished':>10}  "
        f"{'vanished':>8}  {'obsolete':>8}  {'total':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    totals = [0, 0, 0, 0, 0]
    for item in stats:
        label = item.name if item.name else "<empty>"
        lines.append(
            f"{label:<{name_width}}  {item.active:>8}  {item.unfinished:>10}  "
            f"{item.vanished:>8}  {item.obsolete:>8}  {item.total:>8}"
        )
        totals[0] += item.active
        totals[1] += item.unfinished
        totals[2] += item.vanished
        totals[3] += item.obsolete
        totals[4] += item.total
    lines.append("-" * len(header))
    lines.append(
        f"{'TOTAL':<{name_width}}  {totals[0]:>8}  {totals[1]:>10}  "
        f"{totals[2]:>8}  {totals[3]:>8}  {totals[4]:>8}"
    )
    return "\n".join(lines)


def _expand_source_files(values: list[str] | None) -> list[str]:
    expanded: list[str] = []
    for raw in values or ():
        for part in raw.split(","):
            cleaned = part.strip()
            if cleaned:
                expanded.append(cleaned)
    return expanded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safely migrate Qt .ts contexts, move split-file entries, prune obsolete entries, and report catalog stats.",
    )
    parser.add_argument(
        "ts_path",
        nargs="?",
        type=Path,
        default=DEFAULT_TS,
        help="Path to the Qt .ts catalog file (defaults to neptrainkit_zh_CN.ts).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write the updated .ts catalog to this path instead of updating ts_path in place.",
    )
    parser.add_argument(
        "--rename-context",
        nargs=2,
        metavar=("OLD", "NEW"),
        action="append",
        default=[],
        help="Rename (or copy with --copy) all entries from context OLD to context NEW.",
    )
    parser.add_argument(
        "--move-source",
        nargs=2,
        metavar=("OLD_CTX", "NEW_CTX"),
        default=None,
        help="Move (or copy with --copy) entries in OLD_CTX whose <location> matches --source-file into NEW_CTX.",
    )
    parser.add_argument(
        "--source-file",
        nargs="+",
        action="extend",
        default=[],
        metavar="FILE",
        help="Source file path(s) to match against <location filename=...> when using --move-source.",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy entries into the destination context while leaving the source context intact.",
    )
    parser.add_argument(
        "--prune-obsolete",
        action="store_true",
        help="Remove entries marked type='obsolete' while preserving type='vanished' entries.",
    )
    parser.add_argument(
        "--prune-vanished",
        action="store_true",
        help="Explicitly remove entries marked type='vanished' (preserved by default).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute changes and print statistics without writing any file.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print per-context active / unfinished / vanished / obsolete counts without modifying the file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the statistics report as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    source_files = _expand_source_files(args.source_file)
    if args.move_source and not source_files:
        parser.error("--move-source requires at least one --source-file argument.")
    if source_files and not args.move_source:
        parser.error("--source-file can only be used together with --move-source.")

    ts_path: Path = args.ts_path
    if not ts_path.is_file():
        print(f"Error: .ts file not found: {ts_path}", file=sys.stderr)
        return 2

    try:
        tree, doctype = parse_ts(ts_path)
    except ET.ParseError as exc:
        print(f"Error: failed to parse XML in {ts_path}: {exc}", file=sys.stderr)
        return 2

    root = tree.getroot()
    summary = MigrationSummary()
    mutated = False

    try:
        for old_name, new_name in args.rename_context:
            rename_context(root, old_name, new_name, copy_only=args.copy, summary=summary)
            mutated = True

        if args.move_source:
            old_ctx, new_ctx = args.move_source
            move_source_entries(
                root,
                old_ctx,
                new_ctx,
                source_files,
                copy_only=args.copy,
                summary=summary,
            )
            mutated = True

        if args.prune_obsolete or args.prune_vanished:
            prune_entries(
                root,
                prune_obsolete=args.prune_obsolete,
                prune_vanished=args.prune_vanished,
                summary=summary,
            )
            mutated = True
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    stats = collect_context_stats(root)
    if args.json:
        payload = {
            "dry_run": bool(args.dry_run or args.check),
            "summary": asdict(summary),
            "contexts": [
                {**asdict(item), "total": item.total}
                for item in stats
            ],
            "totals": {
                "active": sum(item.active for item in stats),
                "unfinished": sum(item.unfinished for item in stats),
                "vanished": sum(item.vanished for item in stats),
                "obsolete": sum(item.obsolete for item in stats),
                "total": sum(item.total for item in stats),
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_stats_report(stats, summary=summary if mutated else None))

    if mutated and not args.dry_run and not args.check:
        destination = args.output if args.output is not None else ts_path
        write_ts(tree, destination, doctype=doctype)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
