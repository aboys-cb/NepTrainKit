"""Single-source-of-truth model fingerprinting, registration, and capability helpers.

Shared by :class:`~NepTrainKit.core.validation.service.ValidationService` and
:class:`~NepTrainKit.core.dataset.services.ModelService` so both paths enforce
identical hashing, adapter inspection, capability resolution, and ``ModelVersion``
normalization without touching the SQLite schema or importing Qt.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select

from NepTrainKit.core.dataset.models import (
    BenchmarkRun,
    BenchmarkSet,
    BenchmarkSuite,
    Event,
    ModelVersion,
    Project,
    StorageRef,
)

from .adapters import (
    ModelAdapter,
    ModelArtifactInfo,
    find_supported_model_files,
    get_model_adapter,
    inspect_model_bytes,
)
from .library import FileRef, Library, sha256_bytes
from .protocols.base import ModelCapabilities
from .scorecard import finite_metrics

INBOX_PROJECT = "Inbox"


class ModelRemovedDuringValidation(ValueError):
    """The queued version no longer owns this model ID."""

    def __init__(self):
        super().__init__("The model was deleted or replaced before the result could be saved.")


def serialize_record(row) -> dict[str, Any]:
    """Convert a SQLAlchemy ORM row into a plain JSON-friendly dictionary."""
    result = {column.name: getattr(row, column.name) for column in row.__table__.columns}
    for key, value in result.items():
        if isinstance(value, dt.datetime):
            result[key] = value.isoformat(timespec="seconds") + "Z"
    return result


def utcnow() -> dt.datetime:
    return dt.datetime.utcnow()


def require_run_model(session, model_id: int, expected_hash: str | None = None) -> ModelVersion:
    owner = session.get(ModelVersion, model_id)
    if owner is None or expected_hash is not None and owner.content_hash != expected_hash:
        raise ModelRemovedDuringValidation()
    return owner


def parse_model_header(data: bytes) -> tuple[str, tuple[str, ...]]:
    """Return (model kind, elements) from the first line of a NEP ``nep.txt``."""
    artifact = get_model_adapter("NEP").inspect_bytes(data)
    return artifact.model_kind, artifact.elements


def find_model_files(path: str | Path, *, model_type: str | None = None) -> list[Path]:
    """Recognise local model files through the registered adapter registry."""
    return find_supported_model_files(path, model_type=model_type)


@dataclass(frozen=True)
class ModelDraft:
    """Opened model bytes, kept in memory until Save or Run is requested."""

    data: bytes
    source_path: str
    model_type: str | None = None
    model_kind: str = ""
    elements: tuple[str, ...] | None = None

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        model_type: str | None = None,
        elements: Iterable[str] | None = None,
        model_kind: str = "",
    ):
        path = Path(path).expanduser().resolve()
        data = path.read_bytes()
        artifact = inspect_model_bytes(
            data,
            model_type=model_type,
            source_path=str(path),
            elements=tuple(elements) if elements is not None else None,
            model_kind=model_kind,
        )
        return cls(
            data,
            str(path),
            model_type=artifact.model_type,
            model_kind=artifact.model_kind,
            elements=artifact.elements,
        )

    @property
    def content_hash(self) -> str:
        return sha256_bytes(self.data)

    @property
    def name(self) -> str:
        path = Path(self.source_path)
        return (path.parent.name if path.stem == "nep" else path.stem)[:80]


@dataclass(frozen=True)
class ModelSnapshot:
    """Verified local model artifact stored in the content-addressed library."""

    artifact: ModelArtifactInfo
    content_hash: str
    source_path: str
    data: bytes


def adapter_or_none(model: Mapping[str, Any] | str | None) -> ModelAdapter | None:
    """Return the registered adapter for a model mapping or type string, or ``None``."""
    model_type = model.get("model_type") if isinstance(model, Mapping) else model
    try:
        return get_model_adapter(model_type or "NEP")
    except ValueError:
        return None


def model_capabilities(model: Mapping[str, Any]) -> ModelCapabilities:
    """Resolve :class:`ModelCapabilities` for any persisted or in-memory model record."""
    model_type = model.get("model_type") or "NEP"
    adapter = adapter_or_none(model_type)
    if adapter is None:
        kind = str(model.get("model_kind") or "")
        return ModelCapabilities(
            model_kind=kind,
            elements=tuple(model.get("elements") or ()),
            is_spin="spin" in kind.lower(),
            supports_live_energy=False,
            supports_live_descriptors=False,
            supports_relaxation=False,
            supports_reference_free_diagnostic=False,
            model_type=str(model_type),
        )
    return adapter.capabilities_for_model(model)


def coerce_model_draft(
    path: str | Path | ModelDraft,
    *,
    model_type: str | None = None,
    elements: Iterable[str] | None = None,
    model_kind: str = "",
) -> ModelDraft:
    """Normalise a local path or existing :class:`ModelDraft` with optional metadata overrides."""
    if isinstance(path, ModelDraft):
        if model_type is not None or elements is not None or model_kind:
            return ModelDraft(
                path.data,
                path.source_path,
                model_type=model_type if model_type is not None else path.model_type,
                model_kind=model_kind or path.model_kind,
                elements=tuple(elements) if elements is not None else path.elements,
            )
        return path
    return ModelDraft.from_file(
        path,
        model_type=model_type,
        elements=elements,
        model_kind=model_kind,
    )


def resolve_local_model_path(
    source: str | Path | None,
    *,
    model_type: str | None = None,
) -> tuple[ModelAdapter, Path]:
    """Resolve a local model file or directory for ``model_type`` through its adapter."""
    adapter = get_model_adapter(model_type or "NEP")
    source_text = str(source) if source else ""
    if not source_text or "://" in source_text:
        if adapter.model_type.upper() == "NEP":
            raise ValueError("Provide a local NEP file or a directory containing nep.txt.")
        raise ValueError(f"Provide a local {adapter.model_type} model file or directory.")
    path = Path(source_text).expanduser()
    if path.is_dir():
        discovered = adapter.find_model_files(path)
        if discovered:
            path = discovered[0]
        elif adapter.model_type.upper() == "NEP":
            path = path / "nep.txt"
        else:
            raise ValueError(f"No {adapter.model_type} model file found in {path}.")
    return adapter, path.resolve()


def fingerprint_model_file(
    source: str | Path,
    *,
    model_type: str | None = None,
    elements: Iterable[str] | None = None,
    model_kind: str = "",
) -> ModelArtifactInfo:
    """Read and inspect a local model artifact without writing to the library."""
    adapter, resolved_path = resolve_local_model_path(source, model_type=model_type)
    data = resolved_path.read_bytes()
    return inspect_model_bytes(
        data,
        model_type=adapter.model_type,
        source_path=str(resolved_path),
        elements=tuple(elements) if elements is not None else None,
        model_kind=model_kind,
    )


def snapshot_model_draft(library: Library, draft: ModelDraft) -> ModelSnapshot:
    """Inspect ``draft`` bytes and persist them immutably in ``library``."""
    artifact = inspect_model_bytes(
        draft.data,
        model_type=draft.model_type,
        source_path=draft.source_path,
        elements=draft.elements,
        model_kind=draft.model_kind,
    )
    digest = library.put_bytes(draft.data)
    return ModelSnapshot(
        artifact=artifact,
        content_hash=digest,
        source_path=draft.source_path,
        data=draft.data,
    )


def snapshot_model_path(
    library: Library,
    source: str | Path,
    *,
    model_type: str | None = None,
    elements: Iterable[str] | None = None,
    model_kind: str = "",
) -> ModelSnapshot:
    """Resolve, inspect, and persist a local model file into ``library``."""
    adapter, resolved_path = resolve_local_model_path(source, model_type=model_type)
    data = resolved_path.read_bytes()
    artifact = inspect_model_bytes(
        data,
        model_type=adapter.model_type,
        source_path=str(resolved_path),
        elements=tuple(elements) if elements is not None else None,
        model_kind=model_kind,
    )
    digest = library.put_bytes(data)
    return ModelSnapshot(
        artifact=artifact,
        content_hash=digest,
        source_path=str(resolved_path),
        data=data,
    )


def try_snapshot_model_for_db(
    db_path: Path | None,
    source: str | Path | None,
    *,
    model_type: str | None = None,
    elements: Iterable[str] | None = None,
    model_kind: str = "",
) -> ModelSnapshot | None:
    """Best-effort snapshot into the co-located validation library for ``db_path``.

    Returns ``None`` when ``db_path`` is not backed by a library directory or
    when ``source`` is missing, remote, or not yet self-describing.
    """
    if db_path is None or not source:
        return None
    library_root = Path(db_path).parent
    if not (library_root / "library.json").is_file():
        return None
    try:
        library = Library(library_root, create=False)
        return snapshot_model_path(
            library,
            source,
            model_type=model_type,
            elements=elements,
            model_kind=model_kind,
        )
    except (OSError, ValueError):
        return None


def build_model_version(
    *,
    name: str,
    model_type: str,
    model_path: str | Path | None,
    project_id: int | None,
    snapshot: ModelSnapshot | None = None,
    notes: str = "",
    parent_id: int | None = None,
    data_size: int | None = None,
    energy: float | None = None,
    force: float | None = None,
    virial: float | None = None,
    dataset_ref: dict[str, Any] | None = None,
    auto_captured: bool = False,
    tags: Iterable[Any] | None = None,
    id: int | None = None,
) -> ModelVersion:
    """Construct a normalized :class:`ModelVersion` ORM instance from shared fields."""
    if isinstance(model_path, Path):
        normalized_path: str | None = model_path.as_posix()
    else:
        normalized_path = model_path
    kwargs: dict[str, Any] = {
        "name": name,
        "project_id": project_id,
        "model_type": snapshot.artifact.model_type if snapshot is not None else model_type,
        "model_path": normalized_path,
        "notes": notes,
        "parent_id": parent_id,
        "data_size": data_size,
        "energy": energy,
        "force": force,
        "virial": virial,
        "content_hash": snapshot.content_hash if snapshot is not None else None,
        "model_kind": snapshot.artifact.model_kind if snapshot is not None else "",
        "elements": list(snapshot.artifact.elements) if snapshot is not None else [],
        "source_path": snapshot.source_path if snapshot is not None else "",
        "dataset_ref": dataset_ref if dataset_ref is not None else {},
        "auto_captured": auto_captured,
    }
    if id is not None:
        kwargs["id"] = id
    if tags is not None:
        kwargs["tags"] = set(tags)
    return ModelVersion(**kwargs)


def apply_snapshot_to_model_row(row: ModelVersion, snapshot: ModelSnapshot) -> ModelVersion:
    """Attach an immutable library snapshot to an existing un-snapshotted row in place."""
    row.model_type = snapshot.artifact.model_type
    row.content_hash = snapshot.content_hash
    row.model_kind = snapshot.artifact.model_kind
    row.elements = list(snapshot.artifact.elements)
    row.source_path = snapshot.source_path
    return row


def inbox_project_id(session) -> int:
    project = session.scalars(select(Project).where(Project.name == INBOX_PROJECT)).first()
    if project is None:
        project = Project(name=INBOX_PROJECT, notes="Models captured without an explicit project.")
        session.add(project)
        session.flush()
    return project.id


def find_model_row_by_hash(
    session,
    digest: str,
    *,
    project_id: int | None = None,
    filter_project: bool = False,
    preferred_id: int | None = None,
) -> ModelVersion | None:
    """Find a deduplicated ``ModelVersion`` row by ``content_hash``."""
    query = select(ModelVersion).where(ModelVersion.content_hash == digest)
    if filter_project:
        if project_id is None:
            query = query.where(ModelVersion.project_id.is_(None))
        else:
            query = query.where(ModelVersion.project_id == project_id)
    order_clauses = []
    if preferred_id is not None:
        order_clauses.append((ModelVersion.id == preferred_id).desc())
    order_clauses.extend((ModelVersion.project_id.is_(None), ModelVersion.id))
    return session.scalars(query.order_by(*order_clauses)).first()


def capture_model_in_session(
    session,
    library: Library,
    draft: ModelDraft,
    *,
    project_id: int | None,
    name: str,
    auto: bool,
    dataset_ref: dict[str, Any] | None = None,
    notes: str = "",
    temporary: bool = False,
) -> ModelVersion:
    """Deduplicate bytes globally and upsert a ``ModelVersion`` within the target project."""
    path = Path(draft.source_path)
    snapshot = snapshot_model_draft(library, draft)
    digest = snapshot.content_hash
    if project_id is not None and session.get(Project, project_id) is None:
        raise ValueError(f"Project {project_id} not found")
    target_project = None if temporary else (project_id or inbox_project_id(session))
    row = find_model_row_by_hash(
        session,
        digest,
        project_id=target_project,
        filter_project=not temporary,
    )
    if row is None and not temporary:
        # Promote the temporary record in place so existing runs keep their identity.
        row = find_model_row_by_hash(session, digest, project_id=None, filter_project=True)
        if row is not None:
            row.project_id = target_project
    if row is None:
        default_name = path.parent.name if path.stem == "nep" else path.stem
        row = build_model_version(
            name=(name.strip() or default_name or path.name)[:80],
            project_id=target_project,
            model_type=snapshot.artifact.model_type,
            model_path=str(path),
            snapshot=snapshot,
            notes=notes,
            dataset_ref=dataset_ref or {},
            auto_captured=True if temporary else auto,
        )
        session.add(row)
    else:
        row.last_seen_at = utcnow()
        if not auto and not temporary:
            row.auto_captured = False
        if name.strip() and not temporary:
            row.name = name.strip()[:80]
        if dataset_ref and not row.dataset_ref:
            row.dataset_ref = dataset_ref
    session.flush()
    return row


def capture_model(
    db,
    library: Library,
    path: str | Path | ModelDraft,
    *,
    name: str = "",
    dataset_path: str | Path | None = None,
    auto: bool = True,
    project_id: int | None = None,
    notes: str = "",
    temporary: bool = False,
    model_type: str | None = None,
    elements: Iterable[str] | None = None,
    model_kind: str = "",
) -> dict[str, Any]:
    """Deduplicate bytes globally, version records within the chosen project."""
    draft = coerce_model_draft(path, model_type=model_type, elements=elements, model_kind=model_kind)
    dataset_ref = FileRef.of(dataset_path).to_dict() if (dataset_path and Path(dataset_path).is_file()) else {}
    with db.write_session() as session:
        row = capture_model_in_session(
            session,
            library,
            draft,
            project_id=project_id,
            name=name,
            auto=auto,
            dataset_ref=dataset_ref,
            notes=notes,
            temporary=temporary,
        )
        return serialize_record(row)


def record_imported_accuracy(session, row: ModelVersion | None, summary: Mapping[str, Any]) -> None:
    if row is None or row.content_hash != summary.get("model_sha256"):
        raise ValueError("Imported output statistics do not match the saved model snapshot.")
    metrics = summary.get("metrics", {})
    status = summary.get("status")
    if status not in {"verified", "unverified"} or not finite_metrics(metrics):
        raise ValueError("No usable existing-output statistics are available for this model.")
    event = Event(entity_type="model_version", entity_id=row.id, action="import_accuracy", payload_json=dict(summary))
    session.add(event)
    session.flush()
    if status == "unverified" and (row.accuracy_source or {}).get("status") == "verified":
        return
    row.energy = metrics.get("energy_rmse")
    row.force = metrics.get("force_rmse")
    row.virial = metrics.get("virial_rmse")
    row.accuracy_source = {"event_id": event.id, "group": summary.get("group"), "status": status}


def save_model(
    db,
    library: Library,
    draft: ModelDraft | str | Path,
    *,
    project_name: str,
    name: str,
    accuracy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Explicitly save to a chosen project; other project associations stay unchanged."""
    project_name, name = project_name.strip(), name.strip()
    if not project_name or not name or len(project_name) > 200 or len(name) > 80:
        raise ValueError("Choose a project and a version name (up to 80 characters).")
    if not isinstance(draft, ModelDraft):
        draft = ModelDraft.from_file(draft)
    with db.write_session() as session:
        project = session.scalars(select(Project).where(Project.name == project_name)).first()
        if project is None:
            project = Project(name=project_name)
            session.add(project)
            session.flush()
        row = capture_model_in_session(session, library, draft, project_id=project.id, name=name, auto=False)
        if accuracy is not None:
            record_imported_accuracy(session, row, accuracy)
        return serialize_record(row)


def save_imported_accuracy(db, model_id: int, summary: Mapping[str, Any]) -> dict[str, Any]:
    with db.write_session() as session:
        row = session.get(ModelVersion, model_id)
        record_imported_accuracy(session, row, summary)
        return serialize_record(row)


def get_imported_accuracy(db, model_id: int) -> dict[str, Any]:
    with db.session() as session:
        row = session.get(ModelVersion, model_id)
        if row is None or not row.accuracy_source:
            return {}
        event = session.get(Event, row.accuracy_source["event_id"])
        return dict(event.payload_json) if event else {}


def list_projects(db) -> list[dict[str, Any]]:
    with db.session() as session:
        return [serialize_record(row) for row in session.scalars(select(Project).order_by(Project.name))]


def load_models_and_projects(session) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    """Return ordered model records and ``{project_id: name}`` inside an existing session."""
    models = {
        row.id: serialize_record(row)
        for row in session.scalars(
            select(ModelVersion).order_by(ModelVersion.last_seen_at.desc(), ModelVersion.id.desc())
        )
    }
    project_names = {row.id: row.name for row in session.scalars(select(Project))}
    return models, project_names


def find_model_by_hash(db, digest: str, *, preferred_id: int | None = None) -> dict[str, Any] | None:
    with db.session() as session:
        row = find_model_row_by_hash(session, digest, preferred_id=preferred_id)
        return serialize_record(row) if row is not None else None


def find_model_by_file(db, path: str | Path) -> dict[str, Any] | None:
    """Return the captured version whose bytes equal ``path`` right now, if any."""
    try:
        digest = sha256_bytes(Path(path).read_bytes())
    except OSError:
        return None
    return find_model_by_hash(db, digest)


def get_model(db, model_id: int) -> dict[str, Any]:
    with db.session() as session:
        row = session.get(ModelVersion, model_id)
        if row is None:
            raise ValueError(f"Unknown model version: {model_id}")
        return serialize_record(row)


def list_models(db, *, starred_only: bool = False) -> list[dict[str, Any]]:
    with db.session() as session:
        query = select(ModelVersion).where(ModelVersion.content_hash.is_not(None))
        if starred_only:
            query = query.where(ModelVersion.starred.is_(True))
        query = query.order_by(ModelVersion.last_seen_at.desc(), ModelVersion.id.desc())
        return [serialize_record(row) for row in session.scalars(query)]


def snapshot_registered_models(db, library: Library) -> dict[int, str]:
    """Attach snapshots to explicitly registered local model entries in place."""
    unavailable: dict[int, str] = {}
    with db.write_session() as session:
        rows = session.scalars(
            select(ModelVersion).where(
                ModelVersion.content_hash.is_(None),
                ModelVersion.project_id.is_not(None),
            )
        ).all()
        for row in rows:
            try:
                existing_elements = tuple(row.elements) if row.elements else None
                snapshot = snapshot_model_path(
                    library,
                    row.model_path or "",
                    model_type=row.model_type,
                    elements=existing_elements,
                    model_kind=row.model_kind or "",
                )
            except (OSError, ValueError) as error:
                unavailable[row.id] = str(error)
                continue
            apply_snapshot_to_model_row(row, snapshot)
        session.commit()
    return unavailable


def star_model(db, model_id: int, starred: bool = True, *, expected_hash: str | None = None) -> None:
    with db.write_session() as session:
        row = session.get(ModelVersion, model_id)
        if row is None or (expected_hash is not None and row.content_hash != expected_hash):
            raise ValueError(f"Unknown model version: {model_id}")
        if row.project_id is None:
            raise ValueError("Save this temporary model to a project first.")
        row.starred = starred
        if starred:
            row.auto_captured = False


def open_model_file(db, library: Library, model_id: int) -> Path:
    model = get_model(db, model_id)
    if not model["content_hash"]:
        raise ValueError("This model version has no snapshot; capture its nep.txt first.")
    return library.open_object(model["content_hash"])


def collect_garbage(db, library: Library, *, older_than_days: int = 30, dry_run: bool = True) -> dict[str, Any]:
    """Forget stale auto-captured versions and delete unreferenced library files.

    Starred models, baselines and manually captured models are never removed.
    """
    from NepTrainKit.core.dataset.services import preserve_shared_model_runs

    cutoff = utcnow() - dt.timedelta(days=older_than_days)
    with db.write_session() as session:
        baselines = set(
            session.scalars(
                select(BenchmarkSuite.baseline_model_id).where(BenchmarkSuite.baseline_model_id.is_not(None))
            )
        )
        stale = [
            row
            for row in session.scalars(
                select(ModelVersion).where(
                    ModelVersion.auto_captured.is_(True),
                    ModelVersion.starred.is_(False),
                    ModelVersion.last_seen_at < cutoff,
                )
            )
            if row.id not in baselines and not row.children
        ]
        stale_ids = [row.id for row in stale]
        transfers = preserve_shared_model_runs(session, stale_ids, dry_run=dry_run)
        keep_models = set(
            session.scalars(
                select(ModelVersion.content_hash).where(
                    ModelVersion.content_hash.is_not(None), ModelVersion.id.not_in(stale_ids)
                )
            )
        )
        keep_sets = set(session.scalars(select(BenchmarkSet.object_hash)))
        keep_sets |= set(
            session.scalars(select(StorageRef.content_hash).where(StorageRef.scheme == "cas://"))
        )
        keep_results = set(
            session.scalars(
                select(BenchmarkRun.result_path).where(
                    BenchmarkRun.model_id.not_in(set(stale_ids) - transfers.keys())
                )
            )
        )
        if not dry_run and stale_ids:
            session.execute(delete(BenchmarkRun).where(BenchmarkRun.model_id.in_(stale_ids)))
            for row in stale:
                session.delete(row)
            session.commit()
    with db.write_session() as session:
        # Recheck after pruning: another publisher may have committed in between.
        keep = keep_models | keep_sets
        if not dry_run:
            keep.update(session.scalars(select(ModelVersion.content_hash)))
            keep.update(session.scalars(select(BenchmarkSet.object_hash)))
            keep.update(session.scalars(select(StorageRef.content_hash).where(StorageRef.scheme == "cas://")))
            keep_results.update(session.scalars(select(BenchmarkRun.result_path)))
        orphan_objects = [(digest, path) for digest, path in library.iter_objects() if digest not in keep]
        orphan_results = [
            path
            for path in library.results_dir.glob("*.json")
            if f"results/{path.name}" not in keep_results
        ]
        freed = sum(path.stat().st_size for _, path in orphan_objects) + sum(
            path.stat().st_size for path in orphan_results
        )
        if not dry_run:
            for digest, _ in orphan_objects:
                library.delete_object(digest)
            for path in orphan_results:
                path.unlink(missing_ok=True)
        return {
            "models": len(stale_ids),
            "objects": len(orphan_objects),
            "results": len(orphan_results),
            "bytes": freed,
            "dry_run": dry_run,
        }


__all__ = [
    "INBOX_PROJECT",
    "ModelDraft",
    "ModelRemovedDuringValidation",
    "ModelSnapshot",
    "adapter_or_none",
    "apply_snapshot_to_model_row",
    "build_model_version",
    "capture_model",
    "capture_model_in_session",
    "coerce_model_draft",
    "collect_garbage",
    "find_model_by_file",
    "find_model_by_hash",
    "find_model_files",
    "find_model_row_by_hash",
    "fingerprint_model_file",
    "get_imported_accuracy",
    "get_model",
    "inbox_project_id",
    "list_models",
    "list_projects",
    "load_models_and_projects",
    "model_capabilities",
    "open_model_file",
    "parse_model_header",
    "record_imported_accuracy",
    "require_run_model",
    "resolve_local_model_path",
    "save_imported_accuracy",
    "save_model",
    "serialize_record",
    "snapshot_model_draft",
    "snapshot_model_path",
    "snapshot_registered_models",
    "star_model",
    "try_snapshot_model_for_db",
    "utcnow",
]
