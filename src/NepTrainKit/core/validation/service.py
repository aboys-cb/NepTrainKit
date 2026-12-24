"""Model capture, benchmark sets, cached evaluation and the scorecard.

Everything here is UI-free so the GUI, the command line and tests share it.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete, select, func

from .adapters import (
    ModelAdapter,
    find_supported_model_files,
    get_model_adapter,
    inspect_model_bytes,
    package_version,
    validate_offline_prediction,
)
from .protocols import headline_metrics_for_set, protocol_for_set

from NepTrainKit.core.dataset.models import (
    BenchmarkRun,
    BenchmarkSet,
    BenchmarkSuite,
    BenchmarkSuiteSet,
    BenchmarkSuiteGroup,
    ModelVersion,
    Project,
    StorageRef,
    Event,
)

from .grouping import eos_frame_groups
from .library import FileRef, Library, get_library, sha256_bytes
from .protocols import FIXED_GEOMETRY, ModelCapabilities, detect_protocol, get_protocol, read_frames
from .protocols.base import unlabelled_copies

INBOX_PROJECT = "Inbox"
SOURCE_KINDS = ("DFT", "Other", "Demo")
DEFAULT_MAX_SET_BYTES = 50 * 1024 * 1024
DEFAULT_TOLERANCE = 0.05


class ModelRemovedDuringValidation(ValueError):
    """The queued version no longer owns this model ID."""

    def __init__(self):
        super().__init__("The model was deleted or replaced before the result could be saved.")


def _run_model(session, model_id, expected_hash=None):
    owner = session.get(ModelVersion, model_id)
    if owner is None or expected_hash is not None and owner.content_hash != expected_hash:
        raise ModelRemovedDuringValidation()
    return owner


class SetTooLargeError(ValueError):
    """Raised so the UI can ask whether to copy a large file anyway."""

    def __init__(self, size: int, limit: int):
        super().__init__(f"Benchmark file is {size / 1e6:.1f} MB (limit {limit / 1e6:.0f} MB).")
        self.size = size
        self.limit = limit


class SetRejectedError(ValueError):
    def __init__(self, issues):
        self.issues = list(issues)
        super().__init__("; ".join(issue.message for issue in self.issues))


def parse_model_header(data: bytes) -> tuple[str, tuple[str, ...]]:
    """Return (model kind, elements) from the first line of a NEP ``nep.txt``."""
    artifact = get_model_adapter("NEP").inspect_bytes(data)
    return artifact.model_kind, artifact.elements


def find_model_files(path: str | Path, *, model_type: str | None = None) -> list[Path]:
    """Recognise local model files through the registered adapter registry."""
    return find_supported_model_files(path, model_type=model_type)


def _record(row) -> dict:
    result = {column.name: getattr(row, column.name) for column in row.__table__.columns}
    for key, value in result.items():
        if isinstance(value, dt.datetime):
            result[key] = value.isoformat(timespec="seconds") + "Z"
    return result


def _now() -> dt.datetime:
    return dt.datetime.utcnow()


_package_version = package_version


def _default_nep_predictor(model_path: Path, backend: str):
    return get_model_adapter("NEP").create_predictor(model_path, backend)


_nep_predictor = _default_nep_predictor


class _OfflineLiveInferenceGuard:
    """Invoke the adapter's offline error only when cached predictions are absent."""

    def __init__(self, adapter: ModelAdapter, model_path: Path, backend: str):
        self._adapter = adapter
        self._model_path = model_path
        self._backend = backend

    def predict(self, structures):
        return self._adapter.create_predictor(self._model_path, self._backend)


class _StaticPredictionProvider:
    """Supply validated offline prediction arrays to :class:`CachedPrediction`."""

    def __init__(self, prediction):
        self._prediction = prediction

    def predict(self, structures):
        return self._prediction


def compare(
    value: float | None, baseline: float | None, better: str, tolerance: float, abs_tolerance: float = 0.0
) -> str | None:
    """``better`` / ``worse`` / ``same`` relative to the baseline value.

    Differences within ``tolerance`` of the baseline, or within ``abs_tolerance``
    in the metric's own unit, are ``same``.
    """
    if better == "none" or value is None or baseline is None or not math.isfinite(value) or not math.isfinite(baseline):
        return None
    if better == "closer-to-zero":
        value, baseline, better = abs(value), abs(baseline), "lower"
    scale = max(abs(baseline), 1e-12)
    if abs(value - baseline) <= max(tolerance * scale, abs_tolerance):
        return "same"
    improved = value < baseline if better == "lower" else value > baseline
    return "better" if improved else "worse"


def _finite_metrics(metrics: dict) -> bool:
    values = [value for value in metrics.values() if value is not None]
    return bool(values) and all(math.isfinite(value) for value in values)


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


@dataclass
class ValidationService:
    library: Library | None = None
    predictor_factory: Callable[[Path, str], object] | None = None
    backend: str = "auto"

    def __post_init__(self):
        self.library = self.library or get_library()
        self.db = self.library.database
        self.predictor_factory = self.predictor_factory or _nep_predictor
        self._temporary_suites = {}
        self._temporary_sets = {}
        self._temporary_data = {}
        self._temporary_runs = {}
        self._temporary_results = {}
        self._accuracy_view_cache = {}
        self._plot_series_cache = {}

    # -- models ---------------------------------------------------------------
    def _inbox_project_id(self, session) -> int:
        project = session.scalars(select(Project).where(Project.name == INBOX_PROJECT)).first()
        if project is None:
            project = Project(name=INBOX_PROJECT, notes="Models captured without an explicit project.")
            session.add(project)
            session.flush()
        return project.id

    def capture_model(
        self,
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
    ) -> dict:
        """Deduplicate bytes globally, version records within the chosen project.

        Temporary validation has no project and can reuse any saved association.
        """
        if isinstance(path, ModelDraft):
            if model_type is not None or elements is not None or model_kind:
                draft = ModelDraft(
                    path.data,
                    path.source_path,
                    model_type=model_type if model_type is not None else path.model_type,
                    model_kind=model_kind or path.model_kind,
                    elements=tuple(elements) if elements is not None else path.elements,
                )
            else:
                draft = path
        else:
            draft = ModelDraft.from_file(
                path,
                model_type=model_type,
                elements=elements,
                model_kind=model_kind,
            )
        dataset_ref = {}
        if dataset_path and Path(dataset_path).is_file():
            dataset_ref = FileRef.of(dataset_path).to_dict()
        with self.db.write_session() as session:
            row = self._capture_model(session, draft, project_id=project_id, name=name, auto=auto,
                                      dataset_ref=dataset_ref, notes=notes, temporary=temporary)
            return _record(row)

    def _capture_model(self, session, draft, *, project_id, name, auto, dataset_ref=None, notes="", temporary=False):
        path = Path(draft.source_path)
        artifact = inspect_model_bytes(
            draft.data,
            model_type=draft.model_type,
            source_path=draft.source_path,
            elements=draft.elements,
            model_kind=draft.model_kind,
        )
        digest = self.library.put_bytes(draft.data)
        if project_id is not None and session.get(Project, project_id) is None:
            raise ValueError(f"Project {project_id} not found")
        target_project = None if temporary else (project_id or self._inbox_project_id(session))
        query = select(ModelVersion).where(ModelVersion.content_hash == digest)
        if not temporary:
            query = query.where(ModelVersion.project_id == target_project)
        row = session.scalars(query.order_by(ModelVersion.project_id.is_(None), ModelVersion.id)).first()
        if row is None and not temporary:
            # Promote the temporary record in place so existing runs keep their identity.
            row = session.scalars(select(ModelVersion).where(
                ModelVersion.content_hash == digest, ModelVersion.project_id.is_(None)
            )).first()
            if row is not None:
                row.project_id = target_project
        if row is None:
            default_name = path.parent.name if path.stem == "nep" else path.stem
            row = ModelVersion(
                name=(name.strip() or default_name or path.name)[:80],
                project_id=target_project,
                model_type=artifact.model_type,
                model_path=str(path),
                notes=notes,
                content_hash=digest,
                model_kind=artifact.model_kind,
                elements=list(artifact.elements),
                source_path=str(path),
                dataset_ref=dataset_ref or {},
                auto_captured=True if temporary else auto,
            )
            session.add(row)
        else:
            row.last_seen_at = _now()
            if not auto and not temporary:
                row.auto_captured = False
            if name.strip() and not temporary:
                row.name = name.strip()[:80]
            if dataset_ref and not row.dataset_ref:
                row.dataset_ref = dataset_ref
        session.flush()
        return row

    def save_model(self, draft: ModelDraft, *, project_name: str, name: str, accuracy: dict | None = None) -> dict:
        """Explicitly save to a chosen project; other project associations stay unchanged."""
        project_name, name = project_name.strip(), name.strip()
        if not project_name or not name or len(project_name) > 200 or len(name) > 80:
            raise ValueError("Choose a project and a version name (up to 80 characters).")
        if not isinstance(draft, ModelDraft):
            draft = ModelDraft.from_file(draft)
        with self.db.write_session() as session:
            project = session.scalars(select(Project).where(Project.name == project_name)).first()
            if project is None:
                project = Project(name=project_name)
                session.add(project)
                session.flush()
            row = self._capture_model(session, draft, project_id=project.id, name=name, auto=False)
            if accuracy is not None:
                self._record_imported_accuracy(session, row, accuracy)
            return _record(row)

    @staticmethod
    def _record_imported_accuracy(session, row, summary):
        if row is None or row.content_hash != summary.get("model_sha256"):
            raise ValueError("Imported output statistics do not match the saved model snapshot.")
        metrics = summary.get("metrics", {})
        status = summary.get("status")
        if status not in {"verified", "unverified"} or not _finite_metrics(metrics):
            raise ValueError("No usable existing-output statistics are available for this model.")
        event = Event(entity_type="model_version", entity_id=row.id, action="import_accuracy", payload_json=summary)
        session.add(event)
        session.flush()
        if status == "unverified" and (row.accuracy_source or {}).get("status") == "verified":
            return
        row.energy = metrics.get("energy_rmse")
        row.force = metrics.get("force_rmse")
        row.virial = metrics.get("virial_rmse")
        row.accuracy_source = {"event_id": event.id, "group": summary.get("group"), "status": status}

    def save_imported_accuracy(self, model_id: int, summary: dict) -> dict:
        """Archive the output summary and update the preferred registered precision."""
        with self.db.write_session() as session:
            row = session.get(ModelVersion, model_id)
            self._record_imported_accuracy(session, row, summary)
            return _record(row)

    def imported_accuracy(self, model_id: int) -> dict:
        with self.db.session() as session:
            row = session.get(ModelVersion, model_id)
            if row is None or not row.accuracy_source:
                return {}
            event = session.get(Event, row.accuracy_source["event_id"])
            return dict(event.payload_json) if event else {}

    def projects(self) -> list[dict]:
        with self.db.session() as session:
            return [_record(row) for row in session.scalars(select(Project).order_by(Project.name))]

    def find_model_by_hash(self, digest: str, *, preferred_id: int | None = None) -> dict | None:
        with self.db.session() as session:
            row = session.scalars(select(ModelVersion).where(ModelVersion.content_hash == digest)
                                  .order_by((ModelVersion.id == preferred_id).desc(),
                                            ModelVersion.project_id.is_(None), ModelVersion.id)).first()
            return _record(row) if row is not None else None

    def find_model_by_file(self, path: str | Path) -> dict | None:
        """Return the captured version whose bytes equal ``path`` right now, if any."""
        try:
            digest = sha256_bytes(Path(path).read_bytes())
        except OSError:
            return None
        return self.find_model_by_hash(digest)

    def get_model(self, model_id: int) -> dict:
        with self.db.session() as session:
            row = session.get(ModelVersion, model_id)
            if row is None:
                raise ValueError(f"Unknown model version: {model_id}")
            return _record(row)

    def models(self, *, starred_only: bool = False) -> list[dict]:
        with self.db.session() as session:
            query = select(ModelVersion).where(ModelVersion.content_hash.is_not(None))
            if starred_only:
                query = query.where(ModelVersion.starred.is_(True))
            query = query.order_by(ModelVersion.last_seen_at.desc(), ModelVersion.id.desc())
            return [_record(row) for row in session.scalars(query)]

    def snapshot_registered_models(self) -> dict[int, str]:
        """Attach snapshots to explicitly registered local model entries in place.

        Existing snapshots remain immutable. A missing/remote/invalid path remains
        a project entry, with a reason it cannot yet appear in validation.
        """
        unavailable = {}
        with self.db.write_session() as session:
            rows = session.scalars(select(ModelVersion).where(
                ModelVersion.content_hash.is_(None), ModelVersion.project_id.is_not(None)
            )).all()
            for row in rows:
                try:
                    adapter = get_model_adapter(row.model_type)
                    source = row.model_path or ""
                    if not source or "://" in source:
                        if adapter.model_type.upper() == "NEP":
                            raise ValueError("Provide a local NEP file or a directory containing nep.txt.")
                        raise ValueError(f"Provide a local {adapter.model_type} model file or directory.")
                    path = Path(source).expanduser()
                    if path.is_dir():
                        discovered = adapter.find_model_files(path)
                        if discovered:
                            path = discovered[0]
                        elif adapter.model_type.upper() == "NEP":
                            path = path / "nep.txt"
                        else:
                            raise ValueError(f"No {adapter.model_type} model file found in {path}.")
                    resolved_path = path.resolve()
                    data = resolved_path.read_bytes()
                    existing_elements = tuple(row.elements) if row.elements else None
                    artifact = inspect_model_bytes(
                        data,
                        model_type=adapter.model_type,
                        source_path=str(resolved_path),
                        elements=existing_elements,
                        model_kind=row.model_kind or "",
                    )
                    digest = self.library.put_bytes(data)
                except (OSError, ValueError) as error:
                    unavailable[row.id] = str(error)
                    continue
                row.model_type = artifact.model_type
                row.content_hash = digest
                row.model_kind = artifact.model_kind
                row.elements = list(artifact.elements)
                row.source_path = str(resolved_path)
            session.commit()
        return unavailable

    def star_model(self, model_id: int, starred: bool = True, *, expected_hash: str | None = None) -> None:
        with self.db.write_session() as session:
            row = session.get(ModelVersion, model_id)
            if row is None or (expected_hash is not None and row.content_hash != expected_hash):
                raise ValueError(f"Unknown model version: {model_id}")
            if row.project_id is None:
                raise ValueError("Save this temporary model to a project first.")
            row.starred = starred
            if starred:
                row.auto_captured = False

    def model_file(self, model_id: int) -> Path:
        model = self.get_model(model_id)
        if not model["content_hash"]:
            raise ValueError("This model version has no snapshot; capture its nep.txt first.")
        return self.library.open_object(model["content_hash"])

    @staticmethod
    def capabilities(model: dict) -> ModelCapabilities:
        model_type = model.get("model_type") or "NEP"
        try:
            adapter = get_model_adapter(model_type)
        except ValueError:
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

    # -- benchmark sets -------------------------------------------------------
    def import_set(
        self,
        path: str | Path,
        *,
        name: str,
        provenance: dict,
        protocol: str | None = None,
        max_bytes: int = DEFAULT_MAX_SET_BYTES,
        allow_large: bool = False,
        expected_hash: str | None = None,
        analysis: dict | None = None,
    ) -> dict:
        """Seal an EXTXYZ with optional provenance; never infer that labels are DFT."""
        return self._import_sets(
            path, name=name, provenance=provenance, protocol=protocol,
            max_bytes=max_bytes, allow_large=allow_large, expected_hash=expected_hash, analysis=analysis,
        )[0]

    def import_eos_groups(
        self, path: str | Path, *, name: str, provenance: dict,
        group_field: str, group_names: list[str],
        max_bytes: int = DEFAULT_MAX_SET_BYTES, allow_large: bool = False,
        expected_hash: str | None = None,
    ) -> list[dict]:
        """Seal selected scans atomically, keeping the original file and frame indices."""
        if not group_field or not group_names or len(set(group_names)) != len(group_names):
            raise ValueError("Choose a grouping field and at least one distinct EOS group.")
        return self._import_sets(
            path, name=name, provenance=provenance, protocol="eos",
            max_bytes=max_bytes, allow_large=allow_large,
            group_field=group_field, group_names=group_names, expected_hash=expected_hash,
        )

    def _import_sets(
        self, path, *, name, provenance, protocol, max_bytes, allow_large,
        group_field=None, group_names=None, expected_hash=None, analysis=None, prepare_only=False,
    ) -> list[dict]:
        if not name.strip():
            raise ValueError("A benchmark set needs a name.")
        if provenance.get("source_kind") and provenance["source_kind"] not in SOURCE_KINDS:
            raise ValueError(f"Declare the reference source kind: one of {', '.join(SOURCE_KINDS)}.")
        path = Path(path).expanduser().resolve()
        size = path.stat().st_size
        if size > max_bytes and not allow_large:
            raise SetTooLargeError(size, max_bytes)
        data = path.read_bytes()
        if expected_hash is not None and sha256_bytes(data) != expected_hash:
            raise ValueError("The reference file changed. Load it again and review the new curve.")
        frames = read_frames(data)
        if protocol is None:
            ranked = detect_protocol(frames)
            if not ranked:
                raise ValueError("No validation protocol recognises this file.")
            chosen = ranked[0][1]
        else:
            chosen = get_protocol(protocol, analysis=analysis)
        if analysis is not None and chosen.kind != "response":
            raise ValueError("Analysis settings require the reference response protocol.")
        if group_field is None:
            selections = [(name.strip(), frames, None)]
        else:
            groups = eos_frame_groups(frames, group_field)
            if any(group not in groups for group in group_names):
                raise ValueError("A selected EOS group is no longer present in the file.")
            selections = [
                (f"{name.strip()} / {group}", [frames[i] for i in groups[group]],
                 {"field": group_field, "value": group, "indices": groups[group]})
                for group in group_names
            ]
        # Validate every selected group before writing any benchmark records.
        prepared = []
        for set_name, subset, selection in selections:
            issues = chosen.check(subset)
            if any(issue.level == "error" for issue in issues):
                raise SetRejectedError([issue for issue in issues if issue.level == "error"])
            summary = chosen.summarize_reference(subset)
            summary["warnings"] = [issue.message for issue in issues if issue.level == "warning"]
            elements = sorted({symbol for atoms in subset for symbol in atoms.get_chemical_symbols()})
            prepared.append((set_name, summary, elements, selection))
        source_ref = FileRef.of(path).to_dict()
        clean_provenance = {key: value for key, value in sorted(provenance.items()) if value not in ("", None)}
        package = dict(data=data, chosen=chosen, prepared=prepared, source_ref=source_ref, clean_provenance=clean_provenance)
        if prepare_only:
            return package
        with self.db.write_session() as session:
            records = self._seal_references(session, package)
            session.commit()
            return [_record(row) for row in records]

    def _seal_references(self, session, package):
        data, chosen, prepared, source_ref, clean_provenance = (package[key] for key in
            ('data', 'chosen', 'prepared', 'source_ref', 'clean_provenance'))
        object_hash = self.library.put_bytes(data)
        records = []
        for set_name, summary, elements, selection in prepared:
            identity = [object_hash, chosen.kind, chosen.version, clean_provenance]
            reference = dict(source_ref)
            if chosen.kind == "response":
                reference["analysis"] = chosen.spec.to_dict()
                identity.append(reference["analysis"])
            if selection is not None:
                identity.append(selection)
                reference["eos_group"] = selection
            key = sha256_bytes(json.dumps(identity, sort_keys=True).encode())
            row = session.get(BenchmarkSet, key)
            if row is None:
                row = BenchmarkSet(
                    id=key, name=set_name, protocol=chosen.kind,
                    protocol_version=chosen.version, object_hash=object_hash,
                    source_ref=reference, elements=elements,
                    provenance=clean_provenance, summary=summary,
                )
                session.add(row)
                session.flush()
            records.append(row)
        return records

    def import_reference_batch(self, entries, *, suite_name=None, group_by_directory=False):
        """Seal each source and attach all its items to the requested suite in one transaction."""
        packages = [self._import_sets(entry['path'], name=entry['name'], provenance=entry.get('provenance', {}),
                    protocol=entry['protocol'], analysis=entry.get('analysis'), expected_hash=entry['expected_hash'],
                    group_field=entry.get('group_field'), group_names=entry.get('group_names'),
                    max_bytes=DEFAULT_MAX_SET_BYTES, allow_large=entry.get('allow_large', False), prepare_only=True)
                    for entry in entries]
        if not packages:
            raise ValueError("Select at least one reference dataset.")
        with self.db.write_session() as session:
            suite = None
            if suite_name is not None:
                name = suite_name.strip()
                if not name:
                    raise ValueError("Choose or name a validation plan.")
                suite = session.scalar(select(BenchmarkSuite).where(BenchmarkSuite.name == name))
                if suite is None:
                    suite = BenchmarkSuite(name=name)
                    session.add(suite)
                    session.flush()
            rows, folder_members = [], {}
            for package in packages:
                members = self._seal_references(session, package)
                rows.extend(members)
                if group_by_directory and suite is not None:
                    folder = Path(package["source_ref"]["path"]).parent
                    folder_members.setdefault(folder.name or folder.anchor, []).extend(row.id for row in members)
            if suite is not None:
                self._add_to_suite(session, suite.id, [row.id for row in rows])
                for row in rows:
                    row.archived = False
                for name, ids in folder_members.items():
                    group = self._get_or_create_group(session, suite.id, name)
                    for link in self._suite_links(session, suite.id, ids):
                        link.group_id = group.id
            return [_record(row) for row in rows]

    def get_set(self, set_id: str) -> dict:
        if set_id in self._temporary_sets:
            return dict(self._temporary_sets[set_id])
        with self.db.session() as session:
            row = session.get(BenchmarkSet, set_id)
            if row is None:
                raise ValueError(f"Unknown benchmark set: {set_id}")
            return _record(row)

    def sets(self, *, protocol: str | None = None, include_archived: bool = False) -> list[dict]:
        with self.db.session() as session:
            query = select(BenchmarkSet)
            if protocol:
                query = query.where(BenchmarkSet.protocol == protocol)
            if not include_archived:
                query = query.where(BenchmarkSet.archived.is_(False))
            return [_record(row) for row in session.scalars(query.order_by(BenchmarkSet.created_at.desc()))]

    def set_frames(self, set_id: str):
        if set_id in self._temporary_data:
            return read_frames(self._temporary_data[set_id])
        benchmark = self.get_set(set_id)
        frames = read_frames(self.library.open_object(benchmark["object_hash"]).read_bytes())
        selection = (benchmark.get("source_ref") or {}).get("eos_group")
        if selection is not None:
            frames = [frames[index] for index in selection["indices"]]
        return frames

    def matching_sets(self, model_id: int) -> list[dict]:
        """Return the sets whose elements the model covers."""
        elements = set(self.get_model(model_id)["elements"] or ())
        return [item for item in self.sets() if set(item["elements"]) <= elements]

    def create_diagnostic_plan(self, name, experiments, *, temporary=False):
        """Create a saved plan by default; session-only trials require explicit opt-in."""
        from .protocols.diagnostic import encode_experiment
        if not name.strip() or not experiments:
            raise ValueError("Enter a plan name and select at least one experiment.")
        prepared = []
        protocol = get_protocol("diagnostic")
        for seed, spec in experiments:
            data = encode_experiment(seed, spec)
            frames = read_frames(data)
            digest = sha256_bytes(data)
            summary = protocol.summarize_reference(frames)
            key = "temporary:" + digest
            record = dict(id=key, name=summary["formula"] + " / " + summary["title"],
                          protocol="diagnostic", protocol_version=protocol.version,
                          object_hash=digest, source_ref={}, provenance={}, summary=summary,
                          elements=sorted(set(seed.get_chemical_symbols())), archived=False)
            prepared.append((record, data))
        suite_id = min([0, *self._temporary_suites]) - 1
        suite = dict(id=suite_id, name=name.strip() + " · Temporary", notes="Reference-free diagnostic", baseline_model_id=None,
                     baseline_note="", temporary=True, set_ids=list(dict.fromkeys(r["id"] for r, _ in prepared)))
        existing_keys = set(self._temporary_sets)
        for record, data in prepared:
            self._temporary_sets[record["id"]] = record
            self._temporary_data[record["id"]] = data
        self._temporary_suites[suite_id] = suite
        if temporary:
            return dict(suite)
        try:
            return self.save_diagnostic_plan(suite_id, name)
        finally:
            # Failed saves leave the editor available to retry, not a ghost draft
            # in the selector. Shared data belonging to other trials is untouched.
            self._temporary_suites.pop(suite_id, None)
            for key in suite["set_ids"]:
                if key not in existing_keys:
                    self._temporary_sets.pop(key, None)
                    self._temporary_data.pop(key, None)

    def save_diagnostic_plan(self, suite_id, name):
        """Save as a new plan atomically; existing plans and baselines are never overwritten."""
        if suite_id not in self._temporary_suites or not name.strip():
            raise ValueError("Select a temporary diagnostic plan and enter a new name.")
        records = self.suite_sets(suite_id)
        with self.db.write_session() as session:
            if session.scalars(select(BenchmarkSuite).where(BenchmarkSuite.name == name.strip())).first():
                raise ValueError("A plan with this name already exists; choose a different name.")
            temporary = self._temporary_suite(session, suite_id)
            baseline_id = temporary["baseline_model_id"]
            suite = BenchmarkSuite(name=name.strip(), notes="Reference-free diagnostic", baseline_model_id=baseline_id,
                                   baseline_note=temporary["baseline_note"])
            if baseline_id is not None:
                session.get(ModelVersion, baseline_id).auto_captured = False
            session.add(suite)
            session.flush()
            for index, item in enumerate(records):
                digest = self.library.put_bytes(self._temporary_data[item["id"]])
                key = sha256_bytes(json.dumps([digest, "diagnostic", item["protocol_version"]]).encode())
                if session.get(BenchmarkSet, key) is None:
                    session.add(BenchmarkSet(id=key, name=item["name"], protocol="diagnostic",
                        protocol_version=item["protocol_version"], object_hash=digest, source_ref={},
                        provenance={}, summary=item["summary"], elements=item["elements"]))
                    session.flush()
                session.add(BenchmarkSuiteSet(suite_id=suite.id, set_id=key, position=index))
                # Keep already computed results when an explicitly saved experiment has the same bytes.
                for (model_id, set_id), run in self._temporary_runs.items():
                    if set_id != item["id"]:
                        continue
                    owner = session.get(ModelVersion, model_id)
                    if owner is None or owner.content_hash != run["environment"]["model_sha256"]:
                        continue
                    run_id = uuid.uuid4().hex
                    result_path = self.library.write_result(run_id, self.run_details(run)) if run["status"] == "succeeded" else ""
                    session.add(BenchmarkRun(id=run_id, model_id=model_id, set_id=key,
                        protocol_version=run["protocol_version"], status=run["status"], metrics=run["metrics"],
                        error=run["error"], environment=run["environment"], result_path=result_path,
                        elapsed_seconds=run["elapsed_seconds"]))
            session.commit()
            return _record(suite)

    # -- suites ---------------------------------------------------------------
    def create_suite(self, name: str, set_ids: Iterable[str] = (), *, notes: str = "") -> dict:
        with self.db.write_session() as session:
            suite = BenchmarkSuite(name=name.strip(), notes=notes)
            session.add(suite)
            session.flush()
            self._add_to_suite(session, suite.id, set_ids)
            return _record(suite)

    def add_to_suite(self, suite_id: int, set_ids: Iterable[str]) -> None:
        with self.db.write_session() as session:
            if session.get(BenchmarkSuite, suite_id) is None:
                raise ValueError(f"Unknown benchmark suite: {suite_id}")
            self._add_to_suite(session, suite_id, set_ids)

    def _add_to_suite(self, session, suite_id, set_ids):
        existing = set(session.scalars(select(BenchmarkSuiteSet.set_id).where(BenchmarkSuiteSet.suite_id == suite_id)))
        last_position = session.scalar(select(func.max(BenchmarkSuiteSet.position)).where(BenchmarkSuiteSet.suite_id == suite_id))
        position = last_position + 1 if last_position is not None else 0
        for set_id in dict.fromkeys(set_ids):
            if set_id in existing:
                continue
            if session.get(BenchmarkSet, set_id) is None:
                raise ValueError(f"Unknown benchmark set: {set_id}")
            session.add(BenchmarkSuiteSet(suite_id=suite_id, set_id=set_id, position=position))
            position += 1

    def _temporary_suite(self, session, suite_id):
        suite = dict(self._temporary_suites[suite_id])
        digest = suite.pop("baseline_hash", None)
        if suite["baseline_model_id"] is not None:
            model = session.get(ModelVersion, suite["baseline_model_id"])
            if model is None or model.content_hash != digest:
                suite.update(baseline_model_id=None, baseline_note="")
        return suite

    def get_suite(self, suite_id: int) -> dict:
        with self.db.session() as session:
            if suite_id in self._temporary_suites:
                return self._temporary_suite(session, suite_id)
            suite = session.get(BenchmarkSuite, suite_id)
            if suite is None:
                raise ValueError(f"Unknown benchmark suite: {suite_id}")
            return _record(suite)

    def suites(self) -> list[dict]:
        with self.db.session() as session:
            temporary = [self._temporary_suite(session, key) for key in self._temporary_suites]
            return temporary + [_record(row) for row in session.scalars(select(BenchmarkSuite).order_by(BenchmarkSuite.name))]

    def suite_sets(self, suite_id: int) -> list[dict]:
        if suite_id in self._temporary_suites:
            return [self.get_set(key) for key in self._temporary_suites[suite_id]["set_ids"]]
        with self.db.session() as session:
            rows = session.execute(
                select(BenchmarkSet)
                .join(BenchmarkSuiteSet, BenchmarkSuiteSet.set_id == BenchmarkSet.id)
                .where(BenchmarkSuiteSet.suite_id == suite_id)
                .order_by(BenchmarkSuiteSet.position)
            ).scalars()
            return [_record(row) for row in rows]

    def suite_groups(self, suite_id):
        if suite_id in self._temporary_suites:
            return []
        with self.db.session() as session:
            return [_record(row) for row in session.scalars(select(BenchmarkSuiteGroup).where(
                BenchmarkSuiteGroup.suite_id == suite_id).order_by(BenchmarkSuiteGroup.position, BenchmarkSuiteGroup.id))]

    def create_group(self, suite_id, name):
        with self.db.write_session() as session:
            if session.get(BenchmarkSuite, suite_id) is None:
                raise ValueError("Save this validation suite before managing its topics.")
            return _record(self._get_or_create_group(session, suite_id, name))

    @staticmethod
    def _get_or_create_group(session, suite_id, name):
        name = name.strip()
        if not name or len(name) > 200:
            raise ValueError("A topic needs a name of at most 200 characters.")
        groups = select(BenchmarkSuiteGroup).where(BenchmarkSuiteGroup.suite_id == suite_id)
        row = session.scalar(groups.where(BenchmarkSuiteGroup.name == name))
        if row is None:
            last = session.scalar(select(func.max(BenchmarkSuiteGroup.position)).where(BenchmarkSuiteGroup.suite_id == suite_id))
            row = BenchmarkSuiteGroup(suite_id=suite_id, name=name, position=0 if last is None else last + 1)
            session.add(row)
            session.flush()
        return row

    def suite_items(self, suite_id):
        records = self.suite_sets(suite_id)
        if suite_id in self._temporary_suites:
            return [dict(row, group_id=None, group_name="") for row in records]
        with self.db.session() as session:
            links = {row.set_id: row for row in session.scalars(select(BenchmarkSuiteSet).where(BenchmarkSuiteSet.suite_id == suite_id))}
            groups = {row.id: row.name for row in session.scalars(select(BenchmarkSuiteGroup).where(BenchmarkSuiteGroup.suite_id == suite_id))}
            return [dict(row, name=links[row['id']].display_name or row['name'],
                         group_id=links[row['id']].group_id, group_name=groups.get(links[row['id']].group_id, '')) for row in records]

    @staticmethod
    def _suite_links(session, suite_id, set_ids):
        ids = list(dict.fromkeys(set_ids))
        links = list(session.scalars(select(BenchmarkSuiteSet).where(BenchmarkSuiteSet.suite_id == suite_id, BenchmarkSuiteSet.set_id.in_(ids))))
        if not ids or len(links) != len(ids):
            raise ValueError("Some selected items no longer belong to this suite.")
        return links

    def assign_group(self, suite_id, set_ids, group_id):
        with self.db.write_session() as session:
            group = session.get(BenchmarkSuiteGroup, group_id) if group_id is not None else None
            if group_id is not None and (group is None or group.suite_id != suite_id):
                raise ValueError("The topic does not belong to this suite.")
            for link in self._suite_links(session, suite_id, set_ids):
                link.group_id = group_id

    def rename_group(self, suite_id, group_id, name):
        name = name.strip()
        if not name or len(name) > 200:
            raise ValueError("A topic needs a name of at most 200 characters.")
        with self.db.write_session() as session:
            group = session.get(BenchmarkSuiteGroup, group_id)
            if group is None or group.suite_id != suite_id:
                raise ValueError("The topic does not belong to this suite.")
            if session.scalar(select(BenchmarkSuiteGroup.id).where(BenchmarkSuiteGroup.suite_id == suite_id, BenchmarkSuiteGroup.name == name, BenchmarkSuiteGroup.id != group_id)):
                raise ValueError("A topic with this name already exists.")
            group.name = name

    def remove_group(self, suite_id, group_id):
        with self.db.write_session() as session:
            group = session.get(BenchmarkSuiteGroup, group_id)
            if group is None or group.suite_id != suite_id:
                raise ValueError("The topic does not belong to this suite.")
            session.delete(group)  # Members return to the ungrouped topic via SET NULL.

    def rename_suite_item(self, suite_id, set_id, name):
        if not name.strip():
            raise ValueError("A validation item needs a name.")
        with self.db.write_session() as session:
            self._suite_links(session, suite_id, [set_id])[0].display_name = name.strip()

    def remove_from_suite(self, suite_id, set_ids):
        with self.db.write_session() as session:
            for link in self._suite_links(session, suite_id, set_ids):
                session.delete(link)

    def replace_suite_item(self, suite_id, old_id, new_id):
        with self.db.write_session() as session:
            link = self._suite_links(session, suite_id, [old_id])[0]
            if session.get(BenchmarkSet, new_id) is None:
                raise ValueError("The replacement reference does not exist.")
            if old_id == new_id:
                return
            if session.get(BenchmarkSuiteSet, (suite_id, new_id)) is not None:
                raise ValueError("This analysis already belongs to the current suite.")
            session.add(BenchmarkSuiteSet(suite_id=suite_id, set_id=new_id, group_id=link.group_id,
                                         display_name=link.display_name, position=link.position))
            session.delete(link)

    def add_existing_references(self, suite_id, set_ids, *, group_id=None):
        ids = list(dict.fromkeys(set_ids))
        with self.db.write_session() as session:
            if session.get(BenchmarkSuite, suite_id) is None:
                raise ValueError("The destination suite no longer exists.")
            group = session.get(BenchmarkSuiteGroup, group_id) if group_id is not None else None
            if group_id is not None and (group is None or group.suite_id != suite_id):
                raise ValueError("The topic does not belong to this suite.")
            rows = [session.get(BenchmarkSet, key) for key in ids]
            if any(row is None for row in rows):
                raise ValueError("The reference no longer exists.")
            before = set(session.scalars(select(BenchmarkSuiteSet.set_id).where(BenchmarkSuiteSet.suite_id == suite_id)))
            self._add_to_suite(session, suite_id, ids)
            session.flush()
            for row in rows:
                row.archived = False
                if row.id not in before:
                    session.get(BenchmarkSuiteSet, (suite_id, row.id)).group_id = group_id

    def reference_usage(self, set_id):
        with self.db.session() as session:
            return [dict(id=row.id, name=row.name) for row in session.scalars(select(BenchmarkSuite).join(
                BenchmarkSuiteSet, BenchmarkSuite.id == BenchmarkSuiteSet.suite_id).where(BenchmarkSuiteSet.set_id == set_id))]

    def archive_reference(self, suite_id, set_ids):
        with self.db.write_session() as session:
            links = self._suite_links(session, suite_id, set_ids)
            for link in links:
                if session.scalar(select(BenchmarkSuiteSet.suite_id).where(BenchmarkSuiteSet.set_id == link.set_id, BenchmarkSuiteSet.suite_id != suite_id)) is not None:
                    raise ValueError("This reference is used by other suites; remove it from the current suite instead.")
            for link in links:
                session.get(BenchmarkSet, link.set_id).archived = True
                session.delete(link)

    def restore_reference(self, set_id):
        with self.db.write_session() as session:
            row = session.get(BenchmarkSet, set_id)
            if row is None:
                raise ValueError("The reference no longer exists.")
            row.archived = False

    def reference_history(self, set_ids):
        with self.db.session() as session:
            saved = [_record(row) for row in session.scalars(select(BenchmarkRun).where(
                BenchmarkRun.set_id.in_(set_ids)).order_by(BenchmarkRun.created_at.desc(), BenchmarkRun.id.desc()))]
            temporary = []
            for (model_id, key), run in self._temporary_runs.items():
                if key in set_ids:
                    owner = session.get(ModelVersion, model_id)
                    if owner and owner.content_hash == run["environment"]["model_sha256"]:
                        temporary.append(dict(run))
            return temporary + saved

    def set_baseline(self, suite_id: int, model_id: int | None, note: str = "") -> None:
        if suite_id in self._temporary_suites:
            model = self.get_model(model_id) if model_id is not None else None
            if model and model["project_id"] is None:
                raise ValueError("Save this temporary model to a project first.")
            self._temporary_suites[suite_id].update(baseline_model_id=model_id, baseline_note=note.strip(),
                                                    baseline_hash=model["content_hash"] if model else None)
            return
        with self.db.session() as session:
            suite = session.get(BenchmarkSuite, suite_id)
            if suite is None:
                raise ValueError(f"Unknown benchmark suite: {suite_id}")
            if model_id is not None and session.get(ModelVersion, model_id) is None:
                raise ValueError(f"Unknown model version: {model_id}")
            if model_id is not None and session.get(ModelVersion, model_id).project_id is None:
                raise ValueError("Save this temporary model to a project first.")
            suite.baseline_model_id = model_id
            suite.baseline_note = note.strip()
            if model_id is not None:
                session.get(ModelVersion, model_id).auto_captured = False  # never garbage-collect a baseline
            session.commit()

    # -- evaluation -----------------------------------------------------------
    def latest_run(self, model_id: int, set_id: str, *, protocol_version: int | None = None) -> dict | None:
        with self.db.session() as session:
            model = session.get(ModelVersion, model_id)
            if set_id in self._temporary_sets:
                run = self._temporary_runs.get((model_id, set_id))
                if (model and run and run["environment"]["model_sha256"] == model.content_hash
                        and (protocol_version is None or run["protocol_version"] == protocol_version)):
                    return dict(run)
                return None
            query = select(BenchmarkRun).join(ModelVersion, BenchmarkRun.model_id == ModelVersion.id).where(
                BenchmarkRun.set_id == set_id,
                ModelVersion.content_hash == model.content_hash if model and model.content_hash else BenchmarkRun.model_id == model_id,
            )
            if protocol_version is not None:
                query = query.where(BenchmarkRun.protocol_version == protocol_version)
            row = session.scalars(query.order_by(BenchmarkRun.created_at.desc())).first()
            return _record(row) if row is not None else None

    def _adapter_or_none(self, model: dict) -> ModelAdapter | None:
        try:
            return get_model_adapter(model.get("model_type") or "NEP")
        except ValueError:
            return None

    def _environment_for(
        self,
        model: dict,
        benchmark: dict,
        protocol,
        adapter: ModelAdapter | None,
        *,
        offline: bool = False,
    ) -> dict:
        if adapter is not None:
            adapter_env = dict(adapter.cache_environment_fingerprint())
            if "nep_adapters" in adapter_env and _package_version is not package_version:
                adapter_env["nep_adapters"] = _package_version("nep-adapters")
        else:
            adapter_env = {
                "adapter": str(model.get("model_type") or "unknown"),
                "inference_mode": "offline",
            }
        is_offline = offline or (adapter is not None and not adapter.supports_live_inference)
        environment = {
            "protocol": protocol.kind,
            "requested_backend": "offline" if is_offline else self.backend,
            "mode": protocol.mode,
            "neptrainkit": _package_version("NepTrainKit"),
            **adapter_env,
            "ase": _package_version("ase"),
            "numpy": _package_version("numpy"),
            "model_sha256": model["content_hash"],
            "dataset_sha256": benchmark["object_hash"],
            "selection": (benchmark.get("source_ref") or {}).get("eos_group"),
            "analysis": (benchmark.get("source_ref") or {}).get("analysis"),
            "reference_label_counts": benchmark.get("summary", {}).get("label_counts", {}),
        }
        if is_offline:
            environment["backend"] = "offline"
        return environment

    def _create_predictor(self, model: dict, model_path: Path, adapter: ModelAdapter):
        if not adapter.supports_live_inference:
            return adapter.create_predictor(model_path, self.backend)
        if self.predictor_factory is not _default_nep_predictor and adapter.model_type.upper() == "NEP":
            return self.predictor_factory(model_path, self.backend)
        return adapter.create_predictor(model_path, self.backend)

    def _predict(
        self,
        model: dict,
        model_path: Path,
        benchmark: dict,
        protocol,
        *,
        adapter: ModelAdapter,
        environment: dict,
        cached: dict | None,
        force: bool,
        cache_directory: str | Path | None,
        frames,
    ):
        if not adapter.supports_live_inference:
            if (
                cache_directory is None
                and not force
                and cached
                and cached["status"] == "succeeded"
                and _finite_metrics(cached["metrics"])
                and cached["environment"] == environment
            ):
                with self.db.session() as session:
                    _run_model(session, model["id"], model["content_hash"])
                    return cached, None, frames
            if force:
                adapter.create_predictor(model_path, self.backend)
            if frames is None:
                frames = self.set_frames(benchmark["id"])
            shared = self._prediction_cache(
                environment,
                _OfflineLiveInferenceGuard(adapter, model_path, self.backend),
                refresh=False,
            )
            evaluation = protocol.evaluate(shared, frames)
            if shared.source:
                evaluation.details["prediction_source"] = shared.source
            return None, evaluation, frames

        predictor = None
        try:
            predictor = self._create_predictor(model, model_path, adapter)
            environment["backend"] = str(getattr(predictor, "backend", self.backend))
            if protocol.kind == "diagnostic":
                environment["model_capabilities"] = sorted(
                    getattr(getattr(predictor, "model_info", None), "capability_names", ())
                )
            if (
                cache_directory is None
                and cached
                and cached["status"] == "succeeded"
                and _finite_metrics(cached["metrics"])
                and cached["environment"] == environment
            ):
                with self.db.session() as session:
                    _run_model(session, model["id"], model["content_hash"])
                    return cached, None, frames
            if frames is None:
                frames = self.set_frames(benchmark["id"])
            if protocol.kind == "diagnostic":
                evaluation = protocol.evaluate(predictor, frames)
            else:
                shared = self._prediction_cache(environment, predictor, refresh=force)
                evaluation = protocol.evaluate(shared, frames)
                if shared.source:
                    evaluation.details["prediction_source"] = shared.source
            return None, evaluation, frames
        finally:
            close = getattr(predictor, "close", None)
            if callable(close):
                close()

    @staticmethod
    def _finalize_evaluation(model, benchmark, protocol, frames, evaluation, environment, *, cache_warning=None):
        if not _finite_metrics(evaluation.metrics):
            raise ValueError("Validation metrics must be finite.")
        metrics = evaluation.metrics
        if protocol.kind == "efv":
            environment["reference_label_counts"] = {
                key: {field: value for field, value in count.items() if field != "evaluated_components"}
                for key, count in evaluation.details["label_counts"].items()
            }
        selection = (benchmark.get("source_ref") or {}).get("eos_group")
        evaluation.details["evaluation_scope"] = {
            "kind": "selected_dataset",
            "index_base": 0,
            "frame_indices": selection["indices"] if selection else list(range(len(frames))),
            "atom_counts": [len(frame) for frame in frames],
            "atoms": "all atoms carrying each reference quantity",
        }
        evaluation.details["model_sha256"] = model["content_hash"]
        evaluation.details["dataset_sha256"] = benchmark["object_hash"]
        warnings = list(evaluation.warnings)
        if cache_warning:
            warnings.append("Cache not used; predictions recalculated: " + cache_warning)
        return metrics, {"details": evaluation.details, "warnings": warnings}

    def _save_run(
        self,
        *,
        run_id: str,
        model_id: int,
        expected_hash: str | None,
        set_id: str,
        protocol,
        status: str,
        metrics: dict,
        result: dict | None,
        error: str,
        environment: dict,
        elapsed_seconds: float,
        evaluation=None,
    ) -> dict:
        result_path = ""
        with self.db.write_session() as session:
            _run_model(session, model_id, expected_hash)
            if set_id in self._temporary_sets:
                if status == "succeeded":
                    self._temporary_results[run_id] = result
                run = dict(
                    id=run_id,
                    model_id=model_id,
                    set_id=set_id,
                    protocol_version=protocol.version,
                    status=status,
                    metrics=metrics,
                    result_path="",
                    error=error,
                    environment=environment,
                    elapsed_seconds=elapsed_seconds,
                )
                self._temporary_runs[(model_id, set_id)] = run
                return dict(run)
            if status == "succeeded":
                if protocol.kind == "efv" and evaluation is not None:
                    reference = session.get(BenchmarkSet, set_id)
                    label_counts = {
                        key: {field: value for field, value in count.items() if field != "evaluated_components"}
                        for key, count in evaluation.details["label_counts"].items()
                    }
                    reference.summary = dict(
                        reference.summary,
                        label_counts=label_counts,
                        has_forces=bool(label_counts["force"]["components"]),
                        has_virials=bool(label_counts["virial"]["components"]),
                        warnings=[],
                    )
                    reference.protocol_version = protocol.version
                elif protocol.kind == "response" and protocol.spec.mode == "slices":
                    session.get(BenchmarkSet, set_id).protocol_version = protocol.version
                try:
                    result_path = self.library.write_result(run_id, result)
                except Exception as exc:
                    status, error = "failed", str(exc) or type(exc).__name__
            row = BenchmarkRun(
                id=run_id,
                model_id=model_id,
                set_id=set_id,
                protocol_version=protocol.version,
                status=status,
                metrics=metrics,
                result_path=result_path,
                error=error,
                environment=environment,
                elapsed_seconds=elapsed_seconds,
            )
            session.add(row)
            session.commit()
            return _record(row)

    def evaluate(self, model_id: int, set_id: str, *, force: bool = False,
                 cache_directory: str | Path | None = None, expected_model_hash: str | None = None) -> dict:
        """Evaluate immutable inputs, optionally importing fully verified official outputs."""
        with self.db.session() as session:
            model = _record(_run_model(session, model_id, expected_model_hash))
        benchmark = self.get_set(set_id)
        protocol = protocol_for_set(benchmark)
        if cache_directory is not None and protocol.kind != "efv":
            raise ValueError("Official output caches are supported only for accuracy evaluation.")
        cached = None if force else self.latest_run(model_id, set_id, protocol_version=protocol.version)
        run_id = uuid.uuid4().hex
        start = time.monotonic()
        adapter = self._adapter_or_none(model)
        environment = self._environment_for(model, benchmark, protocol, adapter)
        status, metrics, error, result = "failed", {}, "", None
        evaluation = None
        reason = protocol.supports(self.capabilities(model))
        if reason is None and not set(benchmark["elements"]) <= set(model["elements"] or ()):
            reason = "The model does not cover every element of this benchmark set."
        if reason is not None:
            status, error = "unsupported", reason
        else:
            cache_warning = None
            try:
                if not model["content_hash"]:
                    raise ValueError("This model version has no snapshot; capture its nep.txt first.")
                resolved_adapter = adapter if adapter is not None else get_model_adapter(model.get("model_type") or "NEP")
                model_path = self.library.open_object(model["content_hash"])
                # A cache hit must not conceal a damaged or missing sealed dataset.
                if set_id not in self._temporary_data:
                    self.library.open_object(benchmark["object_hash"])
                frames = None
                if cache_directory is not None and not force:
                    from NepTrainKit.core.prediction_cache import load_accuracy_cache
                    from .accuracy import accuracy_labels, accuracy_statistics
                    from .protocols.base import Evaluation
                    frames = self.set_frames(set_id)
                    labels = accuracy_labels(frames)
                    try:
                        values, source = load_accuracy_cache(
                            cache_directory, model_hash=model["content_hash"],
                            dataset_hash=benchmark["object_hash"], labels=labels,
                        )
                        acc_metrics, details = accuracy_statistics(labels, values)
                        details["prediction_source"] = source
                        evaluation = Evaluation(metrics=acc_metrics, details=details)
                        backend_record = source.get("backend", {})
                        environment["backend"] = (
                            backend_record.get("resolved", "verified_cache")
                            if isinstance(backend_record, dict) else "verified_cache"
                        )
                        environment["nep_adapters"] = source["nep_adapters_version"]
                    except (OSError, ValueError, TypeError, KeyError) as exc:
                        cache_warning = str(exc)
                if evaluation is None:
                    cached_hit, evaluation, frames = self._predict(
                        model,
                        model_path,
                        benchmark,
                        protocol,
                        adapter=resolved_adapter,
                        environment=environment,
                        cached=cached,
                        force=force,
                        cache_directory=cache_directory,
                        frames=frames,
                    )
                    if cached_hit is not None:
                        return cached_hit
                metrics, result = self._finalize_evaluation(
                    model, benchmark, protocol, frames, evaluation, environment, cache_warning=cache_warning
                )
                status = "succeeded"
            except ModelRemovedDuringValidation:
                raise
            except Exception as exc:
                from .protocols.diagnostic import UnsupportedDiagnostic
                if isinstance(exc, UnsupportedDiagnostic):
                    status = "unsupported"
                metrics = {}
                error = str(exc) or type(exc).__name__
                if cache_warning:
                    error = "Cache rejected: " + cache_warning + "; " + error
        return self._save_run(
            run_id=run_id,
            model_id=model_id,
            expected_hash=model["content_hash"],
            set_id=set_id,
            protocol=protocol,
            status=status,
            metrics=metrics,
            result=result,
            error=error,
            environment=environment,
            elapsed_seconds=time.monotonic() - start,
            evaluation=evaluation,
        )

    def import_offline_predictions(
        self,
        model_id: int,
        set_id: str,
        *,
        energy,
        forces,
        structure_virials,
        mforces=None,
        frames=None,
        atom_counts=None,
        positions=None,
        cells=None,
        coordinate_atol: float = 1e-6,
        source_metadata: dict | None = None,
        expected_model_hash: str | None = None,
    ) -> dict:
        """Validate and cache offline MLIP predictions, then score a fixed-geometry set."""
        with self.db.session() as session:
            model = _record(_run_model(session, model_id, expected_model_hash))
        if not model["content_hash"]:
            raise ValueError("This model version has no snapshot; capture its nep.txt first.")
        benchmark = self.get_set(set_id)
        protocol = protocol_for_set(benchmark)
        caps = self.capabilities(model)
        reason = protocol.supports(caps)
        if reason is not None:
            raise ValueError(reason)
        if protocol.kind == "diagnostic":
            raise ValueError(
                "Offline predictions are only supported for fixed-geometry reference protocols, "
                "not reference-free diagnostics."
            )
        if protocol.mode != FIXED_GEOMETRY:
            raise ValueError(
                f"Offline predictions require a {FIXED_GEOMETRY} protocol (got {protocol.mode})."
            )
        if not set(benchmark["elements"]) <= set(model["elements"] or ()):
            raise ValueError("The model does not cover every element of this benchmark set.")
        adapter = get_model_adapter(model.get("model_type") or "NEP")
        model_path = self.library.open_object(model["content_hash"])
        if set_id not in self._temporary_data:
            self.library.open_object(benchmark["object_hash"])
        ref_frames = self.set_frames(set_id)
        validated = validate_offline_prediction(
            ref_frames,
            energy=energy,
            forces=forces,
            structure_virials=structure_virials,
            mforces=mforces,
            frames=frames,
            atom_counts=atom_counts,
            positions=positions,
            cells=cells,
            coordinate_atol=coordinate_atol,
        )
        run_id = uuid.uuid4().hex
        start = time.monotonic()
        environment = self._environment_for(model, benchmark, protocol, adapter, offline=True)
        writer = self._prediction_cache(environment, _StaticPredictionProvider(validated), refresh=True)
        writer.predict(unlabelled_copies(ref_frames))
        reader = self._prediction_cache(
            environment,
            _OfflineLiveInferenceGuard(adapter, model_path, "offline"),
            refresh=False,
        )
        status, metrics, error, result = "failed", {}, "", None
        evaluation = None
        try:
            evaluation = protocol.evaluate(reader, ref_frames)
            prediction_source = {
                "kind": "offline_import",
                "key": reader.path.stem,
                "model_type": adapter.model_type,
            }
            if source_metadata:
                prediction_source["metadata"] = dict(source_metadata)
            evaluation.details["prediction_source"] = prediction_source
            metrics, result = self._finalize_evaluation(
                model, benchmark, protocol, ref_frames, evaluation, environment
            )
            status = "succeeded"
        except ModelRemovedDuringValidation:
            raise
        except Exception as exc:
            metrics = {}
            error = str(exc) or type(exc).__name__
        return self._save_run(
            run_id=run_id,
            model_id=model_id,
            expected_hash=model["content_hash"],
            set_id=set_id,
            protocol=protocol,
            status=status,
            metrics=metrics,
            result=result,
            error=error,
            environment=environment,
            elapsed_seconds=time.monotonic() - start,
            evaluation=evaluation,
        )

    def run_suite(self, model_id: int, suite_id: int, *, force: bool = False, progress=None,
                  expected_model_hash: str | None = None) -> list[dict]:
        with self.db.session() as session:
            model_hash = _run_model(session, model_id, expected_model_hash).content_hash
        sets = self.suite_sets(suite_id)
        runs = []
        for index, benchmark in enumerate(sets):
            if progress is not None:
                progress(index, len(sets), benchmark)
            runs.append(self.evaluate(model_id, benchmark["id"], force=force, expected_model_hash=model_hash))
        return runs

    def _prediction_cache(self, environment, predictor=None, *, refresh=False):
        from .predictions import CachedPrediction

        identity = {key: value for key, value in environment.items()
                    if key not in ("protocol", "mode", "analysis", "reference_label_counts")}
        return CachedPrediction(predictor, self.library.root / "cache" / "predictions", identity, refresh=refresh)

    def accuracy_view_data(self, benchmark, run, details):
        """Restore frame errors from verified prediction caches without evaluating a model."""
        from .accuracy import accuracy_labels, frame_error_statistics, frame_group_labels, prediction_values
        from types import SimpleNamespace

        if "frame_errors" in details and "frame_groups" in details:
            return details
        if run.get("set_id") != benchmark["id"] or run.get("environment", {}).get("dataset_sha256") != benchmark["object_hash"]:
            return details
        cache = self._accuracy_view_cache
        if cache.get("benchmark") != benchmark["id"]:
            frames = protocol_for_set(benchmark)._frames(self.set_frames(benchmark["id"]))
            cache.clear()
            cache.update(benchmark=benchmark["id"], labels=accuracy_labels(frames),
                         groups=frame_group_labels(frames), runs={})
        cached = cache["runs"].get(run["model_id"])
        if cached and cached[0] == run["id"]:
            return dict(details, **cached[1])
        labels = cache["labels"]
        expected = dict(energy=(len(labels.atom_counts),), forces=(int(labels.atom_counts.sum()), 3),
                        structure_virials=(len(labels.atom_counts), 9), mforces=(int(labels.atom_counts.sum()), 3))
        arrays = self._prediction_cache(run["environment"]).read_arrays(
            expected, required={"energy", "forces", "structure_virials"})
        restored = {"frame_groups": cache["groups"]}
        if arrays is not None:
            predicted = prediction_values(SimpleNamespace(**{"mforces": None, **arrays}), labels)
            restored["frame_errors"] = frame_error_statistics(labels, predicted)
        elif "errors" in details:
            energy = [None] * len(labels.atom_counts)
            for row, value in zip(details["rows"], details["errors"]):
                energy[row["terms"][0][0]] = None if value is None else abs(value)
            restored["frame_errors"] = {"energy": energy}
        cache["runs"][run["model_id"]] = (run["id"], restored)
        return dict(details, **restored)

    def response_plot_series(self, benchmark):
        """Add plot coordinates to old references using their sealed input frames."""
        from .response_plot import response_plot_series

        summary = benchmark["summary"]
        if "plot_series" not in summary or (not summary["plot_series"] and summary["analysis"]["mode"] == "four_state"):
            if benchmark["id"] in self._plot_series_cache:
                summary["plot_series"] = self._plot_series_cache[benchmark["id"]]
                return summary["plot_series"]
            frames = protocol_for_set(benchmark)._frames(self.set_frames(benchmark["id"]))
            summary["plot_series"] = response_plot_series(frames, summary)
            self._plot_series_cache[benchmark["id"]] = summary["plot_series"]
        return summary["plot_series"]

    def absolute_scan_energies(self, benchmark, run=None):
        """Restore the absolute zero for older relative scans without evaluating a model."""
        from types import SimpleNamespace

        protocol = protocol_for_set(benchmark)
        if run and (run.get("set_id") != benchmark["id"] or
                    run["environment"].get("dataset_sha256") != benchmark["object_hash"]):
            return None
        try:
            frames = self.set_frames(benchmark["id"])
        except (OSError, ValueError):
            return None
        prediction = None
        if run is not None:
            env = run["environment"]
            values = self._prediction_cache(env).read_arrays({"energy": (len(frames),)}, required={"energy"})
            if values is None:
                return None
            prediction = SimpleNamespace(**values)
        return protocol.absolute_scan_energies(frames, benchmark["summary"]["rows"], prediction)

    def run_details(self, run: dict) -> dict:
        if run["id"] in self._temporary_results:
            return self._temporary_results[run["id"]]
        return self.library.read_result(run.get("result_path", ""))

    # -- scorecard ------------------------------------------------------------
    def scorecard(
        self, suite_id: int | None, model_ids: Iterable[int] | None = None, *, tolerance: float = DEFAULT_TOLERANCE,
        draft: ModelDraft | None = None, include_model: int | str | None = None,
    ) -> dict:
        """Headline metrics of each model on each set, compared with the suite baseline.

        Include a requested ID or snapshot hash even when the suite has no matching elements.
        Only cached runs are read; call :meth:`run_suite` first to fill gaps.
        """
        suite = self.get_suite(suite_id) if suite_id is not None else None
        sets = self.suite_sets(suite_id) if suite_id is not None else []
        columns = []
        for benchmark in sets:
            protocol = protocol_for_set(benchmark)
            for metric in headline_metrics_for_set(benchmark, protocol):
                columns.append(
                    {
                        "set_id": benchmark["id"],
                        "set_name": benchmark["name"],
                        "protocol": protocol.kind,
                        "protocol_version": protocol.version,
                        "metric": metric.key,
                        "label": metric.label,
                        "unit": metric.unit,
                        "better": metric.better,
                        "abs_tolerance": metric.abs_tolerance,
                    }
                )
        baseline_id = suite["baseline_model_id"] if suite else None
        include_compatible = model_ids is None
        with self.db.session() as session:
            models = {
                row.id: _record(row) for row in session.scalars(select(ModelVersion).order_by(
                    ModelVersion.last_seen_at.desc(), ModelVersion.id.desc()
                ))
            }
            set_ids = [benchmark["id"] for benchmark in sets if benchmark["id"] not in self._temporary_sets]
            if include_compatible:
                model_ids = list(session.scalars(select(BenchmarkRun.model_id).where(
                    BenchmarkRun.set_id.in_(set_ids)
                ).distinct()))
            ranked = select(
                BenchmarkRun.id,
                func.row_number().over(
                    partition_by=(func.coalesce(ModelVersion.content_hash, ModelVersion.id),
                                  BenchmarkRun.set_id, BenchmarkRun.protocol_version),
                    order_by=BenchmarkRun.created_at.desc(),
                ).label("rank"),
            ).join(ModelVersion, BenchmarkRun.model_id == ModelVersion.id).where(
                BenchmarkRun.set_id.in_(set_ids)
            ).subquery()
            records = [_record(row) for row in session.scalars(select(BenchmarkRun).join(
                ranked, BenchmarkRun.id == ranked.c.id
            ).where(ranked.c.rank == 1))]
        latest = {}
        versions = {}
        for run in records:
            model = models[run["model_id"]]
            identity = model["content_hash"] or model["id"]
            latest.setdefault((identity, run["set_id"], run["protocol_version"]), run)
            key = (identity, run["set_id"])
            versions[key] = max(versions.get(key, 0), run["protocol_version"])
        if include_compatible:
            # Show compatible snapshots before their first run, including newly opened models.
            model_ids.extend(
                model["id"] for model in models.values()
                if model["content_hash"] and (
                    include_model in (model["id"], model["content_hash"]) or not sets
                    or any(set(benchmark["elements"]) <= set(model["elements"] or ()) for benchmark in sets)
                )
            )
        model_ids = list(dict.fromkeys([*(model_ids or [])] + ([baseline_id] if baseline_id else [])))
        for model_id in model_ids:
            if model_id not in models:
                raise ValueError(f"Unknown model version: {model_id}")

        def cells_for(model_id):
            identity = models[model_id]["content_hash"] or model_id
            runs = {}
            cells = []
            for column in columns:
                key = column["set_id"]
                if key not in runs:
                    version = column["protocol_version"]
                    if key in self._temporary_sets:
                        run = self._temporary_runs.get((model_id, key))
                        runs[key] = run if (run and run["protocol_version"] == version
                                            and run["environment"]["model_sha256"] == identity) else None
                    else:
                        model = models[model_id]
                        runs[key] = latest.get((model["content_hash"] or model_id, key, version))
                    run = runs[key]
                    if run and run["status"] == "succeeded" and not _finite_metrics(run["metrics"]):
                        # Old libraries may contain successful runs with NaN/Inf metrics.
                        runs[key] = dict(run, status="failed", error="Validation metrics must be finite.")
                run = runs[key]
                value = None
                if run is not None and run["status"] == "succeeded":
                    value = run["metrics"].get(column["metric"])
                cells.append(
                    {
                        "value": value,
                        "status": run["status"] if run else "missing",
                        "previous_version": versions.get((identity, key)) if run is None else None,
                        "error": run["error"] if run else "",
                        "run_id": run["id"] if run else None,
                    }
                )
            return cells

        baseline_cells = cells_for(baseline_id) if baseline_id else None
        ranked_columns = [index for index, column in enumerate(columns) if column["better"] != "none"]
        project_names = {project["id"]: project["name"] for project in self.projects()}
        rows = []
        for model_id in model_ids:
            model = models[model_id]
            cells = cells_for(model_id) if model_id != baseline_id else baseline_cells
            for index, cell in enumerate(cells):
                cell = dict(cell)
                base = baseline_cells[index]["value"] if baseline_cells else None
                cell["verdict"] = None if model_id == baseline_id else compare(
                    cell["value"], base, columns[index]["better"], tolerance, columns[index]["abs_tolerance"]
                )
                cells[index] = cell
            set_statuses = {column["set_id"]: cell["status"] for column, cell in zip(columns, cells)}
            complete = bool(sets) and len(set_statuses) == len(sets) and all(
                status == "succeeded" for status in set_statuses.values()
            )
            comparable = complete and baseline_cells is not None and bool(ranked_columns) and all(
                cells[index]["value"] is not None and baseline_cells[index]["value"] is not None
                for index in ranked_columns
            )
            rows.append(
                {
                    "model_id": model_id,
                    "name": model["name"],
                    "content_hash": model["content_hash"],
                    "project_name": project_names.get(model["project_id"], ""),
                    "temporary": model["project_id"] is None,
                    "is_baseline": model_id == baseline_id,
                    "starred": model["starred"],
                    "energy": model["energy"],
                    "force": model["force"],
                    "model_type": model["model_type"],
                    "model_kind": model["model_kind"],
                    "data_size": model["data_size"],
                    "cells": cells,
                    "regressions": sum(1 for cell in cells if cell.get("verdict") == "worse"),
                    "total_sets": len(sets),
                    "completed_sets": sum(status == "succeeded" for status in set_statuses.values()),
                    "failed_sets": sum(status == "failed" for status in set_statuses.values()),
                    "complete": complete,
                    "comparison_complete": comparable,
                }
            )
        if draft is not None:
            rows.append({
                "model_id": 0, "name": draft.name, "project_name": "", "temporary": True,
                "content_hash": draft.content_hash,
                "model_type": draft.model_type or "NEP",
                "is_baseline": False, "starred": False, "regressions": 0,
                "cells": [{"value": None, "status": "missing", "error": "", "run_id": None, "verdict": None} for _ in columns],
                "total_sets": len(sets), "completed_sets": 0, "failed_sets": 0,
                "complete": False, "comparison_complete": False,
            })
        return {"suite": suite, "columns": columns, "rows": rows, "tolerance": tolerance}

    # -- housekeeping ---------------------------------------------------------
    def collect_garbage(self, *, older_than_days: int = 30, dry_run: bool = True) -> dict:
        """Forget stale auto-captured versions and delete unreferenced library files.

        Starred models, baselines and manually captured models are never removed.
        """
        from NepTrainKit.core.dataset.services import preserve_shared_model_runs

        cutoff = _now() - dt.timedelta(days=older_than_days)
        with self.db.write_session() as session:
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
        with self.db.write_session() as session:
            # Recheck after pruning: another publisher may have committed in between.
            keep = keep_models | keep_sets
            if not dry_run:
                keep.update(session.scalars(select(ModelVersion.content_hash)))
                keep.update(session.scalars(select(BenchmarkSet.object_hash)))
                keep.update(session.scalars(select(StorageRef.content_hash).where(StorageRef.scheme == "cas://")))
                keep_results.update(session.scalars(select(BenchmarkRun.result_path)))
            orphan_objects = [(digest, path) for digest, path in self.library.iter_objects() if digest not in keep]
            orphan_results = [
                path
                for path in self.library.results_dir.glob("*.json")
                if f"results/{path.name}" not in keep_results
            ]
            freed = sum(path.stat().st_size for _, path in orphan_objects) + sum(p.stat().st_size for p in orphan_results)
            if not dry_run:
                for digest, _ in orphan_objects:
                    self.library.delete_object(digest)
                for path in orphan_results:
                    path.unlink(missing_ok=True)
            return {
                "models": len(stale_ids),
                "objects": len(orphan_objects),
                "results": len(orphan_results),
                "bytes": freed,
                "dry_run": dry_run,
            }
