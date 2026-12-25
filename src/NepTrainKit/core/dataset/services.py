"""Service layer for registering datasets and models."""
from __future__ import annotations

import datetime
from contextlib import nullcontext
from pathlib import Path

from typing import Iterable
from dataclasses import dataclass, field

from loguru import logger
from sqlalchemy import select, func, distinct, case, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import aliased

from .database import Database
from .models import (
    Tag, ModelVersionTag, BenchmarkRun, BenchmarkSuite,
    Project,
    ModelVersion,
)
from NepTrainKit.core.validation.library import FileRef
from NepTrainKit.core.validation.model_registry import (
    ModelDraft,
    build_model_version,
    resolve_local_model_path,
    snapshot_model_draft,
    try_snapshot_model_for_db,
)


_UNSET = object()


def _descendant_ids(session, model, roots, *scope):
    descendants = select(model.id).where(model.id.in_(roots)).cte(recursive=True)
    descendants = descendants.union(select(model.id).where(model.parent_id == descendants.c.id, *scope))
    return set(session.scalars(select(descendants.c.id)))


def preserve_shared_model_runs(session, removed_ids, *, dry_run=False):
    """Transfer shared run ownership before model/project cascades remove its owner."""
    if not removed_ids:
        return {}
    removed = dict(session.execute(
        select(ModelVersion.id, ModelVersion.content_hash).where(ModelVersion.id.in_(removed_ids))
    ).all())
    survivors = {}
    for model_id, digest in session.execute(
        select(ModelVersion.id, ModelVersion.content_hash).where(
            ModelVersion.id.not_in(removed_ids),
            ModelVersion.content_hash.in_([value for value in removed.values() if value]),
        ).order_by(ModelVersion.project_id.is_(None), ModelVersion.id)
    ):
        survivors.setdefault(digest, model_id)
    transfers = {model_id: survivors[digest] for model_id, digest in removed.items() if digest in survivors}
    if transfers and not dry_run:
        session.execute(update(BenchmarkRun).where(BenchmarkRun.model_id.in_(transfers)).values(
            model_id=case(transfers, value=BenchmarkRun.model_id)
        ))
    return transfers


@dataclass(frozen=True)
class DeletionImpact:
    project_ids: frozenset[int]
    model_ids: frozenset[int]
    run_count: int
    target_created_at: datetime.datetime


def _remove_registry_item(db, model, key, *, dry_run, reviewed):
    with db.write_session() as session:
        target = session.get(model, key)
        if target is None:
            raise ValueError("The selection has changed. Review the deletion again.")
        if model is Project:
            projects = _descendant_ids(session, Project, [key])
            versions = set(session.scalars(select(ModelVersion.id).where(ModelVersion.project_id.in_(projects))))
        else:
            projects = set()
            versions = _descendant_ids(session, ModelVersion, [key], ModelVersion.project_id == target.project_id)
        transfers = preserve_shared_model_runs(session, versions, dry_run=dry_run)
        lost_runs = session.scalar(select(func.count(BenchmarkRun.id)).where(
            BenchmarkRun.model_id.in_(versions - transfers.keys())
        ))
        impact = DeletionImpact(frozenset(projects), frozenset(versions), lost_runs, target.created_at)
        if dry_run:
            return impact
        if reviewed is not None and reviewed != impact:
            raise ValueError("The selection has changed. Review the deletion again.")
        # Lineage is not ownership. Detach surviving versions before the database cascade.
        session.execute(update(ModelVersion).where(
            ModelVersion.parent_id.in_(versions), ModelVersion.id.not_in(versions),
        ).values(parent_id=None))
        session.query(model).filter_by(id=key).delete(synchronize_session=False)
        return impact


@dataclass
class ProjectItem:
    """Hierarchical project node used in dataset navigation."""
    project_id: int
    name:str
    parent_id:int
    model_num:int
    notes:str
    children:list[ProjectItem]=field( default_factory=list)


@dataclass
class TagItem:
    """Lightweight tag representation returned to callers."""
    name:str
    tag_id:int
    color:str
    notes:str

@dataclass
class ModelItem:
    """Aggregated metadata describing a stored NEP model."""
    model_id: int
    model_type:str
    name:str
    data_size:int
    energy:float
    force:float
    virial: float
    parent_id:int
    project_id:int
    model_path:str

    notes:str
    created_at:datetime.datetime
    tags:list[TagItem]=field( default_factory=list)

    children:list[ModelItem]=field( default_factory=list)
    model_kind: str = ""
    accuracy_source: dict | None = None
    content_hash: str | None = None
    elements: tuple[str, ...] = ()
    source_path: str = ""
    dataset_ref: dict = field(default_factory=dict)


@dataclass
class TagService:
    """Service class for tag CRUD operations."""
    db: Database

    def create_tag(self, name: str, color: str = "#D1E9FF", notes: str = "") -> TagItem | None:
        """Create a new tag. Returns TagItem or None if name exists."""
        n = name.strip()
        if not n:
            return None
        with self.db.session() as session:
            tag = Tag(name=n, color=color, notes=notes)
            session.add(tag)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                return None
            return TagItem(name=tag.name, tag_id=tag.id, color=tag.color, notes=tag.notes)

    def update_tag(self, tag_id: int, **kwargs) -> None:
        """Update tag fields by id."""
        if not kwargs:
            return
        with self.db.session() as session:
            session.query(Tag).filter_by(id=tag_id).update(kwargs)
            session.commit()

    def remove_tag(self, tag_id: int) -> None:
        """Remove tag by id."""
        with self.db.session() as session:
            session.query(Tag).filter_by(id=tag_id).delete()
            session.commit()

    def get_tags(self, **kwargs) -> list[TagItem]:
        """List tags matching filters."""
        with self.db.session() as session:
            tags = (
                session.query(Tag)
                .filter_by(**kwargs)
                .order_by(Tag.created_at)
                .all()
            )
            return [TagItem(name=t.name, tag_id=t.id, color=t.color, notes=t.notes) for t in tags]

@dataclass
class ProjectService:
    """Manage creation and traversal of project hierarchies."""
    db: Database

    @staticmethod
    def _project_item(node: Project) -> ProjectItem:
        return ProjectItem(
            project_id=node.id,
            name=node.name,
            notes=node.notes,
            parent_id=node.parent_id,
            model_num=node.model_num,
        )

    @classmethod
    def _assemble_project_tree(
        cls,
        rows: Iterable[Project],
        matched_ids: set[int] | None = None,
    ) -> list[ProjectItem]:
        items = {row.id: cls._project_item(row) for row in rows}
        roots: list[ProjectItem] = []
        for item in items.values():
            parent = items.get(item.parent_id)
            if parent is not None:
                parent.children.append(item)
            elif matched_ids is None or item.project_id in matched_ids:
                roots.append(item)

        visited: set[int] = set()

        def _rollup_model_num(node: ProjectItem) -> int:
            if node.project_id in visited:
                return 0
            visited.add(node.project_id)
            total = node.model_num
            for child in node.children:
                total += _rollup_model_num(child)
            node.model_num = total
            return total

        for root in roots:
            _rollup_model_num(root)
        return roots

    def _build_tree(self, node: Project) -> ProjectItem:
        """Recursively convert ORM project records into ProjectItem dataclasses."""
        item = self._project_item(node)
        for child in node.children:
            child_item = self._build_tree(child)
            item.model_num += child_item.model_num
            item.children.append(child_item)
        return item

    def search_projects(self, **kwargs) -> list[ProjectItem]:
        """Return ProjectItem trees matching the provided ORM filters without N+1 queries."""
        with self.db.session() as session:
            if not kwargs:
                rows = (
                    session.query(Project)
                    .order_by(Project.created_at, Project.id)
                    .all()
                )
                return self._assemble_project_tree(rows)

            matched_ids = set(
                session.scalars(select(Project.id).filter_by(**kwargs))
            )
            if not matched_ids:
                return []
            subtree_ids = _descendant_ids(session, Project, list(matched_ids))
            rows = (
                session.query(Project)
                .filter(Project.id.in_(subtree_ids))
                .order_by(Project.created_at, Project.id)
                .all()
            )
            return self._assemble_project_tree(rows, matched_ids=matched_ids)


    def get_project_by_id(self, project_id: int) -> ProjectItem|None:
        """Return a single project by id or ``None`` when not found."""
        projects = self.search_projects(id=project_id)
        if len(projects) == 0:
            return None
        return projects[0]

    def create_project(self, name: str, notes: str = "", parent_id: int = None, *, _session=None) -> Project|None:
        """Create a project record and return the ORM instance."""
        try:
            with (self.db.session() if _session is None else nullcontext(_session)) as session:
                family = Project(name=name, notes=notes,parent_id=parent_id )
                session.add(family)
                session.flush()
                if _session is None:
                    session.commit()
                return family
        except Exception as e:
            logger.error(e)
            return None
    def modify_project(self, project_id: int, name: str, notes: str = "", parent_id: int = None ) -> Project|None:
        """Update project attributes and persist the changes."""
        with self.db.write_session() as session:
            if session.get(Project, project_id) is None:
                raise ValueError(f"Project {project_id} not found")
            if session.scalar(select(Project.id).where(Project.name == name, Project.id != project_id)) is not None:
                raise ValueError("Project name already exists.")
            seen = {project_id}
            ancestor_id = parent_id
            while ancestor_id is not None:
                if ancestor_id in seen:
                    raise ValueError("A project cannot be its own ancestor.")
                seen.add(ancestor_id)
                ancestor = session.get(Project, ancestor_id)
                if ancestor is None:
                    raise ValueError(f"Project {ancestor_id} not found")
                ancestor_id = ancestor.parent_id
            session.query(Project).filter_by(id=project_id).update(
                {"name": name, "notes": notes, "parent_id": parent_id}
            )


    def remove_project(self, project_id: int, *, dry_run=False, reviewed=None) -> DeletionImpact:
        """Preview or delete this project, its subprojects and their owned versions."""
        return _remove_registry_item(self.db, Project, project_id, dry_run=dry_run, reviewed=reviewed)


@dataclass
class ModelService:
    """Query and mutate model metadata with advanced filters."""
    db: Database

    def _project_ids_with_descendants_subq(self, session, root_ids: list[int]):
        """Return a subquery selecting project ids including all descendants."""
        P = aliased(Project)

        # Support both single and multiple root project ids
        roots = select(Project.id).where(Project.id.in_(root_ids)).cte("roots")

        # Recursive CTE to collect descendant projects
        desc = select(roots.c.id.label("id")).cte("desc", recursive=True)
        desc = desc.union_all(
            select(P.id).where(P.parent_id == desc.c.id)
        )
        # Return the descendant ids subquery for use in IN clauses
        return select(desc.c.id)
    def search_models_advanced(
            self,
            *,
            project_id: int | list[int] | None = None,
            include_descendants: bool = True,
            parent_id: int | None = None,
            name_contains: str | None = None,
            notes_contains: str | None = None,
            model_type: str | None = None,
            tags_all: Iterable[str] | None = None,
            tags_any: Iterable[str] | None = None,
            tags_none: Iterable[str] | None = None,
            elements_all: Iterable[str] | None = None,
            order_by_created_asc: bool = True,
            limit: int | None = None,
            offset: int | None = None,
    ) -> list[ModelItem]:
        """Advanced filtering interface for model listings."""
        names_all = self._normalize_names(tags_all) if tags_all else []
        names_any = self._normalize_names(tags_any) if tags_any else []
        names_none = self._normalize_names(tags_none) if tags_none else []
        required_elements = {
            token.casefold() for token in self._normalize_names(elements_all or ())
        }

        with self.db.session() as session:
            mv = ModelVersion
            tg = Tag
            mvt = ModelVersionTag

            q = session.query(mv)

            # Filter by project roots and optionally include descendants
            if project_id is not None:
                if isinstance(project_id, int):
                    roots = [project_id]
                else:
                    roots = list(project_id)
                if include_descendants:
                    subq = self._project_ids_with_descendants_subq(session, roots)
                    q = q.filter(mv.project_id.in_(subq))
                else:
                    q = q.filter(mv.project_id.in_(roots))

            # Optionally filter by parent model id
            if parent_id is not None:
                if parent_id<0:
                    q = q.filter(mv.parent_id == None)

                else:

                    q = q.filter(mv.parent_id == parent_id)
            if model_type:
                q = q.filter(mv.model_type == model_type)
            if name_contains:
                q = q.filter(mv.name.like(f"%{name_contains}%"))
            if notes_contains:
                q = q.filter(mv.notes.like(f"%{notes_contains}%"))

            # Tag filter: match any of the provided tags
            if names_any:
                q = q.filter(mv.tags.any(tg.name.in_(names_any)))

            # Tag filter: require all provided tags
            if names_all:
                q = (q.join(mv.tags)
                     .filter(tg.name.in_(names_all))
                     .group_by(mv.id)
                     .having(func.count(distinct(tg.id)) == len(names_all)))

            # Tag filter: exclude models containing forbidden tags
            if names_none:
                sub_exists = (
                    session.query(mvt.model_version_id)
                    .join(tg, tg.id == mvt.tag_id)
                    .filter(mvt.model_version_id == mv.id,
                            tg.name.in_(names_none))
                    .exists()
                )
                q = q.filter(~sub_exists)

            q = q.order_by(
                mv.created_at.asc() if order_by_created_asc else mv.created_at.desc(),
                mv.id.asc(),
            )
            if not required_elements:
                if offset: q = q.offset(offset)
                if limit:  q = q.limit(limit)

            models = q.all()
            if required_elements:
                models = [
                    row for row in models
                    if required_elements <= {str(el).casefold() for el in (row.elements or ())}
                ]
                start = offset or 0
                end = (start + limit) if limit else None
                models = models[start:end]
            items = {row.id: self._model_item(row) for row in models}
            roots: list[ModelItem] = []
            for item in items.values():
                parent = items.get(item.parent_id)
                (parent.children if parent is not None else roots).append(item)
            return roots

    # --- Tag helpers ---
    @staticmethod
    def _normalize_names(names: Iterable[str]) -> list[str]:
        """Canonicalise tag names by trimming, deduplicating, and normalising case."""
        # Trim whitespace, normalise case, and remove duplicates while preserving order
        seen = set()
        result = []
        for n in names or []:
            if not n:
                continue
            s = n.strip()
            if not s:
                continue
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            result.append(s)
        return result

    # --- Tag helpers ---
    def _get_or_create_tags(self, names: Iterable[str], session) -> list["Tag"]:
        """Return existing and new tags in the caller's transaction."""
        names = self._normalize_names(names)
        if not names:
            return []
        existing = session.query(Tag).where(Tag.name.in_(names)).all()

        have_lower = {t.name.lower(): t for t in existing}
        to_create = [Tag(name=n) for n in names if n.lower() not in have_lower]
        if to_create:
            session.add_all(to_create)
            session.flush()  # caller owns the transaction
        return existing + to_create
    @staticmethod
    def _model_item(node: ModelVersion) -> ModelItem:
        return ModelItem(
            model_id=node.id, name=node.name, notes=node.notes, parent_id=node.parent_id,
            project_id=node.project_id, model_type=node.model_type, model_kind=node.model_kind,
            accuracy_source=node.accuracy_source, content_hash=node.content_hash,
            elements=tuple(str(e) for e in (node.elements or ())),
            source_path=str(node.source_path or ""),
            dataset_ref=dict(node.dataset_ref) if isinstance(node.dataset_ref, dict) else {},
            data_size=node.data_size, energy=node.energy, force=node.force, virial=node.virial,
            model_path=node.model_path, created_at=node.created_at,
            tags=[TagItem(name=t.name, tag_id=t.id, notes=t.notes, color=t.color) for t in node.tags],
        )

    def _build_tree(self, node: ModelVersion) -> ModelItem:
        item = self._model_item(node)
        item.children = [self._build_tree(child) for child in node.children]
        return item

    def get_models_by_project_id(self, project_id: int | None) -> list[ModelItem]:
        """List registered versions once, including versions whose parent is outside the filter."""
        with self.db.session() as session:
            query = select(ModelVersion).where(ModelVersion.project_id.is_not(None))
            if project_id is not None:
                projects = self._project_ids_with_descendants_subq(session, [project_id])
                query = query.where(ModelVersion.project_id.in_(projects)).order_by(ModelVersion.created_at)
            else:
                query = query.order_by(ModelVersion.created_at.desc())
            items = {row.id: self._model_item(row) for row in session.scalars(query.order_by(ModelVersion.id))}
        roots = []
        for item in items.values():
            parent = items.get(item.parent_id)
            (parent.children if parent is not None else roots).append(item)
        return roots

    def add_version(self,
                    project_id: int,
                    name: str,
                    model_type: str,
                    model_path: Path | str | None = None,
                    data_size: int | None = None,
                    energy: float | None = None,
                    force: float | None = None,
                    virial: float | None = None,
                    tags: list[str] | None = None,
                    notes: str = "",
                    parent_id: int | None = None,
                    id: int | None = None,
                    *, _session=None,
                    ) -> ModelVersion:

        with (self.db.session() if _session is None else nullcontext(_session)) as session:
            tag_objs = self._get_or_create_tags(tags or [], session)

            project = session.get(Project, project_id)
            if project is None:
                raise ValueError(f"Project {project} not found")
            if parent_id is not None:
                if id is not None and id == parent_id:
                    raise ValueError("A model cannot be its own ancestor.")
                if session.get(ModelVersion, parent_id) is None:
                    raise ValueError(f"ModelVersion {parent_id} not found")

            snapshot = try_snapshot_model_for_db(self.db.path, model_path, model_type=model_type)
            version = build_model_version(
                id=id,
                project_id=project_id,
                name=name,
                model_type=model_type,
                model_path=model_path,
                snapshot=snapshot,
                data_size=data_size,
                energy=energy,
                force=force,
                virial=virial,
                notes=notes,
                parent_id=parent_id,
                tags=tag_objs,
            )
            session.add(version)
            session.flush()
            if _session is None:
                session.commit()
            return version

    def modify_model(self, model_id: int, **kwargs) -> ModelVersion:
        """Edit metadata; different model bytes create a new immutable version."""
        with self.db.write_session() as session:
            original = session.get(ModelVersion, model_id)
            if original is None:
                raise ValueError(f"ModelVersion {model_id} not found")
            mv = original
            path_value = str(kwargs.get("model_path", original.model_path))
            if original.content_hash:
                if kwargs.get("model_type", original.model_type).upper() != original.model_type.upper():
                    raise ValueError(
                        "Cannot change the model type of a snapshotted model version; create a new model instead."
                    )
                resolved_path = None
                if path_value != original.model_path:
                    _, resolved_path = resolve_local_model_path(path_value, model_type=original.model_type)
                else:
                    try:
                        _, candidate = resolve_local_model_path(path_value, model_type=original.model_type)
                    except ValueError:
                        candidate = None
                    if candidate is not None and candidate.is_file():
                        resolved_path = candidate
                # Metadata edits still work when an unchanged source is offline.
                if resolved_path is not None:
                    from NepTrainKit.core.validation.library import Library

                    draft = ModelDraft.from_file(
                        resolved_path,
                        model_type=original.model_type,
                        elements=tuple(original.elements) if original.elements else None,
                        model_kind=original.model_kind or "",
                    )
                    if draft.content_hash != original.content_hash:
                        library = Library(self.db.path.parent, create=False)
                        snapshot = snapshot_model_draft(library, draft)
                        mv = build_model_version(
                            name=original.name,
                            project_id=original.project_id,
                            model_type=original.model_type,
                            model_path=path_value,
                            snapshot=snapshot,
                            notes=original.notes,
                            parent_id=original.id,
                            tags=original.tags,
                        )
                        session.add(mv)
                        # Never carry measurements from the old model to new bytes.
                        for key in ("energy", "force", "virial", "data_size"):
                            if kwargs.get(key) == getattr(original, key):
                                kwargs.pop(key, None)
                        kwargs.pop("parent_id", None)
                        if kwargs.get("name", original.name) == original.name:
                            kwargs["name"] = original.name[:70] + " · new version"
                    else:
                        mv.source_path = draft.source_path
            if mv is original:
                ancestor_id = kwargs.get("parent_id", original.parent_id)
                seen = {original.id}
                while ancestor_id is not None:
                    if ancestor_id in seen:
                        raise ValueError("A model cannot be its own ancestor.")
                    seen.add(ancestor_id)
                    ancestor = session.get(ModelVersion, ancestor_id)
                    if ancestor is None:
                        raise ValueError(f"ModelVersion {ancestor_id} not found")
                    ancestor_id = ancestor.parent_id
            tags = kwargs.pop("tags", None)
            if tags is not None:
                # This helper flushes rather than committing a partial model edit.
                tag_objs = self._get_or_create_tags(tags, session)
                mv.tags = set(tag_objs)
            dataset_path = kwargs.pop("dataset_path", _UNSET)
            if dataset_path is not _UNSET:
                cleaned = str(dataset_path or "").strip()
                existing_ref = original.dataset_ref if isinstance(original.dataset_ref, dict) else {}
                if not cleaned:
                    mv.dataset_ref = {}
                elif cleaned == str(existing_ref.get("path", "") or "").strip() and mv is original:
                    mv.dataset_ref = dict(existing_ref)
                else:
                    candidate = Path(cleaned).expanduser()
                    if candidate.is_file():
                        mv.dataset_ref = FileRef.of(candidate).to_dict()
                    else:
                        mv.dataset_ref = {"path": cleaned}
            for key, value in kwargs.items():
                if key in ("energy", "force", "virial") and value != getattr(mv, key):
                    mv.accuracy_source = None
                setattr(mv, key, str(value) if key == "model_path" else value)
        return mv

    def remove_model(self, model_id: int, *, dry_run=False, reviewed=None) -> DeletionImpact:
        """Preview or delete this version and its descendants within the same project."""
        return _remove_registry_item(self.db, ModelVersion, model_id, dry_run=dry_run, reviewed=reviewed)

    def remove_models(
        self, model_ids: Iterable[int], *, dry_run: bool = False, reviewed: DeletionImpact | None = None
    ) -> DeletionImpact:
        """Preview or delete multiple model versions and their same-project descendants atomically."""
        roots = sorted({int(mid) for mid in model_ids})
        if not roots:
            raise ValueError("Select at least one potential to delete.")
        with self.db.write_session() as session:
            targets = list(
                session.scalars(select(ModelVersion).where(ModelVersion.id.in_(roots)))
            )
            if len(targets) != len(roots):
                raise ValueError("The selection has changed. Review the deletion again.")
            versions: set[int] = set()
            for target in targets:
                versions |= _descendant_ids(
                    session, ModelVersion, [target.id], ModelVersion.project_id == target.project_id
                )
            transfers = preserve_shared_model_runs(session, versions, dry_run=dry_run)
            lost_runs = int(
                session.scalar(
                    select(func.count(BenchmarkRun.id)).where(
                        BenchmarkRun.model_id.in_(versions - transfers.keys())
                    )
                )
                or 0
            )
            marker_time = min(
                (t.created_at for t in targets if t.created_at is not None),
                default=datetime.datetime.min,
            )
            impact = DeletionImpact(frozenset(), frozenset(versions), lost_runs, marker_time)
            if dry_run:
                return impact
            if reviewed is not None and reviewed != impact:
                raise ValueError("The selection has changed. Review the deletion again.")
            session.execute(
                update(ModelVersion)
                .where(ModelVersion.parent_id.in_(versions), ModelVersion.id.not_in(versions))
                .values(parent_id=None)
            )
            session.query(ModelVersion).filter(ModelVersion.id.in_(versions)).delete(
                synchronize_session=False
            )
            return impact

    def move_models_to_project(self, model_ids: Iterable[int], project_id: int) -> int:
        """Move selected potentials into ``project_id`` atomically."""
        ids = sorted({int(mid) for mid in model_ids})
        if not ids:
            return 0
        with self.db.write_session() as session:
            project = session.get(Project, int(project_id))
            if project is None:
                raise ValueError(f"Project {project_id} not found")
            models = list(
                session.scalars(select(ModelVersion).where(ModelVersion.id.in_(ids)))
            )
            moved_ids = {m.id for m in models}
            moved = 0
            for mv in models:
                if mv.project_id == project.id:
                    continue
                if mv.parent_id is not None and mv.parent_id not in moved_ids:
                    parent = session.get(ModelVersion, mv.parent_id)
                    if parent is None or parent.project_id != project.id:
                        mv.parent_id = None
                mv.project_id = project.id
                moved += 1
            return moved

    def add_tag_to_models(self, model_ids: Iterable[int], tag_name: str) -> int:
        """Attach ``tag_name`` to every selected model without dropping existing tags."""
        ids = sorted({int(mid) for mid in model_ids})
        cleaned = str(tag_name or "").strip()
        if not ids or not cleaned:
            return 0
        with self.db.write_session() as session:
            tag_objs = self._get_or_create_tags([cleaned], session)
            if not tag_objs:
                return 0
            tag_obj = tag_objs[0]
            models = list(
                session.scalars(select(ModelVersion).where(ModelVersion.id.in_(ids)))
            )
            updated = 0
            for mv in models:
                if tag_obj not in mv.tags:
                    mv.tags.add(tag_obj)
                    updated += 1
            return updated


_LEGACY_NEP_DATA_PREFIX = "https://gitlab.com/brucefan1983/nep-data"


def prune_legacy_nep_data_project(db: Database) -> bool:
    """Remove an untouched legacy ``NEP-Data`` seeded project from an existing DB.

    Only deletes when the project matches the historical built-in seed notes, has
    no subprojects, and every model inside it is an un-snapshotted GitLab URL
    with no benchmark runs or suite baseline references.
    """
    with db.write_session() as session:
        project = session.scalar(select(Project).where(Project.name == "NEP-Data"))
        if project is None:
            return False
        notes = (project.notes or "").strip()
        if not (
            notes.startswith("Catalog nep-data@")
            or _LEGACY_NEP_DATA_PREFIX in notes
        ):
            return False
        has_children = session.scalar(
            select(func.count(Project.id)).where(Project.parent_id == project.id)
        )
        if has_children:
            return False
        models = list(
            session.scalars(select(ModelVersion).where(ModelVersion.project_id == project.id))
        )
        if any(
            m.content_hash
            or not (m.model_path or "").startswith(_LEGACY_NEP_DATA_PREFIX)
            for m in models
        ):
            return False
        model_ids = [m.id for m in models]
        if model_ids:
            has_runs = session.scalar(
                select(func.count(BenchmarkRun.id)).where(BenchmarkRun.model_id.in_(model_ids))
            )
            has_baselines = session.scalar(
                select(func.count(BenchmarkSuite.id)).where(
                    BenchmarkSuite.baseline_model_id.in_(model_ids)
                )
            )
            has_external_children = session.scalar(
                select(func.count(ModelVersion.id)).where(
                    ModelVersion.parent_id.in_(model_ids),
                    ModelVersion.project_id != project.id,
                )
            )
            if has_runs or has_baselines or has_external_children:
                return False
        session.query(Project).filter_by(id=project.id).delete(synchronize_session=False)
        return True
