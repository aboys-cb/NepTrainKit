from __future__ import annotations

import json

import pytest
from sqlalchemy import func, select

from NepTrainKit.core.dataset.catalog import (
    CatalogValidationError,
    import_dataset_catalog,
    load_dataset_catalog,
    parse_dataset_catalog,
)
from NepTrainKit.core.dataset.database import Database
from NepTrainKit.core.dataset.models import ModelVersion
from NepTrainKit.core.dataset.services import (
    ModelService,
    ProjectService,
    prune_legacy_nep_data_project,
)


def _sample_catalog_payload():
    return {
        "schema_version": 1,
        "catalog_id": "test-assets",
        "catalog_version": "1.0.0",
        "source": {"url": "https://example.invalid/catalog"},
        "project": {"name": "Imported assets", "notes": "test"},
        "models": [
            {
                "id": 10,
                "name": "parent",
                "model_type": "NEP",
                "model_path": "https://example.invalid/parent",
                "data_size": 1,
                "energy": 0,
                "force": 0,
                "virial": 0,
            },
            {
                "id": 20,
                "parent_id": 10,
                "name": "child",
                "model_type": "NEP",
                "model_path": "https://example.invalid/child",
                "data_size": 1,
                "energy": 0,
                "force": 0,
                "virial": 0,
            },
        ],
    }


def test_external_catalog_loads_and_validates_parent_graph(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(_sample_catalog_payload()), encoding="utf-8")
    catalog = load_dataset_catalog(path)

    assert catalog.schema_version == 1
    assert catalog.catalog_id == "test-assets"
    assert len(catalog.models) == 2
    model_ids = {model.catalog_id for model in catalog.models}
    assert all(
        model.parent_id is None or model.parent_id in model_ids
        for model in catalog.models
    )


def test_external_catalog_rejects_unsupported_schema(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps({"schema_version": 99, "models": []}),
        encoding="utf-8",
    )

    with pytest.raises(CatalogValidationError, match="schema_version=99"):
        load_dataset_catalog(path)


def test_catalog_import_remaps_parent_ids(tmp_path):
    catalog = parse_dataset_catalog(
        {
            "schema_version": 1,
            "catalog_id": "test-assets",
            "catalog_version": "1.0.0",
            "source": {"url": "https://example.invalid/catalog"},
            "project": {"name": "Imported assets", "notes": "test"},
            "models": [
                {
                    "id": 10,
                    "name": "parent",
                    "model_type": "NEP",
                    "model_path": "https://example.invalid/parent",
                    "data_size": 1,
                    "energy": 0,
                    "force": 0,
                    "virial": 0,
                },
                {
                    "id": 20,
                    "parent_id": 10,
                    "name": "child",
                    "model_type": "NEP",
                    "model_path": "https://example.invalid/child",
                    "data_size": 1,
                    "energy": 0,
                    "force": 0,
                    "virial": 0,
                },
            ],
        }
    )
    database = Database(tmp_path / "catalog.db")
    result = import_dataset_catalog(
        catalog,
        ProjectService(database),
        ModelService(database),
    )

    assert result.imported_models == 2
    with database.session() as session:
        models = session.scalars(
            select(ModelVersion).order_by(ModelVersion.name)
        ).all()
    by_name = {model.name: model for model in models}
    assert by_name["child"].parent_id == by_name["parent"].id
    assert by_name["parent"].id not in {10, 20}


def test_prune_legacy_nep_data_project_removes_untouched_seed_only(tmp_path):
    database = Database(tmp_path / "legacy.db")
    projects = ProjectService(database)
    models = ModelService(database)
    legacy = projects.create_project(
        "NEP-Data",
        notes="Catalog nep-data@2026.07.23. NEP official public datasets: https://gitlab.com/brucefan1983/nep-data",
    )
    models.add_version(
        project_id=legacy.id,
        name="2021_Fan_PbTe_demo",
        model_type="NEP",
        model_path="https://gitlab.com/brucefan1983/nep-data/-/tree/main/2021_Fan_PbTe_demo",
    )
    assert prune_legacy_nep_data_project(database) is True
    assert projects.search_projects() == []

    # Also cleans the older Chinese-note seeded NEP-Data project from pre-catalog databases.
    legacy_zh = projects.create_project(
        "NEP-Data",
        notes="NEP官方的公开数据集,地址：https://gitlab.com/brucefan1983/nep-data",
    )
    models.add_version(
        project_id=legacy_zh.id,
        name="2024_Ying_LiH",
        model_type="NEP",
        model_path="https://gitlab.com/brucefan1983/nep-data/-/tree/main/2024_Ying_LiH",
    )
    assert prune_legacy_nep_data_project(database) is True
    assert projects.search_projects() == []

    # A user project named NEP-Data with custom notes or local files is never removed.
    custom = projects.create_project("NEP-Data", notes="My local models")
    models.add_version(
        project_id=custom.id,
        name="local",
        model_type="NEP",
        model_path="/tmp/local/nep.txt",
    )
    assert prune_legacy_nep_data_project(database) is False
    assert [p.name for p in projects.search_projects()] == ["NEP-Data"]
