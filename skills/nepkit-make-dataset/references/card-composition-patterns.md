# Make Dataset Card Composition Patterns (`workflow_schema: 2`)

Verified schema-2 JSON patterns ready to validate with `nepkit workflow validate` and adapt to specific materials systems. Always verify live defaults and bounds via `nepkit cards --card <ClassName> --json`.

> **Key schema-2 fields**:
> - Top-level object requires `"workflow_schema": 2` and `"cards": [...]`.
> - Each card entry uses `"class"`, `"check_state": true`, and `"params": {...}`.
> - `CardGroup` uses `"card_list": [...]` and optional `"filter_card": <dataset-filter-card | null>`.
> - `WorkflowFork` uses `"merge": true | false` (up to 3 entries in `"branches"`, each with `"id"`, `"name"`, `"enabled"`, `"cards"`). An unmerged fork (`"merge": false`) **must** be the final enabled top-level node.

---

## Pattern 1 — Serial Alloy Sweep + Realization + Perturb + Portable FPS

Demonstrates the mandatory `CompositionSweepCard` -> `RandomOccupancyCard(source="Auto (Comp tag)")` chain, `GeometryFilterCard` safety gate, and portable `"nep_path": "bundled:nep89"` in `FPSFilterDataCard`.

```json
{
  "workflow_schema": 2,
  "cards": [
    {
      "class": "SuperCellCard",
      "check_state": true,
      "params": {
        "mode": "max_atoms",
        "output_mode": "single",
        "target_policy": "at_least",
        "max_atoms": 32,
        "fixed_axis_flags": [false, false, false],
        "fixed_axis_scale": [1, 1, 1]
      }
    },
    {
      "class": "CompositionSweepCard",
      "check_state": true,
      "params": {
        "elements": "Fe,Ni,Cr",
        "order": "2,3",
        "method": "Grid",
        "step": 0.25,
        "include_endpoints": true,
        "max_outputs": 16,
        "use_seed": true,
        "seed": 42
      }
    },
    {
      "class": "RandomOccupancyCard",
      "check_state": true,
      "params": {
        "source": "Auto (Comp tag)",
        "mode": "Exact",
        "samples": 2,
        "use_seed": true,
        "seed": 42
      }
    },
    {
      "class": "PerturbCard",
      "check_state": true,
      "params": {
        "engine_type": 0,
        "max_distance": 0.15,
        "max_num": 4,
        "use_seed": true,
        "seed": 42
      }
    },
    {
      "class": "GeometryFilterCard",
      "check_state": true,
      "params": {
        "min_pair_distance": 1.5,
        "require_finite_cell": true
      }
    },
    {
      "class": "FPSFilterDataCard",
      "check_state": true,
      "params": {
        "nep_path": "bundled:nep89",
        "n_samples": 60,
        "min_distance": 0.01,
        "backend": "auto",
        "strategy": "global",
        "existing_dataset_path": ""
      }
    }
  ]
}
```

---

## Pattern 2 — Generator Chain for Ordered Alloy Sublattices (No Seed Required)

Demonstrates `OrderedAlloyPrototypeCard` (generator, no `-i` input required) -> `SuperCellCard` -> `FiniteCellAlloyOccupancyCard`.

```json
{
  "workflow_schema": 2,
  "cards": [
    {
      "class": "OrderedAlloyPrototypeCard",
      "check_state": true,
      "params": {
        "prototype": "L12/A3B",
        "a_range": [3.55, 3.65, 0.05],
        "covera": 1.0,
        "sublattice_elements": "A:Ni,B:Al",
        "max_outputs": 10
      }
    },
    {
      "class": "SuperCellCard",
      "check_state": true,
      "params": {
        "mode": "scale",
        "output_mode": "single",
        "super_scale": [2, 2, 2]
      }
    },
    {
      "class": "FiniteCellAlloyOccupancyCard",
      "check_state": true,
      "params": {
        "site_rules": "{\"A\":{\"composition\":{\"Ni\":0.875,\"Fe\":0.125},\"elements\":[\"Ni\",\"Fe\"],\"mode\":\"fixed_fraction\"},\"B\":{\"composition\":{\"Al\":1.0},\"elements\":[\"Al\"],\"mode\":\"fixed_fraction\"}}",
        "arrangements_per_composition": 4,
        "use_seed": true,
        "seed": 42,
        "max_outputs": 40
      }
    }
  ]
}
```

---

## Pattern 3 — `CardGroup` Additive Pool with Post-Merge `filter_card`

Feeds one shared parent supercell to independent deformation paths (normal strain + shear + stochastic cell perturbation), sums their outputs instead of multiplying them, filters close contacts immediately after merge via `filter_card`, and then applies `PerturbCard`.

```json
{
  "workflow_schema": 2,
  "cards": [
    {
      "class": "SuperCellCard",
      "check_state": true,
      "params": {
        "mode": "scale",
        "output_mode": "single",
        "super_scale": [2, 2, 2]
      }
    },
    {
      "class": "CardGroup",
      "check_state": true,
      "card_list": [
        {
          "class": "CellStrainCard",
          "check_state": true,
          "params": {
            "axes": "isotropic",
            "x_range": [-6.0, 6.0, 2.0],
            "identify_organic": false
          }
        },
        {
          "class": "ShearMatrixCard",
          "check_state": true,
          "params": {
            "xy_range": [-0.06, 0.06, 0.03],
            "yz_range": [0.0, 0.0, 0.05],
            "xz_range": [0.0, 0.0, 0.05],
            "symmetric": true,
            "identify_organic": false
          }
        },
        {
          "class": "CellScalingCard",
          "check_state": true,
          "params": {
            "engine_type": 0,
            "max_scaling": 0.04,
            "max_num": 12,
            "perturb_angle": true,
            "use_seed": true,
            "seed": 42
          }
        }
      ],
      "filter_card": {
        "class": "GeometryFilterCard",
        "check_state": true,
        "params": {
          "min_pair_distance": 1.4,
          "require_finite_cell": true
        }
      }
    },
    {
      "class": "PerturbCard",
      "check_state": true,
      "params": {
        "engine_type": 0,
        "max_distance": 0.12,
        "max_num": 3,
        "use_seed": true,
        "seed": 42
      }
    }
  ]
}
```

---

## Pattern 4 — Merged `WorkflowFork` (`"merge": true`) for FM + Layered AFM -> Shared Spin Perturbation

Demonstrates `GroupLabelCard` -> `WorkflowFork(merge=true)` with FM and group-A/B AFM branches converging into `MagneticMomentRotationCard`.

```json
{
  "workflow_schema": 2,
  "cards": [
    {
      "class": "SuperCellCard",
      "check_state": true,
      "params": {
        "mode": "scale",
        "output_mode": "single",
        "super_scale": [2, 2, 2]
      }
    },
    {
      "class": "GroupLabelCard",
      "check_state": true,
      "params": {
        "miller_index": "001",
        "layer_tolerance": 0.05,
        "group_a": "A",
        "group_b": "B",
        "overwrite": true
      }
    },
    {
      "class": "WorkflowFork",
      "check_state": true,
      "merge": true,
      "branches": [
        {
          "id": "A",
          "name": "FM",
          "enabled": true,
          "cards": [
            {
              "class": "MagneticOrderCard",
              "check_state": true,
              "params": {
                "format": "noncollinear",
                "axis": [0.0, 0.0, 1.0],
                "magmom_map": "Fe:2.2,Ni:0.6",
                "gen_fm": true,
                "gen_afm": false,
                "gen_pm": false,
                "max_outputs": 4
              }
            }
          ]
        },
        {
          "id": "B",
          "name": "AFM_001",
          "enabled": true,
          "cards": [
            {
              "class": "MagneticOrderCard",
              "check_state": true,
              "params": {
                "format": "noncollinear",
                "axis": [0.0, 0.0, 1.0],
                "magmom_map": "Fe:2.2,Ni:0.6",
                "gen_fm": false,
                "gen_afm": true,
                "afm_mode": "group_ab",
                "afm_group_a": "A",
                "afm_group_b": "B",
                "gen_pm": false,
                "max_outputs": 4
              }
            }
          ]
        }
      ]
    },
    {
      "class": "MagneticMomentRotationCard",
      "check_state": true,
      "params": {
        "max_angle": 25.0,
        "num_structures": 10,
        "lift_scalar": true,
        "disturb_magnitude": true,
        "magnitude_factor": [0.85, 1.15],
        "use_seed": true,
        "seed": 42
      }
    }
  ]
}
```

---

## Pattern 5 — Terminal Unmerged `WorkflowFork` (`"merge": false`) for Separate Branch Exports

Use when two pipelines share a prepared parent but must stay in separate EXTXYZ files (for example, pristine vs single-vacancy magnetic comparisons, or training pool vs sealed benchmark curve). Run with:

```bash
nepkit workflow run fork_unmerged.json -i seed.vasp --scope branches --output-dir ./branches
```

```json
{
  "workflow_schema": 2,
  "cards": [
    {
      "class": "SuperCellCard",
      "check_state": true,
      "params": {
        "mode": "scale",
        "output_mode": "single",
        "super_scale": [3, 3, 3]
      }
    },
    {
      "class": "WorkflowFork",
      "check_state": true,
      "merge": false,
      "branches": [
        {
          "id": "A",
          "name": "pristine_fm",
          "enabled": true,
          "cards": [
            {
              "class": "SetMagneticMomentsCard",
              "check_state": true,
              "params": {
                "source": "Map/default magnitude",
                "format": "Non-collinear (vector)",
                "axis": [0.0, 0.0, 1.0],
                "magmom_map": "Fe:2.2"
              }
            },
            {
              "class": "CellStrainCard",
              "check_state": true,
              "params": {
                "axes": "isotropic",
                "x_range": [-4.0, 4.0, 2.0]
              }
            }
          ]
        },
        {
          "id": "B",
          "name": "vacancy_fm",
          "enabled": true,
          "cards": [
            {
              "class": "VacancyDefectCard",
              "check_state": true,
              "params": {
                "use_num": true,
                "num_condition": 1,
                "count_mode": "fixed",
                "max_structures": 3,
                "use_seed": true,
                "seed": 42
              }
            },
            {
              "class": "SetMagneticMomentsCard",
              "check_state": true,
              "params": {
                "source": "Map/default magnitude",
                "format": "Non-collinear (vector)",
                "axis": [0.0, 0.0, 1.0],
                "magmom_map": "Fe:2.2"
              }
            }
          ]
        }
      ]
    }
  ]
}
```
