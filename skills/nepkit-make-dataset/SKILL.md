---
name: nepkit-make-dataset
description: Design, validate, and run portable NepTrainKit Make Dataset workflows (`workflow_schema: 2`) from materials goals and seed structures. Use when users ask to build or revise NEP training datasets, expand supercells, scan strains/defects/alloys/slabs/magnetism/solvation, filter candidates via GeometryFilter or FPS, or export Make Dataset JSON / DFT POSCAR+MAGMOM batches (构建数据集, 扩胞微扰, 生成训练集工作流, 缺陷/合金/磁性结构生成).
---

# NepTrainKit Make Dataset Workflow

Build validated, reproducible `workflow_schema: 2` JSON pipelines using NepTrainKit's 44 registered cards and containers without guessing card parameters or structure constraints.

## Core Execution Rules

- **Ground every schema live**: Never guess `params` keys, `Literal` choices, bounds, or units from memory. Query the installed `nepkit cards` CLI (or MCP `list_cards`).
- **Inspect seeds before designing**: Never assume lattice dimensions, atom counts, element order, PBC flags, `group` labels, or magnetic moments. Inspect supplied seed files first.
- **Confirm before large runs**: Agree on what varies vs stays fixed, atom/structure budgets, and a plain-text flowchart before generating heavy batches.
- **Validate and dry-run before handoff**: Every delivered workflow JSON must pass `nepkit workflow validate` and, whenever a seed file is available, a bounded dry-run (`dry_run_workflow` or a small test run).

## Step 1 — Inspect Seed Structures & Clarify Materials Constraints

Inspect any supplied seed file (`.xyz`, `.extxyz`, `.vasp`, `POSCAR`, `.cif`) first:

- **With MCP**: call `inspect_seed_structures(path="seed.vasp", max_frames=10)` to inspect frame count, formulas, atom counts, lattice `(a, b, c, alpha, beta, gamma)`, PBC, `Config_type`, magnetic-moment arrays, and `group` labels without exposing raw coordinates.
- **With CLI / Python**:
  ```bash
  python -c "from ase.io import read; s=read('seed.vasp'); print(s.get_chemical_formula(), len(s), s.cell.cellpar().round(3), s.pbc.tolist(), list(s.arrays))"
  ```
  (After writing a workflow JSON, `nepkit workflow preview workflow.json -i seed.vasp` checks whether the workflow requires input and reports the parsed frame count.)

Clarify only the consequential materials decisions (ask one focused question at a time with a sensible default):
1. **Physics scope**: What varies (strain, vacancies, doping, composition, magnetic order, slip, solvation) and what stays fixed (pure references, vacuum axis, sublattice stoichiometry)?
2. **Cell & atom budget**: Periodic supercell size needed for integer stoichiometry, periodic-image defect separation, or magnetic periodicity (e.g., even AFM layers, commensurate finite-$q$ wavelengths). Keep vacuum/non-periodic axes at repeat `1` (`fixed_axis_flags` in `SuperCellCard`). Skip expansion if the seed already satisfies the constraint.
3. **Target pool size & delivery mode**: Expected structure count before/after filtering, single merged EXTXYZ vs per-branch EXTXYZ files, or GUI review / DFT `POSCAR`+`MAGMOM.txt` export.

For defect placement, GSFE paths, and collinear/noncollinear magnetic sampling rules, read [references/defects-and-magnetism.md](references/defects-and-magnetism.md).

## Step 2 — Query Live Card Schemas & Enforce Prerequisites

Discover available cards and inspect exact parameter contracts before writing JSON:

```bash
nepkit cards                                                          # 44-card summary (kind, input/no-input, field count)
nepkit cards --kind generator --json                                  # list generator cards (no input seed needed)
nepkit cards --card SuperCellCard PerturbCard FPSFilterDataCard --json # full types, defaults, choices, bounds, units
```

When connected to `nepkit mcp`, call `list_cards()` for a compact summary or `list_cards(cards=[...], detail="full")` for complete schemas.

**Check `discoverable` status and skip deprecated compatibility cards**:
- Prefer `StrictGSFEPathCard` over deprecated `StackingFaultCard` (`discoverable: false`).
- Prefer `LocalMagneticResponseCard` or `SOCTextureResponseCard` over deprecated `SmallAngleSpinTiltCard` and `SpinSpiralCard` (`discoverable: false`).

**Enforce mandatory cross-card prerequisites**:
- **Composition sweeps**: `CompositionSweepCard` only writes `Comp(...)` tags into `Config_type` and does **not** mutate atomic species. Always follow it with `RandomOccupancyCard` using `"source": "Auto (Comp tag)"`.
- **Ordered alloy sublattices**: Pair `OrderedAlloyPrototypeCard` (generator, builds base cells with `A`/`B` sublattice labels) -> `SuperCellCard` -> `FiniteCellAlloyOccupancyCard`.
- **Layer-based AFM or group-pair response**: Run `GroupLabelCard` (writes alternating `A`/`B` into `atoms.arrays["group"]` along `miller_index`) upstream of `MagneticOrderCard(afm_mode="group_ab")`, `LocalMagneticResponseCard` (group-pair canting), or group-targeted `RandomDopingCard` / `RandomVacancyCard`.
- **Magnetic moment initialization**: Initialize moments with `SetMagneticMomentsCard` or `MagneticOrderCard` before downstream `MagneticMomentRotationCard`, `SpinDisorderCard`, `LocalMagneticResponseCard`, `MagnetoelasticResponseCard`, or `SOCTextureResponseCard` (unless the seed already carries valid moments).
- **Portable descriptor FPS**: In `FPSFilterDataCard`, set `"nep_path": "bundled:nep89"` for zero-path portable workflows (or point to the project's trained `nep.txt` when domain-specific/spin descriptors are needed). Set `"existing_dataset_path"` during active learning to warm-start FPS against an existing `train.xyz`.
- **Lattice + atomic perturbation order**: Apply lattice deformation (`CellStrainCard`, `CellScalingCard`, `BainPathCard`, `ShearAngleCard`, `ShearMatrixCard`) **before** `PerturbCard`.

## Step 3 — Budget the Candidate Pool & Choose Topology

Compute candidate counts explicitly before setting per-card limits:
- **Serial cards multiply** yields ($N_{\text{out}} = N_{\text{in}} \times k_1 \times k_2$). Keep serial chains bounded to prevent combinatorial explosion.
- **`CardGroup` adds** yields across independent children fed the same parent ($N_{\text{out}} = \sum_i N_i$) and merges them, optionally through a dataset `"filter_card"` (`GeometryFilterCard` or `FPSFilterDataCard`).
- **`WorkflowFork` runs up to 3 independent branches**:
  - `"merge": true` merges enabled branch outputs into a shared downstream card (e.g., FM + AFM branches merging into `MagneticMomentRotationCard`).
  - `"merge": false` (terminal only — an unmerged fork MUST be the last enabled card) keeps branches separate for per-branch export (`--output-dir` or GUI per-branch export).

Consult [references/card-composition-patterns.md](references/card-composition-patterns.md) for verified `workflow_schema: 2` JSON skeletons covering serial chains, `CardGroup` + `filter_card`, merged vs unmerged `WorkflowFork`, and cross-card chains.

Present a brief plain-text flowchart showing inputs, card order, branches/merges, key parameters/units, estimated counts, and filtering/export points before finalizing JSON for complex workflows.

## Step 4 — Validate, Dry-Run, Execute, or Hand Off to GUI

### 1. Static schema & parameter validation (always required)
```bash
nepkit workflow validate workflow.json --json
nepkit workflow preview workflow.json -i seed.vasp
```
Exit code `0` means valid; `2` reports exact `code`, `path`, and `card` errors. With MCP, call `validate_workflow(workflow_path="workflow.json", input_count=1)` to also inspect estimated peak output scale and explosion risk (`low` / `medium` / `high` / `blocked`).

### 2. In-memory dry-run (catches structure-dependent `CardOperationError`)
- **With MCP**: call `dry_run_workflow(workflow_path="workflow.json", seed_path="seed.vasp", max_outputs=20)` — runs in memory on at most 1 seed frame (0 for generators), blocks unsafe peak > 1000, and reports per-stage counts, output formulas, atom-count range, and shortest pair-distance health (`ok`, `warning` < 1.0 Å, `critical` < 0.5 Å).
- **With CLI**: test on a 1-frame seed (or temporary reduced counts) before full execution:
  ```bash
  nepkit workflow run workflow.json -i seed.vasp -o preview_out.xyz --scope final
  ```

### 3. Headless execution options
```bash
# Final output only (default --scope final)
nepkit workflow run workflow.json -i seed.vasp -o candidates.xyz --scope final

# Unmerged terminal WorkflowFork -> one EXTXYZ per branch
nepkit workflow run fork_workflow.json -i seed.vasp --scope branches --output-dir ./branch_outputs

# Extract one intermediate stage or card class (mutually exclusive with --scope / --output-dir)
nepkit workflow run workflow.json -i seed.vasp -o stage3.xyz --stage 3
nepkit workflow run workflow.json -i seed.vasp -o strained.xyz --card CellStrainCard
```
Omit `-i` for generator-led workflows (`CrystalPrototypeBuilderCard`, `OrderedAlloyPrototypeCard`). Use `--scope all` only for diagnostics (concatenates every intermediate stage).

### 4. Desktop GUI handoff & DFT batch export
Users can import the validated JSON directly in NepTrainKit's **Make Dataset** workbench via **Load -> Open** (or copy JSON and press **`Ctrl+V`** on the canvas), inspect any card's outputs in the **inline 3D preview**, and export either:
- **EXTXYZ** (single final file or per-branch files for unmerged forks), or
- **Save -> Export DFT POSCAR batch folder...**, which writes numbered VASP5 directories (`0000/POSCAR`, plus `0000/MAGMOM.txt` aligned to sorted species order whenever collinear/noncollinear moments exist) alongside a top-level `manifest.json`.
