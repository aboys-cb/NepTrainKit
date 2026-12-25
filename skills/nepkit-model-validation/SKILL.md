---
name: nepkit-model-validation
description: Manage NepTrainKit validation libraries, seal benchmark sets, evaluate and compare NEP model versions (`nep.txt`), inspect multi-model scorecards and regression verdicts, and interpret EFV, EOS/mEOS, reference response (including four-state exchange), and reference-free diagnostic protocols via `nepkit validate` and MCP `validation_scorecard` (模型验证, 势函数对比, 基准评测, EOS 状态方程, 四态法磁交换, 回归检测).
---

# NepTrainKit Model Validation

Evaluate `nep.txt` iterations against sealed, immutable benchmark suites, compare candidate models against a baseline with automated regression exit codes, and turn failure modes into targeted active-learning seeds.

## Step 1 — Operate the Validation Library via CLI & MCP

All global flags (`--library`, `--backend`, `--json`) go **before** the subcommand in `nepkit validate` (also available as `nepkit-validate`). Default library location comes from `NEPTRAINKIT_LIBRARY` or the user setting.

### End-to-End CLI Playbook
```bash
# 1. Register / snapshot a nep.txt model version (SHA-256 content-addressed)
nepkit validate --library ./val_lib --json capture runs/gen1/nep.txt --name gen1 --dataset runs/gen1/train.xyz --star

# 2. Seal labelled EXTXYZ reference sets into the library
nepkit validate --library ./val_lib --json import holdout_efv.xyz --name "Holdout EFV" --source DFT --protocol efv --note "PBE, 520 eV"
nepkit validate --library ./val_lib --json import fe_bcc_fm_eos.xyz --name "Fe bcc FM EOS" --source DFT --protocol eos --note "PBE, fixed FM"
nepkit validate --library ./val_lib --json import four_state_j.xyz --name "Fe 1NN Jij" --source DFT --protocol response --analysis four_state_recipe.json --note "SOC off"

# 3. Assemble a suite and pin a baseline model
nepkit validate --library ./val_lib --json suite create FeSuite <set_id_1> <set_id_2> <set_id_3>
nepkit validate --library ./val_lib --json suite add FeSuite <extra_set_id>
nepkit validate --library ./val_lib --json suite baseline FeSuite gen1_or_model_id --note "Production v1 baseline"

# 4. Evaluate a candidate nep.txt (or model id) on the suite and print the scorecard
nepkit validate --library ./val_lib --backend auto --json run runs/gen2/nep.txt --suite FeSuite

# 5. Inventory & garbage collection
nepkit validate --library ./val_lib --json list models
nepkit validate --library ./val_lib --json list sets
nepkit validate --library ./val_lib --json suite list
nepkit validate --library ./val_lib --json library --gc --days 30
```

Pass `--force` to `run` to bypass cached run results. Pass `--allow-large` to `import` only when deliberately sealing very large benchmark files.

### Automated Gate Exit Codes (`nepkit validate run`)
- **`0`**: Completed cleanly with **0 regressions** against the suite baseline and **0 diagnostic check failures**.
- **`1`**: Completed, but **at least one baseline regression** (`row.regressions > 0`) **or** at least one reference-free diagnostic consistency failure (`check_failures > 0`).
- **`2`**: Execution failed, suite is empty, model/set error occurred, or baseline comparison is incomplete (`complete: false` or `comparison_complete: false`).

### Read-Only MCP Inspection (`validation_scorecard`)
When connected to `nepkit mcp`, query cached library state without running live inference or modifying SQLite:
- List suites and models: `validation_scorecard(action="list", library_path="./val_lib", starred_only=false)`
- Read a suite scorecard: `validation_scorecard(action="scorecard", library_path="./val_lib", suite="FeSuite", model_ids=[1, 2], tolerance=0.05)`
- Local paths are stripped unless `include_paths=true` is explicitly requested.

### Projects, Multi-Branch mEOS, Diagnostic Plans & Sharing Packages
Operations beyond the core CLI subcommands (`capture`, `import`, `suite`, `run`, `list`, `library`) are managed in the desktop **Model Validation** workbench or via `NepTrainKit.core.validation` Python APIs (see [references/protocols-and-cli-playbook.md](references/protocols-and-cli-playbook.md)):
- **Projects**: Organize models by project in the desktop Model Validation UI or via `ValidationService.save_model(..., project_name=...)`.
- **Multi-branch `mEOS` splitting**: Split a multi-phase or multi-magnetic-order EOS file into separate sealed EOS sets automatically via the GUI EOS group importer or `ValidationService.import_eos_groups(...)`.
- **Reference-free diagnostic plans**: Create unlabelled scan specs (`DiagnosticSpec`) via the desktop **New reference-free diagnostic** wizard or `encode_experiment` / `ValidationService.create_diagnostic_plan(...)`, then run via CLI/GUI.
- **Portable validation sharing packages (`.zip`, v1)**: Export/import reproducible reference suites (SHA-256 verified EXTXYZ + optional `nep.txt`, max 512 MiB, never bundling cached predictions) via the desktop **Model Validation** Share/Import actions or `NepTrainKit.core.validation.package` (`build_package`, `export_package`, `inspect_package`, `import_package`). Note: v1 packages support reference protocols (`efv`, `eos`, `response`) and exclude `diagnostic` plans.

## Step 2 — Interpret All 4 Validation Protocols

Read [references/protocols-and-cli-playbook.md](references/protocols-and-cli-playbook.md) for exact metric tables, analysis JSON schemas, and formatting constraints.

| Protocol | Primary Purpose | Headline Scorecard Metrics | Key Physical Pitfall to Check |
|---|---|---|---|
| `efv` | Holdout parity across diverse structures | `energy_rmse` (meV/atom), `force_rmse` (meV/Å), `mforce_rmse` (meV/μB), `virial_rmse` (meV/atom) | Independent label masks: confirm evaluated component counts and inspect worst-frame outliers, not just global RMSE. |
| `eos` / `mEOS` | Single-branch bulk energy–volume curve & Birch-Murnaghan fit | `shape_rmse` (meV/atom), `v0_error` (%), `b0_error` (%) | `shape_rmse` removes one constant offset per branch—never compare relative phase stability across aligned EOS curves; keep each phase/magnetic order in its own EOS set with $\ge 5$ bracketed volume points. |
| `response` | Differential energies, scans, combinations, four-state exchange $J_{ij}$ / DMI, cross terms, or grouped EFV `slices` | `response_rmse`, `max_response_error` (plus `sign_mismatches`, `excluded_groups`; or EFV metrics for `slices`) | Check `sign_mismatches > 0` (wrong ordering/coupling sign even when RMSE looks small) and inspect `exchange.projections` / `symmetric_chiral` for four-state scans. |
| `diagnostic` | Reference-free internal physics & derivative consistency (`volume`, `displacement`, `spin_angle`, `spin_magnitude`) | `energy_span` (meV/atom, unranked), `check_failures` | Never proves external accuracy; `check_failures > 0` signals broken analytic forces/virials/mforces, translational drift, or violated declared time-reversal / spin-rotation symmetry. |

### Baseline Verdict Semantics
Each non-baseline cell receives `verdict` (`better`, `worse`, `same`, or `null` for unranked metrics) using relative tolerance `tolerance` (default `5%`) OR metric-specific `abs_tolerance` (`0.1%` for `v0_error`, `1.0%` for `b0_error`). A single `worse` cell increments `row.regressions` and makes `nepkit validate run` return exit code `1`.

## Step 3 — Convert Regressions into Active-Learning Seeds

Never respond to a validation failure by randomly inflating `train.xyz`. Map the specific regression directly to a targeted sampling recipe:
- **Worst-frame `efv` spikes**: Inspect failing holdout indices and chemical/magnetic motifs -> run `nepkit-dataset-audit` to confirm whether `train.xyz` has conflicting labels or a coverage hole -> sample around similar prototypes/strains/spin states with `nepkit-make-dataset`.
- **`eos` / `mEOS` `v0_error` / `b0_error` or high-compression curvature drift**: Add `CellStrainCard` (isotropic & uniaxial/triaxial) + `BainPathCard` on the failing phase/magnetic branch, keeping volume bounds wide enough to bracket the minimum.
- **`response` `sign_mismatches` or `four_state` $J_{ij}$ error**: Generate controlled `LocalMagneticResponseCard` / `MagnetoelasticResponseCard` / `SOCTextureResponseCard` or phase-ordering (`OrderedAlloyPrototypeCard` / `MagneticOrderCard`) candidates matching the failing response coordinate; preserve full `response_group` sets in DFT labeling.
- **`diagnostic` `check_failures > 0`**: Fix model architecture/descriptor/backend/input-spin setup first (e.g., spin-model derivative mismatch, cutoff discontinuity, or non-smooth short-range repulsion) before spending DFT compute.
