# Model Validation Protocols & CLI Playbook

Verified reference for `nepkit validate` CLI subcommands, JSON scorecard fields, protocol data contracts, and portable sharing packages.

## 1. Verified `nepkit validate` CLI Reference

Global options (placed **before** the subcommand):
- `--library <DIR>`: Validation library directory (defaults to `NEPTRAINKIT_LIBRARY` or saved user setting).
- `--backend {auto,cpu,cuda}`: Inference backend for `run` (default `auto`).
- `--json`: Emit compact machine-readable JSON to stdout.

| Subcommand | Exact Synopsis | Notes |
|---|---|---|
| `capture` | `nepkit validate capture <nep.txt> [--name NAME] [--dataset PATH] [--star]` | Snapshots `nep.txt` by SHA-256; records `model_kind` and `elements`. |
| `import` | `nepkit validate import <file.xyz> --name NAME --source {DFT,Other,Demo} [--protocol {efv,eos,response,diagnostic}] [--analysis RECIPE.json] [--note TEXT] [--allow-large]` | Seals immutable reference frames. Passing `--analysis` implies `--protocol response` unless overridden. |
| `suite create` | `nepkit validate suite create <name> [<set_id> ...]` | Creates a named benchmark suite with optional initial set IDs. |
| `suite add` | `nepkit validate suite add <suite> <set_id> [<set_id> ...]` | Appends existing sealed set IDs to `<suite>` (name or numeric ID). |
| `suite baseline` | `nepkit validate suite baseline <suite> <model> [--note TEXT]` | Pins a baseline by `nep.txt` path or numeric model ID. |
| `suite list` | `nepkit validate suite list` | Lists all suites with IDs and `baseline_model_id`. |
| `run` | `nepkit validate run <model> --suite <suite> [--force]` | Evaluates `<model>` (`nep.txt` path or numeric ID), prints scorecard, returns `0` / `1` / `2`. |
| `list` | `nepkit validate list {models,sets}` | Lists captured model versions or sealed benchmark sets. |
| `library` | `nepkit validate library [--gc] [--days 30]` | Shows library root & byte usage (`objects`, `results`, `database`); `--gc` prunes stale auto-captured versions and orphans. |

### Exit Codes for `nepkit validate run`
- `0`: All suite items succeeded, baseline comparison (if configured) is complete, `row.regressions == 0`, and all diagnostic runs have `check_failures == 0`.
- `1`: Run completed, but `candidate["regressions"] > 0` OR any diagnostic item reported `metrics["check_failures"] > 0`.
- `2`: Error (`ValueError`/`OSError`), empty suite, any item `status != "succeeded"`, `candidate["complete"] == false`, or ranked baseline comparison incomplete (`candidate["comparison_complete"] == false`).

### Scorecard JSON Structure (`nepkit validate --json run ...` or MCP `validation_scorecard`)
```json
{
  "suite": { "id": 1, "name": "FeSuite", "baseline_model_id": 1, "baseline_note": "..." },
  "columns": [
    {
      "set_id": "...", "set_name": "Holdout EFV", "protocol": "efv", "protocol_version": 3,
      "metric": "energy_rmse", "label": "Energy RMSE", "unit": "meV/atom",
      "better": "lower", "abs_tolerance": 0.0
    }
  ],
  "rows": [
    {
      "model_id": 2, "name": "gen2", "content_hash": "...", "project_name": "Inbox",
      "is_baseline": false, "starred": false, "model_type": "NEP", "model_kind": "nep4",
      "cells": [
        { "value": 1.42, "status": "succeeded", "error": "", "run_id": "...", "verdict": "better" }
      ],
      "regressions": 0, "total_sets": 3, "completed_sets": 3, "failed_sets": 0,
      "complete": true, "comparison_complete": true
    }
  ],
  "tolerance": 0.05
}
```
Verdict rules (`tolerance = 0.05` default):
- `better="lower"`: smaller value wins; `better="closer-to-zero"` (`v0_error`, `b0_error`): smaller `abs(value)` wins; `better="none"` (`diagnostic` metrics, `excluded_groups`): unranked (`verdict: null`).
- Within `max(tolerance * max(|baseline|, 1e-12), abs_tolerance)` -> `"same"`.

---

## 2. Protocol Formatting Rules & Analysis Recipes

### A. `efv` (Energy / Force / Virial / Magnetic Force, `version=3`)
- **Requirements**: Non-empty EXTXYZ with at least one finite reference label among `energy`, `forces`, `virial`/`stress`, or `mforce`/`force_mag`.
- **Headline metrics**: `energy_rmse` (meV/atom), `force_rmse` (meV/Å), `mforce_rmse` (meV/μB), `virial_rmse` (meV/atom). Secondary: corresponding MAE metrics.
- **Masking**: Each quantity is evaluated independently on structures carrying that label; if `mforce` labels exist on a non-spin model, a warning is emitted and `mforce_rmse` is omitted rather than crashing.

### B. `eos` & Multi-Branch `mEOS` (`version=2`)
- **Strict single-branch requirements**:
  - At least **5** fully periodic (`pbc="T T T"`) bulk frames with positive, unique volumes.
  - Identical atom counts and species order across all frames.
  - Identical input magnetic order and moment magnitudes across all frames (tolerance `1e-7`).
  - Finite reference energies; Birch-Murnaghan `v0_error` / `b0_error` require a bracketed interior energy minimum (if the minimum sits at the first or last volume point, a warning is recorded and `V₀`/`B₀` are omitted instead of extrapolated).
- **Headline metrics**: `shape_rmse` (meV/atom, single least-squares offset removed), `v0_error` (%, `abs_tolerance=0.1`, `closer-to-zero`), `b0_error` (%, `abs_tolerance=1.0`, `closer-to-zero`). Secondary: `max_shape_error`, `raw_rmse`.
- **Multi-branch `mEOS` rule**: Never mix two crystal phases or two magnetic orders (e.g., FM + AFM) in one `eos` set. Split them into separate files before `nepkit validate import --protocol eos`, or split automatically in the desktop GUI / headless Python via `ValidationService.import_eos_groups(...)`.

### C. `response` (Reference Response Analysis, `version=1` / `slices` `version=2`)
Pass a JSON recipe file via `nepkit validate import data.xyz --name "..." --source DFT --protocol response --analysis recipe.json`.

Supported `mode` values:
1. **`scan`**: 1D/2D response curve vs `x_field` (e.g. `volume_per_atom`, `volume`, or EXTXYZ `info` scalar field; optional `second_axis`), relative to each group's minimum when `relative: true`.
2. **`difference`**: Energy/stress difference relative to `reference` state within each fixed-geometry group (`state_fields` required).
3. **`combination`**: Explicit linear combination of named states (`terms: [[[state_vals], coeff], ...]`).
4. **`four_state`**: Independent two-spin four-state energy difference $E(1,1) + E(-1,-1) - E(1,-1) - E(-1,1)$ on fixed geometry with `state_fields` of length 2 taking values `1` and `-1`.
   - Set `"extract_exchange": true` (requires `"normalization": "total"`, explicit `"pair_fields"`, `"axis_fields"`, `"index_base": 0 | 1`, positive `"multiplicity"`) to extract unit-spin bilinear exchange projections $J_{ij}^{\alpha\beta}$ under $H = \sum \mathbf{e}_i^T \mathbf{J}_{ij} \mathbf{e}_j$ and symmetric / chiral (DMI) decompositions when crossed off-diagonal axis pairs are present.
5. **`cross`**: Four-point `(1,1)+(0,0)-(1,0)-(0,1)` cross-coupling difference (e.g. magnetoelastic strain $\times$ spin cross term).
6. **`slices`**: Grouped EFV accuracy breakdown by `group_fields` (reports EFV RMSE/MAE metrics per slice).

**Verified `four_state` exchange recipe example (`four_state_recipe.json`)**:
```json
{
  "mode": "four_state",
  "group_fields": ["pair_id", "axis_i", "axis_j"],
  "state_fields": ["s_i", "s_j"],
  "normalization": "total",
  "energy_unit": "meV",
  "quantity": "energy",
  "extract_exchange": true,
  "pair_fields": ["site_i", "site_j"],
  "axis_fields": ["axis_i", "axis_j"],
  "index_base": 0,
  "multiplicity": 1.0
}
```
Required invariants for `extract_exchange: true`: explicit finite 3D vector moments (`spin`), constant nonzero moment lengths on the target pair, all non-pair spins fixed across the 4 frames, and independently flipped pair directions.

### D. `diagnostic` (Reference-Free Diagnostic, unlabelled single seed)
- Encodes a single clean seed frame with `info["ntk_diagnostic"]` containing `DiagnosticSpec`:
  - `kind`: `"volume"` ($\Delta V/V$ %), `"displacement"` (Å along `axis`), `"spin_angle"` (° around `axis` non-parallel to target spin), or `"spin_magnitude"` (moment scale factor; requires `variable_moments: true`).
  - `low`, `high`, `points` ($3..101$, bracketing origin `0.0` or `1.0` for `spin_magnitude`), `atom` (0-based), `axis`, `derivative_step`, `abs_tolerance`, `rel_tolerance`.
  - Symmetry opt-ins: `zero_field` (enables time-reversal check $\mathbf{m} \to -\mathbf{m}$), `no_soc` (with `zero_field`, enables global spin-rotation invariance check).
- Built-in consistency checks:
  1. **Energy–generalized force consistency**: Compares central finite-difference $\text{d}E/\text{d}x$ (step halving $h, h/2, h/4$) against analytic virial/force/mforce derivative at origin (`pass` / `fail` / `undetermined` / `not_applicable`).
  2. **Global translational invariance**: Rigid shift of all atoms; tolerance $10^{-5}$ eV/atom.
  3. **Time-reversal & global spin-rotation invariance** (spin kinds only when declared): tolerance $10^{-5}$ eV/atom.
- Create headless diagnostic EXTXYZ files via Python:
  ```python
  from pathlib import Path
  from ase.io import read
  from NepTrainKit.core.validation.protocols.diagnostic import DiagnosticSpec, encode_experiment

  seed = read("seed.xyz")
  spec = DiagnosticSpec(kind="volume", low=-6.0, high=6.0, points=13)
  Path("diag_vol.xyz").write_bytes(encode_experiment(seed, spec))
  ```
  Then import with `nepkit validate import diag_vol.xyz --name "Vol diag" --source Other --protocol diagnostic`.

---

## 3. Portable Validation Sharing Packages (v1 `.zip`)

Share sealed reference suites (and optional baseline/candidate `nep.txt` files) across machines via the desktop **Model Validation** workbench or Python:

```python
from NepTrainKit.core.validation.library import Library
from NepTrainKit.core.validation.service import ValidationService
from NepTrainKit.core.validation.package import build_package, export_package, inspect_package, import_package

svc = ValidationService(Library("./val_lib"))
preview = build_package(svc, suite_id=1, model_ids=[1])
export_package(preview, "FeSuite_v1.zip")

# On another machine:
incoming = inspect_package("FeSuite_v1.zip")
import_package(svc, incoming, name="FeSuite_imported", project_name="FeAlloy")
```
Key invariants:
- Archive format `neptrainkit-validation` version `1` (`manifest.json` + `objects/<sha256>`), max unpacked size `512 MiB`.
- Every object SHA-256 and protocol check is re-verified on import; cached predictions are **never** imported.
- Reference-free `diagnostic` plans are not included in v1 sharing packages; keep diagnostic plans local or share their seed + `DiagnosticSpec` JSON separately.
