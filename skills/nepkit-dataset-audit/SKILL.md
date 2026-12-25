---
name: nepkit-dataset-audit
description: Audit NEP training and candidate EXTXYZ/XYZ datasets headlessly with `nepkit audit` (or MCP `audit_dataset`), diagnose data-quality blockers, composition/prototype coverage, magnetic-order balance, and shell-resolved chemical/magnetic SRO, and produce both Show NEP cleaning filters and Make Dataset gap-filling plans (训练集审计, 数据清洗, 异常结构排查, SRO 短程序分析, 磁序分布审计).
---

# NepTrainKit Dataset Audit

Run headless, privacy-safe diagnostics on EXTXYZ/XYZ datasets, triage blockers vs physical extremes, and deliver two concrete outputs: **Show NEP cleaning filters** and **Make Dataset gap-filling recipes**.

## Step 1 — Run the Headless Audit

### CLI
```bash
# Baseline audit (data quality, composition, config types, labels, phase, magnetism, chemical SRO)
nepkit audit train.xyz --json -o audit_summary.json

# With trained/seed nep.txt to unlock NEP cutoff-aware local_chemistry & pair_contacts audits
nepkit audit train.xyz --model nep.txt --json -o audit_summary.json
```

Useful flags:
- `--model <nep.txt>`: **Pass whenever a NEP model exists.** Without `--model`, `local_chemistry` and `pair_contacts` report `status: "unavailable"`. With `--model`, NepTrainKit inspects radial and angular cutoff neighbor counts, absent model elements, zero-contact pairs, and low-support pairs.
- `--scope {active,all}`: Scope recorded in the summary (default `active`).
- `--no-phase` / `--no-magnetism`: Skip phase or magnetic inventory on huge non-crystalline/non-magnetic pools when speed matters.
- `--include-paths`: Retain `source.source_path`, `source.model_path`, and `source.dataset_id`. **Omit by default** so exported JSON summaries strip local paths/project names; raw atomic coordinates are always omitted (`privacy.raw_coordinates_omitted: true`).

### MCP (Read-Only)
When connected to `nepkit mcp`, call:
```json
{
  "dataset_path": "train.xyz",
  "model_path": "nep.txt",
  "include_phase": true,
  "include_magnetism": true,
  "include_paths": false,
  "include_structure_indices": true,
  "max_index_samples": 20
}
```
using the `audit_dataset` tool.

### Top-Level JSON Contract
Inspect these exact top-level keys from `nepkit audit --json`:
- `schema_version`, `generated_at`, `ruleset_version`, `privacy`, `fingerprints`, `scope`
- `overview`: `structure_count`, `elements`, `composition_point_count`, `atom_count_range`, `config_type_count`, `missing_config_type_count`, `label_counts`, `data_quality`, `finding_counts` (includes `readiness`: `clear` | `review_recommended` | `action_required`), `phase_distribution`, `magnetic_distribution`, `chemical_sro`
- `dimensions`: 6 entries (`data_quality`, `composition`, `config_types`, `label_ranges`, `local_chemistry`, `pair_contacts`)
- `local_chemistry`: radial/angular cutoff environment counts + nested `pair_contacts` (`zero_contact_pairs`, `low_support_pairs`, `not_co_occurring_pairs`)
- `findings`: prioritized list sorted `blocker` -> `review` -> `evidence` -> `unavailable`, each with `code`, `kind`, `severity`, `observed`, `rule`, `limit`, `affected_structure_count`, and bounded `sample_structure_indices`
- `disclaimer` (and `source` only if `--include-paths` is passed)

## Step 2 — Diagnose Systematically Across 4 Axes

Consult [references/findings-and-sro-remediation.md](references/findings-and-sro-remediation.md) for the complete finding-code table, SRO thresholds, and remediation mappings.

### Axis 1 — Data Integrity & Label Sanity (`data_quality`, `label_ranges`, `config_types`)
- **Blockers (`kind: "blocker"`) — fix or drop before GPUMD training**:
  - `data_quality:empty_structure`, `nonfinite_geometry`, `invalid_pbc`, `invalid_cell`, `unknown_elements`, `invalid_label_shape`, `nonfinite_labels`
  - `data_quality:short_distance` (any pair $< 0.5$ Å under declared PBC; verify whether intentional collision data or corrupt geometry)
  - `data_quality:label_conflicts` (identical geometry within $10^{-8}$ rounding but conflicting energy/force/virial labels — typically mixed DFT settings, magnetic states, or unconverged SCF)
- **Review signals (`kind: "review"`) — inspect, never blind-delete**:
  - `data_quality:exact_duplicates` (check intentional weighting vs accidental merge)
  - `label_ranges:energy_high_tail` (top 5% energy/atom) and `label_ranges:force_high_tail` (top 10% max force): check whether physically intended (defects, melts, high pressure) or unconverged DFT outliers.
  - Check `overview.missing_config_type_count` and `overview.label_counts` (missing virial/stress or force labels across subsets).

### Axis 2 — Composition, Crystal-Prototype & Local-Chemistry Coverage
- Inspect `overview.elements`, `overview.composition_point_count`, and `composition:<Elem>` low-frequency ranges.
- Inspect `overview.phase_distribution`: `structure_phases`, `structure_phase_fractions`, `local_phase_fractions`, and `confirmed_candidates` across standard crystal prototypes (`fcc`, `bcc`, `hcp`, `diamond`, `l10`, `l12`, `b1`, `b2`, `b3`, `b4`, `fluorite`, `nias`, `d03`, `l21`, `c1b`, `d019`, `c14`, `c15`, `mixed`, `unresolved`).
- When `--model nep.txt` was passed, check `local_chemistry.absent_model_elements`, `local_chemistry.sparse_bin_count`, and `local_chemistry.pair_contacts.zero_contact_pairs` / `low_support_pairs` inside radial and angular cutoffs.

### Axis 3 — Magnetic-Order Inventory (`overview.magnetic_distribution`)
- Check `orders` and `order_fractions` (`fm`, `afm_layered`, `afm_double_layered`, `afm`, `ferrimagnetic`, `pm_like`, `noncollinear`, `unresolved`, `low_moment`, `no_spin`).
- Check global balance metrics: `mean_net_moment_ratio`, `mean_collinearity`, `mean_q_peak_strength`.
  - `mean_collinearity` near `1.0` with zero `noncollinear` / `pm_like` frames warns a spin-NEP model has never seen canted or finite-temperature disordered spins.
  - High `missing_spin_count` (`no_spin`) mixed into a magnetic dataset indicates frames missing the canonical per-atom `spin` column.
- Check `element_summaries` (per-species moment & order) and `element_pair_summaries` (`parallel` / `antiparallel` / `mixed` coupling balance).

### Axis 4 — Shell-Resolved Chemical SRO, Magnetic SRO & Chem-Mag Coupling
- **Chemical SRO** (`overview.chemical_sro`): Inspect `regimes` (`sro_ordered`, `sro_random`, `sro_clustered`, `sro_single_element`) and 1NN/2NN hetero-pair Warren-Cowley $\alpha$ in `shell_chemical_pairs`:
  - $\alpha < -0.10$: chemical ordering (hetero-neighbor preference)
  - $-0.10 \le \alpha \le +0.10$: random solid solution
  - $\alpha > +0.10$: chemical clustering / phase segregation (homo-neighbor preference)
  - Missing one regime (e.g., all random solid solutions with zero ordered or clustered frames) causes poor phase-stability / order-disorder transferability.
- **Magnetic SRO & Chem-Mag Coupling** (`overview.magnetic_distribution.shell_magnetic_pairs` and `chem_mag_coupling`): Check 1NN/2NN spin `correlation`, `parallel_fraction`, `antiparallel_fraction`, `mean_chirality`, and whether magnetic moments/local spin correlations are sampled across varying unlike-neighbor counts (`unlike_neighbor_count`, `dominant_ligand`, `mean_moment`, `moment_std`).

## Step 3 — Deliver Dual Actionable Output

Every audit report should conclude with both:

### 1. Ready-to-Paste `Show NEP` Cleaning & Inspection Filters (`Ctrl+F`)
Give exact filter expressions targeting the flagged structures (always confirm visually in `Show NEP` before deleting):
- **By audit finding indices**: `index == 17 || index == 21`
- **By high force / virial / stress / energy**:
  - `any(force.ref.norm > 20)` or `force.norm > 20`
  - `energy_per_atom > -3.5` or `virial.err.norm > 1.0` or `stress.xx > 20`
- **By active-plot outlier coordinates**: `x > -3.7 && y > -3.7`
- **By size / lattice / element**: `natoms > 200`, `a < 2.5 || b < 2.5 || c < 2.5`, `count.Fe >= 4 && !has.H`
- **By element-specific magnetic moments**: `any(atomic.element == "Fe" && atomic.spin.norm < 0.5)`
- **By `Config_type`**: Use the dedicated **Config type** condition row in the `Ctrl+F` composite filter bar (supports contains / exact / regex, `Aa` case toggle, semicolon multi-values, and Negate), combined via `AND`/`OR` with any custom expression above.

### 2. Targeted Gap-Filling Plan (`nepkit-make-dataset`)
Translate every genuine coverage gap (not out-of-scope sparsity!) into concrete `nepkit-make-dataset` card sequences — see [references/findings-and-sro-remediation.md](references/findings-and-sro-remediation.md) for the gap-to-card recipe matrix.
