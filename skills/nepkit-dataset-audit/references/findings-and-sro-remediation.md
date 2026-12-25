# Audit Findings, SRO Diagnostics, and Remediation Reference

## 1. Complete Audit Finding Codes & Triage Matrix

| Finding Code | Kind | What It Detects | Recommended Action |
|---|---|---|---|
| `data_quality:empty_structure` | blocker | Zero-atom frame | Remove frame before training. |
| `data_quality:nonfinite_geometry` | blocker | NaN/Inf in positions or cell, or invalid position shape | Inspect source parser; fix or remove frame. |
| `data_quality:invalid_pbc` | blocker | `pbc` cannot be parsed as 1 or 3 booleans | Fix EXTXYZ header `pbc="T T T"` / `"T T F"`. |
| `data_quality:invalid_cell` | blocker | Zero-length or linearly dependent periodic lattice vectors | Repair lattice matrix or drop corrupt frame. |
| `data_quality:unknown_elements` | blocker | Unrecognized element symbol or species-length mismatch | Fix species column / chemical symbols. |
| `data_quality:invalid_label_shape` | blocker | Non-scalar energy, forces $\ne (N,3)$, virial/stress $\notin \{6,9\}$ | Fix DFT-to-EXTXYZ converter output. |
| `data_quality:nonfinite_labels` | blocker | NaN/Inf in energy, forces, virial, spin, or `mforce` | Remove unconverged / broken DFT frame. |
| `data_quality:short_distance` | blocker | Any pair distance $< 0.5$ Å under declared PBC | Inspect in `Show NEP` 3D viewer; drop unless intentional collision data. |
| `data_quality:label_conflicts` | blocker | Identical geometry (rounded to $10^{-8}$) with labels disagreeing beyond `energy: 1e-5`, `forces: 1e-5`, `virial: 1e-4` | Check DFT functional/k-point/ENCUT/magnetic-state provenance; reconcile or remove conflicting copy. |
| `data_quality:exact_duplicates` | review | Repeated identical geometries with consistent labels | Check whether intentional weighting; deduplicate if accidental double-merge. |
| `label_ranges:energy_high_tail` | review | Top 5% energy/atom ($\ge 95$th percentile) | Inspect in `Show NEP` (absolute energy/atom varies across compositions; not automatically bad). |
| `label_ranges:force_high_tail` | review | Top 10% max atomic force ($\ge 90$th percentile) | Inspect with `any(force.ref.norm > <threshold>)`; check for bad geometry vs hot/defect physics. |
| `composition:<Elem>` | evidence | Low-frequency composition histogram bins for `<Elem>` | Fill only if that composition region is inside target model scope. |
| `local_chemistry:<scope>:<Elem>` | evidence | Sparse radial/angular cutoff neighbor count or neighbor fraction bins (requires `--model`) | Add local environments covering missing coordination or chemistry. |
| `pair_contacts:<scope>:<A>:<B>` | evidence | Directed element-pair contacts inside NEP radial/angular cutoff (requires `--model`) | For `zero_contact_pairs` / `low_support_pairs` that physically coexist, add mixed-interface or alloy frames. |

> **Remember**: Audit findings are descriptive diagnostics of the dataset, not automatic delete commands or global coverage proofs. Always check `limit` and domain scope before removing extremes or generating new data.

---

## 2. Phase, Magnetic, and SRO Interpretation Guide

### Structural Phase Buckets (`overview.phase_distribution.structure_phases`)
Supported adaptive-CNA / prototype labels:
`fcc`, `bcc`, `hcp`, `diamond`, `l10`, `l12`, `b1`, `b2`, `b3`, `b4`, `fluorite`, `nias`, `d03`, `l21`, `c1b`, `d019`, `c14`, `c15`, `mixed`, `unresolved`.
- Heavy concentration in a single bulk phase (e.g., 100% `bcc`) with zero competing phases (`fcc`, `hcp`, `l12`, `b2`) leaves phase-transition paths (such as Bain/martensitic transformations) unconstrained.

### Magnetic Order Buckets (`overview.magnetic_distribution.orders`)
Partition labels:
`fm`, `afm_layered`, `afm_double_layered`, `afm`, `ferrimagnetic`, `pm_like`, `noncollinear`, `unresolved`, `low_moment`, `no_spin`.
- **Single-order collapse**: All `fm` (`mean_net_moment_ratio ~ 1.0`, `mean_collinearity ~ 1.0`) -> model will fail on AFM ordering, spin waves, and finite-$T$ demagnetization.
- **Collinear-only spin dataset**: High `mean_collinearity` with no `noncollinear` / `pm_like` states -> cannot learn transverse spin stiffness or canting forces (`mforce`).
- **Mixed spin / non-spin (`no_spin > 0`)**: Separate non-magnetic frames or populate valid converged `spin` vectors before spin-NEP training.

### Shell-Resolved Chemical SRO, Magnetic SRO & Chem-Mag Coupling
- **Chemical SRO** (`overview.chemical_sro`):
  - Partition labels: `sro_ordered` (1NN hetero-pair $\alpha < -0.10$), `sro_random` ($-0.10 \le \alpha \le 0.10$), `sro_clustered` ($\alpha > +0.10$), `sro_single_element`.
  - Check both `shell: 1` (1NN) and `shell: 2` (2NN) hetero-pairs in `shell_chemical_pairs`: e.g., B2/L12/L10 ordered alloys show strongly negative 1NN $\alpha$ and positive 2NN $\alpha$; random solid solutions cluster near $\alpha \approx 0$; segregated interfaces/precipitates show positive 1NN $\alpha$.
- **Magnetic SRO** (`overview.magnetic_distribution.shell_magnetic_pairs`):
  - `coupling_label`: `parallel` ($\text{correlation} \ge 0.50$), `antiparallel` ($\text{correlation} \le -0.50$), `mixed` (in between).
  - Inspect `mean_chirality` when training noncollinear/DMI/spiral models.
- **Chem-Mag Coupling** (`overview.magnetic_distribution.chem_mag_coupling`):
  - Tracks how each element's `mean_moment`, `moment_std`, and `mean_local_correlation` vary with `unlike_neighbor_count` and `dominant_ligand`. Narrow `unlike_neighbor_count` coverage means local moment collapse/enhancement across chemical environments is undersampled.

---

## 3. `Show NEP` `Ctrl+F` Quick-Filter & `query_expr` Reference

Press **`Ctrl+F`** in `Show NEP` to open the composite filter bar (default **AND** across rows; toggle **OR**, per-row enable switch, and per-row **Negate**). Confirm match preview, then apply via **Replace / Add to / Remove from selection** before deleting or exporting.

### Dedicated Composite Filter Rows (Non-Expression)
- **Config type**: contains / exact / startswith / endswith / regex, case toggle `Aa`, semicolon-separated OR list (e.g., `vacancy;interstitial`).
- **Formula**: exact / contains / regex (e.g., `Fe2O3`).
- **Must include / Must exclude / Only allow elements**: comma- or space-separated symbols (e.g., `Fe, O`).
- **Atomic condition**: GUI builder for element-scoped `any`/`all` spin, force, mforce, or charge thresholds.

### Custom Expression Syntax (`query_expr`)
- **Operators**: `&&` / `and`, `||` / `or`, `!` / `not`, `>`, `>=`, `<`, `<=`, `==`, `!=`, `+`, `-`, `*`, `/`, `(...)`.
- **Quantifiers**: `any(<cond>)` and `all(<cond>)` (at least one atom-level field inside; no nested quantifiers; no `len()`/`mean()`/`min()`/`atom[i]`).
- **Built-in structure tokens**: `index`, `natoms` (`n_atoms`), `volume`, `a`, `b`, `c`, `alpha`, `beta`, `gamma`, `spin_natoms`, `energy`, `energy_per_atom`, `has_energy`, `has_forces`, `has_virial`, `has_bec`, plus active-plot coordinates `x`, `y`.
- **Element tokens** (only elements present in active structures): `count.<Elem>`, `frac.<Elem>`, `has.<Elem>` (e.g., `count.Fe >= 4`, `frac.Ni > 0.25`, `has.H && !has.O`).
- **Dataset fields**: `force`, `mforce`, `stress`, `virial`, `dipole`, `bec`.
  - Views: `.ref` (default), `.pred`, `.err` (`pred - ref`).
  - Components: `.x`, `.y`, `.z` (3-vectors), `.xx`, `.yy`, `.zz`, `.xy`, `.yz`, `.zx` (6-tensors), or `.norm`. **Numeric suffixes like `.1` are forbidden; multi-component fields require a component or `.norm`.**
  - Outside `any()`/`all()`, atom-level fields reduce per structure via `max(abs(values))`. Inside `any()`/`all()`, signed per-atom values are evaluated before reducing.
- **Atomic properties**: `atomic.<name>` (e.g. `atomic.spin.norm`, `atomic.spin.z`, `atomic.charge`; no `.ref/.pred/.err` views) and `atomic.element == "Fe"` (only inside `any()`/`all()`, quoted standard symbol).

### Copy-Paste `Show NEP` Cleaning Recipes
```text
# Inspect specific structures flagged by nepkit audit sample_structure_indices
index == 17 || index == 21 || index == 42

# High reference force or large prediction force error
any(force.ref.norm > 20)
any(force.err.norm > 0.5)

# Energy / virial / stress extremes
energy_per_atom > -3.0 || !has_forces
virial.err.norm > 1.0 || stress.xx > 25

# Collapsed or huge cells
volume / natoms < 6.0 || a < 2.5 || natoms > 250

# Missing spin or collapsed Fe moments in a magnetic dataset
spin_natoms == 0
any(atomic.element == "Fe" && atomic.spin.norm < 0.5)
has.Fe && all(atomic.element != "Fe" || atomic.spin.norm > 1.5)

# Select scatter-plot region directly
x > -3.5 && y < -3.0
```

---

## 4. Gap-to-Card Remediation Matrix (`nepkit-make-dataset`)

| Audit Gap / Finding | Recommended `nepkit-make-dataset` Card Recipe |
|---|---|
| Missing competing crystal phases (`fcc`/`bcc`/`hcp` or Bain transition) | `CrystalPrototypeBuilderCard` or `BainPathCard` + `CellStrainCard` + `PerturbCard` |
| Missing ordered intermetallics / negative 1NN SRO ($\alpha < -0.10$) | `OrderedAlloyPrototypeCard` (`L12/A3B`, `B2/AB`, `L10/AB`) -> `SuperCellCard` -> `FiniteCellAlloyOccupancyCard` + `PerturbCard` |
| Missing random solid-solution compositions ($\alpha \approx 0$) | `SuperCellCard` -> `CompositionSweepCard` -> `RandomOccupancyCard(source="Auto (Comp tag)")` -> `PerturbCard` |
| Missing clustered / segregated interfaces ($\alpha > +0.10$) or `zero_contact_pairs` | `InterfaceLayerMixCard` or `CompositionGradientCard` or `ConditionalReplaceCard` -> `PerturbCard` -> `GeometryFilterCard` |
| Sparse high-energy / deformed local coordination bins | `CardGroup([CellStrainCard, ShearMatrixCard, CellScalingCard], filter_card=GeometryFilterCard)` -> `PerturbCard` |
| Missing vacancy / interstitial / surface environments | `SuperCellCard` -> `CardGroup([VacancyDefectCard, RandomVacancyCard, InsertDefectCard])` or `RandomSlabCard` -> `InsertDefectCard(mode=1)` |
| Single magnetic order only (missing AFM / PM-like) | `SuperCellCard` -> `GroupLabelCard` -> `MagneticOrderCard(gen_fm=true, gen_afm=true, gen_pm=true)` |
| Collinear-only spins (`mean_collinearity ~ 1.0`, no canting/spirals) | `SetMagneticMomentsCard(format="Non-collinear (vector)")` -> `CardGroup([MagneticMomentRotationCard, SpinDisorderCard, CorrelatedRandomSpinCard, SOCTextureResponseCard])` |
| Narrow `chem_mag_coupling` across ligand counts | `CompositionSweepCard` -> `RandomOccupancyCard` -> `MagneticOrderCard` -> `MagneticMomentRotationCard` -> `FPSFilterDataCard(strategy="physics")` |
