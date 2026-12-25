# Defect and Magnetic Workflow Rules

Domain constraints for designing physically valid defect, stacking-fault, and collinear/noncollinear magnetic training workflows in NepTrainKit Make Dataset.

## 1. Point Defects, Substitutions, Interstitials, and Stacking Faults

### Scoping Questions & Sizing
- Clarify defect type (vacancy, antisite/substitutional dopant, interstitial, adsorbate, stacking fault), target elements or labeled regions (`atoms.arrays["group"]`), count or concentration per structure, and whether a pristine reference frame must be retained.
- For dilute point defects, default to **1 vacancy/interstitial per supercell** and size the supercell for both target concentration and periodic-image separation (typically $\ge 10$ Å between periodic images along periodic axes).
- Check site availability, minimum insertion distances (`min_distance` in `InsertDefectCard`), and combinatorial upper bounds on unique random placements before setting `max_structures`.

### Card Selection
- **Expand first**: Run `SuperCellCard` before placing defects so periodic images are well separated (never replicate a single-defect cell unless an ordered defect superlattice is intended).
- **Unrestricted vacancies**: `VacancyDefectCard` (overall vacancy count or concentration across all species).
- **Species- or group-targeted vacancies**: `RandomVacancyCard` (rules specifying element, optional `group`, and count range).
- **Substitutional doping**: `RandomDopingCard` (atomic %, mass %, or integer count, optionally restricted to `group` labels from `GroupLabelCard`).
- **Interstitials & surface adsorbates**: `InsertDefectCard` (`mode=0` for bulk interstitials, `mode=1` for upper-surface adsorbates on a slab built with `RandomSlabCard`, respecting `min_distance`).
- **Generalized stacking-fault energy (GSFE) paths**: Always use `StrictGSFEPathCard` (`discoverable: true`) with explicit `plane_hkl`, `slip_uvw`, `displacement_range`, and `cut_mode` on a cell oriented for the slip plane and direction. **Do not** use legacy `StackingFaultCard` (`discoverable: false`).

### Ordering & Topology
- Pool independent defect families from the same parent supercell using `CardGroup` (or separate `WorkflowFork` branches) unless coexisting multi-defect structures are specifically requested.
- **Defect + strain**:
  - To evaluate one defect configuration across strains, place the defect first, then apply `CellStrainCard` / `CellScalingCard` and optionally `PerturbCard`.
  - If defect placement depends on distance cutoffs inside the strained cell, deform first and place defects in the strained cell.
- Keep stochastic `PerturbCard` **off** controlled GSFE or pure defect-formation reference paths unless thermalized off-path sampling is explicitly requested.

## 2. Magnetic Orders, Spin Perturbations, and Controlled Spin Responses

### Scoping Questions & Periodic Closure
- Clarify whether the task is:
  1. **Order comparison** (FM vs layered/checkerboard AFM vs disordered PM-like),
  2. **Thermal / off-equilibrium sampling around a reference state** (small/large spin tilts, spin flips, spatially correlated spin disorder), or
  3. **Controlled response scans** (single-spin tilt, pair exchange / four-state coupling, magnetoelastic strain-spin coupling, global SOC anisotropy, finite-$q$ spin spirals).
- Confirm per-element reference moments (`magmom_map`, in $\mu_\text{B}$), target magnetic species (`apply_elements`), and representation (`collinear` scalar vs `noncollinear` 3D vector).
- **Expand before assigning new magnetic patterns**: Replicating an already-magnetic cell tiles its existing spin pattern unchanged. For new AFM sublattices or finite-$q$ spin textures, run `SuperCellCard` **first** with repeats commensurate with the sublattice/wavelength (e.g., even repeats along the AFM stacking axis for alternating layers) and verify periodic closure.
- **Fixed Cartesian $q$ vs reciprocal index**: A fixed reciprocal-cell index (`q_reciprocal_index`) changes the physical wavevector $|\mathbf{q}|$ when supercell size changes. For size comparisons at fixed physical $\mathbf{q}$, use commensurate supercells and generate the texture on each cell explicitly.

### Card Selection & Prerequisites
- **Layer sublattice labeling**: Run `GroupLabelCard` (`miller_index`, `layer_tolerance`, `group_a="A"`, `group_b="B"`) before `MagneticOrderCard(afm_mode="group_ab")` or group-pair `LocalMagneticResponseCard`.
- **Reference order generation**: Use `MagneticOrderCard` to generate FM (`gen_fm`), AFM (`gen_afm`, via `afm_mode="k_vector"` or `"group_ab"`), and/or disordered PM-like (`gen_pm`) initial states independently on the same geometry.
- **Moment initialization / format lifting**: Use `SetMagneticMomentsCard` (`source="Map/default magnitude"`, `"Constant magnitude"`, or `"Existing initial magmoms"`) to initialize moments or lift collinear scalar moments into 3D vectors (`format="Non-collinear (vector)"`, `lift_scalar=true`) before vector-spin cards.
- **Stochastic spin sampling around a reference**:
  - `MagneticMomentRotationCard`: random angular deflections (`max_angle`) and optional magnitude scaling (`disturb_magnitude`, `magnitude_factor`).
  - `SpinDisorderCard`: partial spin flips, random reorientation, or cone deflection across specified `fractions`.
  - `CorrelatedRandomSpinCard`: spatially correlated noncollinear spin fields controlled by `correlation_kernel` and `correlation_length`.
  - `FoldedHelixCard`: symmetric clockwise-then-counterclockwise layered helical textures.
- **Controlled response scans** (prefer these over deprecated `SmallAngleSpinTiltCard` and `SpinSpiralCard`):
  - `LocalMagneticResponseCard`: single-spin tilt, atom-pair canting, group-pair canting, or moment-magnitude scans with `response_group` manifest lineage.
  - `MagnetoelasticResponseCard`: paired lattice deformation (volume, uniaxial, biaxial, shear, or Bain) + local spin-rotation grids.
  - `SOCTextureResponseCard`: global anisotropy rotation or commensurate finite-$q$ helical/cycloidal textures (`require_commensurate=true`).

### Invariants & DFT Label Discipline
- **Preserve `response_group` integrity**: Never run random subsampling or `FPSFilterDataCard` inside a controlled response scan branch if you intend to use the output for differential / four-state / curve-response validation; preserve complete `response_group` sets through selection and export.
- **Order of operations**: Establish crystal geometry and alloy/defect composition **before** assigning or perturbing spins. When defects or substitutions follow an existing magnetic state, verify that site indices and moment arrays remain aligned after atom deletion, insertion, or species swap.
- **Pristine vs defective magnetic comparisons**: Branch from the same expanded parent supercell using `WorkflowFork` and apply the identical magnetic protocol to both pristine and defective branches while keeping their outputs separate (`"merge": false` + `--output-dir`).
- **DFT initial targets vs converged training labels**: Moments written by Make Dataset cards (`spin` / `initial_magmoms`, exported to `0000/MAGMOM.txt` for VASP) are **DFT initial or constrained spin targets**, not final DFT outputs. Always train NEP spin models on converged (or consistently constrained) DFT moments and energies/forces/magnetic forces.
