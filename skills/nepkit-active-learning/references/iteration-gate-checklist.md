# Active Learning Iteration Gate Checklist

Use these concrete gates at every active-learning round (`gen k -> gen k+1`) to prevent silent dataset corruption, validation leakage, and wasted GPU/DFT compute.

---

## Gate 1 — Round Kickoff & Leakage Check (Before Generating Candidates)

- [ ] **Current audit captured**: `nepkit audit train_gen_k.xyz --model nep_gen_k.txt --json -o round_k_audit.json` completed cleanly.
- [ ] **Current validation scorecard captured**: `nepkit validate --library ./val_lib --json run nep_gen_k.txt --suite <Suite>` recorded as the round-$k$ reference.
- [ ] **Root cause classified**:
  - [ ] All `data_quality` blockers and bad DFT outliers in `train_gen_k.xyz` cleaned **before** generating new candidates.
  - [ ] Remaining target errors confirmed as genuine coverage/extrapolation gaps (phase, composition, local chemistry/pair contacts, magnetic order, SRO, or response curve).
- [ ] **Sealed validation isolation**: Sealed benchmark sets in `./val_lib` are **never** copied into `train_gen_{k+1}.xyz` or used as training frames.

---

## Gate 2 — Candidate Generation & Pre-DFT Screening

- [ ] **Seeds inspected**: Verified cell lengths, atom counts, element list, PBC, `group` labels, and magnetic moments on seeds before parameterizing cards.
- [ ] **Workflow validated**: `nepkit workflow validate round_k1_workflow.json --json` exits `0` with zero errors.
- [ ] **Dry-run healthy**: Bounded dry-run (`dry_run_workflow` or 1-seed CLI test) passed with `pair_distance_health.status == "ok"` (no severe overlaps `< 0.5 Å` or unintended close contacts `< 1.0 Å`).
- [ ] **Geometry & budget gates applied**:
  - [ ] `GeometryFilterCard` enforces physically safe `min_pair_distance` and volume/density bounds.
  - [ ] `FPSFilterDataCard` sets `"existing_dataset_path": "train_gen_k.xyz"` (warm-start deduplication against current training pool) and appropriate `"nep_path"` (`nep_gen_k.txt` or `"bundled:nep89"`) and `"strategy"` (`global`, `element_set`, or `physics`).
  - [ ] Controlled differential / four-state / EOS branches kept separate from random subsampling/FPS so every `response_group` stays complete.
- [ ] **DFT budget verified**: Final candidate count and max atom count fit planned HPC DFT walltime.

---

## Gate 3 — DFT Labeling, Consistency & Merge

- [ ] **Batch export verified**:
  - Numbered `0000/POSCAR`, `0001/POSCAR`, ... plus `manifest.json` generated (and `0000/MAGMOM.txt` present and atom-order aligned for every magnetic frame).
  - Headless Python helper when automating on HPC:
    ```python
    from ase.io import read
    from NepTrainKit.core.io.dft_batch_export import export_dft_poscar_batch

    structures = read("candidates_gen_k1.xyz", index=":")
    export_dft_poscar_batch("dft_round_k1", structures, prefix="al_gen_k1")
    ```
- [ ] **DFT protocol parity verified**:
  - [ ] Same XC functional, PAW/pseudopotentials, `ENCUT`, k-mesh density, smearing, and convergence threshold (`EDIFF`) as `train_gen_k.xyz`.
  - [ ] **DFT-D3 consistency**: Either ALL training frames include the exact same DFT-D3 dispersion correction (or GPUMD D3 subtraction convention), or NONE do — never mix raw and D3-corrected energies/forces/virials.
  - [ ] **Energy baseline alignment**: If any frames originate from a distinct reference offset, verify aligned per-element energy baselines (`Show NEP` Energy Baseline Shift: `REF_GROUP` / `ZERO_BASELINE` / `DFT_TO_NEP`) and confirm zero `label_conflicts`.
  - [ ] **Magnetic convergence**: Every spin-model training frame stores **converged** DFT magnetic moments (and `mforce` if constrained-DFT training is used), not merely initial `MAGMOM` guesses; unconverged SCF runs discarded.
- [ ] **Provenance tagging**: New frames carry explicit `Config_type` tags (e.g., `al_gen3_<motif>`) and expected label columns (`energy`, `forces`, optional `virial`/`spin`/`mforce`).

---

## Gate 4 — Mandatory Pre-Training Dataset Gate (Before Launching GPUMD)

Run:
```bash
nepkit audit train_gen_k1.xyz --model nep_gen_k.txt --json -o round_k1_pretrain_audit.json
```
Require **all** of the following before launching GPUMD:
- [ ] `overview.data_quality.blocker_count == 0`
- [ ] `overview.finding_counts.by_kind.blocker == 0` (`readiness` is `"clear"` or inspected `"review_recommended"`, never `"action_required"`).
- [ ] Zero unexpected `data_quality:label_conflicts`, `nonfinite_labels`, `short_distance`, or `invalid_label_shape`.
- [ ] `overview.label_counts` matches expected `energy`, `force`, and `virial` coverage (no accidental label loss during merge).
- [ ] New `Config_type` group appears in `dimensions[config_types].stats.groups` with the expected frame count.
- [ ] Target gap visibly closed compared to `round_k_audit.json` (fewer `zero_contact_pairs` / `sparse_bin_count`, improved phase / magnetic-order / SRO balance).

---

## Gate 5 — Post-Training Validation Gate & Loop Termination

Run:
```bash
nepkit validate --library ./val_lib --json capture runs/gen_k1/nep.txt --name gen_k1 --dataset train_gen_k1.xyz
nepkit validate --library ./val_lib --json run runs/gen_k1/nep.txt --suite <Suite> > round_k1_scorecard.json
```
Decision rules:
- [ ] **Promote (`exit 0` + improvement)**: Zero regressions (`row.regressions == 0`), zero diagnostic failures (`check_failures == 0`), target protocol RMSE / $V_0$ / $B_0$ / `sign_mismatches` improved -> star model and pin as new suite baseline (`suite baseline`).
- [ ] **Diagnose & rollback (`exit 1`)**: Any baseline regression or diagnostic check failure -> do **not** promote; inspect regressed column & newly added `Config_type` in `Show NEP` (check for outlier forces, energy offset mismatch, or over-weighting).
- [ ] **Fix tooling (`exit 2`)**: Resolve incomplete run, missing elements, or crashed evaluation before judging model quality.
- [ ] **Stop iterating** when all target protocols meet accuracy tolerances, `nepkit validate run` returns `0` with stable/flat gains across consecutive rounds, and target MD/application trajectories show no out-of-distribution extrapolation spikes.
