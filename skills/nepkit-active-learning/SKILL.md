---
name: nepkit-active-learning
description: Orchestrate end-to-end NEP active-learning iterations tying together dataset auditing (`nepkit audit`), sealed model validation (`nepkit validate`), targeted Make Dataset candidate generation (`nepkit workflow`) with warm-start FPS (`existing_dataset_path`), DFT POSCAR+MAGMOM handoff, energy/D3 consistency checks, and pre-GPUMD quality gates (主动学习迭代, 闭环补样, 训练验证闭环, 热启动 FPS 选样, DFT 标注合入).
---

# NepTrainKit Active Learning Round Orchestration

Run disciplined, leak-free active-learning rounds (`gen k -> gen k+1`) by chaining three sibling workflows: `nepkit-dataset-audit`, `nepkit-model-validation`, and `nepkit-make-dataset`. Consult [references/iteration-gate-checklist.md](references/iteration-gate-checklist.md) for the full go/no-go gate checklists.

```text
[train_gen_k.xyz + nep_gen_k.txt]
        │
        ├─► 1. Audit + Sealed Validate ──► Triage: Label bug (clean!) vs Coverage hole (sample!)
        │
        ├─► 2. Targeted Make Dataset Workflow + GeometryFilter + Warm-Start FPS (existing_dataset_path)
        │
        ├─► 3. DFT Single-Point Batch (POSCAR + MAGMOM.txt) ─► Convergence + Energy Baseline + DFT-D3 Check
        │
        ├─► 4. Merge -> train_gen_{k+1}.xyz ─► Mandatory Pre-Training Gate (`nepkit audit`: 0 blockers)
        │
        └─► 5. Train GPUMD -> nep_gen_{k+1}.txt ─► Post-Training Gate (`nepkit validate run`: exit 0)
```

## Step 1 — Baseline & Gap Triage (Clean vs Sample)

Before generating a single new structure, diagnose **why** `nep_gen_k.txt` underperforms:

```bash
# 1. Audit the current training set with the current model's cutoffs
nepkit audit train_gen_k.xyz --model nep_gen_k.txt --json -o round_k_audit.json

# 2. Evaluate the current model on the sealed validation suite
nepkit validate --library ./val_lib --json run nep_gen_k.txt --suite MySuite > round_k_scorecard.json
```

With MCP, pair `audit_dataset(dataset_path="train_gen_k.xyz", model_path="nep_gen_k.txt")` with `validation_scorecard(action="scorecard", library_path="./val_lib", suite="MySuite")`.

**Separate root causes strictly**:
1. **Corrupt labels or data blockers -> CLEAN FIRST, DO NOT SAMPLE MORE**:
   - `data_quality:label_conflicts`, `nonfinite_labels`, `short_distance`, `invalid_label_shape`, mixed DFT settings, or severe `Show NEP` parity outliers on well-covered compositions.
   - Clean in `Show NEP` (`Ctrl+F` filter expressions from `nepkit-dataset-audit`) before starting a new round. Adding new DFT frames never cures contradictory training targets.
2. **Genuine extrapolation / coverage holes -> TARGETED SAMPLING**:
   - `local_chemistry` sparse bins, `pair_contacts.zero_contact_pairs` / `low_support_pairs`, missing crystal phases (`phase_distribution`), missing magnetic orders / collinear-only spins (`magnetic_distribution`), missing chemical SRO regimes (`chemical_sro`), or specific validation failures (`efv` worst-frame motifs, `eos` $V_0/B_0$ drift, `response` sign mismatches / four-state $J_{ij}$ error).
   - If `diagnostic` reports `check_failures > 0`, fix model/cutoff/spin configuration before spending DFT compute.

## Step 2 — Targeted Candidate Generation & Warm-Start FPS

1. **Collect minimal seed structures**: Extract representative seeds (failing MD/extrapolation snapshots, prototype cells, or worst-frame motifs — **never** copy sealed validation frames into `train.xyz`!). Inspect seeds first via MCP `inspect_seed_structures` or ASE.
2. **Design a bounded `workflow_schema: 2` workflow** (follow `nepkit-make-dataset` and query live params via `nepkit cards --card ... --json`):
   - Place `GeometryFilterCard` (`min_pair_distance`, volume/density bounds, `require_finite_cell: true`) ahead of selection so overlapping geometries never consume DFT hours.
   - Append `FPSFilterDataCard` with **warm-start against the current training set**:
     ```json
     {
       "class": "FPSFilterDataCard",
       "check_state": true,
       "params": {
         "nep_path": "nep_gen_k.txt",
         "n_samples": 120,
         "min_distance": 0.02,
         "backend": "auto",
         "strategy": "physics",
         "existing_dataset_path": "train_gen_k.xyz"
       }
     }
     ```
     - Setting `"existing_dataset_path": "train_gen_k.xyz"` seeds FPS with all existing training descriptors so new candidates fill actual descriptor-space gaps rather than duplicating `train_gen_k.xyz`.
     - Use `"nep_path": "nep_gen_k.txt"` for domain-trained (including spin) descriptors, or `"bundled:nep89"` when introducing elements absent from `nep_gen_k.txt`.
     - Choose `"strategy"`: `"global"` (uniform descriptor coverage), `"element_set"` (balanced quotas across chemical subsystems), or `"physics"` (coverage-aware strata across phase/composition/magnetic order).
     - **Exception**: Do **not** run FPS on controlled differential / four-state / EOS response branches whose complete `response_group` must remain intact.
3. **Validate, dry-run, and execute headlessly**:
   ```bash
   nepkit workflow validate round_k1_workflow.json --json
   nepkit workflow run round_k1_workflow.json -i seeds.xyz -o candidates_gen_k1.xyz --scope final
   ```
   (When connected to MCP, call `dry_run_workflow` on a single seed before running the full batch.)

## Step 3 — DFT Batch Handoff, Alignment & Pre-Training Gate

1. **Export single-point DFT inputs**:
   - In the GUI (**Make Dataset -> Save -> Export DFT POSCAR batch folder...**) or via Python `export_dft_poscar_batch("dft_round_k1", structures, prefix="al_gen_k1")` (`NepTrainKit.core.io.dft_batch_export`), write numbered VASP5 directories (`0000/POSCAR`, plus species-aligned `0000/MAGMOM.txt` for magnetic frames) and `manifest.json`.
   - Keep DFT settings (XC functional, PAW potentials, `ENCUT`, k-point spacing, smearing, `ISPIN`/`LNONCOLLINEAR`/`LSORBIT`, and **DFT-D3** dispersion) **strictly identical** to `train_gen_k.xyz`.
2. **Vet converged DFT outputs before merging**:
   - Drop unconverged electronic/SCF frames and verify finite energies, forces, virials, and converged magnetic moments (for spin models, replace initial `MAGMOM` targets with converged DFT moments).
   - **Check energy baseline alignment & DFT-D3 consistency**:
     - Never mix bare-DFT and DFT-D3 labels (or different per-element reference energies/pseudopotentials) inside `train.xyz`.
     - If combining distinct DFT setups that intentionally require per-element reference alignment, apply and record a consistent energy baseline shift (`REF_GROUP` / `ZERO_BASELINE` / `DFT_TO_NEP`) in `Show NEP` before merging, and verify zero `data_quality:label_conflicts`.
   - Tag every new frame with an explicit round provenance `Config_type` (e.g., `al_gen2_bcc_vac_strain`) so it remains selectable in `Show NEP`.
3. **Mandatory Pre-GPUMD Audit Gate**:
   ```bash
   nepkit audit train_gen_k1.xyz --model nep_gen_k.txt --json -o round_k1_pretrain_audit.json
   ```
   Do **not** launch GPUMD training until `overview.data_quality.blocker_count == 0`, `overview.finding_counts.by_kind.blocker == 0`, and expected label counts (`energy`, `force`, `virial`) match your `nep.in` weights.

## Step 4 — Post-Training Validation Gate & Promotion

After GPUMD finishes `nep_gen_k1.txt`:
```bash
nepkit validate --library ./val_lib --json capture runs/gen_k1/nep.txt --name gen_k1 --dataset train_gen_k1.xyz
nepkit validate --library ./val_lib --json run runs/gen_k1/nep.txt --suite MySuite
```
- **Exit `0` + target metrics improved**: Star and promote `gen_k1` (`nepkit validate --library ./val_lib suite baseline MySuite <model_id> --note "Round k+1"`), then check stopping criteria.
- **Exit `1` (regression or diagnostic check failure)**: Inspect which column returned `verdict: "worse"` or `check_failures > 0` before promoting; either tune training weights / clean newly introduced conflicting DFT frames or target the regressed protocol in round $k+2$.
- **Exit `2` (error / incomplete)**: Resolve missing elements, malformed sets, or backend errors before comparing metrics.
