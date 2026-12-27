# NepTrainKit Agent Notes

## Project Skills

### User & Researcher Skills

Route NEP dataset, validation, and active-learning tasks to the corresponding repo-local skill:

- **Make Dataset workflow authoring & execution** (`workflow_schema: 2`, `nepkit cards`, `nepkit workflow` validate/dry-run/run): read `skills/nepkit-make-dataset/SKILL.md`.
- **Dataset audit & gap diagnosis** (`nepkit audit` integrity, crystal phases, magnetic orders, shell-resolved SRO, `Show NEP` quick-filter expressions, gap-filling recipes): read `skills/nepkit-dataset-audit/SKILL.md`.
- **Model validation & benchmarking** (desktop Model Validation workbench, `NepTrainKit.core.validation.ValidationService`, and MCP `validation_scorecard` across `nep.txt` versions for E/F/V/MF accuracy, EOS/mEOS, reference responses, and four-state exchange diagnostics): read `skills/nepkit-model-validation/SKILL.md`.
- **End-to-end active-learning loop** (dataset audit, multi-model validation, targeted Make Dataset candidate generation including warm-start FPS against existing `train.xyz`, and pre-training quality gates): read `skills/nepkit-active-learning/SKILL.md`.

### Developer Card Skill

This repo has a local skill at `skills/make-dataset-card-dev/SKILL.md`.

Before changing Make Dataset cards, card operations, card docs, or card tests:

1. Read `skills/make-dataset-card-dev/SKILL.md` from this checkout.
2. Follow its operation/params/UI/docs/tests contract.
3. If the global Codex skill is not installed or does not auto-trigger, say so briefly and use the repo-local `SKILL.md` as the source of truth.

The skill should trigger naturally when the task is about adding, migrating, refactoring, or testing Make Dataset cards. Do not assume every developer has it installed globally; the repo-local file is the fallback.

## Change Style

- Keep changes surgical. Touch only files needed for the requested behavior.
- Prefer existing helpers, card patterns, canvas backends, and result-data contracts over new abstractions.
- Do not add optional flexibility, new dependencies, or broad refactors unless the user asks.
- Preserve user-visible workflows unless the task explicitly changes them.

## Tests

- For ordinary fixes, run the smallest targeted pytest command that covers the behavior, then broaden if risk warrants it.
- Before committing a repo change, run `git diff --check`.
- For Make Dataset card work, also run `python skills/make-dataset-card-dev/scripts/run_card_checks.py --quick` when the script is available.
- Keep ad hoc generated files out of Git. Use temp paths for fixtures and clean up local outputs created by tests.

## Local Artifacts

Treat `tmp/`, `outputs/`, `diagnostics/`, generated descriptors, copied datasets, compiled local binaries, and similar files as local artifacts unless the user explicitly asks to version them.
