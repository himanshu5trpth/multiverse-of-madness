---
name: multiverse
description: Fork immutable world states, run paired Common Random Numbers (CRN) Monte Carlo ensembles, compute Minimax Regret and Assumption Switchboard flip thresholds, and anchor predictions against observed milestones. Use when stress-testing plans, comparing architecture or staffing options, or running counterfactual what-if analysis.
---

# Multiverse of Madness (`/multiverse`)

> *Try the bad decision in a different universe.*

## When to use
- Comparing two or more competing project, architecture, staffing, or operational plans under uncertainty.
- Finding exact assumption thresholds where the optimal decision flips (Assumption Switchboard).
- Checking whether live execution milestones are drifting outside simulated prediction bands (Reality Anchor).
- Running Pearl abduction-action-prediction structural counterfactuals.

## Quick Commands
- CLI: `multiverse demo`, `multiverse compare --integration-cv 0.50`, `multiverse sensitivity`, `multiverse replay`
- Slash command: `/multiverse`
- Helper script: `python scripts/run_multiverse.py --universes 256`
- References: see `references/worked_examples.md` for worked Plan A vs Plan B inputs and outputs.

## Safety & Epistemic Rules
- All simulated outputs carry `simulated_only = True`. Never present simulated outcomes as observed production facts.
- Default policy is `read_only`. Writes require explicit `--output` or authorized `ActionIntent`.
