---
name: multiverse-of-madness
description: Neurosymbolic counterfactual simulation and regret-minimization skill. Forks world states, runs paired CRN discrete-event Monte Carlo, sweeps assumptions for decision flip thresholds, and checks reality drift.
---

# Multiverse of Madness

> *Try the bad decision in a different universe.*

## Workflow
1. **Universe Fork** (`fork`): Snapshot baseline tasks, queues, capacities, constraints, and assumptions into content-addressed branches.
2. **Time Travel** (`simulate`): Execute paired Common Random Numbers (CRN) discrete-event resource-queue Monte Carlo across N universes (`simulated_only = True`).
3. **Regret Meter & Assumption Switchboard** (`compare`, `sensitivity`): Compute expected utility, p50/p90/p95 quantiles, Minimax Regret, and tornado flip thresholds.
4. **Reality Anchor** (`replay`): Overlay observed execution milestones against simulated p10-p90 prediction bands to detect drift.

See `references/worked_examples.md` and `scripts/run_multiverse.py` for ready-to-run examples.
