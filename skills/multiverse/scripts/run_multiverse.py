#!/usr/bin/env python3
"""Reusable helper script for running Multiverse of Madness counterfactual ensembles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from multiverse_of_madness.engine import (  # noqa: E402
    assumption_switchboard,
    build_demo_branches,
    build_demo_observed_milestones,
    compare_branches,
    replay_reality,
    simulate_branch,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Multiverse of Madness CRN comparison.")
    parser.add_argument("--universes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    branches = build_demo_branches()
    sims = [simulate_branch(b, n_universes=args.universes, seed=args.seed) for b in branches]
    cmp = compare_branches(sims)
    sens = assumption_switchboard(
        branches,
        {"integration_latency_cv": [0.15, 0.25, 0.35, 0.50, 0.70]},
        n_universes=min(128, args.universes),
        seed=args.seed,
    )
    drift = replay_reality(sims[0], build_demo_observed_milestones())
    print(
        json.dumps(
            {
                "simulated_only": True,
                "comparison": cmp.to_dict(),
                "sensitivity": sens.to_dict(),
                "drift": drift.to_dict(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
