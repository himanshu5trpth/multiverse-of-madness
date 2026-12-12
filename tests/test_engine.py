"""Unit tests for the Multiverse of Madness neurosymbolic engine."""

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from multiverse_of_madness.engine import (
    ObservedMilestone,
    TaskSpec,
    WorldState,
    assumption_switchboard,
    build_demo_branches,
    build_demo_observed_milestones,
    build_demo_world,
    compare_branches,
    counterfactual_abduct_predict,
    fork_universe,
    replay_reality,
    simulate_branch,
)


class TestEngine(unittest.TestCase):
    def test_world_state_content_addressed_and_fork(self) -> None:
        w1 = build_demo_world()
        w2 = build_demo_world()
        self.assertEqual(w1.world_id, w2.world_id)
        b = fork_universe(w1, "High-QA", {"resources": {"qa": 3}})
        self.assertEqual(b.parent_world_id, w1.world_id)
        self.assertNotEqual(b.world.world_id, w1.world_id)
        self.assertEqual(b.world.resources["qa"], 3)
        self.assertTrue(b.simulated_only)

    def test_cyclic_dag_raises(self) -> None:
        w = WorldState(
            name="Bad",
            description="Cyclic",
            tasks=(
                TaskSpec("A", "A", "p", 5.0, dependencies=("B",)),
                TaskSpec("B", "B", "p", 5.0, dependencies=("A",)),
            ),
            resources={"p": 1},
            constraints=(),
            assumptions={},
        )
        b = fork_universe(w, "cycle")
        with self.assertRaises(ValueError):
            simulate_branch(b, n_universes=4)

    def test_crn_determinism_and_simulated_only(self) -> None:
        branches = build_demo_branches()
        s1 = simulate_branch(branches[0], n_universes=64, seed=42)
        s2 = simulate_branch(branches[0], n_universes=64, seed=42)
        self.assertTrue(s1.simulated_only)
        self.assertEqual(s1.mean_utility, s2.mean_utility)
        self.assertEqual(s1.makespan_stats, s2.makespan_stats)

    def test_demo_compare_and_switchboard_flip(self) -> None:
        branches = build_demo_branches()
        sims = [simulate_branch(b, n_universes=256, seed=42) for b in branches]
        cmp = compare_branches(sims)
        self.assertEqual(cmp.n_universes, 256)
        self.assertEqual(cmp.expected_utility_winner, "Plan A (Monolith Sprint)")

        sens = assumption_switchboard(
            branches,
            {"integration_latency_cv": [0.15, 0.25, 0.45, 0.70]},
            n_universes=128,
            seed=42,
        )
        sw = sens.sweeps[0]
        self.assertIsNotNone(sw.flip_threshold)
        self.assertEqual(sw.points[-1]["p95_regret_winner"], "Plan B (Decoupled Mesh)")

    def test_pearl_abduction_action_prediction(self) -> None:
        eqs = {
            "delay": {"intercept": 2.0, "weights": {"cv": 20.0}},
            "makespan": {"intercept": 50.0, "weights": {"delay": 1.5, "qa": -5.0}},
        }
        res = counterfactual_abduct_predict(
            eqs,
            factual_observation={"cv": 0.5, "qa": 1.0, "delay": 14.0, "makespan": 70.0},
            intervention={"qa": 3.0},
        )
        self.assertTrue(res.simulated_only)
        self.assertEqual(res.abduced_noise["delay"], 2.0)
        self.assertEqual(res.counterfactual_outcome["makespan"], 60.0)

    def test_reality_anchor_drift_detection(self) -> None:
        branches = build_demo_branches()
        sim_a = simulate_branch(branches[0], n_universes=128, seed=42)
        drift = replay_reality(sim_a, build_demo_observed_milestones())
        self.assertTrue(drift.drift_alert)
        self.assertEqual(drift.matched_tasks, 4)

        # In-band milestones should not trigger drift
        in_band = [
            ObservedMilestone("T1", sim_a.task_bands["T1"]["dur_p50"], 18.0),
            ObservedMilestone("T2", sim_a.task_bands["T2"]["dur_p50"], 38.0),
        ]
        ok_drift = replay_reality(sim_a, in_band)
        self.assertFalse(ok_drift.drift_alert)


if __name__ == "__main__":
    unittest.main()
