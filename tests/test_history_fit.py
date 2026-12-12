"""Unit tests for historical cycle-time parsing and distribution fitting."""

import io
import json
import math
import statistics
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from multiverse_of_madness.cli import main
from multiverse_of_madness.engine import TaskSpec, build_demo_world
from multiverse_of_madness.history_fit import (
    fit_distribution,
    fit_history_csv,
    fit_task_spec,
    parse_cycle_times_csv,
    parse_duration_value,
    task_specs_from_fits,
)


def _quantiles(n: int = 60) -> list[float]:
    return [(i + 0.5) / n for i in range(n)]


def _normal_samples(mean: float = 10.0, sd: float = 2.0) -> list[float]:
    nd = statistics.NormalDist()
    return [mean + sd * nd.inv_cdf(p) for p in _quantiles()]


def _lognormal_samples(base: float = 12.0, sigma: float = 0.4) -> list[float]:
    nd = statistics.NormalDist()
    mu = math.log(base) - 0.5 * sigma * sigma
    return [math.exp(mu + sigma * nd.inv_cdf(p)) for p in _quantiles()]


def _uniform_samples(low: float = 4.0, high: float = 20.0) -> list[float]:
    return [low + (high - low) * p for p in _quantiles()]


def _triangular_samples(base: float = 10.0, cv: float = 0.3) -> list[float]:
    low = base * (1.0 - 1.5 * cv)
    high = base * (1.0 + 2.0 * cv)
    mode = base
    fc = (mode - low) / (high - low)
    out = []
    for u in _quantiles():
        if u < fc:
            out.append(low + math.sqrt(u * (high - low) * (mode - low)))
        else:
            out.append(high - math.sqrt((1.0 - u) * (high - low) * (high - mode)))
    return out


class TestHistoryParsing(unittest.TestCase):
    def test_generic_csv_groups_and_skips_bad_rows(self) -> None:
        text = (
            "task_id,duration_hours\n"
            "T1,10\n"
            "T1,12\n"
            "T2,20\n"
            "T1,\n"
            "T1,0\n"
            "T1,-3\n"
            "T1,not-a-number\n"
        )
        groups = parse_cycle_times_csv(io.StringIO(text))
        self.assertEqual(groups, {"T1": [10.0, 12.0], "T2": [20.0]})

    def test_days_column_and_component_durations(self) -> None:
        groups = parse_cycle_times_csv(io.StringIO("task_id,duration_days\nT1,1\nT1,2\n"))
        self.assertEqual(groups["T1"], [24.0, 48.0])
        self.assertEqual(parse_duration_value("2d 3h"), 51.0)
        self.assertEqual(parse_duration_value("1.5 days"), 36.0)

    def test_jira_semicolon_export_groups_by_issue_type(self) -> None:
        jira = (
            "Issue key;Issue Type;Created;Resolved\n"
            "PROJ-1;Story;2026-01-01 09:00:00;2026-01-03 09:00:00\n"
            "PROJ-2;Story;01/Jan/2026 09:00 AM;02/Jan/2026 09:00 AM\n"
            "PROJ-3;Bug;2026-01-01;2026-01-05\n"
            "PROJ-4;Bug;2026-01-01;\n"
        )
        groups = parse_cycle_times_csv(io.StringIO(jira))
        self.assertEqual(groups, {"Story": [48.0, 24.0], "Bug": [96.0]})

    def test_explicit_group_by_and_errors(self) -> None:
        jira = "Issue key,Issue Type,Cycle Time\nPROJ-1,Story,10\nPROJ-1,Bug,20\n"
        groups = parse_cycle_times_csv(io.StringIO(jira), group_by="Issue key")
        self.assertEqual(groups, {"PROJ-1": [10.0, 20.0]})

        with self.assertRaises(ValueError):
            parse_cycle_times_csv(io.StringIO(jira), group_by="Nope")
        with self.assertRaises(ValueError):
            parse_cycle_times_csv(io.StringIO("task_id,summary\nT1,hello\n"))
        with self.assertRaises(ValueError):
            parse_cycle_times_csv(io.StringIO("task_id,duration_hours\nT1,\nT2,0\n"))


class TestDistributionFitting(unittest.TestCase):
    def test_normal_mle_recovers_mean_and_cv(self) -> None:
        fit = fit_distribution(_normal_samples(), "normal")
        self.assertEqual(fit.distribution, "normal")
        self.assertAlmostEqual(fit.base_duration, 10.0, delta=0.05)
        self.assertAlmostEqual(fit.cv, 0.20, delta=0.01)
        self.assertEqual(fit.method, "mle")

    def test_lognormal_mle_recovers_base_and_cv(self) -> None:
        fit = fit_distribution(_lognormal_samples(), "lognormal")
        expected_cv = math.sqrt(math.exp(0.4**2) - 1.0)
        self.assertAlmostEqual(fit.base_duration, 12.0, delta=0.3)
        self.assertAlmostEqual(fit.cv, expected_cv, delta=0.02)
        self.assertAlmostEqual(fit.parameters["sigma"], 0.4, delta=0.02)

    def test_uniform_mle_uses_min_max(self) -> None:
        fit = fit_distribution([4.0, 12.0, 20.0], "uniform")
        self.assertAlmostEqual(fit.base_duration, 12.0, delta=1e-9)
        self.assertAlmostEqual(fit.cv, 16.0 / (24.0 * math.sqrt(3.0)), delta=1e-9)

        quantile_fit = fit_distribution(_uniform_samples(), "uniform")
        self.assertAlmostEqual(quantile_fit.base_duration, 12.0, delta=0.2)
        self.assertAlmostEqual(quantile_fit.cv, 0.385, delta=0.02)

    def test_triangular_moments_recovers_base_and_cv(self) -> None:
        fit = fit_distribution(_triangular_samples(), "triangular")
        self.assertAlmostEqual(fit.base_duration, 10.0, delta=0.2)
        self.assertAlmostEqual(fit.cv, 0.30, delta=0.02)
        self.assertEqual(fit.method, "method_of_moments")
        self.assertAlmostEqual(fit.parameters["mode"], fit.base_duration, delta=1e-9)

    def test_auto_selects_each_family(self) -> None:
        cases = {
            "normal": _normal_samples(),
            "lognormal": _lognormal_samples(),
            "uniform": _uniform_samples(),
            "triangular": _triangular_samples(),
        }
        for expected, samples in cases.items():
            with self.subTest(expected=expected):
                self.assertEqual(fit_distribution(samples, "auto").distribution, expected)

    def test_constant_and_single_samples_have_zero_cv(self) -> None:
        for dist in ("normal", "lognormal", "triangular", "uniform"):
            with self.subTest(dist=dist):
                fit = fit_distribution([7.5, 7.5, 7.5], dist)
                self.assertEqual(fit.cv, 0.0)
                self.assertAlmostEqual(fit.base_duration, 7.5, delta=1e-6)
        single = fit_distribution([3.0], "auto")
        self.assertEqual(single.cv, 0.0)
        self.assertAlmostEqual(single.base_duration, 3.0, delta=1e-6)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            fit_distribution([], "normal")
        with self.assertRaises(ValueError):
            fit_distribution([1.0, 0.0], "normal")
        with self.assertRaises(ValueError):
            fit_distribution([1.0, -2.0], "lognormal")
        with self.assertRaises(ValueError):
            fit_distribution([1.0, float("nan")], "normal")
        with self.assertRaises(ValueError):
            fit_distribution([1.0, 2.0], "weibull")

    def test_fit_task_spec_and_baseline_patching(self) -> None:
        spec = fit_task_spec([10.0, 12.0, 14.0], "T1", distribution="normal", resource_pool="backend")
        self.assertIsInstance(spec, TaskSpec)
        self.assertEqual(spec.distribution, "normal")
        self.assertAlmostEqual(spec.base_duration, 12.0, delta=1e-6)

        baseline = build_demo_world()
        text = "task_id,duration_hours\nT1,10\nT1,12\nT1,14\nBrand New,20\nBrand New,24\nBrand New,28\n"
        fits = fit_history_csv(io.StringIO(text), distribution="normal")
        specs = {s.task_id: s for s in task_specs_from_fits(fits, baseline)}
        self.assertAlmostEqual(specs["T1"].base_duration, 12.0, delta=1e-6)
        self.assertEqual(specs["T1"].resource_pool, "backend")  # preserved from baseline
        untouched = next(t for t in baseline.tasks if t.task_id == "T2")
        self.assertEqual(specs["T2"], untouched)
        self.assertIn("Brand New", specs)
        self.assertEqual(specs["Brand New"].resource_pool, "default")


class TestHistoryCli(unittest.TestCase):
    def _run_cli(self, args: list[str]) -> tuple[int, str]:
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            rc = main(args)
        return rc, out_buf.getvalue()

    def _write_history(self, tmp: str) -> Path:
        path = Path(tmp) / "history.csv"
        path.write_text(
            "task_id,duration_hours\nT1,10\nT1,12\nT1,14\nLEGACY,20\nLEGACY,24\nLEGACY,28\n",
            encoding="utf-8",
        )
        return path

    def test_inspect_history_flag_json_and_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            history = self._write_history(tmp)
            rc, out = self._run_cli(
                ["--no-color", "--format", "json", "inspect", "--history-csv", str(history),
                 "--history-distribution", "normal"]
            )
            self.assertEqual(rc, 0)
            payload = json.loads(out)
            self.assertIn("T1", payload["history_fit"])
            self.assertIn("LEGACY", payload["history_fit"])
            fitted_world_tasks = {t["task_id"]: t for t in payload["fitted_world"]["tasks"]}
            self.assertAlmostEqual(fitted_world_tasks["T1"]["base_duration"], 12.0, delta=1e-6)
            self.assertEqual(fitted_world_tasks["T1"]["distribution"], "normal")

            rc_text, out_text = self._run_cli(
                ["--no-color", "inspect", "--history", str(history), "--history-distribution", "normal"]
            )
            self.assertEqual(rc_text, 0)
            self.assertIn("Historical Cycle-Time Fit:", out_text)

    def test_fork_history_flag_patches_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            history = self._write_history(tmp)
            rc, out = self._run_cli(
                ["--no-color", "--format", "json", "fork", "--branch-name", "Hist",
                 "--history-csv", str(history), "--history-distribution", "normal"]
            )
            self.assertEqual(rc, 0)
            payload = json.loads(out)
            self.assertIn("history_fit", payload)
            branch_tasks = {t["task_id"]: t for t in payload["world"]["tasks"]}
            self.assertAlmostEqual(branch_tasks["T1"]["base_duration"], 12.0, delta=1e-6)
            self.assertAlmostEqual(branch_tasks["LEGACY"]["base_duration"], 24.0, delta=1e-6)
            self.assertEqual(branch_tasks["LEGACY"]["distribution"], "normal")

    def test_history_flag_missing_file_returns_error_code(self) -> None:
        rc, _ = self._run_cli(["inspect", "--history-csv", "/no/such/history.csv"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
