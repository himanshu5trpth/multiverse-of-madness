"""Core neurosymbolic counterfactual simulation, CRN Monte Carlo, regret, and drift engine."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import statistics
from dataclasses import dataclass, field, asdict
from typing import Any


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _crn_uniform(seed: int, universe_idx: int, task_key: str, role: str) -> float:
    """Deterministic paired uniform variate in (1e-12, 1 - 1e-12) for CRN."""
    token = f"{seed}:{universe_idx}:{task_key}:{role}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    val = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return min(max(val, 1e-12), 1.0 - 1e-12)


def _crn_normal(seed: int, universe_idx: int, task_key: str, role: str) -> float:
    """Box-Muller paired standard normal variate for CRN."""
    u1 = _crn_uniform(seed, universe_idx, task_key, f"{role}:u1")
    u2 = _crn_uniform(seed, universe_idx, task_key, f"{role}:u2")
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    name: str
    resource_pool: str
    base_duration: float
    distribution: str = "lognormal"  # normal | lognormal | triangular | uniform
    cv: float = 0.20
    dependencies: tuple[str, ...] = ()
    priority: int = 1
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "resource_pool": self.resource_pool,
            "base_duration": self.base_duration,
            "distribution": self.distribution,
            "cv": self.cv,
            "dependencies": list(self.dependencies),
            "priority": self.priority,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskSpec:
        return cls(
            task_id=str(data["task_id"]),
            name=str(data.get("name", data["task_id"])),
            resource_pool=str(data.get("resource_pool", "default")),
            base_duration=float(data["base_duration"]),
            distribution=str(data.get("distribution", "lognormal")),
            cv=float(data.get("cv", 0.20)),
            dependencies=tuple(data.get("dependencies", ())),
            priority=int(data.get("priority", 1)),
            tags=tuple(data.get("tags", ())),
        )


@dataclass(frozen=True)
class ConstraintSpec:
    constraint_id: str
    metric: str  # makespan | cost | sla_breach_count
    op: str  # <= | < | >= | >
    threshold: float
    hard: bool = True

    def evaluate(self, metrics: dict[str, float]) -> bool:
        val = float(metrics.get(self.metric, 0.0))
        if self.op == "<=":
            return val <= self.threshold
        if self.op == "<":
            return val < self.threshold
        if self.op == ">=":
            return val >= self.threshold
        if self.op == ">":
            return val > self.threshold
        raise ValueError(f"Unsupported constraint operator: {self.op}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConstraintSpec:
        return cls(
            constraint_id=str(data["constraint_id"]),
            metric=str(data["metric"]),
            op=str(data["op"]),
            threshold=float(data["threshold"]),
            hard=bool(data.get("hard", True)),
        )


@dataclass(frozen=True)
class WorldState:
    name: str
    description: str
    tasks: tuple[TaskSpec, ...]
    resources: dict[str, int]
    constraints: tuple[ConstraintSpec, ...]
    assumptions: dict[str, float]
    structural_equations: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def world_id(self) -> str:
        return _canonical_digest(self.to_dict())[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "tasks": [t.to_dict() for t in self.tasks],
            "resources": dict(sorted(self.resources.items())),
            "constraints": [c.to_dict() for c in self.constraints],
            "assumptions": dict(sorted(self.assumptions.items())),
            "structural_equations": self.structural_equations,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldState:
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            tasks=tuple(TaskSpec.from_dict(t) for t in data.get("tasks", ())),
            resources={str(k): int(v) for k, v in data.get("resources", {}).items()},
            constraints=tuple(ConstraintSpec.from_dict(c) for c in data.get("constraints", ())),
            assumptions={str(k): float(v) for k, v in data.get("assumptions", {}).items()},
            structural_equations=dict(data.get("structural_equations", {})),
        )


@dataclass(frozen=True)
class UniverseBranch:
    branch_id: str
    branch_name: str
    parent_world_id: str
    world: WorldState
    overrides: dict[str, Any]
    simulated_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "branch_name": self.branch_name,
            "parent_world_id": self.parent_world_id,
            "world_id": self.world.world_id,
            "overrides": self.overrides,
            "simulated_only": self.simulated_only,
            "world": self.world.to_dict(),
        }


def fork_universe(
    baseline: WorldState,
    branch_name: str,
    overrides: dict[str, Any] | None = None,
) -> UniverseBranch:
    """Snapshot and fork an immutable baseline WorldState into a content-addressed branch."""
    ov = dict(overrides or {})
    tasks_by_id = {t.task_id: t for t in baseline.tasks}
    task_order = [t.task_id for t in baseline.tasks]

    # Apply task removals
    for rm_id in ov.get("remove_tasks", []):
        tasks_by_id.pop(rm_id, None)
        if rm_id in task_order:
            task_order.remove(rm_id)

    # Apply task replacements/additions
    for t_raw in ov.get("upsert_tasks", []):
        t = t_raw if isinstance(t_raw, TaskSpec) else TaskSpec.from_dict(t_raw)
        if t.task_id not in tasks_by_id:
            task_order.append(t.task_id)
        tasks_by_id[t.task_id] = t

    # Apply per-task scalar overrides
    for tid, patch in ov.get("task_patches", {}).items():
        if tid in tasks_by_id:
            cur = tasks_by_id[tid].to_dict()
            cur.update(patch)
            tasks_by_id[tid] = TaskSpec.from_dict(cur)

    new_resources = dict(baseline.resources)
    for pool, cap in ov.get("resources", {}).items():
        new_resources[str(pool)] = max(1, int(cap))

    new_assumptions = dict(baseline.assumptions)
    for k, v in ov.get("assumptions", {}).items():
        new_assumptions[str(k)] = float(v)

    new_constraints = list(baseline.constraints)
    if "constraints" in ov:
        new_constraints = [
            c if isinstance(c, ConstraintSpec) else ConstraintSpec.from_dict(c)
            for c in ov["constraints"]
        ]

    new_world = WorldState(
        name=ov.get("name", f"{baseline.name} :: {branch_name}"),
        description=ov.get("description", baseline.description),
        tasks=tuple(tasks_by_id[tid] for tid in task_order),
        resources=new_resources,
        constraints=tuple(new_constraints),
        assumptions=new_assumptions,
        structural_equations=ov.get("structural_equations", baseline.structural_equations),
    )

    branch_payload = {
        "branch_name": branch_name,
        "parent_world_id": baseline.world_id,
        "world_id": new_world.world_id,
        "overrides": ov,
    }
    branch_id = _canonical_digest(branch_payload)[:16]
    return UniverseBranch(
        branch_id=branch_id,
        branch_name=branch_name,
        parent_world_id=baseline.world_id,
        world=new_world,
        overrides=ov,
        simulated_only=True,
    )


def _validate_dag(tasks: tuple[TaskSpec, ...]) -> None:
    by_id = {t.task_id: t for t in tasks}
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def dfs(tid: str) -> None:
        s = state.get(tid, 0)
        if s == 1:
            raise ValueError(f"Cyclic task dependency detected involving '{tid}'")
        if s == 2:
            return
        state[tid] = 1
        for dep in by_id[tid].dependencies:
            if dep not in by_id:
                raise ValueError(f"Task '{tid}' depends on unknown task '{dep}'")
            dfs(dep)
        state[tid] = 2

    for t in tasks:
        dfs(t.task_id)


def _sample_task_duration(
    task: TaskSpec,
    assumptions: dict[str, float],
    seed: int,
    universe_idx: int,
) -> float:
    cv = task.cv
    if "integration" in task.tags and "integration_latency_cv" in assumptions:
        cv = max(0.02, float(assumptions["integration_latency_cv"]))

    base = max(0.05, task.base_duration)
    scope_creep = float(assumptions.get("scope_creep_factor", 1.0))
    base *= max(0.5, scope_creep)

    z = _crn_normal(seed, universe_idx, task.task_id, "duration")
    u = _crn_uniform(seed, universe_idx, task.task_id, "duration_u")

    if task.distribution == "normal":
        dur = max(0.05, base * (1.0 + cv * z))
    elif task.distribution == "uniform":
        half = base * cv * math.sqrt(3.0)
        dur = max(0.05, base + (2.0 * u - 1.0) * half)
    elif task.distribution == "triangular":
        low = max(0.05, base * (1.0 - cv * 1.5))
        high = base * (1.0 + cv * 2.0)
        mode = base
        fc = (mode - low) / max(1e-9, high - low)
        if u < fc:
            dur = low + math.sqrt(u * (high - low) * (mode - low))
        else:
            dur = high - math.sqrt((1.0 - u) * (high - low) * (high - mode))
    else:  # lognormal
        sigma2 = math.log(1.0 + cv * cv)
        sigma = math.sqrt(sigma2)
        mu = math.log(base) - 0.5 * sigma2
        dur = max(0.05, math.exp(mu + sigma * z))

    rework_prob = float(assumptions.get("rework_prob", 0.0))
    if "integration" in task.tags or "qa" in task.tags:
        rw_u = _crn_uniform(seed, universe_idx, task.task_id, "rework")
        if rw_u < rework_prob:
            dur *= float(assumptions.get("rework_multiplier", 1.45))

    return dur


@dataclass(frozen=True)
class UniverseRun:
    universe_idx: int
    makespan: float
    total_cost: float
    sla_breach_count: int
    utility: float
    constraints_satisfied: bool
    task_durations: dict[str, float]
    task_finish_times: dict[str, float]
    simulated_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SimulationResult:
    branch_id: str
    branch_name: str
    world_id: str
    n_universes: int
    seed: int
    assumptions: dict[str, float]
    runs: tuple[UniverseRun, ...]
    makespan_stats: dict[str, float]
    cost_stats: dict[str, float]
    mean_utility: float
    constraint_violation_prob: float
    task_bands: dict[str, dict[str, float]]
    simulated_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "branch_name": self.branch_name,
            "world_id": self.world_id,
            "n_universes": self.n_universes,
            "seed": self.seed,
            "assumptions": self.assumptions,
            "makespan_stats": self.makespan_stats,
            "cost_stats": self.cost_stats,
            "mean_utility": self.mean_utility,
            "constraint_violation_prob": self.constraint_violation_prob,
            "task_bands": self.task_bands,
            "simulated_only": self.simulated_only,
            "runs": [r.to_dict() for r in self.runs],
        }


def simulate_branch(
    branch: UniverseBranch,
    n_universes: int = 256,
    seed: int = 42,
    assumptions_override: dict[str, float] | None = None,
) -> SimulationResult:
    """Run discrete-event resource-queue Monte Carlo with Common Random Numbers (CRN)."""
    if n_universes < 1:
        raise ValueError("n_universes must be >= 1")
    world = branch.world
    _validate_dag(world.tasks)

    assumptions = dict(world.assumptions)
    if assumptions_override:
        assumptions.update(assumptions_override)

    hourly_rate = float(assumptions.get("engineer_hourly_rate", 160.0))
    delay_penalty_per_hr = float(assumptions.get("delay_penalty_per_hr", 420.0))
    sla_deadline = float(assumptions.get("sla_deadline_hrs", 120.0))
    violation_penalty = float(assumptions.get("constraint_violation_penalty", 15000.0))

    tasks_by_id = {t.task_id: t for t in world.tasks}
    runs: list[UniverseRun] = []
    task_dur_samples: dict[str, list[float]] = {t.task_id: [] for t in world.tasks}
    task_fin_samples: dict[str, list[float]] = {t.task_id: [] for t in world.tasks}

    for u_idx in range(n_universes):
        avail = {pool: max(1, cap) for pool, cap in world.resources.items()}
        for t in world.tasks:
            avail.setdefault(t.resource_pool, 1)

        remaining_deps = {t.task_id: len(t.dependencies) for t in world.tasks}
        dependents: dict[str, list[str]] = {t.task_id: [] for t in world.tasks}
        for t in world.tasks:
            for dep in t.dependencies:
                dependents[dep].append(t.task_id)

        ready: list[tuple[int, str]] = []
        for t in world.tasks:
            if remaining_deps[t.task_id] == 0:
                heapq.heappush(ready, (-t.priority, t.task_id))

        in_flight: list[tuple[float, str, str]] = []
        now = 0.0
        durations: dict[str, float] = {}
        finish_times: dict[str, float] = {}
        total_effort_hrs = 0.0

        while ready or in_flight:
            # Schedule as many ready tasks as resource capacity allows
            deferred: list[tuple[int, str]] = []
            while ready:
                prio, tid = heapq.heappop(ready)
                t = tasks_by_id[tid]
                if avail[t.resource_pool] > 0:
                    avail[t.resource_pool] -= 1
                    dur = _sample_task_duration(t, assumptions, seed, u_idx)
                    durations[tid] = dur
                    total_effort_hrs += dur
                    heapq.heappush(in_flight, (now + dur, tid, t.resource_pool))
                else:
                    deferred.append((prio, tid))
            for item in deferred:
                heapq.heappush(ready, item)

            if not in_flight:
                break

            fin_t, fin_tid, fin_pool = heapq.heappop(in_flight)
            now = fin_t
            finish_times[fin_tid] = fin_t
            avail[fin_pool] += 1
            for dep_tid in dependents[fin_tid]:
                remaining_deps[dep_tid] -= 1
                if remaining_deps[dep_tid] == 0:
                    dt = tasks_by_id[dep_tid]
                    heapq.heappush(ready, (-dt.priority, dep_tid))

        makespan = now
        sla_breach_count = 1 if makespan > sla_deadline else 0
        delay_hrs = max(0.0, makespan - sla_deadline)
        total_cost = total_effort_hrs * hourly_rate + delay_hrs * delay_penalty_per_hr

        metrics = {
            "makespan": makespan,
            "cost": total_cost,
            "sla_breach_count": float(sla_breach_count),
        }
        hard_ok = all(c.evaluate(metrics) for c in world.constraints if c.hard)
        penalty = 0.0 if hard_ok else violation_penalty
        utility = -(total_cost + makespan * 120.0 + penalty)

        for tid, d in durations.items():
            task_dur_samples[tid].append(d)
            task_fin_samples[tid].append(finish_times[tid])

        runs.append(
            UniverseRun(
                universe_idx=u_idx,
                makespan=round(makespan, 4),
                total_cost=round(total_cost, 2),
                sla_breach_count=sla_breach_count,
                utility=round(utility, 2),
                constraints_satisfied=hard_ok,
                task_durations={k: round(v, 4) for k, v in durations.items()},
                task_finish_times={k: round(v, 4) for k, v in finish_times.items()},
                simulated_only=True,
            )
        )

    makespans = sorted(r.makespan for r in runs)
    costs = sorted(r.total_cost for r in runs)
    utilities = [r.utility for r in runs]
    violations = sum(1 for r in runs if not r.constraints_satisfied)

    task_bands: dict[str, dict[str, float]] = {}
    for tid in task_dur_samples:
        ds = sorted(task_dur_samples[tid])
        fs = sorted(task_fin_samples[tid])
        task_bands[tid] = {
            "dur_p10": round(_quantile(ds, 0.10), 4),
            "dur_p50": round(_quantile(ds, 0.50), 4),
            "dur_p90": round(_quantile(ds, 0.90), 4),
            "dur_p95": round(_quantile(ds, 0.95), 4),
            "finish_p10": round(_quantile(fs, 0.10), 4),
            "finish_p50": round(_quantile(fs, 0.50), 4),
            "finish_p90": round(_quantile(fs, 0.90), 4),
            "finish_p95": round(_quantile(fs, 0.95), 4),
        }

    return SimulationResult(
        branch_id=branch.branch_id,
        branch_name=branch.branch_name,
        world_id=world.world_id,
        n_universes=n_universes,
        seed=seed,
        assumptions=assumptions,
        runs=tuple(runs),
        makespan_stats={
            "mean": round(statistics.fmean(makespans), 4),
            "p50": round(_quantile(makespans, 0.50), 4),
            "p90": round(_quantile(makespans, 0.90), 4),
            "p95": round(_quantile(makespans, 0.95), 4),
            "max": round(makespans[-1], 4),
        },
        cost_stats={
            "mean": round(statistics.fmean(costs), 2),
            "p50": round(_quantile(costs, 0.50), 2),
            "p90": round(_quantile(costs, 0.90), 2),
            "p95": round(_quantile(costs, 0.95), 2),
            "max": round(costs[-1], 2),
        },
        mean_utility=round(statistics.fmean(utilities), 2),
        constraint_violation_prob=round(violations / float(n_universes), 4),
        task_bands=task_bands,
        simulated_only=True,
    )


@dataclass(frozen=True)
class CounterfactualResult:
    intervention: dict[str, float]
    factual_outcome: dict[str, float]
    abduced_noise: dict[str, float]
    counterfactual_outcome: dict[str, float]
    delta: dict[str, float]
    simulated_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def counterfactual_abduct_predict(
    structural_equations: dict[str, dict[str, Any]],
    factual_observation: dict[str, float],
    intervention: dict[str, float],
) -> CounterfactualResult:
    """Pearl 3-step Abduction-Action-Prediction on linear/affine structural causal equations."""
    # 1. Abduction: U_v = Y_v - (intercept + sum(w_p * X_p))
    abduced_u: dict[str, float] = {}
    for var, eq in structural_equations.items():
        intercept = float(eq.get("intercept", 0.0))
        weights = eq.get("weights", {})
        pred = intercept + sum(float(w) * float(factual_observation.get(p, 0.0)) for p, w in weights.items())
        obs_val = float(factual_observation.get(var, pred))
        abduced_u[var] = round(obs_val - pred, 6)

    # 2. Action + 3. Prediction (topological order of equations)
    cf_vals: dict[str, float] = dict(factual_observation)
    for k, v in intervention.items():
        cf_vals[k] = float(v)

    for var, eq in structural_equations.items():
        if var in intervention:
            continue
        intercept = float(eq.get("intercept", 0.0))
        weights = eq.get("weights", {})
        val = intercept + sum(float(w) * float(cf_vals.get(p, 0.0)) for p, w in weights.items()) + abduced_u[var]
        cf_vals[var] = round(val, 6)

    delta = {
        k: round(cf_vals[k] - float(factual_observation.get(k, 0.0)), 6)
        for k in cf_vals
    }
    return CounterfactualResult(
        intervention=dict(intervention),
        factual_outcome=dict(factual_observation),
        abduced_noise=abduced_u,
        counterfactual_outcome=cf_vals,
        delta=delta,
        simulated_only=True,
    )


@dataclass(frozen=True)
class BranchSummary:
    branch_id: str
    branch_name: str
    mean_utility: float
    p50_makespan: float
    p90_makespan: float
    p95_makespan: float
    p50_cost: float
    p95_cost: float
    constraint_violation_prob: float
    mean_regret: float
    p95_regret: float
    max_regret: float
    win_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ComparisonReport:
    n_universes: int
    expected_utility_winner: str
    minimax_regret_winner: str
    p95_regret_winner: str
    summaries: tuple[BranchSummary, ...]
    simulated_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_universes": self.n_universes,
            "expected_utility_winner": self.expected_utility_winner,
            "minimax_regret_winner": self.minimax_regret_winner,
            "p95_regret_winner": self.p95_regret_winner,
            "summaries": [s.to_dict() for s in self.summaries],
            "simulated_only": self.simulated_only,
        }


def compare_branches(results: list[SimulationResult]) -> ComparisonReport:
    """Compute paired CRN regret, quantiles, and Minimax Regret across simulated branches."""
    if not results:
        raise ValueError("At least one SimulationResult is required")
    n_u = results[0].n_universes
    if any(r.n_universes != n_u for r in results):
        raise ValueError("All branches must share the same n_universes for paired CRN comparison")

    regrets_by_branch: dict[str, list[float]] = {r.branch_name: [] for r in results}
    wins_by_branch: dict[str, int] = {r.branch_name: 0 for r in results}

    for u_idx in range(n_u):
        utilities = [(r.branch_name, r.runs[u_idx].utility) for r in results]
        best_u = max(u for _, u in utilities)
        best_name = max(utilities, key=lambda item: item[1])[0]
        wins_by_branch[best_name] += 1
        for b_name, u_val in utilities:
            regrets_by_branch[b_name].append(best_u - u_val)

    summaries: list[BranchSummary] = []
    for r in results:
        regs = sorted(regrets_by_branch[r.branch_name])
        summaries.append(
            BranchSummary(
                branch_id=r.branch_id,
                branch_name=r.branch_name,
                mean_utility=r.mean_utility,
                p50_makespan=r.makespan_stats["p50"],
                p90_makespan=r.makespan_stats["p90"],
                p95_makespan=r.makespan_stats["p95"],
                p50_cost=r.cost_stats["p50"],
                p95_cost=r.cost_stats["p95"],
                constraint_violation_prob=r.constraint_violation_prob,
                mean_regret=round(statistics.fmean(regs), 2),
                p95_regret=round(_quantile(regs, 0.95), 2),
                max_regret=round(regs[-1], 2),
                win_rate=round(wins_by_branch[r.branch_name] / float(n_u), 4),
            )
        )

    eu_winner = max(summaries, key=lambda s: s.mean_utility).branch_name
    mm_winner = min(summaries, key=lambda s: s.max_regret).branch_name
    p95_winner = min(summaries, key=lambda s: s.p95_regret).branch_name

    return ComparisonReport(
        n_universes=n_u,
        expected_utility_winner=eu_winner,
        minimax_regret_winner=mm_winner,
        p95_regret_winner=p95_winner,
        summaries=tuple(summaries),
        simulated_only=True,
    )


@dataclass(frozen=True)
class AssumptionSweepResult:
    parameter: str
    points: tuple[dict[str, Any], ...]
    flip_threshold: float | None
    flip_description: str
    utility_swing: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter": self.parameter,
            "points": list(self.points),
            "flip_threshold": self.flip_threshold,
            "flip_description": self.flip_description,
            "utility_swing": self.utility_swing,
        }


@dataclass(frozen=True)
class SensitivityReport:
    sweeps: tuple[AssumptionSweepResult, ...]
    tornado_ranking: tuple[dict[str, Any], ...]
    simulated_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "sweeps": [s.to_dict() for s in self.sweeps],
            "tornado_ranking": list(self.tornado_ranking),
            "simulated_only": self.simulated_only,
        }


def assumption_switchboard(
    branches: list[UniverseBranch],
    parameter_grid: dict[str, list[float]],
    n_universes: int = 128,
    seed: int = 42,
) -> SensitivityReport:
    """Sweep assumptions across branches to compute tornado sensitivity and exact flip thresholds."""
    if len(branches) < 2:
        raise ValueError("assumption_switchboard requires at least 2 branches")

    sweeps: list[AssumptionSweepResult] = []
    for param, values in parameter_grid.items():
        points: list[dict[str, Any]] = []
        winners: list[str] = []
        deltas: list[float] = []

        for val in values:
            sim_results = [
                simulate_branch(b, n_universes=n_universes, seed=seed, assumptions_override={param: val})
                for b in branches
            ]
            cmp = compare_branches(sim_results)
            winner = cmp.p95_regret_winner
            winners.append(winner)
            u_vals = {s.branch_name: s.mean_utility for s in cmp.summaries}
            p95_regs = {s.branch_name: s.p95_regret for s in cmp.summaries}
            delta_u = round(u_vals[branches[0].branch_name] - u_vals[branches[1].branch_name], 2)
            deltas.append(delta_u)
            points.append(
                {
                    "value": val,
                    "p95_regret_winner": winner,
                    "expected_utility_winner": cmp.expected_utility_winner,
                    "utility_delta": delta_u,
                    "p95_regrets": p95_regs,
                }
            )

        flip_threshold: float | None = None
        flip_desc = f"Winner stays {winners[0]} across tested range."
        for idx in range(1, len(winners)):
            if winners[idx] != winners[idx - 1]:
                # Linear interpolation of p95 regret gap or midpoint threshold
                v0, v1 = values[idx - 1], values[idx]
                flip_threshold = round((v0 + v1) / 2.0, 4)
                flip_desc = (
                    f"Decision flips from '{winners[idx - 1]}' to '{winners[idx]}' "
                    f"around {param} ~= {flip_threshold}"
                )
                break

        swing = round(max(deltas) - min(deltas), 2) if deltas else 0.0
        sweeps.append(
            AssumptionSweepResult(
                parameter=param,
                points=tuple(points),
                flip_threshold=flip_threshold,
                flip_description=flip_desc,
                utility_swing=swing,
            )
        )

    tornado = sorted(
        [
            {
                "parameter": s.parameter,
                "utility_swing": s.utility_swing,
                "flip_threshold": s.flip_threshold,
                "flip_description": s.flip_description,
            }
            for s in sweeps
        ],
        key=lambda x: x["utility_swing"],
        reverse=True,
    )
    return SensitivityReport(sweeps=tuple(sweeps), tornado_ranking=tuple(tornado), simulated_only=True)


@dataclass(frozen=True)
class ObservedMilestone:
    task_id: str
    observed_duration: float
    observed_finish_time: float


@dataclass(frozen=True)
class DriftReport:
    branch_id: str
    branch_name: str
    matched_tasks: int
    inside_p90_count: int
    coverage_rate: float
    mean_abs_z_score: float
    drift_alert: bool
    summary: str
    task_overlays: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "branch_name": self.branch_name,
            "matched_tasks": self.matched_tasks,
            "inside_p90_count": self.inside_p90_count,
            "coverage_rate": self.coverage_rate,
            "mean_abs_z_score": self.mean_abs_z_score,
            "drift_alert": self.drift_alert,
            "summary": self.summary,
            "task_overlays": list(self.task_overlays),
        }


def replay_reality(
    sim_result: SimulationResult,
    milestones: list[ObservedMilestone],
) -> DriftReport:
    """Overlay real observed execution milestones against simulated prediction bands."""
    overlays: list[dict[str, Any]] = []
    inside_p90 = 0
    z_scores: list[float] = []

    for m in milestones:
        band = sim_result.task_bands.get(m.task_id)
        if not band:
            continue
        p10, p50, p90, p95 = band["dur_p10"], band["dur_p50"], band["dur_p90"], band["dur_p95"]
        in_p90 = p10 <= m.observed_duration <= p90
        if in_p90:
            inside_p90 += 1
        # Robust scale estimate from p90-p10 (~2.563 sigma)
        scale = max(0.25, (p90 - p10) / 2.563)
        z = (m.observed_duration - p50) / scale
        z_scores.append(abs(z))
        overlays.append(
            {
                "task_id": m.task_id,
                "observed_duration": m.observed_duration,
                "observed_finish_time": m.observed_finish_time,
                "predicted_p10": p10,
                "predicted_p50": p50,
                "predicted_p90": p90,
                "predicted_p95": p95,
                "inside_p90_band": in_p90,
                "z_score": round(z, 3),
                "status": "OK" if in_p90 else ("OUTLIER_P95" if m.observed_duration > p95 else "BAND_EDGE"),
            }
        )

    matched = len(overlays)
    cov = round(inside_p90 / float(matched), 4) if matched else 1.0
    mean_z = round(statistics.fmean(z_scores), 3) if z_scores else 0.0
    drift_alert = (matched > 0) and (cov < 0.65 or mean_z > 1.8)
    summary = (
        f"DRIFT DETECTED: {inside_p90}/{matched} milestones inside p90 band (mean |z|={mean_z})."
        if drift_alert
        else f"Model anchored: {inside_p90}/{matched} milestones inside p90 band (mean |z|={mean_z})."
    )
    return DriftReport(
        branch_id=sim_result.branch_id,
        branch_name=sim_result.branch_name,
        matched_tasks=matched,
        inside_p90_count=inside_p90,
        coverage_rate=cov,
        mean_abs_z_score=mean_z,
        drift_alert=drift_alert,
        summary=summary,
        task_overlays=tuple(overlays),
    )


def build_demo_world() -> WorldState:
    """Baseline project staffing & architecture world state for the 256-universe demo."""
    tasks = (
        TaskSpec("T1", "Core API Schema", "backend", 18.0, "lognormal", 0.15, (), priority=3),
        TaskSpec("T2", "Auth & Policy Layer", "backend", 20.0, "lognormal", 0.18, ("T1",), priority=2),
        TaskSpec("T3", "Legacy Billing Adapter", "integration", 26.0, "lognormal", 0.20, ("T1",), priority=3, tags=("integration",)),
        TaskSpec("T4", "Event Bus Bridge", "integration", 24.0, "lognormal", 0.20, ("T2", "T3"), priority=2, tags=("integration",)),
        TaskSpec("T5", "End-to-End QA Gate", "qa", 16.0, "triangular", 0.20, ("T4",), priority=2, tags=("qa",)),
        TaskSpec("T6", "Canary Rollout", "backend", 10.0, "normal", 0.12, ("T5",), priority=1),
    )
    constraints = (
        ConstraintSpec("C1_SLA", "makespan", "<=", 125.0, hard=True),
        ConstraintSpec("C2_BUDGET", "cost", "<=", 26000.0, hard=True),
    )
    assumptions = {
        "integration_latency_cv": 0.20,
        "rework_prob": 0.12,
        "rework_multiplier": 1.45,
        "scope_creep_factor": 1.0,
        "engineer_hourly_rate": 160.0,
        "delay_penalty_per_hr": 450.0,
        "sla_deadline_hrs": 115.0,
        "constraint_violation_penalty": 18000.0,
    }
    structural_eqs = {
        "integration_delay": {"intercept": 2.0, "weights": {"integration_latency_cv": 30.0, "coupling": 8.0}},
        "total_makespan": {"intercept": 78.0, "weights": {"integration_delay": 1.15, "qa_capacity": -4.5}},
    }
    return WorldState(
        name="Q3 Platform Migration",
        description="Two staffing & architecture plans competing under integration uncertainty.",
        tasks=tasks,
        resources={"backend": 2, "integration": 1, "qa": 1},
        constraints=constraints,
        assumptions=assumptions,
        structural_equations=structural_eqs,
    )


def build_demo_branches(baseline: WorldState | None = None) -> list[UniverseBranch]:
    """Return Plan A (Monolith Sprint) and Plan B (Decoupled Mesh) forked from baseline."""
    base = baseline or build_demo_world()
    plan_a = fork_universe(
        base,
        "Plan A (Monolith Sprint)",
        overrides={
            "description": "Lean team, tight coupling; lower nominal cost if integration stays calm.",
            "resources": {"backend": 2, "integration": 1, "qa": 1},
        },
    )
    plan_b = fork_universe(
        base,
        "Plan B (Decoupled Mesh)",
        overrides={
            "description": "Extra integration & QA capacity + decoupled adapter; shields tail risk.",
            "resources": {"backend": 2, "integration": 2, "qa": 2},
            "upsert_tasks": [
                TaskSpec("T3", "Decoupled Billing Port", "integration", 27.0, "lognormal", 0.12, ("T1",), priority=3),
                TaskSpec("T4", "Async Contract Bridge", "integration", 25.0, "lognormal", 0.12, ("T2", "T3"), priority=2),
                TaskSpec("T7", "Contract Harness Setup", "backend", 24.0, "normal", 0.10, ("T1",), priority=2),
            ],
        },
    )
    return [plan_a, plan_b]


def build_demo_observed_milestones() -> list[ObservedMilestone]:
    """Sample real execution milestones showing integration drift on Plan A."""
    return [
        ObservedMilestone("T1", 17.5, 17.5),
        ObservedMilestone("T2", 21.2, 38.7),
        ObservedMilestone("T3", 46.8, 64.3),
        ObservedMilestone("T4", 49.4, 113.7),
    ]
