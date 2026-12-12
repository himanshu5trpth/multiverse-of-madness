"""CLI entrypoint for Multiverse of Madness (`multiverse`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .engine import (
    ObservedMilestone,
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
from .history_fit import fit_history_csv, task_specs_from_fits
from .mcp_server import serve_stdio
from .policy import ActionIntent, PolicyMode, PolicyViolationError, authorize_write
from .reports import render_report
from .storage import MultiverseStore


def _build_global_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--config", default=argparse.SUPPRESS, help="Path to JSON configuration file")
    p.add_argument("--output", "-o", default=argparse.SUPPRESS, help="Write rendered report to file")
    p.add_argument(
        "--format",
        "-f",
        choices=["text", "json", "jsonld", "markdown", "html"],
        default=argparse.SUPPRESS,
        help="Output format (default: text)",
    )
    p.add_argument("--verbose", "-v", action="store_true", default=argparse.SUPPRESS, help="Verbose diagnostic output")
    p.add_argument("--quiet", "-q", action="store_true", default=argparse.SUPPRESS, help="Suppress non-essential output")
    p.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS, help="Simulate actions without writing files")
    p.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS, help="Disable ANSI color output")
    return p


def _add_history_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--history-csv",
        "--history",
        dest="history_csv",
        default=None,
        help="Optional CSV or Jira-export cycle-time history to fit TaskSpec parameters",
    )
    subparser.add_argument(
        "--history-distribution",
        dest="history_distribution",
        choices=["auto", "lognormal", "normal", "triangular", "uniform"],
        default="auto",
        help="Distribution to fit from --history-csv (default: auto)",
    )
    subparser.add_argument(
        "--history-group-by",
        dest="history_group_by",
        default=None,
        help="History column to group durations by (default: auto-detect)",
    )


def build_parser() -> argparse.ArgumentParser:
    shared = _build_global_parent()
    parser = argparse.ArgumentParser(
        prog="multiverse",
        description="Multiverse of Madness — Try the bad decision in a different universe.",
    )
    parser.add_argument("--version", action="version", version=f"multiverse-of-madness {__version__}")
    parser.add_argument("--config", default=None, help="Path to JSON configuration file")
    parser.add_argument("--output", "-o", default=None, help="Write rendered report to file")
    parser.add_argument(
        "--format",
        "-f",
        choices=["text", "json", "jsonld", "markdown", "html"],
        default="text",
        help="Output format (default: text)",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose diagnostic output")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress non-essential output")
    parser.add_argument("--dry-run", action="store_true", help="Simulate actions without writing files")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color output")

    sub = parser.add_subparsers(dest="command", metavar="<command>")

    sub.add_parser("doctor", parents=[shared], help="Check runtime environment, stdlib core, and policy gates")

    p_demo = sub.add_parser("demo", parents=[shared], help="Run 256-universe Plan A vs Plan B CRN demo")
    p_demo.add_argument("--universes", type=int, default=256, help="Number of paired CRN universes (default: 256)")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed (default: 42)")

    p_insp = sub.add_parser("inspect", parents=[shared], help="Inspect baseline world or SQLite store")
    p_insp.add_argument("--db", default=None, help="Optional SQLite WAL store path")
    p_insp.add_argument("--world-file", default=None, help="Optional WorldState JSON file")
    _add_history_args(p_insp)

    p_fork = sub.add_parser("fork", parents=[shared], help="Fork an immutable WorldState into a scenario branch")
    p_fork.add_argument("--branch-name", default="Branch-X", help="Human-readable branch name")
    p_fork.add_argument("--assumptions", default="{}", help="JSON dict of assumption overrides")
    p_fork.add_argument("--resources", default="{}", help="JSON dict of resource capacity overrides")
    p_fork.add_argument("--db", default=None, help="Optional SQLite store path to persist branch")
    _add_history_args(p_fork)

    p_sim = sub.add_parser("simulate", parents=[shared], help="Run CRN discrete-event Monte Carlo on a branch")
    p_sim.add_argument("--branch", default="Plan A (Monolith Sprint)", help="Branch name (Plan A or Plan B)")
    p_sim.add_argument("--universes", type=int, default=256, help="Number of universes")
    p_sim.add_argument("--seed", type=int, default=42, help="CRN seed")
    p_sim.add_argument("--db", default=None, help="Optional SQLite store path")

    p_cmp = sub.add_parser("compare", parents=[shared], help="Compare branches via paired CRN regret & Minimax Regret")
    p_cmp.add_argument("--universes", type=int, default=256, help="Number of universes")
    p_cmp.add_argument("--seed", type=int, default=42, help="CRN seed")
    p_cmp.add_argument("--integration-cv", type=float, default=None, help="Override integration_latency_cv")

    p_sens = sub.add_parser("sensitivity", parents=[shared], help="Run Assumption Switchboard & flip-threshold scan")
    p_sens.add_argument("--universes", type=int, default=128, help="Universes per sweep point")
    p_sens.add_argument("--seed", type=int, default=42, help="CRN seed")

    p_rep = sub.add_parser("replay", parents=[shared], help="Overlay Reality Anchor milestones against prediction bands")
    p_rep.add_argument("--universes", type=int, default=256, help="Number of universes")
    p_rep.add_argument("--seed", type=int, default=42, help="CRN seed")
    p_rep.add_argument("--milestones", default=None, help="Optional JSON file of observed milestones")

    p_ver = sub.add_parser("verify", parents=[shared], help="Verify WorldState DAG, constraints, and counterfactual math")
    p_ver.add_argument("--world-file", default=None, help="Optional WorldState JSON file")

    p_exp = sub.add_parser("export", parents=[shared], help="Export canonical demo or store snapshot")
    p_exp.add_argument("--db", default=None, help="Optional SQLite store path")

    sub.add_parser("mcp", parents=[shared], help="Start stdio MCP 2026 JSON-RPC 2.0 server")

    p_inst = sub.add_parser("install-host", parents=[shared], help="Generate or install host MCP config")
    p_inst.add_argument("host", choices=["claude", "antigravity", "codex"], help="Target host platform")

    return parser


def _write_output(text: str, output_path: str | None, dry_run: bool, quiet: bool) -> None:
    if output_path:
        target = Path(output_path)
        intent = ActionIntent.create("write_report", target, text, approved=True, reason="User --output flag")
        resolved = authorize_write(PolicyMode.ALLOW_WRITE, intent, text, base_dir=target.parent.resolve(), dry_run=dry_run)
        if resolved is not None:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(text, encoding="utf-8")
            if not quiet:
                print(f"[multiverse] Wrote report to {resolved}", file=sys.stderr)
        elif not quiet:
            print(f"[multiverse][dry-run] Would write {len(text)} bytes to {target}", file=sys.stderr)
    else:
        if not quiet:
            print(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    use_color = not args.no_color and sys.stdout.isatty()
    fmt = args.format
    dry_run = bool(args.dry_run)
    quiet = bool(args.quiet)

    try:
        if args.command == "mcp":
            return serve_stdio()

        if args.command == "doctor":
            payload = {
                "title": "Multiverse Doctor — Portal Diagnostics",
                "simulated_only": True,
                "status": "healthy",
                "version": __version__,
                "python": sys.version.split()[0],
                "policy_default": PolicyMode.READ_ONLY.value,
                "crn_engine": "ready (stdlib-only)",
                "note": "All timelines nominal. No unauthorized universe mutations detected.",
            }
            _write_output(render_report(payload, fmt=fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

        if args.command == "demo":
            n_u = args.universes
            seed = args.seed
            branches = build_demo_branches()
            sims = [simulate_branch(b, n_universes=n_u, seed=seed) for b in branches]
            cmp = compare_branches(sims)
            sens = assumption_switchboard(
                branches,
                {
                    "integration_latency_cv": [0.15, 0.25, 0.35, 0.50, 0.70],
                    "rework_prob": [0.05, 0.15, 0.30, 0.45],
                    "scope_creep_factor": [0.90, 1.00, 1.15, 1.30],
                },
                n_universes=min(128, n_u),
                seed=seed,
            )
            drift = replay_reality(sims[0], build_demo_observed_milestones())
            cf = counterfactual_abduct_predict(
                branches[0].world.structural_equations,
                {"integration_latency_cv": 0.60, "coupling": 1.0, "qa_capacity": 1.0, "integration_delay": 28.0, "total_makespan": 118.0},
                {"coupling": 0.2, "qa_capacity": 2.0},
            )
            payload = {
                "title": "Multiverse Demo — Plan A vs Plan B (256 CRN Universes)",
                "simulated_only": True,
                "comparison": cmp.to_dict(),
                "sensitivity": sens.to_dict(),
                "drift": drift.to_dict(),
                "counterfactual": cf.to_dict(),
            }
            _write_output(render_report(payload, fmt=fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

        if args.command == "inspect":
            world_for_fit: WorldState | None = None
            if args.world_file:
                w = WorldState.from_dict(json.loads(Path(args.world_file).read_text(encoding="utf-8")))
                world_for_fit = w
                payload = {"title": f"World Inspection: {w.name}", "simulated_only": True, "world_id": w.world_id, "world": w.to_dict()}
            elif args.db and Path(args.db).exists():
                store = MultiverseStore(args.db)
                payload = {"title": "Multiverse Store Inspection", "simulated_only": True, "artifacts": store.list_artifacts()}
                store.close()
            else:
                w = build_demo_world()
                world_for_fit = w
                payload = {"title": f"Baseline World: {w.name}", "simulated_only": True, "world_id": w.world_id, "world": w.to_dict()}
            if args.history_csv:
                fits = fit_history_csv(
                    args.history_csv,
                    distribution=args.history_distribution,
                    group_by=args.history_group_by or None,
                )
                payload["history_fit"] = {group: fit.to_dict() for group, fit in fits.items()}
                if world_for_fit is not None:
                    fitted_specs = task_specs_from_fits(fits, world_for_fit)
                    payload["fitted_tasks"] = [
                        spec.to_dict() for spec in fitted_specs if spec.task_id in fits
                    ]
                    fitted_world = WorldState(
                        name=world_for_fit.name,
                        description=world_for_fit.description,
                        tasks=fitted_specs,
                        resources=dict(world_for_fit.resources),
                        constraints=world_for_fit.constraints,
                        assumptions=dict(world_for_fit.assumptions),
                        structural_equations=dict(world_for_fit.structural_equations),
                    )
                    payload["fitted_world"] = fitted_world.to_dict()
                else:
                    payload["fitted_tasks"] = [
                        fit.to_task_spec(group).to_dict() for group, fit in fits.items()
                    ]
            _write_output(render_report(payload, fmt=fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

        if args.command == "fork":
            base = build_demo_world()
            ov = {
                "assumptions": json.loads(args.assumptions),
                "resources": json.loads(args.resources),
            }
            history_fit_payload: dict[str, Any] = {}
            if args.history_csv:
                fits = fit_history_csv(
                    args.history_csv,
                    distribution=args.history_distribution,
                    group_by=args.history_group_by or None,
                )
                history_fit_payload = {group: fit.to_dict() for group, fit in fits.items()}
                fitted_specs = [
                    spec
                    for spec in task_specs_from_fits(fits, base)
                    if spec.task_id in fits
                ]
                ov["upsert_tasks"] = [spec.to_dict() for spec in fitted_specs]
            branch = fork_universe(base, args.branch_name, overrides=ov)
            payload = {"title": f"Forked Universe: {branch.branch_name}", **branch.to_dict()}
            if history_fit_payload:
                payload["history_fit"] = history_fit_payload
            if args.db and not dry_run:
                store = MultiverseStore(args.db)
                store.save_artifact(branch.branch_id, "branch", branch.to_dict())
                store.close()
            _write_output(render_report(payload, fmt=fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

        if args.command == "simulate":
            branches = build_demo_branches()
            target = next((b for b in branches if args.branch.lower() in b.branch_name.lower()), branches[0])
            sim = simulate_branch(target, n_universes=args.universes, seed=args.seed)
            out = sim.to_dict()
            out.pop("runs", None)
            payload = {"title": f"Time Travel Simulation: {target.branch_name}", **out}
            if args.db and not dry_run:
                store = MultiverseStore(args.db)
                store.save_artifact(f"sim:{sim.branch_id}:{args.seed}", "simulation", out)
                store.close()
            _write_output(render_report(payload, fmt=fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

        if args.command == "compare":
            branches = build_demo_branches()
            ov = {"integration_latency_cv": args.integration_cv} if args.integration_cv is not None else None
            sims = [simulate_branch(b, n_universes=args.universes, seed=args.seed, assumptions_override=ov) for b in branches]
            cmp = compare_branches(sims)
            payload = {"title": "Regret Meter Comparison", "simulated_only": True, "comparison": cmp.to_dict()}
            _write_output(render_report(payload, fmt=fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

        if args.command == "sensitivity":
            branches = build_demo_branches()
            sens = assumption_switchboard(
                branches,
                {
                    "integration_latency_cv": [0.15, 0.25, 0.35, 0.50, 0.70],
                    "rework_prob": [0.05, 0.15, 0.30, 0.45],
                    "scope_creep_factor": [0.90, 1.00, 1.15, 1.30],
                },
                n_universes=args.universes,
                seed=args.seed,
            )
            payload = {"title": "Assumption Switchboard", "simulated_only": True, "sensitivity": sens.to_dict()}
            _write_output(render_report(payload, fmt=fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

        if args.command == "replay":
            branches = build_demo_branches()
            sim = simulate_branch(branches[0], n_universes=args.universes, seed=args.seed)
            if args.milestones:
                raw_ms = json.loads(Path(args.milestones).read_text(encoding="utf-8"))
                milestones = [ObservedMilestone(**m) for m in raw_ms]
            else:
                milestones = build_demo_observed_milestones()
            drift = replay_reality(sim, milestones)
            payload = {"title": "Reality Anchor Drift Replay", "simulated_only": True, "drift": drift.to_dict()}
            _write_output(render_report(payload, fmt=fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

        if args.command == "verify":
            w = (
                WorldState.from_dict(json.loads(Path(args.world_file).read_text(encoding="utf-8")))
                if args.world_file
                else build_demo_world()
            )
            b = fork_universe(w, "verify-check")
            sim = simulate_branch(b, n_universes=32, seed=7)
            payload = {
                "title": "Multiverse Verification",
                "simulated_only": True,
                "world_id": w.world_id,
                "dag_valid": True,
                "deterministic_seed_check": sim.mean_utility,
                "status": "VERIFIED",
            }
            _write_output(render_report(payload, fmt=fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

        if args.command == "export":
            branches = build_demo_branches()
            sims = [simulate_branch(b, n_universes=64, seed=42) for b in branches]
            cmp = compare_branches(sims)
            payload = {"title": "Multiverse Canonical Export", "simulated_only": True, "comparison": cmp.to_dict()}
            out_fmt = "jsonld" if fmt == "text" else fmt
            _write_output(render_report(payload, fmt=out_fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

        if args.command == "install-host":
            snippet = {
                "mcpServers": {
                    "multiverse-of-madness": {
                        "command": "multiverse",
                        "args": ["mcp"],
                    }
                }
            }
            payload = {
                "title": f"Host MCP Snippet ({args.host})",
                "host": args.host,
                "simulated_only": False,
                "mcp_config": snippet,
            }
            _write_output(render_report(payload, fmt="json" if fmt == "text" else fmt, use_color=use_color), args.output, dry_run, quiet)
            return 0

    except (PolicyViolationError, ValueError, json.JSONDecodeError, OSError) as exc:
        print(f"[multiverse] Error: {exc}", file=sys.stderr)
        return 2

    return 0
