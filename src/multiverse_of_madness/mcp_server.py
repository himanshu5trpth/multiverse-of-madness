"""Stdio MCP 2026 JSON-RPC 2.0 server for Multiverse of Madness."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from . import __version__
from .engine import (
    ObservedMilestone,
    WorldState,
    assumption_switchboard,
    build_demo_branches,
    build_demo_observed_milestones,
    build_demo_world,
    compare_branches,
    fork_universe,
    replay_reality,
    simulate_branch,
)

PROTOCOL_VERSION = "2025-11-25"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "multiverse_doctor",
        "description": "Check Multiverse of Madness runtime health and capabilities.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "multiverse_demo",
        "description": "Run the 256-universe Plan A vs Plan B CRN demo with Assumption Switchboard and Reality Anchor.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "n_universes": {"type": "integer", "default": 256},
                "seed": {"type": "integer", "default": 42},
            },
        },
    },
    {
        "name": "multiverse_fork",
        "description": "Fork a baseline WorldState into a content-addressed scenario branch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "branch_name": {"type": "string"},
                "overrides": {"type": "object"},
                "world": {"type": "object"},
            },
            "required": ["branch_name"],
        },
    },
    {
        "name": "multiverse_simulate",
        "description": "Simulate a scenario branch across N paired CRN universes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "branch_name": {"type": "string", "default": "Plan A (Monolith Sprint)"},
                "n_universes": {"type": "integer", "default": 256},
                "seed": {"type": "integer", "default": 42},
                "assumptions_override": {"type": "object"},
            },
        },
    },
    {
        "name": "multiverse_compare",
        "description": "Compare branches using paired CRN regret and Minimax Regret.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "n_universes": {"type": "integer", "default": 256},
                "seed": {"type": "integer", "default": 42},
                "integration_latency_cv": {"type": "number"},
            },
        },
    },
    {
        "name": "multiverse_sensitivity",
        "description": "Run the Assumption Switchboard to find tornado sensitivity and decision flip thresholds.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "n_universes": {"type": "integer", "default": 128},
                "seed": {"type": "integer", "default": 42},
            },
        },
    },
    {
        "name": "multiverse_replay",
        "description": "Overlay observed execution milestones against simulated prediction bands.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "n_universes": {"type": "integer", "default": 256},
                "seed": {"type": "integer", "default": 42},
            },
        },
    },
]


def _run_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "multiverse_doctor":
        return {
            "status": "ok",
            "package": "multiverse_of_madness",
            "version": __version__,
            "python": sys.version.split()[0],
            "simulated_only_enforced": True,
        }
    if name == "multiverse_demo":
        n_u = int(args.get("n_universes", 256))
        seed = int(args.get("seed", 42))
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
        return {
            "title": "Plan A vs Plan B — 256-Universe CRN Demo",
            "simulated_only": True,
            "comparison": cmp.to_dict(),
            "sensitivity": sens.to_dict(),
            "drift": drift.to_dict(),
        }
    if name == "multiverse_fork":
        base = WorldState.from_dict(args["world"]) if "world" in args else build_demo_world()
        branch = fork_universe(base, str(args["branch_name"]), args.get("overrides"))
        return branch.to_dict()
    if name == "multiverse_simulate":
        branches = build_demo_branches()
        target = next(
            (b for b in branches if b.branch_name == args.get("branch_name")),
            branches[0],
        )
        sim = simulate_branch(
            target,
            n_universes=int(args.get("n_universes", 256)),
            seed=int(args.get("seed", 42)),
            assumptions_override=args.get("assumptions_override"),
        )
        out = sim.to_dict()
        out.pop("runs", None)
        return out
    if name == "multiverse_compare":
        n_u = int(args.get("n_universes", 256))
        seed = int(args.get("seed", 42))
        ov = {"integration_latency_cv": float(args["integration_latency_cv"])} if "integration_latency_cv" in args else None
        branches = build_demo_branches()
        sims = [simulate_branch(b, n_universes=n_u, seed=seed, assumptions_override=ov) for b in branches]
        return compare_branches(sims).to_dict()
    if name == "multiverse_sensitivity":
        branches = build_demo_branches()
        sens = assumption_switchboard(
            branches,
            {
                "integration_latency_cv": [0.15, 0.25, 0.35, 0.50, 0.70],
                "rework_prob": [0.05, 0.15, 0.30, 0.45],
                "scope_creep_factor": [0.90, 1.00, 1.15, 1.30],
            },
            n_universes=int(args.get("n_universes", 128)),
            seed=int(args.get("seed", 42)),
        )
        return sens.to_dict()
    if name == "multiverse_replay":
        branches = build_demo_branches()
        sim = simulate_branch(
            branches[0],
            n_universes=int(args.get("n_universes", 256)),
            seed=int(args.get("seed", 42)),
        )
        return replay_reality(sim, build_demo_observed_milestones()).to_dict()
    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request and return the response dict (or None for notifications)."""
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "multiverse-of-madness", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments") or {}
        try:
            result = _run_tool(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, indent=2, sort_keys=True)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> int:
    for line in stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()
            continue
        resp = handle_jsonrpc_request(req)
        if resp is not None:
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()
    return 0
