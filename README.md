<p align="center">
  <img src="assets/logo.png" alt="Multiverse of Madness logo" width="220" />
</p>

<h1 align="center">Multiverse of Madness</h1>

<p align="center"><em>Try the bad decision in a different universe.</em></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" /></a>
  <a href="https://github.com/himanshu5trpth/multiverse-of-madness/releases"><img src="https://img.shields.io/badge/Release-v0.1.0-0ea5e9.svg" alt="Release v0.1.0" /></a>
  <a href="plugin.json"><img src="https://img.shields.io/badge/Platforms-Claude%20%7C%20Antigravity%20%7C%20Codex%20%7C%20CLI-6366f1.svg" alt="Supported Platforms" /></a>
  <a href=".github/workflows/ci.yml"><img src="https://github.com/himanshu5trpth/multiverse-of-madness/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
</p>

**Multiverse of Madness** (`multiverse`) is a neurosymbolic counterfactual simulation and regret-minimization engine. Before committing to an irreversible engineering, staffing, or operational plan, it forks an immutable world state into parallel branches, runs paired Common Random Numbers (CRN) Monte Carlo ensembles, finds exact assumption thresholds where the winning decision flips, and checks live execution milestones against predicted bands.

Every simulated output is tagged `simulated_only = True`, and the default policy is `read_only` with SHA-256 digest-bound `ActionIntent` checks.

## Why it matters and who benefits

- **Engineering & product leads**: Compare competing architecture or staffing plans across hundreds of paired timelines instead of relying on single-point estimates.
- **Researchers & analysts**: Run deterministic CRN discrete-event ensembles, Pearl abduction-action-prediction counterfactuals, and tornado sensitivity scans with zero mandatory third-party dependencies.
- **Students & builders**: Inspect how tail risk (p95 regret and Minimax Regret) diverges from expected utility when variance rises, and export canonical JSON-LD or interactive HTML dossiers.

## How it works

<p align="center">
  <img src="assets/overview.png" alt="Multiverse of Madness Quick Overview" width="100%" />
</p>

## See it run

<p align="center">
  <img src="assets/demo.gif" alt="Multiverse of Madness terminal and Portal Dossier walkthrough" width="100%" />
</p>

Full recorded terminal output: [assets/demo-transcript.txt](assets/demo-transcript.txt)

## Platform packages

| Platform | Entry Point | Discovery Manifest | Invocation |
| --- | --- | --- | --- |
| **Claude** | `skills/multiverse/SKILL.md` | `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json` | `/multiverse` |
| **Antigravity** | `skills/multiverse/SKILL.md` | `plugin.json`, `.agents/plugins/marketplace.json` | `/multiverse` |
| **ChatGPT / Codex** | `plugin.json` + MCP stdio | `plugin.json` | `multiverse mcp` |
| **Standalone CLI / ZIP** | `multiverse` / `multiverse.cmd` | `pyproject.toml`, `multiverse-of-madness/SKILL.md` | `multiverse --help` |

## Install

### Claude
```bash
claude plugin marketplace add himanshu5trpth/multiverse-of-madness
claude plugin install multiverse-of-madness@multiverse-of-madness-marketplace
```

### Antigravity
```bash
git clone https://github.com/himanshu5trpth/multiverse-of-madness.git ~/.gemini/config/plugins/multiverse-of-madness
```

### ChatGPT / Codex (MCP stdio)
```bash
git clone https://github.com/himanshu5trpth/multiverse-of-madness.git
cd multiverse-of-madness
python -m pip install -e .
multiverse install-host codex
```

### Local pip or direct ZIP
```bash
pip install git+https://github.com/himanshu5trpth/multiverse-of-madness.git
```
Or download the repository ZIP from GitHub, extract it, and run `./multiverse demo` (Linux/macOS) or `multiverse.cmd demo` (Windows).

## Quick start

```bash
# 1. Check environment and safety gates
multiverse --no-color doctor

# 2. Run the 256-universe Plan A vs Plan B demo
multiverse --no-color demo

# 3. Generate the dark-mode HTML Portal Branch & Regret Dossier
multiverse demo --format html --output portal_dossier.html

# 4. Sweep assumptions to locate the exact decision-flip threshold
multiverse sensitivity
```

## Detailed workflow

<p align="center">
  <img src="assets/architecture.png" alt="Multiverse of Madness Component Architecture" width="100%" />
</p>

1. **Universe Fork (`fork`)**: Snapshots an immutable `WorldState` (tasks, dependency DAG, resource pools, parameter distributions, hard constraints) into content-addressed SHA-256 branches.
2. **Time Travel (`simulate`)**: Executes discrete-event resource-queue Monte Carlo ensembles using paired Common Random Numbers (CRN) across branches for low-variance comparisons, plus Pearl 3-step Abduction-Action-Prediction counterfactuals when structural equations are supplied.
3. **Regret Meter & Assumption Switchboard (`compare`, `sensitivity`)**: Computes expected utility, p50/p90/p95 quantiles, constraint-violation probability, Minimax Regret, and tornado sensitivity bars showing the exact parameter value where the winning plan flips.
4. **Reality Anchor (`replay`)**: Overlays observed execution milestones against simulated p10-p90 prediction bands and raises a `DRIFT_ALERT` when reality diverges from the model.

## Commands and options

Global options: `--help`, `--version`, `--config`, `--output`, `--format {text,json,jsonld,markdown,html}`, `--verbose`, `--quiet`, `--dry-run`, `--no-color`.

Subcommands:
- `doctor`: Verify Python runtime, CRN engine, and read-only policy defaults.
- `demo`: Simulate Plan A vs Plan B across 256 CRN universes with Switchboard and Reality Anchor.
- `inspect`: Inspect a baseline `WorldState` JSON file or SQLite WAL store.
- `fork`: Fork a baseline world into a new content-addressed branch.
- `simulate`: Run CRN Monte Carlo on a single branch.
- `compare`: Compare branches on utility, quantiles, and Minimax Regret.
- `sensitivity`: Run the Assumption Switchboard tornado and flip-threshold scan.
- `replay`: Overlay observed milestones against prediction bands.
- `verify`: Validate task DAG, constraints, and deterministic seed reproducibility.
- `export`: Export canonical JSON-LD (`urn:sha256:...`).
- `mcp`: Start the stdio MCP 2026 JSON-RPC 2.0 server.
- `install-host {claude,antigravity,codex}`: Print MCP host configuration snippet.

## Historical cycle-time fitting

Fit `TaskSpec` parameters (`base_duration`, `cv`, `distribution`) from a generic CSV log or a Jira issue export. Durations come from an explicit duration/cycle-time column when present, otherwise from Created/Resolved-style date pairs (converted to hours). Normal and lognormal fits use MLE, uniform uses the min/max MLE, triangular uses method of moments, and `auto` picks the highest-likelihood family. Uses only the Python standard library.

```bash
# Inspect a world with fitted parameters from history (no mutation)
multiverse inspect --history-csv history.csv --history-distribution auto

# Fork a branch whose matching tasks take their parameters from history
multiverse fork --history-csv jira_export.csv --history-group-by "Issue Type"
```

History groups matching a baseline `task_id` patch that task (other fields preserved); new groups become new tasks in the `default` resource pool.

## Testing

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

MIT License. Copyright (c) 2026 Himanshu Tripathi. See [LICENSE](LICENSE).
