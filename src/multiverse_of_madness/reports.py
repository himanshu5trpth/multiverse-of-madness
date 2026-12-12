"""Report renderers: Terminal text, JSON, JSON-LD, Markdown, and dark-mode HTML Dossier."""

from __future__ import annotations

import html
import json
from typing import Any

from .storage import dumps_canonical_jsonld


def _c(text: str, code: str, use_color: bool) -> str:
    if not use_color:
        return text
    return f"\033[{code}m{text}\033[0m"


def render_report(
    payload: dict[str, Any],
    fmt: str = "text",
    use_color: bool = True,
    artifact_type: str = "MultiverseReport",
) -> str:
    fmt_l = fmt.lower()
    if fmt_l == "json":
        return json.dumps(payload, indent=2, sort_keys=True)
    if fmt_l == "jsonld":
        return dumps_canonical_jsonld(artifact_type, payload)
    if fmt_l == "markdown":
        return _render_markdown(payload)
    if fmt_l == "html":
        return _render_html_dossier(payload)
    return _render_text(payload, use_color=use_color)


def _render_text(payload: dict[str, Any], use_color: bool = True) -> str:
    lines: list[str] = []
    title = payload.get("title", "Multiverse of Madness — Counterfactual Dossier")
    lines.append(_c(f"=== {title} ===", "1;36", use_color))
    if payload.get("simulated_only", True):
        lines.append(_c("[SIMULATED_ONLY=True] Parallel universes are cheap; production outages are not.", "33", use_color))

    if "comparison" in payload:
        cmp = payload["comparison"]
        lines.append("")
        lines.append(_c(f"Regret Meter ({cmp['n_universes']} paired CRN universes):", "1;35", use_color))
        lines.append(f"  Expected Utility Winner : {_c(cmp['expected_utility_winner'], '32', use_color)}")
        lines.append(f"  p95 Regret Winner       : {_c(cmp['p95_regret_winner'], '36', use_color)}")
        lines.append(f"  Minimax Regret Winner   : {_c(cmp['minimax_regret_winner'], '36', use_color)}")
        lines.append("")
        header = f"  {'Branch':<26} {'Mean Util':>11} {'p50(h)':>8} {'p95(h)':>8} {'p95 Regret':>11} {'Viol%':>7}"
        lines.append(_c(header, "1", use_color))
        for s in cmp["summaries"]:
            lines.append(
                f"  {s['branch_name']:<26} {s['mean_utility']:>11.1f} "
                f"{s['p50_makespan']:>8.1f} {s['p95_makespan']:>8.1f} "
                f"{s['p95_regret']:>11.1f} {s['constraint_violation_prob']*100:>6.1f}%"
            )

    if "sensitivity" in payload:
        sens = payload["sensitivity"]
        lines.append("")
        lines.append(_c("Assumption Switchboard (Tornado & Flip Thresholds):", "1;34", use_color))
        for item in sens.get("tornado_ranking", []):
            lines.append(
                f"  - {item['parameter']}: swing={item['utility_swing']:.1f} | {item['flip_description']}"
            )

    if "drift" in payload:
        dr = payload["drift"]
        lines.append("")
        status_color = "31" if dr["drift_alert"] else "32"
        lines.append(_c("Reality Anchor Replay:", "1;33", use_color))
        lines.append(f"  {_c(dr['summary'], status_color, use_color)}")
        for ov in dr.get("task_overlays", []):
            lines.append(
                f"    {ov['task_id']}: obs={ov['observed_duration']:.1f}h "
                f"[p10={ov['predicted_p10']:.1f}, p50={ov['predicted_p50']:.1f}, p90={ov['predicted_p90']:.1f}] "
                f"z={ov['z_score']:+.2f} ({ov['status']})"
            )

    if "counterfactual" in payload:
        cf = payload["counterfactual"]
        lines.append("")
        lines.append(_c("Pearl Abduction-Action-Prediction Counterfactual:", "1;36", use_color))
        lines.append(f"  Intervention : {cf['intervention']}")
        lines.append(f"  Abduced Noise: {cf['abduced_noise']}")
        lines.append(f"  Outcome Delta: {cf['delta']}")

    if "history_fit" in payload:
        lines.append("")
        lines.append(_c("Historical Cycle-Time Fit:", "1;36", use_color))
        for group in sorted(payload["history_fit"]):
            fit = payload["history_fit"][group]
            lines.append(
                f"  {group}: {fit['distribution']} base={fit['base_duration']:.3f} "
                f"cv={fit['cv']:.3f} n={fit['n']}"
            )

    if not any(k in payload for k in ("comparison", "sensitivity", "drift", "counterfactual", "history_fit")):
        lines.append(json.dumps(payload, indent=2, sort_keys=True))

    return "\n".join(lines)


def _render_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = [f"# {payload.get('title', 'Multiverse of Madness Report')}", ""]
    if payload.get("simulated_only", True):
        lines.append("> **Tag:** `simulated_only = True` (Paired Common Random Numbers ensemble)")
        lines.append("")

    if "comparison" in payload:
        cmp = payload["comparison"]
        lines.append(f"## Regret Meter ({cmp['n_universes']} CRN Universes)")
        lines.append(f"- **Expected Utility Winner:** {cmp['expected_utility_winner']}")
        lines.append(f"- **p95 Regret Winner:** {cmp['p95_regret_winner']}")
        lines.append(f"- **Minimax Regret Winner:** {cmp['minimax_regret_winner']}")
        lines.append("")
        lines.append("| Branch | Mean Utility | p50 (h) | p95 (h) | p95 Regret | Max Regret | Violation Prob |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for s in cmp["summaries"]:
            lines.append(
                f"| {s['branch_name']} | {s['mean_utility']:.1f} | {s['p50_makespan']:.1f} | "
                f"{s['p95_makespan']:.1f} | {s['p95_regret']:.1f} | {s['max_regret']:.1f} | "
                f"{s['constraint_violation_prob']*100:.1f}% |"
            )
        lines.append("")

    if "sensitivity" in payload:
        lines.append("## Assumption Switchboard")
        for item in payload["sensitivity"].get("tornado_ranking", []):
            lines.append(f"- **{item['parameter']}** (swing `{item['utility_swing']:.1f}`): {item['flip_description']}")
        lines.append("")

    if "drift" in payload:
        dr = payload["drift"]
        lines.append("## Reality Anchor Replay")
        lines.append(f"- **Status:** {dr['summary']}")
        lines.append("")

    if "history_fit" in payload:
        lines.append("## Historical Cycle-Time Fit")
        lines.append("")
        lines.append("| Group | Distribution | Base Duration | CV | n |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for group in sorted(payload["history_fit"]):
            fit = payload["history_fit"][group]
            lines.append(
                f"| {group} | {fit['distribution']} | {fit['base_duration']:.3f} | {fit['cv']:.3f} | {fit['n']} |"
            )
        lines.append("")
    return "\n".join(lines)


def _render_html_dossier(payload: dict[str, Any]) -> str:
    title = html.escape(str(payload.get("title", "Portal Branch & Regret Dossier")))
    cmp = payload.get("comparison", {})
    summaries = cmp.get("summaries", [])
    sens = payload.get("sensitivity", {})
    tornado = sens.get("tornado_ranking", [])
    drift = payload.get("drift", {})

    # Build inline SVG bar chart for p50/p95 makespan & p95 regret
    max_ms = max((s.get("p95_makespan", 1.0) for s in summaries), default=100.0) or 100.0
    max_reg = max((s.get("p95_regret", 1.0) for s in summaries), default=1000.0) or 1000.0
    svg_bars = []
    for idx, s in enumerate(summaries):
        y = 26 + idx * 54
        w50 = int((s["p50_makespan"] / max_ms) * 280)
        w95 = int((s["p95_makespan"] / max_ms) * 280)
        wreg = int((s["p95_regret"] / max_reg) * 200)
        bname = html.escape(s["branch_name"])
        svg_bars.append(
            f'<text x="10" y="{y}" fill="#e2e8f0" font-size="12" font-family="monospace">{bname}</text>'
            f'<rect x="10" y="{y+8}" width="{w95}" height="14" rx="4" fill="#38bdf8" opacity="0.35"/>'
            f'<rect x="10" y="{y+8}" width="{w50}" height="14" rx="4" fill="#22d3ee"/>'
            f'<text x="{18+w95}" y="{y+19}" fill="#94a3b8" font-size="11">p50={s["p50_makespan"]:.1f}h / p95={s["p95_makespan"]:.1f}h</text>'
            f'<rect x="430" y="{y+8}" width="{max(6, wreg)}" height="14" rx="4" fill="#f59e0b"/>'
            f'<text x="{438+max(6, wreg)}" y="{y+19}" fill="#fbbf24" font-size="11">p95 regret {s["p95_regret"]:.0f}</text>'
        )
    svg_height = max(120, 36 + len(summaries) * 54)

    tornado_rows = "".join(
        f"<tr><td>{html.escape(t['parameter'])}</td>"
        f"<td>{t['utility_swing']:.1f}</td>"
        f"<td>{html.escape(str(t['flip_description']))}</td></tr>"
        for t in tornado
    )
    branch_rows = "".join(
        f"<tr><td>{html.escape(s['branch_name'])}</td>"
        f"<td>{s['mean_utility']:.1f}</td>"
        f"<td>{s['p50_makespan']:.1f}h</td>"
        f"<td>{s['p95_makespan']:.1f}h</td>"
        f"<td>{s['p95_regret']:.1f}</td>"
        f"<td>{s['max_regret']:.1f}</td>"
        f"<td>{s['constraint_violation_prob']*100:.1f}%</td></tr>"
        for s in summaries
    )
    drift_rows = "".join(
        f"<tr><td>{html.escape(o['task_id'])}</td>"
        f"<td>{o['observed_duration']:.1f}h</td>"
        f"<td>[{o['predicted_p10']:.1f}, {o['predicted_p90']:.1f}]</td>"
        f"<td>{o['z_score']:+.2f}</td>"
        f"<td class=\"{'bad' if o['status'] != 'OK' else 'ok'}\">{html.escape(o['status'])}</td></tr>"
        for o in drift.get("task_overlays", [])
    )

    payload_json = html.escape(json.dumps(payload, indent=2, sort_keys=True))
    eu_win = html.escape(str(cmp.get("expected_utility_winner", "N/A")))
    p95_win = html.escape(str(cmp.get("p95_regret_winner", "N/A")))
    mm_win = html.escape(str(cmp.get("minimax_regret_winner", "N/A")))
    drift_sum = html.escape(str(drift.get("summary", "No reality anchor replay attached.")))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title}</title>
<style>
  :root {{
    --bg: #0b1020; --card: #121a30; --border: #263459;
    --text: #e2e8f0; --muted: #94a3b8; --cyan: #22d3ee;
    --indigo: #818cf8; --amber: #f59e0b; --green: #34d399; --red: #f87171;
  }}
  body {{ margin:0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
  .wrap {{ max-width: 1040px; margin: 0 auto; }}
  .hero {{ display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:20px; }}
  .badge {{ background:#1e293b; border:1px solid var(--cyan); color:var(--cyan); padding:4px 10px; border-radius:999px; font-size:12px; }}
  .grid {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:14px; margin-bottom:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:16px; }}
  .kpi-label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:0.06em; }}
  .kpi-val {{ font-size:18px; font-weight:700; margin-top:6px; color:var(--cyan); }}
  .tabs {{ display:flex; gap:8px; margin-bottom:14px; }}
  .tab {{ background:#17223f; color:var(--text); border:1px solid var(--border); padding:8px 14px; border-radius:8px; cursor:pointer; }}
  .tab.active {{ border-color:var(--cyan); color:var(--cyan); }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th, td {{ text-align:left; padding:10px 8px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--indigo); font-weight:600; }}
  .ok {{ color:var(--green); font-weight:600; }}
  .bad {{ color:var(--red); font-weight:600; }}
  pre {{ background:#070b16; padding:14px; border-radius:8px; overflow:auto; max-height:360px; font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <h1 style="margin:0;color:var(--cyan)">{title}</h1>
      <p style="margin:4px 0 0;color:var(--muted)">Try the bad decision in a different universe. &middot; Portal Branch &amp; Regret Dossier</p>
    </div>
    <span class="badge">simulated_only = True</span>
  </div>
  <div class="grid">
    <div class="card"><div class="kpi-label">Expected Utility Winner</div><div class="kpi-val">{eu_win}</div></div>
    <div class="card"><div class="kpi-label">p95 Regret Winner</div><div class="kpi-val" style="color:var(--amber)">{p95_win}</div></div>
    <div class="card"><div class="kpi-label">Minimax Regret Winner</div><div class="kpi-val" style="color:var(--green)">{mm_win}</div></div>
  </div>
  <div class="tabs">
    <button class="tab active" onclick="showTab('branches', this)">Branch &amp; Regret</button>
    <button class="tab" onclick="showTab('switchboard', this)">Assumption Switchboard</button>
    <button class="tab" onclick="showTab('reality', this)">Reality Anchor</button>
    <button class="tab" onclick="showTab('raw', this)">JSON Payload</button>
  </div>
  <div id="branches" class="panel active card">
    <svg width="100%" height="{svg_height}" viewBox="0 0 740 {svg_height}">{''.join(svg_bars)}</svg>
    <table>
      <thead><tr><th>Branch</th><th>Mean Utility</th><th>p50</th><th>p95</th><th>p95 Regret</th><th>Max Regret</th><th>Violation</th></tr></thead>
      <tbody>{branch_rows}</tbody>
    </table>
  </div>
  <div id="switchboard" class="panel card">
    <h3>Tornado Sensitivity &amp; Flip Thresholds</h3>
    <table>
      <thead><tr><th>Assumption</th><th>Utility Swing</th><th>Decision Flip Threshold</th></tr></thead>
      <tbody>{tornado_rows}</tbody>
    </table>
  </div>
  <div id="reality" class="panel card">
    <h3>Reality Anchor Drift Check</h3>
    <p>{drift_sum}</p>
    <table>
      <thead><tr><th>Task</th><th>Observed</th><th>p10-p90 Band</th><th>z-score</th><th>Status</th></tr></thead>
      <tbody>{drift_rows}</tbody>
    </table>
  </div>
  <div id="raw" class="panel card"><pre>{payload_json}</pre></div>
</div>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>"""
