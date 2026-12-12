# Worked Examples — Multiverse of Madness

## Example 1: Plan A vs Plan B across 256 CRN Universes
Run:
```bash
multiverse --no-color demo
```
What happens:
- **Plan A (Monolith Sprint)** wins on expected utility under nominal assumptions (`integration_latency_cv = 0.20`).
- **Plan B (Decoupled Mesh)** minimizes p95 regret and wins as soon as `integration_latency_cv` crosses the Assumption Switchboard flip threshold (`~0.35–0.42`).
- **Reality Anchor** overlays 4 observed milestones (`T1`–`T4`) and flags `DRIFT DETECTED` when `T3` (46.8h) and `T4` (49.4h) fall outside Plan A's p90 prediction band.

## Example 2: JSON-LD Export
```bash
multiverse export --format jsonld --output multiverse_report.jsonld
```
Produces a canonical JSON-LD document with `@context`, `urn:sha256:...` `@id`, and `simulatedOnly: true`.
