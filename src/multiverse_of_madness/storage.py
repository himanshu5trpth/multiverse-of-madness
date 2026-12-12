"""SQLite WAL event log and canonical JSON-LD export."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .engine import _canonical_digest


JSONLD_CONTEXT = {
    "@vocab": "https://schema.org/",
    "mv": "https://multiverse-of-madness.dev/vocab#",
    "worldId": "mv:worldId",
    "branchId": "mv:branchId",
    "simulatedOnly": "mv:simulatedOnly",
    "nUniverses": "mv:nUniverses",
    "minimaxRegretWinner": "mv:minimaxRegretWinner",
    "p95RegretWinner": "mv:p95RegretWinner",
    "expectedUtilityWinner": "mv:expectedUtilityWinner",
    "flipThreshold": "mv:flipThreshold",
    "driftAlert": "mv:driftAlert",
}


def to_jsonld(artifact_type: str, data: dict[str, Any]) -> dict[str, Any]:
    """Wrap a simulation, comparison, sensitivity, or drift payload in canonical JSON-LD."""
    digest = _canonical_digest(data)
    return {
        "@context": JSONLD_CONTEXT,
        "@type": f"mv:{artifact_type}",
        "@id": f"urn:sha256:{digest}",
        "dateCreated": datetime.now(timezone.utc).isoformat(),
        "simulatedOnly": bool(data.get("simulated_only", True)),
        "payload": data,
    }


def dumps_canonical_jsonld(artifact_type: str, data: dict[str, Any]) -> str:
    return json.dumps(to_jsonld(artifact_type, data), indent=2, sort_keys=True)


class MultiverseStore:
    """SQLite WAL store for world snapshots, branches, simulation runs, and audit events."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS artifacts (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                created_at TEXT NOT NULL,
                digest TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                event_type TEXT NOT NULL,
                digest TEXT NOT NULL,
                detail_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def save_artifact(self, artifact_id: str, kind: str, payload: dict[str, Any]) -> str:
        now = datetime.now(timezone.utc).isoformat()
        digest = _canonical_digest(payload)
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO artifacts (id, kind, created_at, digest, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (artifact_id, kind, now, digest, raw),
        )
        self._conn.execute(
            """
            INSERT INTO audit_log (created_at, event_type, digest, detail_json)
            VALUES (?, ?, ?, ?)
            """,
            (now, f"save:{kind}", digest, json.dumps({"artifact_id": artifact_id})),
        )
        self._conn.commit()
        return digest

    def load_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT payload_json FROM artifacts WHERE id = ?",
            (artifact_id,),
        ).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def list_artifacts(self, kind: str | None = None) -> list[dict[str, Any]]:
        if kind:
            rows = self._conn.execute(
                "SELECT id, kind, created_at, digest FROM artifacts WHERE kind = ? ORDER BY created_at DESC",
                (kind,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT id, kind, created_at, digest FROM artifacts ORDER BY created_at DESC"
            ).fetchall()
        return [
            {"id": r[0], "kind": r[1], "created_at": r[2], "digest": r[3]}
            for r in rows
        ]

    def list_audit_events(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT seq, created_at, event_type, digest, detail_json FROM audit_log ORDER BY seq DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "seq": r[0],
                "created_at": r[1],
                "event_type": r[2],
                "digest": r[3],
                "detail": json.loads(r[4]),
            }
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()
