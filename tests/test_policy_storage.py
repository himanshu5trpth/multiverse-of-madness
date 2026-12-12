"""Unit tests for policy gates and SQLite WAL / JSON-LD storage."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from multiverse_of_madness.policy import (
    ActionIntent,
    PolicyMode,
    PolicyViolationError,
    authorize_write,
    contain_path,
)
from multiverse_of_madness.storage import MultiverseStore, to_jsonld


class TestPolicyAndStorage(unittest.TestCase):
    def test_read_only_blocks_write(self) -> None:
        intent = ActionIntent.create("write", "out.json", "hello", approved=True)
        with self.assertRaises(PolicyViolationError):
            authorize_write(PolicyMode.READ_ONLY, intent, "hello")

    def test_digest_mismatch_blocks_write(self) -> None:
        intent = ActionIntent.create("write", "out.json", "hello", approved=True)
        with self.assertRaises(PolicyViolationError):
            authorize_write(PolicyMode.ALLOW_WRITE, intent, "tampered")

    def test_path_containment_blocks_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PolicyViolationError):
                contain_path(tmp, "../escape.txt")
            ok = contain_path(tmp, "sub/report.json")
            self.assertTrue(str(ok).startswith(str(Path(tmp).resolve())))

    def test_sqlite_wal_store_and_jsonld(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mv.sqlite"
            store = MultiverseStore(db)
            digest = store.save_artifact("b1", "branch", {"branch_name": "Plan A", "simulated_only": True})
            self.assertEqual(len(digest), 64)
            loaded = store.load_artifact("b1")
            self.assertEqual(loaded["branch_name"], "Plan A")
            events = store.list_audit_events()
            self.assertEqual(len(events), 1)
            store.close()

        ld = to_jsonld("ComparisonReport", {"simulated_only": True, "n_universes": 256})
        self.assertEqual(ld["@type"], "mv:ComparisonReport")
        self.assertTrue(ld["simulatedOnly"])
        self.assertIn("@context", ld)
        json.dumps(ld)


if __name__ == "__main__":
    unittest.main()
