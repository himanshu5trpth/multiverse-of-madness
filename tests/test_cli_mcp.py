"""Unit tests for CLI flags, subcommands, HTML dossier, and MCP JSON-RPC 2.0 server."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from multiverse_of_madness.cli import main
from multiverse_of_madness.mcp_server import handle_jsonrpc_request


class TestCliAndMcp(unittest.TestCase):
    def _run_cli(self, args: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(args)
        return rc, buf.getvalue()

    def test_doctor_and_dry_run_demo(self) -> None:
        rc, out = self._run_cli(["--no-color", "doctor"])
        self.assertEqual(rc, 0)
        self.assertIn("healthy", out)

        rc2, out2 = self._run_cli(["--dry-run", "--no-color", "demo", "--universes", "32"])
        self.assertEqual(rc2, 0)
        self.assertIn("Regret Meter", out2)

    def test_html_dossier_and_jsonld_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            html_path = Path(tmp) / "dossier.html"
            rc, _ = self._run_cli(["demo", "--universes", "32", "--format", "html", "--output", str(html_path)])
            self.assertEqual(rc, 0)
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("Portal Branch", html_text)
            self.assertIn("simulated_only = True", html_text)

        rc_ld, out_ld = self._run_cli(["export", "--format", "jsonld"])
        self.assertEqual(rc_ld, 0)
        parsed = json.loads(out_ld)
        self.assertEqual(parsed["@type"], "mv:MultiverseReport")

    def test_subcommands_verify_compare_sensitivity_replay(self) -> None:
        for cmd in (["verify"], ["compare", "--universes", "32"], ["sensitivity", "--universes", "16"], ["replay", "--universes", "32"]):
            rc, out = self._run_cli(["--no-color", "--format", "json", *cmd])
            self.assertEqual(rc, 0)
            data = json.loads(out)
            self.assertTrue(data["simulated_only"])

    def test_mcp_jsonrpc_initialize_list_call(self) -> None:
        init_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "multiverse-of-madness")

        list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertIn("multiverse_demo", tool_names)
        self.assertIn("multiverse_sensitivity", tool_names)

        call_resp = handle_jsonrpc_request(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "multiverse_doctor", "arguments": {}}}
        )
        self.assertFalse(call_resp["result"]["isError"])
        payload = json.loads(call_resp["result"]["content"][0]["text"])
        self.assertEqual(payload["status"], "ok")


if __name__ == "__main__":
    unittest.main()
