"""Contract conformance smoke tests for the Python binding."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import kestrelx as kestrel


class ContractTests(unittest.TestCase):
    def test_version_and_capabilities(self) -> None:
        self.assertEqual(kestrel.contract_version(), 2)
        capabilities = kestrel.capabilities()
        self.assertIn("streaming", capabilities)
        self.assertIn("reasoning", capabilities)
        self.assertIn("mcp_http", capabilities)
        self.assertIn("openai_responses", capabilities)
        self.assertIn("anthropic", capabilities)
        self.assertIn("gemini", capabilities)

    def test_shared_fixture(self) -> None:
        fixture = (
            Path(__file__).resolve().parents[2]
            / "kestrel-contract"
            / "fixtures"
            / "full.json"
        )
        kestrel.validate_config(json.loads(fixture.read_text()), True)

    def test_provider_fixture(self) -> None:
        fixture = (
            Path(__file__).resolve().parents[2]
            / "kestrel-contract"
            / "fixtures"
            / "provider.json"
        )
        kestrel.validate_config(json.loads(fixture.read_text()), False)


if __name__ == "__main__":
    unittest.main()
