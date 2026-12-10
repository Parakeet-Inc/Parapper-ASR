from __future__ import annotations

import argparse
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


SCRIPT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPT_DIR))

from parapper_diagnostics.corpora.summarize_jsut_auxiliary_metrics import (  # noqa: E402
    DEFAULT_PARAYOMI_SOURCE_IDENTITY,
    parayomi_identity,
    public_source_identity,
)


class SummarizeJsutAuxiliaryMetricsTests(unittest.TestCase):
    def test_parayomi_identity_uses_anonymous_source_by_default(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            model_dir = temporary_path / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            with patch.object(
                subprocess,
                "check_output",
                side_effect=["f2d8f59\n", ""],
            ):
                identity = parayomi_identity(
                    temporary_path, model_dir, DEFAULT_PARAYOMI_SOURCE_IDENTITY
                )

        serialized = json.dumps(identity)
        self.assertEqual(identity["source_identity"], "local-checkout")
        self.assertEqual(identity["commit"], "f2d8f59")
        self.assertNotIn("repository", identity)
        self.assertNotIn("model_dir", identity)
        self.assertNotIn("github.com", serialized)

    def test_public_source_identity_rejects_urls_and_paths(self) -> None:
        self.assertEqual(public_source_identity("diagnostic-checkout"), "diagnostic-checkout")
        for unsafe_identity in (
            "https://example.invalid/private-repository",
            "C:\\private\\checkout",
            "relative/private-checkout",
        ):
            with self.subTest(unsafe_identity=unsafe_identity):
                with self.assertRaisesRegex(
                    argparse.ArgumentTypeError,
                    "source identity must be a non-URL, non-path public label",
                ):
                    public_source_identity(unsafe_identity)


if __name__ == "__main__":
    unittest.main()
