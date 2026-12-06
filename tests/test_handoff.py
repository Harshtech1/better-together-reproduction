"""Check handoff argument contracts, archive integrity and ZIP-only provenance."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HandoffTests(unittest.TestCase):
    def test_recipe_steps_are_valid_cli_commands(self):
        # Intercept parse_args so the real parser validates every option but no
        # download, training or report action executes.
        import argparse
        import reproduce
        original = argparse.ArgumentParser.parse_args

        class Parsed(Exception):
            pass

        def validate(parser, *args, **kwargs):
            original(parser, *args, **kwargs)
            raise Parsed

        for recipe in sorted((ROOT / "experiments").glob("*.json")):
            steps = json.loads(recipe.read_text())["steps"]
            self.assertTrue(steps)
            for step in steps:
                argv = [token.replace("{device}", "cpu").replace("{feature_batch_size}", "8") for token in step]
                with self.subTest(recipe=recipe.name, step=argv), patch.object(sys, "argv", ["reproduce.py", *argv]), \
                        patch.object(argparse.ArgumentParser, "parse_args", validate):
                    with self.assertRaises(Parsed):
                        reproduce.main()

    def test_archive_restoration_rejects_tampering_and_conflicts(self):
        tool = load_tool("restore_archives")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "resources/archived_trainers"
            source.mkdir(parents=True)
            data = b"VALUE = 42\n"
            name = hashlib.sha256(data).hexdigest() + ".py"
            path = source / name
            path.write_bytes(data)
            self.assertEqual(tool.restore(root), 1)
            self.assertEqual(tool.restore(root), 1)
            target = root / "results/reproduction/provenance/sources" / name
            self.assertEqual(target.read_bytes(), data)
            target.write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                tool.restore(root)
            target.write_bytes(data)
            path.write_text("tampered\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                tool.restore(root)

    def test_provenance_runs_without_git_metadata(self):
        from reproduction import provenance
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "results/reproduction"
            with patch.object(provenance, "ROOT", root), patch.object(provenance, "OUT", destination), \
                    patch.object(provenance, "VISION", root / "vision_language"), \
                    patch.object(provenance, "MULTI", root / "MultiBench"), \
                    patch.object(provenance.subprocess, "check_output", return_value="test-package==1\n") as command:
                provenance.record()
            info = json.loads((destination / "provenance/environment.json").read_text())
            self.assertIsNone(info["sha"])
            self.assertEqual(command.call_count, 1)
            self.assertIn("pip", command.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
