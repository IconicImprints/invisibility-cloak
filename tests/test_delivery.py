"""Verify the final entry point runs independently and the launcher parses."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DeliveryTests(unittest.TestCase):
    def test_standalone_self_test_outside_project(self):
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(ROOT / "invisibility_cloak.py"), "--self-test"],
                cwd=cwd, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS: red detection", result.stdout)

    @unittest.skipUnless(shutil.which("bash"), "macOS launcher needs bash")
    def test_launcher_has_valid_shell_syntax(self):
        result = subprocess.run(["bash", "-n", str(ROOT / "Start.command")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
