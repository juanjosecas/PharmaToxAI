"""The discovery utility can be tested without installing PharmaToxAI."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import venv

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_installations.py"
SPEC = importlib.util.spec_from_file_location("check_installations", SCRIPT)
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


class InstallationCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.pythons = []
        for name in ("empty", "broken", "working"):
            env = cls.root / name / ".venv"
            venv.EnvBuilder(with_pip=False).create(env)
            executable = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            cls.pythons.append(str(executable))
        for executable in cls.pythons[1:]:
            site = Path(subprocess.check_output(
                [executable, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                text=True).strip())
            package = site / "pharmatoxai"
            package.mkdir()
            (package / "__init__.py").write_text("__version__ = 'test'", encoding="utf-8")
            if executable == cls.pythons[2]:
                (package / "featurization.py").write_text(
                    'def calculate_2d_descriptors(smiles): return {"MolWt": 46.069}',
                    encoding="utf-8")
                for name in ("numpy", "pandas", "rdkit", "scipy", "sklearn", "torch"):
                    (site / (name + ".py")).write_text("__version__ = 'test'", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_discover_project_environments(self):
        found, _ = checker.discover([str(self.root)], [])
        for executable in self.pythons:
            self.assertIn(checker.normalized(executable), found)

    def test_separate_environments_and_status(self):
        if not (3, 11) <= sys.version_info[:2] < (3, 13):
            self.skipTest("Smoke test requires a supported Python")
        candidates = {executable: {"test"} for executable in self.pythons}
        results = checker.audit(candidates, 20, False)
        self.assertEqual([r["status"] for r in results],
                         ["NOT_INSTALLED", "BROKEN", "OK"])
        self.assertTrue(results[2]["checks"]["descriptor_smoke_test"]["ok"])
        self.assertEqual(len({r["prefix"] for r in results}), 3)

    def test_missing_interpreter(self):
        result = checker.audit({str(self.root / "missing-python"): {"explicit"}}, 5, False)
        self.assertEqual(result[0]["status"], "PROBE_ERROR")


if __name__ == "__main__":
    unittest.main()
