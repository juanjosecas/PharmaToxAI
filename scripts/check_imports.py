import importlib
import sys
from pathlib import Path

MODULES = [
    "pharmatoxai.data_io",
    "pharmatoxai.curation",
    "pharmatoxai.featurization",
    "pharmatoxai.feature_cleaning",
    "pharmatoxai.splitting",
    "pharmatoxai.training",
    "pharmatoxai.evaluation",
    "pharmatoxai.eda",
    "pharmatoxai.alerts",
]


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    sys.path.insert(0, str(src_path))

    failed = []
    for module in MODULES:
        try:
            importlib.import_module(module)
            print(f"OK: {module}")
        except Exception as exc:
            failed.append((module, exc))
            print(f"FAIL: {module} -> {exc}")

    if failed:
        print("\nImport failures:")
        for module, exc in failed:
            print(f"- {module}: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
