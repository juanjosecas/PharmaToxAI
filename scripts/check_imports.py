import importlib
import sys
from pathlib import Path


def discover_modules(package_dir: Path) -> list[str]:
    modules = ["pharmatoxai"]
    modules.extend(
        f"pharmatoxai.{path.stem}"
        for path in sorted(package_dir.glob("*.py"))
        if path.name != "__init__.py"
    )
    return modules


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    package_dir = src_path / "pharmatoxai"
    sys.path.insert(0, str(src_path))

    failed = []
    for module in discover_modules(package_dir):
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
