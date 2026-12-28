#!/usr/bin/env python3
"""Discover local Python environments and smoke-test PharmaToxAI in each."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


# The probe runs inside each candidate Python, not in the launcher's environment.
PROBE = r"""
import importlib
import importlib.util
import importlib.metadata as metadata
import json
import math
import shutil
import sys

def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None

result = {
    "executable": sys.executable, "prefix": sys.prefix,
    "python": sys.version.split()[0], "version": version("pharmatoxai"),
    "package_path": None, "status": "NOT_INSTALLED", "checks": {},
    "optional": {}, "errors": [],
}

def check(name, action):
    try:
        result["checks"][name] = {"ok": True, "detail": action()}
    except Exception as exc:
        result["checks"][name] = {"ok": False, "detail": repr(exc)}
        result["errors"].append(name + ": " + repr(exc))

def imported(name):
    module = importlib.import_module(name)
    return str(getattr(module, "__version__", None) or version(name) or "imported")

def package():
    module = importlib.import_module("pharmatoxai")
    result["package_path"] = getattr(module, "__file__", None)
    return result["version"] or getattr(module, "__version__", "unknown")

def supported_python():
    if not (3, 11) <= sys.version_info[:2] < (3, 13):
        raise RuntimeError("This checkout requires Python >=3.11,<3.13")
    return result["python"]

def descriptors():
    from pharmatoxai.featurization import calculate_2d_descriptors
    values = calculate_2d_descriptors("CCO")
    mass = float(values["MolWt"])
    if not math.isclose(mass, 46.07, abs_tol=0.05):
        raise ValueError("Unexpected ethanol molecular weight: " + str(mass))
    return "CCO: MolWt = %.3f g/mol" % mass

try:
    spec = importlib.util.find_spec("pharmatoxai")
    if spec is not None:
        result["package_path"] = spec.origin
    if spec is not None or result["version"] is not None:
        result["status"] = "OK"
        check("python_supported", supported_python)
        check("pharmatoxai", package)
        for name in ("numpy", "pandas", "rdkit", "scipy", "sklearn", "torch"):
            check(name, lambda name=name: imported(name))
        check("descriptor_smoke_test", descriptors)
        for name in ("ipykernel", "jupyterlab", "notebook", "torch_geometric",
                     "deepchem", "molfeat", "transformers", "mordred", "padelpy",
                     "xgboost", "lightgbm", "catboost", "shap", "umap", "qmdesc",
                     "chembl_webresource_client", "pyarrow", "tables", "openpyxl", "streamlit"):
            try:
                result["optional"][name] = {"discoverable": importlib.util.find_spec(name) is not None}
            except Exception:
                result["optional"][name] = {"discoverable": False}
        for name in ("java", "xtb"):
            result["optional"][name] = {"path": shutil.which(name)}
        if result["checks"]["torch"]["ok"]:
            try:
                import torch
                result["optional"]["cuda"] = {"available": torch.cuda.is_available(),
                                               "torch_build_cuda": torch.version.cuda}
            except Exception as exc:
                result["optional"]["cuda"] = {"error": repr(exc)}
        if result["errors"]:
            result["status"] = "BROKEN"
except Exception as exc:
    result["status"] = "PROBE_ERROR"
    result["errors"].append(repr(exc))

print("PHARMATOXAI_CHECK:" + json.dumps(result, default=str))
"""


def normalized(path):
    # Resolving symlinks here would collapse distinct virtual environments.
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))


def children(path):
    try:
        return sorted(Path(path).iterdir())
    except OSError:
        return []


def run(command, timeout, cwd=None, env=None):
    return subprocess.run(command, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout,
                          cwd=cwd, env=env, check=False)


def discover(roots, explicit):
    candidates = {}
    warnings = []
    home = Path.home()

    def add(path, source, required=False):
        if not path:
            return
        path = normalized(path)
        if required or Path(path).is_file():
            candidates.setdefault(path, set()).add(source)

    def prefix(path, source):
        if path:
            path = Path(path)
            for relative in ("bin/python", "Scripts/python.exe", "python.exe"):
                candidate = path / relative
                if candidate.is_file():
                    add(candidate, source)
                    break

    def scan_projects(root):
        root = Path(root).expanduser()
        prefix(root, "project:" + str(root))
        for name in (".venv", "venv", "env"):
            prefix(root / name, "project:" + str(root))
        for child in children(root):
            if child.is_dir() and not child.name.startswith("."):
                prefix(child, "root:" + str(root))
                for name in (".venv", "venv"):
                    prefix(child / name, "project:" + str(child))

    add(sys.executable, "current Python")
    for name in ("python", "python3", "python3.11", "python3.12"):
        add(shutil.which(name), "PATH:" + name)
    for path in explicit:
        add(path, "explicit", required=True)
    for name in ("CONDA_PREFIX", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        prefix(os.environ.get(name), name)

    managers = {name: shutil.which(name) for name in ("conda", "mamba", "micromamba")}
    managers["conda"] = managers["conda"] or os.environ.get("CONDA_EXE")
    managers["micromamba"] = managers["micromamba"] or os.environ.get("MAMBA_EXE")
    for name, command in managers.items():
        if not command:
            continue
        try:
            proc = run([command, "env", "list", "--json"], 20)
            if proc.returncode:
                raise ValueError(proc.stderr.strip()[-500:] or "exit " + str(proc.returncode))
            for item in json.loads(proc.stdout).get("envs", []):
                prefix(item, name)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            warnings.append(name + " discovery: " + str(exc))

    bases = [home / name for name in ("miniforge3", "mambaforge", "miniconda3",
                                      "anaconda3", ".conda", ".local/share/mamba", "micromamba")]
    if os.environ.get("MAMBA_ROOT_PREFIX"):
        bases.append(Path(os.environ["MAMBA_ROOT_PREFIX"]))
    for base in bases:
        prefix(base, "conda/mamba base")
        for child in children(base / "envs"):
            prefix(child, "conda/mamba env")
    for root in os.environ.get("CONDA_ENVS_PATH", "").split(os.pathsep):
        if root:
            for child in children(root):
                prefix(child, "CONDA_ENVS_PATH")

    try:
        for item in (home / ".conda/environments.txt").read_text(encoding="utf-8").splitlines():
            if item.strip():
                prefix(item.strip(), "conda registry")
    except OSError:
        pass

    for root in sorted({Path.cwd(), Path(__file__).resolve().parents[1],
                        home / "Documents", home / "Projects", *map(Path, roots)}):
        scan_projects(root)
    for root in (home / ".virtualenvs", home / ".local/share/virtualenvs"):
        for child in children(root):
            prefix(child, "virtualenv")

    # uv-managed Python installations are distinct from project .venv directories.
    uv = shutil.which("uv")
    if uv:
        for args, label in ((["python", "dir"], "uv Python"), (["tool", "dir"], "uv tool")):
            try:
                proc = run([uv, *args], 15)
                if proc.returncode == 0 and proc.stdout.strip():
                    for child in children(proc.stdout.strip()):
                        prefix(child, label)
            except (OSError, subprocess.TimeoutExpired) as exc:
                warnings.append(label + " discovery: " + str(exc))

    if os.name == "nt":
        launcher = shutil.which("py")
        if launcher:
            try:
                for line in run([launcher, "-0p"], 15).stdout.splitlines():
                    parts = line.strip().split(maxsplit=1)
                    if len(parts) == 2:
                        add(parts[1].lstrip("* ").strip(), "Windows py")
            except (OSError, subprocess.TimeoutExpired) as exc:
                warnings.append("Windows py discovery: " + str(exc))

    # Read kernel specifications without executing their commands or wrappers.
    jupyter_roots = [home / ".local/share/jupyter/kernels",
                     home / "Library/Jupyter/kernels",
                     Path(sys.prefix) / "share/jupyter/kernels",
                     Path("/usr/local/share/jupyter/kernels"), Path("/usr/share/jupyter/kernels")]
    for name in ("APPDATA", "PROGRAMDATA"):
        if os.environ.get(name):
            jupyter_roots.append(Path(os.environ[name]) / "jupyter/kernels")
    for item in os.environ.get("JUPYTER_PATH", "").split(os.pathsep):
        if item:
            jupyter_roots.append(Path(item) / "kernels")
    jupyter = shutil.which("jupyter")
    if jupyter:
        try:
            proc = run([jupyter, "kernelspec", "list", "--json"], 20)
            if proc.returncode == 0:
                for name, item in json.loads(proc.stdout).get("kernelspecs", {}).items():
                    if item.get("resource_dir"):
                        jupyter_roots.append(Path(item["resource_dir"]).parent)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            warnings.append("Jupyter discovery: " + str(exc))
    for root in sorted(set(jupyter_roots)):
        for directory in children(root):
            try:
                spec = json.loads((directory / "kernel.json").read_text(encoding="utf-8"))
                argv = spec.get("argv", [])
                if not argv:
                    continue
                executable = Path(argv[0])
                if executable.name.lower().startswith("python"):
                    if executable.is_absolute():
                        add(executable, "Jupyter:" + directory.name, required=True)
                    else:
                        warnings.append("Jupyter:" + directory.name +
                                        " uses a relative Python; use --python to check its actual interpreter")
            except (OSError, ValueError, TypeError):
                continue
    return candidates, warnings


def probe(executable, sources, timeout, pip_check, cwd):
    env = os.environ.copy()
    # Do not inherit another environment's Python import overrides.
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV"):
        env.pop(name, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    location = Path(executable).parent
    prefix = location.parent if location.name.lower() in ("bin", "scripts") else location
    paths = [location, prefix / "Library/bin", prefix / "Scripts", prefix / "bin"]
    env["PATH"] = os.pathsep.join([str(p) for p in paths if p.is_dir()] + [env.get("PATH", "")])
    result = {"candidate": executable, "sources": sorted(sources), "status": "PROBE_ERROR",
              "errors": []}
    try:
        proc = run([executable, "-c", PROBE], timeout, cwd, env)
        lines = [line for line in proc.stdout.splitlines() if line.startswith("PHARMATOXAI_CHECK:")]
        if proc.returncode or not lines:
            raise RuntimeError("exit %s: %s" % (proc.returncode, (proc.stderr or proc.stdout)[-1000:]))
        result.update(json.loads(lines[-1].split(":", 1)[1]))
        if pip_check and result["status"] in ("OK", "BROKEN"):
            proc = run([executable, "-m", "pip", "check"], timeout, cwd, env)
            result["pip_check"] = {"ok": proc.returncode == 0,
                                   "detail": (proc.stdout + proc.stderr).strip()}
            if proc.returncode:
                result["status"] = "BROKEN"
                result["errors"].append("pip check failed (may include unrelated packages)")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        result["status"] = "PROBE_ERROR"
        result["errors"].append(str(exc))
    return result


def audit(candidates, timeout, pip_check):
    results = []
    by_environment = {}
    with tempfile.TemporaryDirectory() as cwd:
        for executable, sources in candidates.items():
            result = probe(executable, sources, timeout, pip_check, cwd)
            # Collapse aliases only after the actual interpreter identifies its prefix.
            if "prefix" in result:
                key = (normalized(result["prefix"]), result["python"],
                       normalized(result["package_path"]) if result["package_path"] else None)
                if key in by_environment:
                    previous = by_environment[key]
                    previous["sources"] = sorted(set(previous["sources"]) | set(result["sources"]))
                    previous["aliases"].append(executable)
                    if previous["status"] != result["status"]:
                        previous["status"] = "BROKEN"
                        previous["errors"].append("Interpreter aliases returned different results: " + executable)
                        previous["errors"].extend(result["errors"])
                    continue
                by_environment[key] = result
            result["aliases"] = [executable]
            results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", default=[],
                        help="Additional project/environment directory (repeatable; one level deep)")
    parser.add_argument("--python", action="append", default=[],
                        help="Explicit trusted Python executable path (repeatable)")
    parser.add_argument("--timeout", type=int, default=120, help="Seconds per probe (default: 120)")
    parser.add_argument("--pip-check", action="store_true", help="Also run pip check in installed environments")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable JSON report")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    candidates, warnings = discover(args.root, args.python)
    results = audit(candidates, args.timeout, args.pip_check)
    counts = {status: sum(r["status"] == status for r in results)
              for status in ("OK", "BROKEN", "NOT_INSTALLED", "PROBE_ERROR")}
    if args.json:
        print(json.dumps({"summary": counts, "environments": results, "warnings": warnings}, indent=2))
    else:
        for result in results:
            print("\n[%s] %s" % (result["status"], result["candidate"]))
            print("  Sources: " + ", ".join(result["sources"]))
            if "python" in result:
                print("  Python: %s | PharmaToxAI: %s" % (result["python"], result["version"] or "-"))
            if result.get("package_path"):
                print("  Package: " + result["package_path"])
            for name, item in result.get("checks", {}).items():
                print("  %s %s: %s" % ("OK" if item["ok"] else "FAIL", name, item["detail"]))
            if result.get("optional"):
                print("  Auxiliary capabilities: " + json.dumps(result["optional"]))
            if "pip_check" in result:
                print("  pip check: " + result["pip_check"]["detail"])
            for error in result["errors"]:
                print("  ERROR: " + error)
        for warning in warnings:
            print("WARNING: " + warning)
        print("\nSummary: " + ", ".join("%s=%d" % item for item in counts.items()))
    if counts["BROKEN"] or counts["PROBE_ERROR"]:
        return 1
    return 0 if counts["OK"] else 2


if __name__ == "__main__":
    sys.exit(main())
