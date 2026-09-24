# Contributing

Thanks for your interest in contributing to PharmaToxAI.

## Development Setup

To set up a development environment, clone the repository and install the required packages. You can create a virtual environment using `venv` or `conda` if desired. The recommended Python version is 3.11.

"environment.yml": file with the required packages for CPU

"environment-gpu.yml": file with the required packages for GPU (actually only has extra packages for CUDA support and PyTorch GPU version)

Conda:

```bash
git clone https://github.com/juanjosecas/PharmaToxAI.git
cd PharmaToxAI
conda create -n pharmatoxai -f environment.yml # for CPU only
# or
conda create -n pharmatoxai-gpu -f environment.yml -f environment-gpu.yml # for GPU support
conda activate pharmatoxai # conda activate pharmatoxai-gpu

pip install -r requirements.txt
```

To install the package in editable mode:

```bash
pip install -e .
```

## Style Notes

- Keep functions focused and composable.
- Avoid adding new module wrappers; extend the consolidated modules instead.
- Prefer explicit imports from module files in examples and docs.
- Use type hints for function signatures.
- Keep docstrings updated and informative, but avoid redundancy.

## Tests

If you add tests, keep them aligned with the new module paths.

## Commit Messages and Releases

PharmaToxAI uses Conventional Commits for automated semantic versioning.

- `fix: ...` creates a patch release, for example `0.3.0 -> 0.3.1`.
- `feat: ...` creates a minor release, for example `0.3.0 -> 0.4.0`.
- `feat!: ...`, `fix!: ...`, or a `BREAKING CHANGE:` footer creates a major release.
- `docs:`, `test:`, `chore:`, and similar maintenance commits do not normally trigger a version bump.

When pull requests are squash-merged, the pull request title should follow this
format because it becomes the commit message on `main`.

Release Please maintains a release pull request automatically. Merging that
release pull request creates the Git tag, GitHub Release, `CHANGELOG.md`, and
updates version metadata.

## Licensing of Contributions

Unless explicitly stated otherwise in writing, contributions intentionally submitted
for inclusion in PharmaToxAI are provided under the Apache License, Version 2.0,
consistent with Section 5 of the project license.

Copyright and attribution notices must not be removed from redistributed source.
Git history is retained as the primary record of individual code contributions.

For academic and scientific use of the project, citation metadata is provided in
`CITATION.cff`.
