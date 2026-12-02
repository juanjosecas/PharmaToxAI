"""Setup script for PharmaToxAI."""

from setuptools import setup, find_packages


def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()


def read_requirements():
    requirements = []
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            requirements.append(line)
    return requirements


EXTRAS_REQUIRE = {
    "sql": ["SQLAlchemy>=2.0"],
    "molfeat": ["molfeat>=0.10.0", "datamol>=0.12.0"],
    "pint": ["pint>=0.23", "periodictable>=1.7"],
    "reports": ["python-docx>=1.1"],
    "onnx": ["skl2onnx>=1.17", "onnx>=1.16"],
    "notebooks": [
        "jupyter>=1.0",
        "ipykernel>=6.25",
        "ipython>=8.0",
        "ipywidgets>=8.0",
        "scienceplots>=0.1.2",
    ],
    "test": ["pytest>=8.0"],
    "pyg": ["torch-geometric>=2.5"],
    "deepchem": ["deepchem==2.8.0"],
}
EXTRAS_REQUIRE["all"] = sorted(
    {dependency for dependencies in EXTRAS_REQUIRE.values() for dependency in dependencies}
)


setup(
    name="pharmatoxai",
    version="0.4.0a1",
    author="Juan José Casal",
    description="A modular QSAR, QSPR, ADMET, and toxicity modeling toolkit",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/juanjosecas/PharmaToxAI",
    license="Apache-2.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.11",
    install_requires=read_requirements(),
    extras_require=EXTRAS_REQUIRE,
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    keywords=(
        "qsar qspr admet toxicity cheminformatics machine-learning "
        "drug-discovery molecular-descriptors applicability-domain"
    ),
)
