# Installation

## Requirements

`tasvisan` requires:

- Python 3.8 or newer
- a scientific Python environment with the package dependencies available
- GUI-related packages if you want to use the data browser

## Install From The Project Source

For local development or documentation testing, install the project in editable
mode from the repository root:

```bash
pip install -e .
```

Editable installation provides the `tasvisan` console command and the
`python -m tasvisan` module entry point.

## Launch The GUI

After installation:

```bash
tasvisan
```

or:

```bash
python -m tasvisan
```

## Install Documentation Tools

Install the package and MkDocs tooling from the repository root:

```bash
pip install -r docs/requirements-docs.txt
```

Build the site and preview it locally:

```bash
mkdocs build
mkdocs serve
```

## Dependency Notes

This project imports several scientific and GUI packages at import time. For
API documentation generation, the build environment also needs the package's
runtime dependencies.

Examples of dependencies declared by the project include:

- `numpy`
- `pandas`
- `matplotlib`
- `scipy`
- `lmfit`
- `h5py`
- `plotly`
- `QtPy`
- `PySide6`

## Recommended Build Environment

Use a dedicated Python environment for documentation builds so that the docs
tooling and the package dependencies are isolated from unrelated work.

## Next Step

After installation is complete, continue to [Quickstart](quickstart.md) for the
basic usage entry points, then review [Instruments](instruments.md) and
[Troubleshooting](troubleshooting.md) if needed.
