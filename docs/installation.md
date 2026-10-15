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

## Install Documentation Tools

If you are building the documentation manually, install Sphinx and Markdown
support in the environment that will run the docs build:

```bash
pip install sphinx myst-parser furo
```

Optional tools for later improvements:

```bash
pip install sphinx-copybutton sphinx-autodoc-typehints
```

You can also keep the docs-related package list in:

- `docs/requirements-docs.txt`

and install it with:

```bash
pip install -r docs/requirements-docs.txt
```

## Dependency Notes

This project imports several scientific and GUI packages at import time. For a
successful Sphinx build, the build environment may need the same runtime
dependencies that the package normally uses.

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
