# Project Structure

## Repository Layout

The repository currently follows a `src`-layout Python package structure:

```text
tasvisan/
|-- docs/
|-- src/
|   `-- tasvisan/
|       |-- gui/
|       |-- tas/
|       |-- utils/
|       |-- __init__.py
|       |-- __main__.py
|       `-- base.py
|-- LICENSE
|-- README.md
|-- pyproject.toml
`-- tasvisan_docs_plan.md
```

## Main Package Areas

## `src/tasvisan`

Top-level package entry point and exported public classes.

## `src/tasvisan/base.py`

Core `TasData` class for general TAS data analysis workflows.

## `src/tasvisan/tas`

Instrument-specific implementations, including:

- `taipan.py`
- `sika.py`
- `bt7.py`
- `bt4.py`
- `validator.py`

## `src/tasvisan/utils`

Helper functions and lower-level utilities used by the analysis layer.

## `src/tasvisan/gui`

Qt-based graphical data browser and related UI resources.

The package exposes this GUI through both the `tasvisan` console script and
the `python -m tasvisan` module entry point.

## Documentation Scope

The documentation structure is intended to reflect this package layout:

- narrative pages for installation and usage
- API pages for core modules and classes
- a dedicated GUI notes page for environment-specific guidance

## Recommended Documentation Priorities

The first API documentation pass should focus on:

1. `tasvisan`
2. `tasvisan.base`
3. `tasvisan.tas.taipan`
4. `tasvisan.tas.sika`
5. `tasvisan.tas.bt7`
6. `tasvisan.tas.bt4`
7. `tasvisan.utils.ubmatrx`

Large helper modules can be added in a later pass after the initial HTML build
is stable.
