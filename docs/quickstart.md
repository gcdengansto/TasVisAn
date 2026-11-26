# Quickstart

## Import The Package

The package import name is `tasvisan`.

```python
import tasvisan
```

## Main Public Classes

The main public classes exposed at package level are:

- `TasData`
- `Taipan`
- `Sika`
- `BT7`
- `BT4`

These classes provide the core entry points for instrument-specific data loading
and analysis workflows.

## Load A Taipan Scan

```python
from tasvisan import Taipan

taipan = Taipan(expnum=12345, title="Example", sample="Sample", user="User")
df = taipan.taipan_data_to_pd(path=r"D:\data", scanno=1)
print(df.head())
```

The exact constructor metadata and file locations depend on the instrument and
experiment. See the Taipan and Sika API pages for instrument-specific methods.

## GUI Entry Point

After installation, launch the Qt data browser with the console command:

```bash
tasvisan
```

It can also be started as a Python module:

```bash
python -m tasvisan
```

The GUI package requires the Qt dependencies declared in `pyproject.toml`
(`QtPy` and `PySide6`) and a working Qt/OpenGL environment.

## Notes For Documentation Expansion

When the API pages are generated, this page should link to:

- the `TasData` base class documentation
- each instrument class
- selected utility functions for data conversion and plotting
