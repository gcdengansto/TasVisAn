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

## GUI Entry Point

The repository README shows the GUI being launched from Python like this:

```python
import tasvisan
tasvisan.gui.TASDataBrowser.main()
```

This workflow depends on a working Qt environment and the GUI dependencies being
installed correctly.

## Suggested First Examples To Add Later

This page is currently a placeholder for fuller examples. Good next additions
would be:

- loading a scan into a pandas DataFrame
- combining scans
- normalizing detector counts
- exporting processed data
- starting the GUI browser

## Notes For Documentation Expansion

When the API pages are generated, this page should link to:

- the `TasData` base class documentation
- each instrument class
- selected utility functions for data conversion and plotting
