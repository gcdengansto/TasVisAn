# GUI Notes

## Overview

`tasvisan` includes a Qt-based GUI data browser under the `gui` package.

The GUI is useful for:

- browsing loaded data tables
- visualizing scans
- exploring contour-style views

## Entry Point

After installation, launch the GUI from a terminal:

```bash
tasvisan
```

The equivalent module entry point is:

```bash
python -m tasvisan
```

Both entry points call `tasvisan.gui.TASDataBrowser.main()`. The package
`pyproject.toml` also declares `tasvisan = "tasvisan.gui.TASDataBrowser:main"`.

## Environment Requirements

The GUI requires Qt-related packages to be installed and available in the Python
environment used to launch it.

Examples:

- `QtPy`
- `PySide6`

## Linux Notes

The project README includes notes for Linux systems where Qt or OpenGL-related
runtime warnings appear. Those environment notes should eventually be moved into
a dedicated troubleshooting page or expanded here.

See also:

- [Troubleshooting](troubleshooting.md)

## Documentation Plan For The GUI

The first documentation version keeps GUI coverage lightweight. Later revisions
can add:

- screenshots
- a description of the main window layout
- common workflows
- troubleshooting for missing Qt backends

## Build Consideration

Because API documentation imports package modules, MkDocs builds need the
package dependencies installed; `docs/requirements-docs.txt` installs them
alongside the MkDocs tooling.
