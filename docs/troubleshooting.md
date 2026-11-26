# Troubleshooting

## Documentation Build Issues

### `mkdocs` Command Not Found

Install the documentation dependencies from the repository root:

```bash
pip install -r docs/requirements-docs.txt
```

### `mkdocs.yml` Not Found

Run MkDocs from the repository root, where `mkdocs.yml` is located:

```bash
mkdocs build
```

If running from another directory, pass the configuration file explicitly:

```bash
mkdocs build --config-file path/to/TasVisAn/mkdocs.yml
```

### mkdocstrings Import Errors

The API pages use mkdocstrings to import package modules and generate their
reference documentation. Install the project and its dependencies in the same
environment:

```bash
pip install -r docs/requirements-docs.txt
```

If import errors persist, check that the missing package is installed in the
Python environment used to run MkDocs. Runtime dependencies include NumPy,
pandas, Matplotlib, SciPy, lmfit, h5py, Plotly, QtPy, PySide6, and inspy-conv.

## GUI-Related Import Failures

Because API docs import package modules, documentation builds may fail if
runtime or Qt dependencies are missing. Reinstall the documentation
dependencies, which include the project in editable mode:

```bash
pip install -r docs/requirements-docs.txt
```

## Linux OpenGL Or Runtime Warnings

The README includes Linux notes for Qt or OpenGL warnings while launching the
GUI. Those environment notes may help when the same warnings appear during
local testing.

## Markdown Page Not Appearing

If a page does not appear in the built site:

1. check that it is included in `mkdocs.yml` under `nav`
2. check that the page path is relative to the `docs/` directory
3. verify that the Markdown file exists at that path

## Broken Relative Links

If a Markdown link does not resolve:

1. confirm the target file exists in `docs/`
2. use a relative path such as `quickstart.md`
3. rebuild the site with `mkdocs build`

## First Build Recommendation

For a clean documentation build:

1. install docs tooling with `pip install -r docs/requirements-docs.txt`
2. run `mkdocs build` from the repository root
