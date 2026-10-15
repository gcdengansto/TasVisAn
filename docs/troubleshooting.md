# Troubleshooting

## Documentation Build Issues

## `myst_parser` Not Found

If Sphinx reports that `myst_parser` cannot be imported, install the Markdown
support package in your documentation environment:

```bash
pip install myst-parser
```

## `furo` Not Found

If the configured theme is missing, install it:

```bash
pip install furo
```

## `automodule` Import Errors

The API stub pages use `automodule`, which means Sphinx will import the actual
Python modules while building the documentation.

If the build fails while importing `tasvisan`, install the package and its
runtime dependencies in the same environment:

```bash
pip install -e .
```

## Missing Scientific Dependencies

If import errors mention packages such as these, install them in the docs build
environment:

- `numpy`
- `pandas`
- `matplotlib`
- `scipy`
- `lmfit`
- `h5py`
- `plotly`
- `QtPy`
- `PySide6`
- `inspy-conv`

## GUI-Related Import Failures

Because the package exposes GUI-related imports, documentation builds may fail
if the Qt stack is missing.

If the Sphinx build fails on GUI imports:

1. install the missing GUI dependencies
2. rerun the build
3. only consider mocked imports later if the real environment becomes too heavy

## Linux OpenGL Or Runtime Warnings

The project README already contains Linux notes for cases where Qt or OpenGL
warnings appear while launching the GUI.

Those environment notes should be reused if the same issues appear during local
testing.

## Markdown Page Not Appearing

If a page does not show up in the built HTML:

1. check that it is included in a `toctree`
2. check that the file extension is `.md`
3. confirm that `myst_parser` is enabled in `docs/conf.py`

## Broken Relative Links

If a Markdown link does not resolve:

1. confirm the target file exists in `docs/`
2. use a relative path such as `quickstart.md`
3. rebuild the site after fixing the link

## First Build Recommendation

For the first full documentation build, prefer a simple path:

1. install docs tooling
2. install the package in editable mode
3. run the Sphinx HTML build

This is usually easier than trying to optimize imports too early.
