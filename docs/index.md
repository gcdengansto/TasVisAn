# TasVisAn Documentation

Welcome to the documentation for `tasvisan`, a Python toolkit for data reduction,
visualization, and analysis of triple-axis spectrometer data.

This documentation is structured to support three common use cases:

- users who want to install and run the package
- researchers who want to understand the available instruments and workflows
- developers who want to inspect the package layout and API

## Overview

`tasvisan` is designed around a core data-analysis layer, instrument-specific
implementations, utility helpers, and a GUI data browser.

The first version of this documentation focuses on:

- installation and environment setup
- basic usage and entry points
- instrument overview
- project structure
- troubleshooting guidance
- API reference
- GUI notes
- development workflow

## Contents

```{toctree}
:maxdepth: 2
:caption: User Guide

installation
quickstart
instruments
project_structure
gui_notes
troubleshooting
development
api/index
```

## Package Summary

- Package name: `tasvisan`
- Source layout: `src/tasvisan`
- Build metadata: `pyproject.toml`
- Main public classes: `TasData`, `Taipan`, `Sika`, `BT7`, `BT4`

## Status

This documentation site is being built incrementally. The current pages provide
the initial structure needed for a Sphinx HTML build and will be expanded with
generated API pages and richer user guides in the next steps.
