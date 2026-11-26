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
- package version `0.2.1`

## Contents

- [Installation](installation.md)
- [Quickstart](quickstart.md)
- [Instruments](instruments.md)
- [Project Structure](project_structure.md)
- [GUI Notes](gui_notes.md)
- [Troubleshooting](troubleshooting.md)
- [Development](development.md)
- [API Reference](api/index.md)

## Package Summary

- Package name: `tasvisan`
- Source layout: `src/tasvisan`
- Build metadata: `pyproject.toml`
- Main public classes: `TasData`, `Taipan`, `Sika`, `BT7`, `BT4`

## Status

The documentation site is built with MkDocs. API pages are generated from the
package source using mkdocstrings.
