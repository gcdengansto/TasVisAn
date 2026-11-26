# Instruments

## Overview

`tasvisan` currently exposes several instrument-oriented classes for different
triple-axis spectrometer workflows.

These classes build on the shared `TasData` base class and adapt parsing or
analysis logic to each instrument family.

## Main Instrument Classes

## `Taipan`

- Intended for the Taipan thermal-neutron triple-axis spectrometer
- Implemented in `tasvisan.tas.taipan`
- Includes Taipan-specific data parsing and experiment handling
- Supports ASCII and HDF-to-pandas workflows
- Provides reduction, plotting, contour, export, polarisation, and scan-simulation tools

## `Sika`

- Intended for the Sika cold-neutron triple-axis spectrometer
- Implemented in `tasvisan.tas.sika`
- Includes Sika-specific parsing and workflow support
- Supports multichannel reduction and 3D plotting
- Provides batch reduction, contour mapping, export, and scan-simulation tools

## `BT7`

- Intended for the BT7 instrument
- Implemented in `tasvisan.tas.bt7`
- Provides BT7-specific data parsing behavior

## `BT4`

- Intended for the BT4 instrument
- Implemented in `tasvisan.tas.bt4`
- Supports NICE-style BT4 data parsing workflows

## Shared Base Layer

All instrument classes inherit from the core `TasData` class in
`tasvisan.base`.

That shared layer provides the foundation for:

- normalization
- scan combination
- data export
- plotting support
- higher-level analysis workflows

## Validation Support

The package also contains instrument-related validation helpers under
`tasvisan.tas.validator`.

These validator classes are useful implementation details and may later be added
to the public API reference if they are intended for direct user access.

## Recommended Reading Order

For a new user, a good reading order is:

1. [Quickstart](quickstart.md)
2. [Project Structure](project_structure.md)
3. [API Reference](api/index.md)

## Next Documentation Expansion

This page can later be expanded with:

- instrument-specific examples
- expected data file formats
- notes on experiment metadata
- links to tutorials and worked examples
