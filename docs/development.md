# Development

## Repository

Project repository:

- <https://github.com/gcdengansto/TasVisAn>

## Editable Install

For local development, install the package in editable mode:

```bash
pip install -e .
```

## Documentation Workflow

The documentation workflow uses MkDocs and mkdocstrings:

1. edit Markdown pages under `docs/`
2. update the navigation in `mkdocs.yml` when adding pages
3. document Python modules with mkdocstrings directives
4. build or preview the site locally
5. publish on GitHub Pages

## Build And Preview

Install the documentation dependencies and build the site:

```bash
pip install -r docs/requirements-docs.txt
mkdocs build
```

To preview changes while editing, run `mkdocs serve` and open the local address
printed in the terminal.

## Recommended Developer Tasks

During the first documentation setup, focus on:

- keeping public docstrings accurate
- improving examples in user-facing pages
- verifying that API imports succeed in the docs environment
- expanding narrative documentation gradually

## Good Follow-Up Additions

Future documentation-related improvements may include:

- screenshot assets for GUI pages
- troubleshooting and FAQ pages

The initial docs dependency file is:

- `docs/requirements-docs.txt`

## GitHub Pages Deployment

The repository includes a GitHub Actions workflow for documentation
deployment:

- `.github/workflows/docs.yml`

It is designed to:

1. install the documentation dependencies
2. build the MkDocs site
3. upload the generated HTML artifact
4. deploy the site using GitHub Pages

By default, the workflow runs on pushes to the `main` branch that touch docs,
source files, the project metadata, or the workflow itself. It can also be
started manually with `workflow_dispatch`.

## Coordination With README

The `README.md` and the docs site should remain aligned. Short project summary
content can stay in the README, while detailed instructions should live in the
`docs/` pages.
