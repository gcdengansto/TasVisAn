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

The documentation workflow is being introduced in stages:

1. create the `docs/` page structure
2. configure Sphinx
3. generate API stubs
4. build HTML locally
5. publish on GitHub Pages

## Suggested Docs Build Commands

Once the documentation environment is ready, a typical local build flow is:

```bash
pip install -r docs/requirements-docs.txt
python -m sphinx -b html docs docs/_build/html
```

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

The repository now includes a GitHub Actions workflow for documentation
deployment:

- `.github/workflows/docs.yml`

It is designed to:

1. install the documentation dependencies
2. build the Sphinx HTML site
3. upload the generated HTML artifact
4. deploy the site using GitHub Pages

By default, the workflow runs on pushes to the `main` branch that touch docs,
source files, the project metadata, or the workflow itself. It can also be
started manually with `workflow_dispatch`.

## Coordination With README

The `README.md` and the docs site should remain aligned. Short project summary
content can stay in the README, while detailed instructions should live in the
`docs/` pages.
