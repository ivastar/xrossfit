# xrossfit

Python tools for jointly fitting photometry and spectroscopy for astronomical sources.

## Features

TBD

## Installation

Install in editable mode for development:

```bash
pip install -e ".[test,docs]"
```

Install as a normal package:

```bash
pip install .
```

## Quick Start

TBD

## Development

Run tests:

```bash
pytest --cov=src/xrossfit tests
```

Run lint/format checks:

```bash
ruff check .
ruff format --check .
```

Build docs locally:

```bash
make -C docs html
```
