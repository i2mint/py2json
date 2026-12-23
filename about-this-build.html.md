# About this build

This documentation was built on **2026-12-23 21:35 UTC** from commit 50aa336 on branch master, for **py2json 0.1.29** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 50aa3362fb484a205bfb3186c89b39a33ed45ac5 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/py2json        |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/py2json                                                                |
| Run          | 51443262136                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 50aa3362fb484a205bfb3186c89b39a33ed45ac5 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #006e51                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.1.29, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/py2json && cd py2json
git checkout 50aa3362fb484a205bfb3186c89b39a33ed45ac5
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
