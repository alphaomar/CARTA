# Contributing

Issues and pull requests are welcome.

- Run `pytest` before opening a pull request; CI runs the tests and the demo on Python 3.10 and 3.12.
- Never commit register microdata or files derived from them. `data/nbs/` and all `outputs/` folders are git-ignored.
- Changes to `paper_experiments/` should only fix bugs; results there must keep matching the paper.
