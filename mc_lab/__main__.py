"""Allow ``python -m mc_lab`` to run the headless CLI."""

from mc_lab.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
