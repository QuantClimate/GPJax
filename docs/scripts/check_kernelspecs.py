"""Verify that every example notebook uses the canonical Python 3 kernelspec.

jupyter-cache keys on the full ``kernelspec`` dictionary, including
``display_name`` and ``name``. Opening a notebook in a local Jupyter session
and re-saving can rewrite those fields to a virtualenv name, silently
invalidating the CI execution cache.
"""

from pathlib import Path
import sys

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
REQUIRED_LINES = (
    "#     display_name: Python 3",
    "#     name: python3",
)


def check_paths(paths: list[Path]) -> list[Path]:
    """Return notebook paths missing a canonical kernelspec line."""
    bad: list[Path] = []
    for path in paths:
        if path.name == "utils.py":
            continue
        lines = set(path.read_text(encoding="utf-8").splitlines())
        if not all(required in lines for required in REQUIRED_LINES):
            bad.append(path)
    return bad


def main(argv: list[str]) -> int:
    targets = [Path(arg) for arg in argv] if argv else sorted(EXAMPLES_DIR.glob("*.py"))
    bad = check_paths(targets)
    if bad:
        for path in bad:
            print(path)
        print(
            "Non-canonical kernelspec: set 'display_name: Python 3' and "
            "'name: python3' in the jupytext header.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
