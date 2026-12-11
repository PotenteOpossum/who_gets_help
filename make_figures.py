"""Make the figures and the LaTeX macros of the paper from the experiment results.

    python make_figures.py                 # from results/full, to output/
    python make_figures.py --quick         # from results/quick
    python make_figures.py --out DIR

Figures are written to DIR/figures, the macros to DIR/generated.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from whogetshelp import figures, report
from whogetshelp.config import OUTPUT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    mode = "quick" if args.quick else "full"
    figures.make_all(mode, args.out / "figures")
    macros = report.write(mode, args.out / "generated")
    print(f"figures -> {args.out / 'figures'}\nmacros  -> {args.out / 'generated'} ({len(macros)} numbers)")


if __name__ == "__main__":
    main()
