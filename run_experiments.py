"""Run the experiments of the paper.

    python run_experiments.py                    # all experiments, results/full
    python run_experiments.py --quick            # small test run, results/quick
    python run_experiments.py --only sweep interventions
"""

from __future__ import annotations

import argparse
import time

from whogetshelp.config import RESULTS_DIR
from whogetshelp.experiments import EXPERIMENTS

FULL_NETWORKS = {"calibration": 0, "sweep": 50, "mechanisms": 50, "interventions": 50, "robustness": 30,
                 "oat": 20, "pairs": 10, "morris": 3, "sobol": 2, "conclusions": 2, "convergence": 200,
                 "noise": 30, "runlength": 30, "bootstrap": 10}
QUICK_NETWORKS = {name: 2 for name in EXPERIMENTS}
QUICK_KWARGS = {"morris": {"r": 3}, "sobol": {"n": 8}, "conclusions": {"n": 6}, "oat": {"levels": 3},
                "pairs": {"levels": 3}, "noise": {"n_points": 3}, "bootstrap": {"n_boot": 3}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--quick", action="store_true", help="2 networks per condition, results/quick")
    parser.add_argument("--jobs", type=int, default=None, help="number of worker processes")
    args = parser.parse_args()
    out_dir = RESULTS_DIR / ("quick" if args.quick else "full")
    sizes = QUICK_NETWORKS if args.quick else FULL_NETWORKS
    for name in args.only:
        start = time.time()
        kwargs = QUICK_KWARGS.get(name, {}) if args.quick else {}
        frame = EXPERIMENTS[name](sizes[name], out_dir, n_jobs=args.jobs, **kwargs)
        print(f"{name:>14}: {len(frame):>8} rows in {time.time() - start:7.1f} s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
