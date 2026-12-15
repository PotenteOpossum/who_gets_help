"""Model parameters and the income curves estimated from the SHED."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

N_CLASSES = 10  # income deciles
MONTHS_PER_YEAR = 12

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = ROOT / "output"

FRIENDSHIP_MATRIX = DATA_DIR / "100_x_100_friendship_matrix.csv"
COUNTY_DATA = DATA_DIR / "social_capital_county.csv"
SHED_CALIBRATION = DATA_DIR / "calibration_shed.json"
SCF_CALIBRATION = DATA_DIR / "calibration_scf.json"


def _load(path: Path, script: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python {script}` first")
    return json.loads(path.read_text())


_SHED = _load(SHED_CALIBRATION, "shed_capacity.py")
_SCF = _load(SCF_CALIBRATION, "scf_giving.py")
BASELINE_SAMPLE = _SHED["baseline_sample"]


def shed_calibration() -> dict:
    return _SHED


def scf_calibration() -> dict:
    return _SCF


def logistic_curve(coef, q) -> np.ndarray:
    z = np.asarray(q, float) / 100.0
    return 1.0 / (1.0 + np.exp(-(coef[0] + coef[1] * z + coef[2] * z ** 2)))


def shed_curve(kind: str, q, sample: str = BASELINE_SAMPLE, coef=None) -> np.ndarray:
    """Fitted SHED share at income percentile q (kind: "capacity" or "need")."""
    return logistic_curve(_SHED["samples"][sample][f"{kind}_coef"] if coef is None else coef, q)


def percentile_grid(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) / n * 100.0


def profile(kind: str, q, gradient: float = 1.0, level: float = 1.0, sample: str = BASELINE_SAMPLE,
            coef=None) -> np.ndarray:
    """SHED curve raised to `gradient`, with mean `level` times the SHED mean, capped at 1."""
    base = shed_curve(kind, percentile_grid(10_000), sample, coef)
    shape = base ** gradient
    return np.minimum(shed_curve(kind, q, sample, coef) ** gradient * level * base.mean() / shape.mean(), 1.0)


@dataclass(frozen=True)
class ModelParams:
    # population and network
    n_nodes: int = 1000
    network_model: str = "ba"          # "ba", "er" or "holme_kim"
    attachment_m: int = 5              # mean degree is about 2m
    triad_prob: float = 1.0            # Holme-Kim only
    label_mode: str = "balanced"       # "balanced" or "correlated" (richer people have more friends)
    degree_ses_rho: float = 0.0        # used when label_mode == "correlated"

    # mixing
    mixing_family: str = "empirical"   # "empirical" or "uniform"
    theta: float = 1.0

    # unexpected expenses and cash availability
    shock_gradient: float = 0.0        # 0: same expense probability at all income levels
    shock_level: float | None = None   # calibrated
    need_target: float | None = None   # None: SHED share behind on bills
    capacity_gradient: float = 1.0     # 1: SHED curve
    capacity_level: float = 1.0
    shed_sample: str = BASELINE_SAMPLE
    shock_coef: tuple | None = None    # set in the survey bootstrap
    capacity_coef: tuple | None = None

    # lending
    willingness: float | None = None   # calibrated
    give_target: float | None = None   # None: SCF share who gave
    lend_cooldown: int = 0             # months after a loan in which the lender cannot lend
    ask_k: int = 0                     # friends asked per month (0: all)
    processing: str = "sequential"     # "sequential" or "simultaneous"

    # time, in months
    warmup: int = 120
    iterations: int = 120

    def with_(self, **changes) -> "ModelParams":
        return replace(self, **changes)

    def shock_of(self, q) -> np.ndarray:
        """Monthly probability of an unexpected $400 expense."""
        if self.shock_level is None:
            raise ValueError("shock_level is not calibrated: use calibration.calibrated(params)")
        return profile("need", q, self.shock_gradient, self.shock_level, self.shed_sample, self.shock_coef)

    def capacity_of(self, q) -> np.ndarray:
        """Monthly chance of having $400."""
        return profile("capacity", q, self.capacity_gradient, self.capacity_level, self.shed_sample,
                       self.capacity_coef)

    @property
    def target_give(self) -> float:
        return float(_SCF["share_gave"]) if self.give_target is None else self.give_target

    @property
    def target_need(self) -> float:
        if self.need_target is None:
            return float(_SHED["samples"][self.shed_sample]["share"]["need"])
        return self.need_target

    @property
    def calibrated(self) -> bool:
        return self.willingness is not None and self.shock_level is not None

    def calibration_key(self) -> tuple:
        """All parameters except mixing and the two calibrated values."""
        d = {k: v for k, v in self.__dict__.items()
             if k not in ("theta", "mixing_family", "willingness", "shock_level")}
        return tuple(sorted(d.items()))


BASELINE = ModelParams()
