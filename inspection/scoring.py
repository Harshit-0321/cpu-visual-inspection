"""Image scores, decision cutoffs and recommendations (shared by both detectors)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

PASS, REVIEW, FLAG = "Pass", "Review", "Flag"


def top_fraction_mean(values: np.ndarray, fraction: float = 0.01) -> float:
    """Mean of the highest `fraction` of values, using at least one value."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size == 0:
        raise ValueError("No valid pixels/patches to score.")
    k = max(1, int(math.ceil(fraction * flat.size)))
    top = np.partition(flat, flat.size - k)[flat.size - k :]  # the k largest, unordered
    return float(top.mean())


@dataclass
class Cutoffs:
    review: float
    flag: float | None          # None when the two cutoffs collapsed (two-level mode)
    review_percentile: float
    flag_percentile: float
    n_validation: int
    collapsed: bool
    note: str

    def as_dict(self) -> dict:
        return asdict(self)


def compute_cutoffs(val_scores, review_pct: float = 90, flag_pct: float = 98, rel_tol: float = 1e-3) -> Cutoffs:
    """Percentiles of scores on held-out GOOD validation images.

    If the Flag cutoff is effectively equal to the Review cutoff, Flag would add nothing,
    so we fall back to Pass/Review only and say why.
    """
    s = np.asarray(val_scores, dtype=np.float64)
    review = float(np.percentile(s, review_pct))
    flag = float(np.percentile(s, flag_pct))
    collapsed = abs(flag - review) <= rel_tol * max(abs(review), 1e-12)
    note = (
        f"{review_pct}th and {flag_pct}th percentiles of {len(s)} validation scores are within "
        f"{rel_tol:.0e} relative; using Pass/Review only."
        if collapsed
        else f"Review = {review_pct}th percentile, Flag = {flag_pct}th percentile of {len(s)} good validation scores."
    )
    return Cutoffs(
        review=review,
        flag=None if collapsed else flag,
        review_percentile=review_pct,
        flag_percentile=flag_pct,
        n_validation=int(len(s)),
        collapsed=collapsed,
        note=note,
    )


def recommend(score: float, cutoffs: Cutoffs | dict) -> str:
    """Pass below Review; Review from Review up to (not including) Flag; Flag at or above Flag."""
    c = cutoffs if isinstance(cutoffs, dict) else cutoffs.as_dict()
    if c.get("flag") is not None and score >= c["flag"]:
        return FLAG
    if score >= c["review"]:
        return REVIEW
    return PASS
