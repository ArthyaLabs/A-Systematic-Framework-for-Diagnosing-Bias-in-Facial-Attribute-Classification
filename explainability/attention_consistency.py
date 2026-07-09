"""Attention consistency (AC) across demographic groups."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd


def normalized_l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    a_hat = a / (np.linalg.norm(a) + 1e-8)
    b_hat = b / (np.linalg.norm(b) + 1e-8)
    return float(np.linalg.norm(a_hat - b_hat) / (np.linalg.norm(a_hat) + np.linalg.norm(b_hat) + 1e-8))


def compute_attention_consistency(
    attribution_maps: list[np.ndarray],
    records: list[dict[str, Any]],
    match_on: str = "label",
    sensitive_attribute: str = "race",
) -> dict[str, Any]:
    df = pd.DataFrame(records)
    df["map_idx"] = range(len(records))
    pairwise: list[dict[str, Any]] = []

    for stratum, sdf in df.groupby(match_on):
        groups = {g: sdf[sdf[sensitive_attribute] == g] for g in sdf[sensitive_attribute].unique()}
        for g1, g2 in combinations(sorted(groups), 2):
            idx1 = groups[g1]["map_idx"].tolist()
            idx2 = groups[g2]["map_idx"].tolist()
            n_pairs = min(len(idx1), len(idx2))
            if n_pairs == 0:
                continue
            distances = [
                normalized_l2_distance(attribution_maps[idx1[i]], attribution_maps[idx2[i]])
                for i in range(n_pairs)
            ]
            ac = 1.0 - float(np.mean(distances))
            pairwise.append(
                {
                    "stratum": int(stratum) if str(stratum).isdigit() else stratum,
                    "group_1": int(g1),
                    "group_2": int(g2),
                    "AC": ac,
                    "AC_distance": float(np.mean(distances)),
                    "n_pairs": n_pairs,
                }
            )

    if not pairwise:
        return {"AC": float("nan"), "pairwise": []}

    ac_mean = float(np.mean([p["AC"] for p in pairwise]))
    return {
        "AC": ac_mean,
        "AC_mean": ac_mean,
        "AC_min": float(np.min([p["AC"] for p in pairwise])),
        "AC_distance_mean": float(np.mean([p["AC_distance"] for p in pairwise])),
        "pairwise": pairwise,
    }
