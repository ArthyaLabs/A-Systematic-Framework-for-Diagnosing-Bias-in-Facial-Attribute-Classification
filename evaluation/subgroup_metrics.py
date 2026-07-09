"""Per-subgroup performance metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from datasets.demographics import format_group_key


def compute_group_metrics(
    table: pd.DataFrame,
    group_col: str,
    positive_class: int = 1,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for value, gdf in table.groupby(group_col):
        y_true = gdf["y_true"].to_numpy()
        y_pred = gdf["y_pred"].to_numpy()
        tp = int(((y_true == positive_class) & (y_pred == positive_class)).sum())
        fp = int(((y_true != positive_class) & (y_pred == positive_class)).sum())
        fn = int(((y_true == positive_class) & (y_pred != positive_class)).sum())
        tn = int(((y_true != positive_class) & (y_pred != positive_class)).sum())
        n = len(gdf)
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(tp + fn, 1)
        selection_rate = float((y_pred == positive_class).mean())
        accuracy = float((y_true == y_pred).mean())
        rows.append(
            {
                "group": format_group_key(group_col, value),
                group_col: value,
                "n": n,
                "accuracy": accuracy,
                "tpr": tpr,
                "fpr": fpr,
                "fnr": fnr,
                "selection_rate": selection_rate,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    return pd.DataFrame(rows)
