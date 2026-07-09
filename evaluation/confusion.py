"""Confusion matrix utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def compute_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=[0, 1])


def confusion_to_dataframe(
    confusion: np.ndarray,
    class_names: tuple[str, str] = ("female", "male"),
) -> pd.DataFrame:
    return pd.DataFrame(
        confusion,
        index=[f"true_{name}" for name in class_names],
        columns=[f"pred_{name}" for name in class_names],
    )
