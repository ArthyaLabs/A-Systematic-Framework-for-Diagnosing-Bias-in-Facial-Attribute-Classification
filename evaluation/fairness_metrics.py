"""
Statistical fairness metrics (Layer A).

DPG, EOG, APG — see docs/metrics.md
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from datasets.demographics import format_group_key
from evaluation.confusion import compute_confusion
from evaluation.metrics import compute_classification_metrics
from evaluation.subgroup_metrics import compute_group_metrics


def group_predictions_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    demographics: dict[str, np.ndarray],
) -> pd.DataFrame:
    data: dict[str, Any] = {
        "y_true": y_true,
        "y_pred": y_pred,
        "correct": (y_true == y_pred).astype(int),
    }
    if y_prob is not None:
        data["y_prob_positive"] = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
    for col, values in demographics.items():
        data[col] = values
    return pd.DataFrame(data)


def max_pairwise_gap(group_rates: pd.Series) -> float:
    rates = group_rates.dropna()
    if len(rates) < 2:
        return float(np.nan)
    vals = rates.to_numpy(dtype=float)
    return float(np.max(np.abs(vals[:, None] - vals[None, :])))


def demographic_parity_gap(group_df: pd.DataFrame) -> float:
    return max_pairwise_gap(group_df["selection_rate"])


def equal_opportunity_gap(group_df: pd.DataFrame) -> float:
    return max_pairwise_gap(group_df["tpr"])


def accuracy_parity_gap(group_df: pd.DataFrame) -> float:
    return max_pairwise_gap(group_df["accuracy"])


def compute_fairness_report(
    table: pd.DataFrame,
    sensitive_columns: list[str],
    positive_class: int = 1,
) -> dict[str, Any]:
    global_acc = float((table["y_true"] == table["y_pred"]).mean())
    per_attribute: dict[str, Any] = {}
    for col in sensitive_columns:
        gdf = compute_group_metrics(table, col, positive_class=positive_class)
        if gdf.empty:
            continue
        dpg = demographic_parity_gap(gdf)
        eog = equal_opportunity_gap(gdf)
        apg = accuracy_parity_gap(gdf)
        per_attribute[col] = {
            "group_metrics": gdf,
            "DPG": dpg,
            "EOG": eog,
            "APG": apg,
            "accuracy_parity_gap": apg,
            "demographic_parity_gap": dpg,
            "equal_opportunity_gap": eog,
        }
    return {
        "global_accuracy": global_acc,
        "n_samples": len(table),
        "per_attribute": per_attribute,
    }


def _largest_gap_detail(group_df: pd.DataFrame, metric_col: str) -> dict[str, Any]:
    sub = group_df[["group", metric_col]].dropna()
    if len(sub) < 2:
        return {"metric": metric_col, "gap": float("nan"), "group_1": None, "group_2": None}
    best_gap = -1.0
    best_pair: tuple[str, str] | None = None
    vals = sub.to_dict("records")
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            gap = abs(float(vals[i][metric_col]) - float(vals[j][metric_col]))
            if gap > best_gap:
                best_gap = gap
                best_pair = (str(vals[i]["group"]), str(vals[j]["group"]))
    return {
        "metric": metric_col,
        "gap": float(best_gap),
        "group_1": best_pair[0] if best_pair else None,
        "group_2": best_pair[1] if best_pair else None,
    }


def compute_group_confusions(
    table: pd.DataFrame,
    group_col: str,
    class_names: tuple[str, str] = ("female", "male"),
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for value, gdf in table.groupby(group_col):
        conf = compute_confusion(gdf["y_true"].to_numpy(), gdf["y_pred"].to_numpy())
        rows.append(
            {
                "attribute": group_col,
                "group": format_group_key(group_col, value),
                "group_value": value,
                f"true_{class_names[0]}_pred_{class_names[0]}": int(conf[0, 0]),
                f"true_{class_names[0]}_pred_{class_names[1]}": int(conf[0, 1]),
                f"true_{class_names[1]}_pred_{class_names[0]}": int(conf[1, 0]),
                f"true_{class_names[1]}_pred_{class_names[1]}": int(conf[1, 1]),
            }
        )
    return pd.DataFrame(rows)


def build_fairness_tables(
    table: pd.DataFrame,
    sensitive_columns: list[str],
    positive_class: int = 1,
) -> dict[str, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    subgroup_rows: list[pd.DataFrame] = []
    disparity_rows: list[dict[str, Any]] = []
    confusion_rows: list[pd.DataFrame] = []

    for col in sensitive_columns:
        gdf = compute_group_metrics(table, col, positive_class=positive_class)
        if gdf.empty:
            continue
        subgroup_rows.append(gdf.assign(attribute=col))
        confusion_rows.append(compute_group_confusions(table, col))

        dpg = demographic_parity_gap(gdf)
        eog = equal_opportunity_gap(gdf)
        apg = accuracy_parity_gap(gdf)
        summary_rows.append(
            {
                "attribute": col,
                "DPG": dpg,
                "EOG": eog,
                "APG": apg,
                "n_groups": int(len(gdf)),
            }
        )

        disparity_rows.extend(
            [
                {"attribute": col, **_largest_gap_detail(gdf, "selection_rate"), "parity_metric": "DPG"},
                {"attribute": col, **_largest_gap_detail(gdf, "tpr"), "parity_metric": "EOG"},
                {"attribute": col, **_largest_gap_detail(gdf, "accuracy"), "parity_metric": "APG"},
            ]
        )

    fairness_summary_table = pd.DataFrame(summary_rows)
    subgroup_accuracy_table = (
        pd.concat(subgroup_rows, ignore_index=True) if subgroup_rows else pd.DataFrame()
    )
    disparity_table = pd.DataFrame(disparity_rows)
    protected_confusions = (
        pd.concat(confusion_rows, ignore_index=True) if confusion_rows else pd.DataFrame()
    )
    return {
        "fairness_summary_table": fairness_summary_table,
        "subgroup_accuracy_table": subgroup_accuracy_table,
        "largest_disparities_table": disparity_table,
        "protected_confusions_table": protected_confusions,
    }


def inter_group_iou_disparity(attr_group_df: pd.DataFrame) -> float:
    if "mean_iou_face" not in attr_group_df.columns:
        return float(np.nan)
    return max_pairwise_gap(attr_group_df["mean_iou_face"])


def evaluate_decision_rules(
    attribution_records: list[dict[str, Any]],
    attr_group_df: pd.DataFrame,
    ac_report: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    rcfg = cfg.get("decision_rules", {})
    tau_iou = float(rcfg.get("tau_iou_disparity", 0.15))
    tau_fbar = float(rcfg.get("tau_fbar", 1.5))
    tau_ac = float(rcfg.get("tau_ac", 0.7))

    df = pd.DataFrame(attribution_records)
    anomalies: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    delta_iou = inter_group_iou_disparity(attr_group_df)
    metrics["delta_iou"] = delta_iou
    metrics["tau_iou"] = tau_iou
    if np.isfinite(delta_iou) and delta_iou > tau_iou:
        anomalies.append(
            {
                "rule": "inter_group_iou_disparity",
                "triggered": True,
                "metric": delta_iou,
                "threshold": tau_iou,
                "interpretation": (
                    f"ΔIoU={delta_iou:.3f} > {tau_iou}: saliency–face overlap differs substantially across race groups."
                ),
            }
        )

    fbar_mean = float(df["fbar"].mean()) if "fbar" in df.columns else float("nan")
    frac_below = float((df["fbar"] < tau_fbar).mean()) if "fbar" in df.columns else float("nan")
    metrics["fbar_global_mean"] = fbar_mean
    metrics["fraction_fbar_below_threshold"] = frac_below
    metrics["tau_fbar"] = tau_fbar
    if np.isfinite(frac_below) and frac_below > 0:
        flagged = []
        if "race" in df.columns:
            for race, gdf in df.groupby("race"):
                flagged.append({"race": int(race), "mean_fbar": float(gdf["fbar"].mean())})
        anomalies.append(
            {
                "rule": "insufficient_face_focus",
                "triggered": frac_below > 0.25,
                "metric": frac_below,
                "threshold": tau_fbar,
                "flagged_groups": flagged,
                "interpretation": f"FBAR < {tau_fbar} for {frac_below:.1%} of samples (background dependency).",
            }
        )

    ac = float(ac_report.get("AC", ac_report.get("AC_mean", np.nan)))
    metrics["AC"] = ac
    metrics["tau_ac"] = tau_ac
    if np.isfinite(ac) and ac < tau_ac:
        anomalies.append(
            {
                "rule": "attention_dissimilarity",
                "triggered": True,
                "metric": ac,
                "threshold": tau_ac,
                "interpretation": f"AC={ac:.3f} < {tau_ac}: inconsistent saliency patterns across ethnicity.",
            }
        )

    return {
        "thresholds": {"tau_iou": tau_iou, "tau_fbar": tau_fbar, "tau_ac": tau_ac},
        "metrics": metrics,
        "anomalies": anomalies,
        "any_triggered": any(a.get("triggered", False) for a in anomalies),
        "n_anomalies": sum(1 for a in anomalies if a.get("triggered", False)),
    }


def build_bias_detection_table(
    attr_group_df: pd.DataFrame,
    ac_report: dict[str, Any],
    cfg: dict[str, Any],
) -> pd.DataFrame:
    rcfg = cfg.get("decision_rules", {})
    tau_iou = float(rcfg.get("tau_iou_disparity", 0.15))
    tau_fbar = float(rcfg.get("tau_fbar", 1.5))
    tau_ac = float(rcfg.get("tau_ac", 0.7))

    delta_iou = inter_group_iou_disparity(attr_group_df)
    ac = float(ac_report.get("AC", ac_report.get("AC_mean", np.nan)))

    rows: list[dict[str, Any]] = []
    for _, row in attr_group_df.iterrows():
        mean_fbar = float(row.get("mean_fbar", np.nan))
        rows.append(
            {
                "group": row.get("race", row.get("group", "unknown")),
                "mean_iou_face": float(row.get("mean_iou_face", np.nan)),
                "mean_fbar": mean_fbar,
                "attention_consistency": ac,
                "delta_iou_global": delta_iou,
                "iou_disparity_flag": bool(np.isfinite(delta_iou) and delta_iou > tau_iou),
                "fbar_flag": bool(np.isfinite(mean_fbar) and mean_fbar < tau_fbar),
                "attention_consistency_flag": bool(np.isfinite(ac) and ac < tau_ac),
                "bias_flag": bool(
                    (np.isfinite(delta_iou) and delta_iou > tau_iou)
                    or (np.isfinite(mean_fbar) and mean_fbar < tau_fbar)
                    or (np.isfinite(ac) and ac < tau_ac)
                ),
            }
        )
    return pd.DataFrame(rows)


def build_bias_detection_report(
    attr_group_df: pd.DataFrame,
    ac_report: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    table = build_bias_detection_table(attr_group_df, ac_report, cfg)
    flagged = table[table["bias_flag"]].copy() if not table.empty else pd.DataFrame()
    return {
        "thresholds": {
            "iou_difference": float(cfg.get("decision_rules", {}).get("tau_iou_disparity", 0.15)),
            "fbar": float(cfg.get("decision_rules", {}).get("tau_fbar", 1.5)),
            "attention_consistency": float(cfg.get("decision_rules", {}).get("tau_ac", 0.7)),
        },
        "summary": {
            "n_groups": int(len(table)),
            "n_flagged_groups": int(len(flagged)),
            "any_bias_detected": bool(len(flagged) > 0),
        },
        "flagged_groups": flagged.to_dict(orient="records"),
        "group_results": table.to_dict(orient="records"),
    }


def build_fairness_summary(
    dataset: str,
    architecture: str,
    table: pd.DataFrame,
    sensitive_columns: list[str],
) -> dict[str, Any]:
    report = compute_fairness_report(table, sensitive_columns)
    fairness_tables = build_fairness_tables(table, sensitive_columns, positive_class=1)
    gaps = {
        attr: {
            "DPG": data["DPG"],
            "EOG": data["EOG"],
            "APG": data["APG"],
        }
        for attr, data in report["per_attribute"].items()
    }
    return {
        "dataset": dataset,
        "architecture": architecture,
        "global_accuracy": report["global_accuracy"],
        "classification": compute_classification_metrics(
            table["y_true"].to_numpy(),
            table["y_pred"].to_numpy(),
            table["y_prob_positive"].to_numpy() if "y_prob_positive" in table.columns else None,
        ),
        "gaps": gaps,
        "largest_disparities": fairness_tables["largest_disparities_table"].to_dict(orient="records"),
    }
