"""Publication-ready table generation and export utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _format_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(4)
    return out


def _to_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def export_table_formats(df: pd.DataFrame, out_base: str | Path) -> dict[str, str]:
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    df = _format_table(df)
    csv_path = out_base.with_suffix(".csv")
    tex_path = out_base.with_suffix(".tex")
    md_path = out_base.with_suffix(".md")
    xlsx_path = out_base.with_suffix(".xlsx")

    df.to_csv(csv_path, index=False)
    tex_path.write_text(df.to_latex(index=False, escape=False), encoding="utf-8")
    md_path.write_text(_to_markdown_table(df), encoding="utf-8")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="table")

    return {
        "csv": str(csv_path),
        "latex": str(tex_path),
        "markdown": str(md_path),
        "excel": str(xlsx_path),
    }


def build_classification_performance_table(outputs_root: str | Path, dataset: str, architectures: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for architecture in architectures:
        path = Path(outputs_root) / dataset / architecture / "fairness_summary.json"
        if not path.exists():
            continue
        summary = _load_json(path)
        classification = summary.get("classification", {})
        rows.append(
            {
                "Architecture": architecture,
                "Accuracy": classification.get("accuracy"),
                "Precision": classification.get("precision"),
                "Recall": classification.get("recall"),
                "Macro F1": classification.get("macro_f1", classification.get("f1")),
                "ROC AUC": classification.get("roc_auc"),
            }
        )
    return pd.DataFrame(rows)


def build_fairness_metrics_table(outputs_root: str | Path, dataset: str, architectures: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for architecture in architectures:
        path = Path(outputs_root) / dataset / architecture / "fairness_metrics_summary.csv"
        df = _safe_read_csv(path)
        if df.empty:
            continue
        for _, row in df.iterrows():
            rows.append(
                {
                    "Architecture": architecture,
                    "Attribute": row.get("attribute"),
                    "DPG": row.get("DPG"),
                    "EOG": row.get("EOG"),
                    "APG": row.get("APG"),
                }
            )
    return pd.DataFrame(rows)


def build_subgroup_accuracy_table(outputs_root: str | Path, dataset: str, architectures: list[str]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for architecture in architectures:
        path = Path(outputs_root) / dataset / architecture / "subgroup_accuracy.csv"
        df = _safe_read_csv(path)
        if df.empty:
            continue
        df = df.copy()
        df.insert(0, "Architecture", architecture)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_model_comparison_table(outputs_root: str | Path, dataset: str, architectures: list[str]) -> pd.DataFrame:
    comparison_path = Path(outputs_root) / dataset / "quantitative_attribution_model_summary.csv"
    comparison = _safe_read_csv(comparison_path)
    classification = build_classification_performance_table(outputs_root, dataset, architectures)
    fairness = build_fairness_metrics_table(outputs_root, dataset, architectures)
    if not fairness.empty:
        fairness = fairness.groupby("Architecture", as_index=False)[["DPG", "EOG", "APG"]].mean(numeric_only=True)
    out = classification.merge(comparison, how="outer", left_on="Architecture", right_on="architecture")
    if "architecture" in out.columns:
        out = out.drop(columns=["architecture"])
    if not fairness.empty:
        out = out.merge(fairness, how="left", on="Architecture")
    return out


def build_bias_detection_results_table(outputs_root: str | Path, dataset: str, architectures: list[str]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for architecture in architectures:
        path = Path(outputs_root) / dataset / architecture / "bias_detection_report.csv"
        df = _safe_read_csv(path)
        if df.empty:
            continue
        df = df.copy()
        df.insert(0, "Architecture", architecture)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def export_publication_tables(
    outputs_root: str | Path,
    dataset: str,
    architectures: list[str],
    destination_dir: str | Path,
) -> dict[str, dict[str, str]]:
    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "classification_performance": build_classification_performance_table(outputs_root, dataset, architectures),
        "fairness_metrics": build_fairness_metrics_table(outputs_root, dataset, architectures),
        "subgroup_accuracy": build_subgroup_accuracy_table(outputs_root, dataset, architectures),
        "model_comparison": build_model_comparison_table(outputs_root, dataset, architectures),
        "bias_detection_results": build_bias_detection_results_table(outputs_root, dataset, architectures),
    }

    exported: dict[str, dict[str, str]] = {}
    workbook_path = destination_dir / "publication_tables.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        for name, df in tables.items():
            exported[name] = export_table_formats(df, destination_dir / name)
            _format_table(df).to_excel(writer, index=False, sheet_name=name[:31] or "table")
    exported["workbook"] = {"excel": str(workbook_path)}
    return exported
