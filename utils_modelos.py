"""
utils_modelos.py
────────────────
Funciones de soporte para el pipeline de modelado:
  Features · Pesos · Evaluación · Plots · Reporte
"""

import numpy as np
import pandas as pd
import pickle, os, time
from typing import Dict, List, Tuple, Optional, Any

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    f1_score,
    confusion_matrix,
    classification_report,
)
import matplotlib.pyplot as plt
import seaborn as sns


# ══════════════════════════════════════════════════════════════
#  PASO 1 – FEATURES
# ══════════════════════════════════════════════════════════════

def cargar_splits(pkl_path: str = "pipeline_data.pkl") -> dict:
    """Carga el PKL y retorna dict con train/val/test."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    print(f"PKL cargado: {pkl_path}")
    for name in ("train", "val", "test"):
        s = data["splits"][name]
        nf = int(s["y"].sum())
        print(f"  {name:>5}: {len(s['y']):>7,} muestras, "
              f"{nf} fraudes ({s['y'].mean()*100:.3f}%)")
    return data


def construir_features(
    Z: np.ndarray,
    strength: np.ndarray,
    subtype: np.ndarray,
    subtype_categories: Optional[list] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Paso 1: construye X_final = [Z1, Z2, strength, dummies_subtype].

    Returns:
        X_final (n, 3+n_cats)
        feature_names: lista de nombres
    """
    # Continuas
    f_cont = np.column_stack([Z, strength])

    # Dummies de subtype
    if subtype_categories is None:
        subtype_categories = sorted(set(subtype))
    dummies = np.zeros((len(subtype), len(subtype_categories)), dtype=float)
    for i, cat in enumerate(subtype_categories):
        dummies[:, i] = (subtype == cat).astype(float)

    X_final = np.hstack([f_cont, dummies])

    feat_names = (
        ["Z1", "Z2", "strength"]
        + [f"is_subtype_{c}" for c in subtype_categories]
    )
    return X_final, feat_names


def escalar_continuas(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    n_cont: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Escala SOLO las primeras n_cont columnas (continuas).
    Las dummies quedan intactas.
    """
    scaler = StandardScaler()
    Xtr = X_train.copy()
    Xva = X_val.copy()
    Xte = X_test.copy()

    Xtr[:, :n_cont] = scaler.fit_transform(X_train[:, :n_cont])
    Xva[:, :n_cont] = scaler.transform(X_val[:, :n_cont])
    Xte[:, :n_cont] = scaler.transform(X_test[:, :n_cont])

    print(f"  Escaladas columnas 0:{n_cont} (fit en train)")
    return Xtr, Xva, Xte, scaler


# ══════════════════════════════════════════════════════════════
#  PASO 2 – PESOS
# ══════════════════════════════════════════════════════════════

C_VALUES = [0.01, 0.1, 1, 5, 10]


def calcular_pesos(y_train: np.ndarray) -> Tuple[float, dict]:
    """
    Calcula r = n0/n1 y genera tabla de pesos.
    Retorna (r, tabla) donde tabla = {c: w1=c*r}.
    """
    n1 = int(y_train.sum())
    n0 = int(len(y_train) - n1)
    r = n0 / n1

    print(f"  n0={n0:,}  n1={n1}  r={r:.1f}")
    print(f"  {'c':>6}  {'w1':>10}  Interpretación")
    print(f"  {'─'*6}  {'─'*10}  {'─'*30}")
    tabla = {}
    interp = {
        0.01: "casi no penaliza FN",
        0.1:  "penalización leve",
        1:    "ratio clásico",
        5:    "fuerte énfasis en recall",
        10:   "extremo (recall agresivo)",
    }
    for c in C_VALUES:
        w1 = c * r
        tabla[c] = w1
        print(f"  {c:>6.2f}  {w1:>10.1f}  {interp.get(c, '')}")

    return r, tabla


def sample_weights(y: np.ndarray, w1: float) -> np.ndarray:
    """Genera array de sample_weight: w0=1 para y=0, w1 para y=1."""
    sw = np.ones(len(y), dtype=float)
    sw[y == 1] = w1
    return sw


# ══════════════════════════════════════════════════════════════
#  PASO 4 – EVALUACIÓN
# ══════════════════════════════════════════════════════════════

def evaluar_modelo(
    model,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    use_decision_function: bool = False,
) -> dict:
    """
    Evalúa un modelo ya entrenado.
    Returns dict con: AUPRC, precision_arr, recall_arr, thresholds_arr,
                      threshold_f1, f1_at_threshold.
    """
    if use_decision_function:
        scores = model.decision_function(X_eval)
    else:
        scores = model.predict_proba(X_eval)[:, 1]

    auprc = average_precision_score(y_eval, scores)
    precision_arr, recall_arr, thresholds_arr = precision_recall_curve(y_eval, scores)

    # Umbral que maximiza F1
    f1_scores = np.where(
        (precision_arr[:-1] + recall_arr[:-1]) > 0,
        2 * precision_arr[:-1] * recall_arr[:-1] / (precision_arr[:-1] + recall_arr[:-1]),
        0,
    )
    best_idx = np.argmax(f1_scores)
    threshold_f1 = thresholds_arr[best_idx]
    f1_best = f1_scores[best_idx]

    return {
        "AUPRC": auprc,
        "precision": precision_arr,
        "recall": recall_arr,
        "thresholds": thresholds_arr,
        "threshold_f1": float(threshold_f1),
        "f1_at_threshold": float(f1_best),
        "scores": scores,
    }


def evaluar_en_test(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float,
    use_decision_function: bool = False,
) -> dict:
    """Evaluación completa en TEST con umbral fijo."""
    result = evaluar_modelo(model, X_test, y_test, use_decision_function)

    if use_decision_function:
        scores = model.decision_function(X_test)
    else:
        scores = model.predict_proba(X_test)[:, 1]

    y_pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    result["confusion_matrix"] = cm
    result["classification_report"] = report
    result["y_pred"] = y_pred
    return result


# ══════════════════════════════════════════════════════════════
#  PLOTS
# ══════════════════════════════════════════════════════════════

def plot_heatmap_grilla(
    df_results: pd.DataFrame,
    row_col: str,
    col_col: str,
    val_col: str = "AUPRC",
    title: str = "AUPRC Heatmap",
    fmt: str = ".4f",
    ax=None,
    cmap: str = "YlOrRd",
):
    """Heatmap genérico (ejeY × ejeX → valor)."""
    pivot = df_results.pivot_table(
        index=row_col, columns=col_col, values=val_col, aggfunc="max"
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(pivot, annot=True, fmt=fmt, cmap=cmap, ax=ax,
                linewidths=0.5, linecolor="white")
    ax.set_title(title, fontsize=13, fontweight="bold")
    return ax


def plot_auprc_vs_c(
    df_results: pd.DataFrame,
    group_col: str = "C",
    title: str = "AUPRC vs multiplicador c",
    ax=None,
):
    """Line plot: AUPRC_val vs c, una línea por valor de group_col."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5))

    for gval, grp in df_results.groupby(group_col):
        grp_sorted = grp.sort_values("c")
        ax.plot(grp_sorted["c"], grp_sorted["AUPRC"],
                marker="o", linewidth=2, label=f"{group_col}={gval}")

    ax.set_xlabel("Multiplicador c", fontsize=11)
    ax.set_ylabel("AUPRC (val)", fontsize=11)
    ax.set_xscale("log")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def plot_pr_curve(
    precision: np.ndarray,
    recall: np.ndarray,
    auprc: float,
    label: str = "",
    ax=None,
    color=None,
):
    """Curva Precision-Recall individual."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, linewidth=2,
            label=f"{label} (AUPRC={auprc:.4f})", color=color)
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Curva Precision-Recall", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1.02])
    ax.set_ylim([0, 1.05])
    return ax


def plot_compare_bar(
    model_names: list,
    auprc_vals: list,
    auprc_tests: list,
    title: str = "AUPRC por modelo",
    ax=None,
):
    """Bar chart comparativo VAL vs TEST."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(model_names))
    w = 0.35
    bars1 = ax.bar(x - w/2, auprc_vals, w, label="Val", color="#3498db", alpha=0.8)
    bars2 = ax.bar(x + w/2, auprc_tests, w, label="Test", color="#e74c3c", alpha=0.8)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_ylabel("AUPRC", fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    return ax


# ══════════════════════════════════════════════════════════════
#  REPORTE ASCII
# ══════════════════════════════════════════════════════════════

def generar_reporte_ascii(
    splits_info: dict,
    feat_names: list,
    resultados: dict,
    filepath: str = "reporte_modelos.txt",
) -> str:
    """Genera el reporte ASCII final."""
    lines = []
    sep = "-" * 60

    lines.append(sep)
    lines.append("REPORTE FINAL – FRAUDE (UMAP + HDBSCAN FEATURES)")
    lines.append(sep)
    lines.append("")

    # Datos
    lines.append("Datos:")
    for name in ("train", "val", "test"):
        info = splits_info[name]
        lines.append(f"- {name.capitalize():>5}: N={info['n']:>7,}, "
                      f"fraudes={info['n_fraud']} "
                      f"(π={info['fraud_pct']:.3f}%)")
    lines.append("")

    # Features
    lines.append("Features:")
    lines.append(f"- {feat_names}")
    lines.append("")
    lines.append("Métrica principal: AUPRC (selección en Val)")
    lines.append("Pesos evaluados: w1 = r*c, c in {0.01, 0.1, 1, 5, 10}, w0=1")
    lines.append("")

    lines.append(sep)
    lines.append("RESULTADOS POR MODELO (MEJOR EN VAL)")
    lines.append(sep)
    lines.append("")

    # Por modelo
    all_test = []
    for model_name, res in resultados.items():
        lines.append(f"[{model_name}]")
        for k, v in res.get("best_params", {}).items():
            lines.append(f"- {k}: {v}")
        lines.append(f"- AUPRC_val:  {res['AUPRC_val']:.4f}")
        lines.append(f"- AUPRC_test: {res['AUPRC_test']:.4f}")
        if "notas" in res:
            lines.append(f"- Notas: {res['notas']}")
        lines.append("")
        all_test.append((model_name, res["AUPRC_test"], res["AUPRC_val"]))

    # Comparativa
    lines.append(sep)
    lines.append("COMPARATIVA FINAL")
    lines.append(sep)
    lines.append("")

    all_test.sort(key=lambda x: -x[1])
    for i, (name, atest, aval) in enumerate(all_test, 1):
        lines.append(f"{i}) {name:<15} AUPRC_test={atest:.4f}  "
                      f"(AUPRC_val={aval:.4f})")
    lines.append("")

    winner = all_test[0][0]
    lines.append(f"Modelo ganador: {winner}")
    lines.append(sep)

    text = "\n".join(lines)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Reporte guardado: {filepath}")
    return text
