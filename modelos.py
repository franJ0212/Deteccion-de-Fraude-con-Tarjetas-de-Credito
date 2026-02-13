"""
modelos.py
──────────
Grid-search runners por modelo.
Cada función retorna un DataFrame con resultados + lista de modelos entrenados.
"""

import time, warnings
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import xgboost as xgb

from utils_modelos import (
    C_VALUES, sample_weights, evaluar_modelo,
)

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════
#  3.A  REGRESIÓN LOGÍSTICA
# ══════════════════════════════════════════════════════════════

def grid_logistica(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    r: float,
    C_grid: list = None,
    c_values: list = None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Grilla: C × multiplicador c.
    Retorna (df_results, best_models{c: model}).
    """
    if C_grid is None:
        C_grid = [0.1, 1, 10]
    if c_values is None:
        c_values = C_VALUES

    total = len(C_grid) * len(c_values)
    records = []
    best_models = {}
    best_auprc = -1

    print(f"LOGÍSTICA: {total} corridas")
    print(f"  C_grid={C_grid},  c_values={c_values}")

    for i, (C, c) in enumerate(
        [(C, c) for C in C_grid for c in c_values], 1
    ):
        w1 = c * r
        sw = sample_weights(y_train, w1)

        t0 = time.time()
        model = LogisticRegression(
            C=C, penalty="l2", solver="lbfgs",
            max_iter=1000, random_state=42,
        )
        model.fit(X_train, y_train, sample_weight=sw)
        t_train = time.time() - t0

        result = evaluar_modelo(model, X_val, y_val)

        rec = {
            "model": "Logistica",
            "C": C, "c": c, "w1": w1,
            "AUPRC": result["AUPRC"],
            "threshold_f1": result["threshold_f1"],
            "f1_at_threshold": result["f1_at_threshold"],
            "time_s": t_train,
        }
        records.append(rec)

        if result["AUPRC"] > best_auprc:
            best_auprc = result["AUPRC"]
            best_models["best"] = {
                "model": model, "C": C, "c": c, "w1": w1,
                "result": result,
            }

        print(f"  [{i:>2}/{total}] C={C:<4}  c={c:<5}  w1={w1:>8.1f}  "
              f"AUPRC={result['AUPRC']:.4f}  ({t_train:.1f}s)")

    df = pd.DataFrame(records)
    print(f"\n  Mejor: C={best_models['best']['C']}, "
          f"c={best_models['best']['c']}, "
          f"AUPRC={best_auprc:.4f}")
    return df, best_models


# ══════════════════════════════════════════════════════════════
#  3.B  XGBOOST
# ══════════════════════════════════════════════════════════════

def grid_xgboost(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    r: float,
    c_values: list = None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Grilla: max_depth × learning_rate × min_child_weight × c.
    Early stopping en val.
    """
    if c_values is None:
        c_values = C_VALUES

    depth_grid = [3, 5]
    lr_grid = [0.05, 0.10]
    mcw_grid = [1, 5]

    configs = [
        (d, lr, mcw)
        for d in depth_grid for lr in lr_grid for mcw in mcw_grid
    ]
    total = len(configs) * len(c_values)

    records = []
    best_models = {}
    best_auprc = -1

    print(f"XGBOOST: {total} corridas (early stopping)")

    for i, ((depth, lr, mcw), c) in enumerate(
        [(cfg, c) for cfg in configs for c in c_values], 1
    ):
        spw = c * r
        t0 = time.time()

        model = xgb.XGBClassifier(
            max_depth=depth,
            learning_rate=lr,
            min_child_weight=mcw,
            subsample=0.8,
            colsample_bytree=0.8,
            n_estimators=3000,
            scale_pos_weight=spw,
            eval_metric="aucpr",
            early_stopping_rounds=50,
            random_state=42,
            verbosity=0,
            use_label_encoder=False,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        t_train = time.time() - t0
        best_iter = model.best_iteration

        result = evaluar_modelo(model, X_val, y_val)

        rec = {
            "model": "XGBoost",
            "max_depth": depth, "lr": lr, "min_child_weight": mcw,
            "c": c, "w1": spw,
            "best_iter": best_iter,
            "AUPRC": result["AUPRC"],
            "threshold_f1": result["threshold_f1"],
            "f1_at_threshold": result["f1_at_threshold"],
            "time_s": t_train,
        }
        records.append(rec)

        if result["AUPRC"] > best_auprc:
            best_auprc = result["AUPRC"]
            best_models["best"] = {
                "model": model,
                "max_depth": depth, "lr": lr, "min_child_weight": mcw,
                "c": c, "w1": spw, "best_iter": best_iter,
                "result": result,
            }

        print(f"  [{i:>2}/{total}] d={depth} lr={lr:.2f} mcw={mcw} "
              f"c={c:<5} spw={spw:>8.1f}  "
              f"AUPRC={result['AUPRC']:.4f}  "
              f"iter={best_iter:>4}  ({t_train:.1f}s)")

    df = pd.DataFrame(records)
    b = best_models["best"]
    print(f"\n  Mejor: d={b['max_depth']} lr={b['lr']} mcw={b['min_child_weight']} "
          f"c={b['c']} AUPRC={best_auprc:.4f}")
    return df, best_models


# ══════════════════════════════════════════════════════════════
#  3.C  SVM RBF
# ══════════════════════════════════════════════════════════════

def grid_svm(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    r: float,
    c_values: list = None,
    subsample_train: int = None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Grilla: C × gamma × c.
    Si subsample_train se especifica, usa submuestra de train.
    """
    if c_values is None:
        c_values = C_VALUES

    C_grid = [1, 10]
    gamma_grid = ["scale", 0.1]
    configs = [(C, g) for C in C_grid for g in gamma_grid]
    total = len(configs) * len(c_values)

    # Subsample si se pide
    if subsample_train is not None and subsample_train < len(y_train):
        rng = np.random.RandomState(42)
        # Mantener todos los fraudes
        idx_f = np.where(y_train == 1)[0]
        idx_l = np.where(y_train == 0)[0]
        n_legit = min(subsample_train - len(idx_f), len(idx_l))
        idx_l_sub = rng.choice(idx_l, size=n_legit, replace=False)
        idx_sub = np.sort(np.concatenate([idx_f, idx_l_sub]))
        X_tr = X_train[idx_sub]
        y_tr = y_train[idx_sub]
        print(f"  SVM subsample: {len(y_tr):,} "
              f"({int(y_tr.sum())} fraudes + {len(y_tr)-int(y_tr.sum()):,} legit)")
    else:
        X_tr = X_train
        y_tr = y_train

    records = []
    best_models = {}
    best_auprc = -1

    print(f"SVM RBF: {total} corridas")

    for i, ((C, gamma), c) in enumerate(
        [(cfg, c) for cfg in configs for c in c_values], 1
    ):
        w1 = c * r
        t0 = time.time()

        model = SVC(
            C=C, gamma=gamma, kernel="rbf",
            class_weight={0: 1, 1: w1},
            probability=True,
            random_state=42,
        )
        model.fit(X_tr, y_tr)
        t_train = time.time() - t0

        result = evaluar_modelo(model, X_val, y_val)

        rec = {
            "model": "SVM",
            "C_svm": C, "gamma": str(gamma),
            "c": c, "w1": w1,
            "AUPRC": result["AUPRC"],
            "threshold_f1": result["threshold_f1"],
            "f1_at_threshold": result["f1_at_threshold"],
            "time_s": t_train,
        }
        records.append(rec)

        if result["AUPRC"] > best_auprc:
            best_auprc = result["AUPRC"]
            best_models["best"] = {
                "model": model, "C_svm": C, "gamma": gamma,
                "c": c, "w1": w1, "result": result,
            }

        print(f"  [{i:>2}/{total}] C={C:<3} γ={str(gamma):<6} "
              f"c={c:<5} w1={w1:>8.1f}  "
              f"AUPRC={result['AUPRC']:.4f}  ({t_train:.1f}s)")

    df = pd.DataFrame(records)
    b = best_models["best"]
    print(f"\n  Mejor: C={b['C_svm']} γ={b['gamma']} "
          f"c={b['c']} AUPRC={best_auprc:.4f}")
    return df, best_models


# ══════════════════════════════════════════════════════════════
#  3.D  MLP + FOCAL LOSS (Keras)
# ══════════════════════════════════════════════════════════════

def _build_focal_loss(alpha: float, gamma: float):
    """Factory de focal loss para Keras."""
    import tensorflow as tf

    def focal_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        # Binary focal loss
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        loss = -alpha_t * tf.pow(1 - p_t, gamma) * tf.math.log(p_t)
        return tf.reduce_mean(loss)

    return focal_loss


def _build_mlp(n_features: int, hidden_units: int, alpha: float, gamma: float):
    """Construye y compila un MLP simple con focal loss."""
    import tensorflow as tf

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(hidden_units, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(hidden_units // 2, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=_build_focal_loss(alpha, gamma),
        metrics=[tf.keras.metrics.AUC(curve="PR", name="auprc")],
    )
    return model


def grid_mlp_focal(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
) -> Tuple[pd.DataFrame, dict]:
    """
    Grilla: alpha × gamma × hidden_units.
    Early stopping con patience=10.
    """
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")

    alpha_grid = [0.75, 0.90]
    gamma_grid = [1, 2]
    units_grid = [32, 64]

    configs = [
        (a, g, u)
        for a in alpha_grid for g in gamma_grid for u in units_grid
    ]
    total = len(configs)

    records = []
    best_models = {}
    best_auprc = -1

    print(f"MLP FOCAL: {total} corridas")

    for i, (alpha, gamma, units) in enumerate(configs, 1):
        t0 = time.time()

        tf.random.set_seed(42)
        np.random.seed(42)

        model = _build_mlp(X_train.shape[1], units, alpha, gamma)

        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_auprc", patience=10, mode="max",
            restore_best_weights=True,
        )

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=200, batch_size=512,
            callbacks=[early_stop],
            verbose=0,
        )
        t_train = time.time() - t0

        best_epoch = np.argmax(history.history["val_auprc"]) + 1

        # Evaluar con sklearn AUPRC
        scores = model.predict(X_val, verbose=0).ravel()
        from sklearn.metrics import average_precision_score, precision_recall_curve
        auprc = average_precision_score(y_val, scores)
        prec, rec, thrs = precision_recall_curve(y_val, scores)
        f1s = np.where(
            (prec[:-1] + rec[:-1]) > 0,
            2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1]), 0
        )
        best_f1_idx = np.argmax(f1s)

        rec_dict = {
            "model": "MLP_Focal",
            "alpha": alpha, "gamma_focal": gamma, "units": units,
            "c": None, "w1": None,
            "best_epoch": best_epoch,
            "AUPRC": auprc,
            "threshold_f1": float(thrs[best_f1_idx]),
            "f1_at_threshold": float(f1s[best_f1_idx]),
            "time_s": t_train,
        }
        records.append(rec_dict)

        if auprc > best_auprc:
            best_auprc = auprc
            # Save weights (not full model to avoid serialization issues)
            weights = model.get_weights()
            best_models["best"] = {
                "weights": weights,
                "alpha": alpha, "gamma_focal": gamma, "units": units,
                "best_epoch": best_epoch,
                "history": history.history,
                "result": {
                    "AUPRC": auprc,
                    "precision": prec,
                    "recall": rec,
                    "thresholds": thrs,
                    "threshold_f1": float(thrs[best_f1_idx]),
                    "f1_at_threshold": float(f1s[best_f1_idx]),
                    "scores": scores,
                },
            }

        print(f"  [{i:>2}/{total}] α={alpha:.2f} γ={gamma} u={units:>2}  "
              f"AUPRC={auprc:.4f}  epoch={best_epoch:>3}  ({t_train:.1f}s)")

    df = pd.DataFrame(records)
    b = best_models["best"]
    print(f"\n  Mejor: α={b['alpha']} γ={b['gamma_focal']} "
          f"u={b['units']} AUPRC={best_auprc:.4f}")
    return df, best_models


def retrain_mlp_focal(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    alpha: float, gamma: float, units: int,
    epochs: int = 200,
) -> Tuple[Any, dict]:
    """Re-entrena MLP focal con los mejores params y evalúa en test."""
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    tf.random.set_seed(42)
    np.random.seed(42)

    model = _build_mlp(X_train.shape[1], units, alpha, gamma)

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_auprc", patience=10, mode="max",
        restore_best_weights=True,
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs, batch_size=512,
        callbacks=[early_stop],
        verbose=0,
    )

    scores = model.predict(X_test, verbose=0).ravel()
    from sklearn.metrics import average_precision_score, precision_recall_curve
    auprc = average_precision_score(y_test, scores)
    prec, rec, thrs = precision_recall_curve(y_test, scores)
    f1s = np.where(
        (prec[:-1] + rec[:-1]) > 0,
        2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1]), 0
    )
    best_f1_idx = np.argmax(f1s)

    result = {
        "AUPRC": auprc,
        "precision": prec,
        "recall": rec,
        "thresholds": thrs,
        "threshold_f1": float(thrs[best_f1_idx]),
        "scores": scores,
    }
    return model, result
