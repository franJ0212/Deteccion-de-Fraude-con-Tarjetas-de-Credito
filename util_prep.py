"""
util_prep.py
────────────
Funciones auxiliares para el pipeline:
  Splits → Scaler → UMAP → HDBSCAN → Subtype → PKL
"""

import numpy as np
import pandas as pd
import pickle, os, time
from typing import Dict, Tuple, Optional, Any

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import umap
import hdbscan


# ══════════════════════════════════════════════════════════════
#  ETAPA 0 ─ SPLITS
# ══════════════════════════════════════════════════════════════

def construir_splits(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Split estratificado en Train / Val / Test.

    Proporción por defecto: 70 / 15 / 15.
    Retorna dict con idx_train, idx_val, idx_test.
    """
    indices = np.arange(len(y))

    # Primer split: train+val vs test
    idx_trainval, idx_test = train_test_split(
        indices, test_size=test_size,
        stratify=y, random_state=random_state,
    )

    # Segundo split: train vs val  (val_size relativo al restante)
    relative_val = val_size / (1 - test_size)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=relative_val,
        stratify=y[idx_trainval], random_state=random_state,
    )

    print(f"  Train : {len(idx_train):>7,}  "
          f"(fraudes: {y[idx_train].sum():>4.0f}  "
          f"· {y[idx_train].mean()*100:.3f}%)")
    print(f"  Val   : {len(idx_val):>7,}  "
          f"(fraudes: {y[idx_val].sum():>4.0f}  "
          f"· {y[idx_val].mean()*100:.3f}%)")
    print(f"  Test  : {len(idx_test):>7,}  "
          f"(fraudes: {y[idx_test].sum():>4.0f}  "
          f"· {y[idx_test].mean()*100:.3f}%)")

    return {
        "idx_train": idx_train,
        "idx_val":   idx_val,
        "idx_test":  idx_test,
    }


# ══════════════════════════════════════════════════════════════
#  ETAPA 1 ─ SCALER
# ══════════════════════════════════════════════════════════════

def fit_transform_scaler(
    X: np.ndarray,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit StandardScaler SOLO en train, transform en los tres splits.
    """
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X[idx_train])
    Xva = scaler.transform(X[idx_val])
    Xte = scaler.transform(X[idx_test])
    print(f"  Scaler fit en {len(idx_train):,} muestras "
          f"({X.shape[1]} features)")
    return Xtr, Xva, Xte, scaler


# ══════════════════════════════════════════════════════════════
#  ETAPA 2 ─ SUBMUESTREO PARA UMAP FIT
# ══════════════════════════════════════════════════════════════

def submuestreo_umap(
    Xtr: np.ndarray,
    y_train: np.ndarray,
    n_legit: int = 30_000,
    random_state: int = 42,
) -> np.ndarray:
    """
    Todos los fraudes de train + submuestra de legítimas.
    Retorna X_fit_umap.
    """
    idx_fraud = np.where(y_train == 1)[0]
    idx_legit = np.where(y_train == 0)[0]

    rng = np.random.RandomState(random_state)
    n_legit = min(n_legit, len(idx_legit))
    idx_legit_sub = rng.choice(idx_legit, size=n_legit, replace=False)

    idx_fit = np.concatenate([idx_fraud, idx_legit_sub])
    rng.shuffle(idx_fit)

    X_fit = Xtr[idx_fit]
    n_f = len(idx_fraud)
    n_l = len(idx_legit_sub)
    print(f"  Submuestra UMAP fit: {len(X_fit):,} "
          f"({n_f} fraudes + {n_l:,} legítimas)")
    return X_fit


# ══════════════════════════════════════════════════════════════
#  ETAPA 3 ─ UMAP
# ══════════════════════════════════════════════════════════════

def entrenar_umap(
    X_fit: np.ndarray,
    Xtr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "euclidean",
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """
    Fit UMAP en X_fit (submuestra de train),
    transform en los tres splits completos.
    """
    print(f"  Entrenando UMAP (n_components={n_components}, "
          f"n_neighbors={n_neighbors}, min_dist={min_dist})...")
    t0 = time.time()

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
    )
    reducer.fit(X_fit)
    t_fit = time.time() - t0
    print(f"    Fit completado en {t_fit:.1f}s")

    print("  Transformando splits...")
    t0 = time.time()
    Z_train = reducer.transform(Xtr)
    Z_val   = reducer.transform(Xva)
    Z_test  = reducer.transform(Xte)
    t_tr = time.time() - t0
    print(f"    Transform completado en {t_tr:.1f}s")

    return Z_train, Z_val, Z_test, reducer


# ══════════════════════════════════════════════════════════════
#  ETAPA 4 ─ HDBSCAN (solo fraudes train)
# ══════════════════════════════════════════════════════════════

def entrenar_hdbscan(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    min_cluster_size: int = 15,
    min_samples: int = 5,
) -> Tuple[Any, np.ndarray, int]:
    """
    Fit HDBSCAN solo en fraudes de train.
    Retorna (modelo, labels_fraudes_train, cluster_A_id).
    """
    Ztr_fraud = Z_train[y_train == 1]
    print(f"  HDBSCAN fit en {len(Ztr_fraud)} fraudes de train...")

    hdb = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        prediction_data=True,
    )
    hdb.fit(Ztr_fraud)

    labels = hdb.labels_
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()

    print(f"    Clusters encontrados: {n_clusters}")
    print(f"    Puntos de ruido:      {n_noise}")

    # Cluster A = el más grande (excluyendo ruido -1)
    if n_clusters > 0:
        from collections import Counter
        counts = Counter(l for l in labels if l >= 0)
        cluster_A_id = counts.most_common(1)[0][0]
        print(f"    Cluster A (mayor):    {cluster_A_id} "
              f"({counts[cluster_A_id]} miembros)")
    else:
        cluster_A_id = -1
        print("    ADVERTENCIA: no se encontró ningún cluster válido")

    # Resumen por cluster
    for cid in sorted(set(labels)):
        tag = "ruido" if cid == -1 else f"cluster {cid}"
        cnt = (labels == cid).sum()
        print(f"      {tag:>12}: {cnt}")

    return hdb, labels, cluster_A_id


# ══════════════════════════════════════════════════════════════
#  ETAPA 5 ─ ASIGNACIÓN DE SUBTYPE
# ══════════════════════════════════════════════════════════════

def asignar_subtypes_train(
    y_train: np.ndarray,
    labels_fraud_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Asigna subtype y strength para TRAIN.
    Convención:
      y=0 → subtype = -2
      y=1 + ruido → subtype = -1
      y=1 + cluster k → subtype = k
    """
    subtype = np.full(len(y_train), -2, dtype=int)
    strength = np.zeros(len(y_train), dtype=float)

    fraud_mask = y_train == 1
    subtype[fraud_mask] = labels_fraud_train
    strength[fraud_mask] = 1.0

    return subtype, strength


def asignar_subtypes_nuevos(
    hdb_model: Any,
    Z_split: np.ndarray,
    y_split: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Asigna subtype y strength para VAL o TEST usando
    hdbscan.approximate_predict (opción preferida).

    Convención:
      y=0 → subtype = -2, strength = 0
      y=1 → approximate_predict → label, strength
    """
    subtype = np.full(len(y_split), -2, dtype=int)
    strength = np.zeros(len(y_split), dtype=float)

    fraud_mask = y_split == 1
    if fraud_mask.sum() == 0:
        return subtype, strength

    Z_fraud = Z_split[fraud_mask]

    labels_new, strengths_new = hdbscan.approximate_predict(
        hdb_model, Z_fraud
    )

    subtype[fraud_mask] = labels_new
    strength[fraud_mask] = strengths_new

    # Resumen
    from collections import Counter
    counts = Counter(int(l) for l in labels_new)
    print(f"    approximate_predict: {len(Z_fraud)} fraudes → {dict(counts)}")

    return subtype, strength


# ══════════════════════════════════════════════════════════════
#  ETAPA 6 ─ EMPAQUETAR Y GUARDAR PKL
# ══════════════════════════════════════════════════════════════

def empaquetar_pkl(
    scaler: StandardScaler,
    umap_model: Any,
    hdb_model: Any,
    cluster_A_id: int,
    Z_train: np.ndarray, y_train: np.ndarray,
    subtype_train: np.ndarray, strength_train: np.ndarray,
    idx_train: np.ndarray,
    Z_val: np.ndarray, y_val: np.ndarray,
    subtype_val: np.ndarray, strength_val: np.ndarray,
    idx_val: np.ndarray,
    Z_test: np.ndarray, y_test: np.ndarray,
    subtype_test: np.ndarray, strength_test: np.ndarray,
    idx_test: np.ndarray,
    umap_params: dict,
    hdbscan_params: dict,
    filepath: str = "pipeline_data.pkl",
) -> str:
    """Empaqueta todo en un único PKL."""

    paquete = {
        "objects": {
            "scaler": scaler,
            "umap": umap_model,
            "hdbscan": hdb_model,
        },
        "splits": {
            "train": {
                "Z": Z_train,
                "y": y_train,
                "subtype": subtype_train,
                "strength": strength_train,
                "idx": idx_train,
            },
            "val": {
                "Z": Z_val,
                "y": y_val,
                "subtype": subtype_val,
                "strength": strength_val,
                "idx": idx_val,
            },
            "test": {
                "Z": Z_test,
                "y": y_test,
                "subtype": subtype_test,
                "strength": strength_test,
                "idx": idx_test,
            },
        },
        "meta": {
            "embedding_dim": Z_train.shape[1],
            "umap_params": umap_params,
            "hdbscan_params": hdbscan_params,
            "cluster_A_id": cluster_A_id,
        },
    }

    with open(filepath, "wb") as f:
        pickle.dump(paquete, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = os.path.getsize(filepath) / 1024 / 1024
    print(f"  PKL guardado: {filepath}  ({size_mb:.1f} MB)")
    return filepath


def cargar_pkl(filepath: str = "pipeline_data.pkl") -> dict:
    """Carga y retorna el paquete completo."""
    with open(filepath, "rb") as f:
        return pickle.load(f)


# ══════════════════════════════════════════════════════════════
#  VISUALIZACIÓN RÁPIDA
# ══════════════════════════════════════════════════════════════

def plot_umap_embedding(
    Z: np.ndarray,
    y: np.ndarray,
    subtype: Optional[np.ndarray] = None,
    title: str = "UMAP Embedding",
    ax=None,
):
    """Scatter coloreado por clase (y opcionalmente subtype para fraudes)."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 9))

    # Legítimas (fondo)
    mask0 = y == 0
    ax.scatter(Z[mask0, 0], Z[mask0, 1],
               c="#2ecc71", s=4, alpha=0.15,
               edgecolors="none", label="Legítima")

    # Fraudes
    mask1 = y == 1
    if subtype is not None:
        # Colorear por subtype
        fraud_subtypes = subtype[mask1]
        unique_st = sorted(set(fraud_subtypes))
        cmap = plt.cm.Set1
        for i, st in enumerate(unique_st):
            st_mask = fraud_subtypes == st
            label = f"Fraude ruido" if st == -1 else f"Fraude cluster {st}"
            color = "gray" if st == -1 else cmap(i / max(len(unique_st), 1))
            ax.scatter(Z[mask1, 0][st_mask], Z[mask1, 1][st_mask],
                       c=[color], s=20, alpha=0.8,
                       edgecolors="black", linewidths=0.3,
                       label=label, zorder=5)
    else:
        ax.scatter(Z[mask1, 0], Z[mask1, 1],
                   c="#e74c3c", s=20, alpha=0.8,
                   edgecolors="black", linewidths=0.3,
                   label="Fraude", zorder=5)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("UMAP dim 1")
    ax.set_ylabel("UMAP dim 2")
    ax.legend(fontsize=9, loc="best", markerscale=2)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax
