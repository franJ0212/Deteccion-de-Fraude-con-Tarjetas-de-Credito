# Detección de Fraude con Tarjetas de Crédito

Análisis completo de detección de fraude sobre el dataset `creditcard.csv` (284,807 transacciones, 492 fraudes — **0.172%**). Incluye EDA, reducción de dimensionalidad con UMAP, clusterización de fraudes con HDBSCAN, y comparativa de 4 modelos supervisados.

---

## Resultados

### Modelo ganador: **SVM RBF** — AUPRC = 0.8692

| # | Modelo            | AUPRC (Val) |   AUPRC (Test)   | Parámetros clave          |
| - | ----------------- | :---------: | :--------------: | -------------------------- |
| 1 | **SVM RBF** |   0.9060   | **0.8692** | C=1, γ=0.1, w₁=578.5     |
| 2 | XGBoost           |   0.8511   |      0.8187      | depth=3, lr=0.05, w₁=57.9 |
| 3 | Logística        |   0.7578   |      0.7844      | C=0.1, w₁=5785.5          |
| 4 | MLP Focal         |   0.8886   |      0.7718      | α=0.75, γ=1, units=32    |

> **Métrica:** AUPRC (Area Under Precision-Recall Curve), selección en validación. Accuracy no es informativa con 0.172% de fraude.

### AUPRC por modelo (Val vs Test)

![AUPRC por modelo](figuras_modelos/compare_auprc_bar_test.png)

### Curvas Precision-Recall (Test)

![Curvas PR](figuras_modelos/compare_pr_curves_test.png)

---

## Representación en baja dimensionalidad

Para visualizar la separabilidad entre clases, se proyectaron las 29 features originales (V1–V28 + Amount) a 2 dimensiones usando **t-SNE** y **UMAP**.

### t-SNE (perplexity=30, muestra de 10k)

![t-SNE 2D](figuras_eda/06_tsne_2d.png)

- Los fraudes (rojo) forman **clusters parcialmente separables** del fondo de transacciones legítimas.
- Algunos fraudes se mezclan con legítimas → la separación **no es trivial**, lo que justifica el uso de modelos supervisados con pesos agresivos.

### UMAP (n_neighbors=15, min_dist=0.1)

![UMAP 2D](figuras_eda/06_umap_2d.png)

- UMAP preserva mejor la **estructura global** que t-SNE, mostrando agrupaciones más definidas.
- Los embeddings UMAP (Z1, Z2) se usan directamente como **features de entrada** para los modelos supervisados, junto con los subtypes de HDBSCAN aplicados sobre este espacio.

> **Decisión de diseño:** Se eligió UMAP sobre t-SNE como base del pipeline porque UMAP permite `transform()` sobre datos nuevos (val/test), mientras que t-SNE requiere re-ajustar con todos los datos.

---

## Metodología

![Metodología](graph.png)

### Datos

| Split |       N | Fraudes |     π |
| ----- | ------: | ------: | -----: |
| Train | 199,364 |     344 | 0.173% |
| Val   |  42,721 |      74 | 0.173% |
| Test  |  42,722 |      74 | 0.173% |

### Features (8 total)

| Tipo         | Features                    | Descripción                  |
| ------------ | --------------------------- | ----------------------------- |
| Continuas    | `Z1`, `Z2`              | Embedding UMAP 2D             |
| Continua     | `strength`                | Fuerza de pertenencia HDBSCAN |
| Categóricas | `is_subtype_{-1,0,1,2,3}` | Dummies de cluster HDBSCAN    |

### Esquema de pesos

Se evaluaron 5 multiplicadores `c` sobre el ratio natural `r = n₀/n₁ = 578.5`:

|    c | w₁ = c × r | Efecto                    |
| ---: | -----------: | ------------------------- |
| 0.01 |          5.8 | Casi no penaliza FN       |
|  0.1 |         57.9 | Penalización leve        |
|    1 |        578.5 | Ratio clásico            |
|    5 |      2,892.7 | Fuerte énfasis en recall |
|   10 |      5,785.5 | Extremo (recall agresivo) |

### Modelos evaluados

| Modelo                     | Corridas | Mecanismo de peso    |
| -------------------------- | :------: | -------------------- |
| Regresión Logística (L2) |    15    | `sample_weight`    |
| XGBoost (early stopping)   |    40    | `scale_pos_weight` |
| SVM RBF (subsampled 30k)   |    20    | `class_weight`     |
| MLP + Focal Loss (Keras)   |    8    | α, γ en Focal Loss |

**Total: 83 corridas**, selección por AUPRC en validación.

---

## Estructura del proyecto

### Notebooks (ejecutar en orden)

| # | Notebook                        | Descripción                                                               |
| - | ------------------------------- | -------------------------------------------------------------------------- |
| 1 | `EDA_Fraude_CreditCard.ipynb` | Análisis exploratorio: desbalanceo, Time, Amount, PCA, t-SNE              |
| 2 | `Pipeline_UMAP_HDBSCAN.ipynb` | Splits → Scaler → UMAP → HDBSCAN → subtypes →`pipeline_data.pkl`    |
| 3 | `Modelado_Fraude.ipynb`       | Features finales, pesos, grillas de 4 modelos →`resultados_grillas.pkl` |
| 4 | `Comparativa_Modelos.ipynb`   | Re-entrena mejores en TEST, comparativa, reporte ASCII                     |

### Módulos Python

| Archivo              | Propósito                                                       |
| -------------------- | ---------------------------------------------------------------- |
| `util_prep.py`     | Splits, scaler, UMAP, HDBSCAN, subtype assignment, PKL           |
| `utils_modelos.py` | Features (dummies + escalado), evaluación AUPRC, plots, reporte |
| `modelos.py`       | Grid runners: Logística, XGBoost, SVM, MLP-Focal                |
| `landmark.py`      | Muestreo representativo (landmarking)                            |

### Scripts auxiliares

| Archivo                      | Propósito                                       |
| ---------------------------- | ------------------------------------------------ |
| `EDA_Fraude_CreditCard.py` | Script standalone del EDA (versión no-notebook) |

### Datos y artefactos

| Archivo                    | Descripción                                         |
| -------------------------- | ---------------------------------------------------- |
| `creditcard.csv`         | Dataset original (150 MB, 284,807 filas)             |
| `pipeline_data.pkl`      | Splits + UMAP embeddings + HDBSCAN subtypes (~49 MB) |
| `resultados_grillas.pkl` | DataFrames con resultados de las 83 corridas (~2 MB) |
| `reporte_modelos.txt`    | Reporte ASCII con resultados finales                 |

### Carpetas de figuras

| Carpeta              | Contenido                                                       |
| -------------------- | --------------------------------------------------------------- |
| `figuras_eda/`     | Gráficos del EDA (desbalanceo, time, amount, PCA, t-SNE, UMAP) |
| `figuras_modelos/` | Heatmaps de grilla, PR curves, bar chart comparativo            |

---

## Requisitos

```
python >= 3.11
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
umap-learn
hdbscan
tensorflow >= 2.18
```

## Ejecución rápida

```bash
# 1. EDA (opcional, solo visualización)
jupyter notebook EDA_Fraude_CreditCard.ipynb

# 2. Pipeline de features
jupyter notebook Pipeline_UMAP_HDBSCAN.ipynb

# 3. Entrenamiento de modelos
jupyter notebook Modelado_Fraude.ipynb

# 4. Comparativa final
jupyter notebook Comparativa_Modelos.ipynb
```

---

## Fuente del dataset

[Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/whenamancodes/fraud-detection/data)

Dataset original de transacciones con tarjeta de crédito realizadas en septiembre 2013 por titulares europeos. Las features V1–V28 son el resultado de una transformación PCA (los datos originales no están disponibles por confidencialidad).
