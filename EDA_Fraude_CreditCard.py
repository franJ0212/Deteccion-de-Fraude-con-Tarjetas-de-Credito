"""
=============================================================================
  EDA · Detección de Fraude con Tarjetas de Crédito
  --------------------------------------------------
  Enfoque: desbalanceo de la variable Class
  Dataset: creditcard.csv  (284 807 txn, 492 fraudes · 0.172 %)
  Variables: Time | V1-V28 (PCA) | Amount | Class (0/1)
=============================================================================
"""

import os, warnings, textwrap
import matplotlib
matplotlib.use("Agg")          # ← backend no interactivo
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from matplotlib.gridspec import GridSpec
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 150,
    "axes.titleweight": "bold",
    "font.family": "sans-serif",
})

OUT_DIR = os.path.join(os.path.dirname(__file__), "figuras_eda")
os.makedirs(OUT_DIR, exist_ok=True)

DATA_PATH = os.path.join(os.path.dirname(__file__), "creditcard.csv")

# ──────────────────────────────────────────────────────────────────────
# 0 · CARGA
# ──────────────────────────────────────────────────────────────────────
print("Cargando datos …")
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")

# ──────────────────────────────────────────────────────────────────────
# 1 · RESUMEN GENERAL
# ──────────────────────────────────────────────────────────────────────
def seccion(titulo: str):
    line = "═" * 70
    print(f"\n{line}\n  {titulo}\n{line}")

seccion("1 · RESUMEN GENERAL")
print(df.info())
print("\nValores nulos por columna:")
print(df.isnull().sum()[df.isnull().sum() > 0] if df.isnull().sum().sum() > 0
      else "  → No hay valores nulos ✓")
print("\nEstadísticos descriptivos (resumen):")
print(df.describe().T[["mean", "std", "min", "50%", "max"]].to_string())

# ──────────────────────────────────────────────────────────────────────
# 2 · ANÁLISIS DE DESBALANCEO DE CLASS
# ──────────────────────────────────────────────────────────────────────
seccion("2 · DESBALANCEO DE CLASS")

counts = df["Class"].value_counts().sort_index()
pcts = df["Class"].value_counts(normalize=True).sort_index() * 100
ratio = counts[0] / counts[1]

print(f"\n  Clase 0 (legítima) : {counts[0]:>10,}  ({pcts[0]:.3f} %)")
print(f"  Clase 1 (fraude)   : {counts[1]:>10,}  ({pcts[1]:.3f} %)")
print(f"  Ratio 0:1          : {ratio:.0f} : 1")

# --- Fig 2a: barras de conteo ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

colors = ["#2ecc71", "#e74c3c"]
labels_cls = ["Legítima (0)", "Fraude (1)"]

bars = axes[0].bar(labels_cls, counts.values, color=colors,
                   edgecolor="white", linewidth=1.2, width=0.55)
for bar, cnt, pct in zip(bars, counts.values, pcts.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.02,
                 f"{cnt:,}\n({pct:.3f} %)", ha="center", va="bottom",
                 fontsize=11, fontweight="bold")
axes[0].set_title("Distribución de Class")
axes[0].set_ylabel("Número de transacciones")
axes[0].set_ylim(0, counts[0] * 1.15)

# --- Fig 2b: pie chart ---
wedges, texts, autotexts = axes[1].pie(
    counts.values, labels=labels_cls, colors=colors, autopct="%1.3f%%",
    startangle=90, explode=(0, 0.12), textprops={"fontsize": 11},
    wedgeprops={"edgecolor": "white", "linewidth": 2})
for at in autotexts:
    at.set_fontweight("bold")
axes[1].set_title("Proporción de Class")

fig.suptitle(f"Desbalanceo de clases  (ratio {ratio:.0f}:1)",
             fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "02_desbalanceo_class.png"),
            bbox_inches="tight")
plt.show()

# ──────────────────────────────────────────────────────────────────────
# 3 · VARIABLE TIME  –  ¿Patrón temporal?
# ──────────────────────────────────────────────────────────────────────
seccion("3 · VARIABLE TIME")

df["Time_hours"] = df["Time"] / 3600  # convertir a horas

print(f"  Rango Time: {df['Time'].min():.0f} s – {df['Time'].max():.0f} s")
print(f"  ≈ {df['Time_hours'].max():.1f} horas  ({df['Time_hours'].max()/24:.1f} días)")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# 3a: histograma general
axes[0, 0].hist(df["Time_hours"], bins=80, color="#3498db",
                edgecolor="white", alpha=0.85)
axes[0, 0].set_title("Distribución de Time (todas las transacciones)")
axes[0, 0].set_xlabel("Horas desde el inicio")
axes[0, 0].set_ylabel("Frecuencia")

# 3b: histogramas separados por clase
for cls, color, label in [(0, "#2ecc71", "Legítima"),
                           (1, "#e74c3c", "Fraude")]:
    subset = df[df["Class"] == cls]
    axes[0, 1].hist(subset["Time_hours"], bins=80, color=color,
                    alpha=0.6, label=label, density=True)
axes[0, 1].set_title("Densidad de Time por clase")
axes[0, 1].set_xlabel("Horas desde el inicio")
axes[0, 1].set_ylabel("Densidad")
axes[0, 1].legend()

# 3c: KDE superpuesto
for cls, color, label in [(0, "#2ecc71", "Legítima"),
                           (1, "#e74c3c", "Fraude")]:
    subset = df[df["Class"] == cls]
    subset["Time_hours"].plot.kde(ax=axes[1, 0], color=color,
                                  label=label, linewidth=2)
axes[1, 0].set_title("KDE de Time por clase")
axes[1, 0].set_xlabel("Horas desde el inicio")
axes[1, 0].set_xlim(0, df["Time_hours"].max())
axes[1, 0].legend()

# 3d: fraudes acumulados en el tiempo
fraud_times = df[df["Class"] == 1]["Time_hours"].sort_values()
axes[1, 1].plot(fraud_times.values, np.arange(1, len(fraud_times) + 1),
                color="#e74c3c", linewidth=2)
axes[1, 1].set_title("Fraudes acumulados en el tiempo")
axes[1, 1].set_xlabel("Horas desde el inicio")
axes[1, 1].set_ylabel("Nº acumulado de fraudes")
axes[1, 1].axhline(len(fraud_times), ls="--", color="gray", alpha=0.5)

fig.suptitle("Análisis temporal (Variable Time)", fontsize=14,
             fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "03_variable_time.png"),
            bbox_inches="tight")
plt.show()

# ──────────────────────────────────────────────────────────────────────
# 4 · VARIABLE AMOUNT
# ──────────────────────────────────────────────────────────────────────
seccion("4 · VARIABLE AMOUNT")

print("\nEstadísticos de Amount por clase:")
print(df.groupby("Class")["Amount"].describe().T.to_string())

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 4a: histograma log
for cls, color, label in [(0, "#2ecc71", "Legítima"),
                           (1, "#e74c3c", "Fraude")]:
    subset = df[df["Class"] == cls]
    axes[0].hist(subset["Amount"].clip(lower=0.01), bins=80, color=color,
                 alpha=0.6, label=label, density=True)
axes[0].set_xscale("log")
axes[0].set_title("Distribución de Amount (escala log)")
axes[0].set_xlabel("Amount (log)")
axes[0].set_ylabel("Densidad")
axes[0].legend()

# 4b: KDE
for cls, color, label in [(0, "#2ecc71", "Legítima"),
                           (1, "#e74c3c", "Fraude")]:
    subset = df[df["Class"] == cls]
    amt = subset["Amount"].clip(lower=0.01)
    np.log10(amt).plot.kde(ax=axes[1], color=color, label=label,
                            linewidth=2)
axes[1].set_title("KDE de log₁₀(Amount) por clase")
axes[1].set_xlabel("log₁₀(Amount)")
axes[1].legend()

# 4c: boxplot
box_data = [df[df["Class"] == 0]["Amount"], df[df["Class"] == 1]["Amount"]]
bp = axes[2].boxplot(box_data, labels=labels_cls, patch_artist=True,
                     widths=0.5, showfliers=True,
                     flierprops=dict(marker=".", markersize=2, alpha=0.3))
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[2].set_title("Boxplot de Amount por clase")
axes[2].set_ylabel("Amount ($)")

fig.suptitle("Análisis de la variable Amount", fontsize=14,
             fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "04_variable_amount.png"),
            bbox_inches="tight")
plt.show()

# ──────────────────────────────────────────────────────────────────────
# 5 · COMPONENTES PCA  (V1 – V28)
# ──────────────────────────────────────────────────────────────────────
seccion("5 · COMPONENTES PCA (V1-V28)")

pca_cols = [f"V{i}" for i in range(1, 29)]

# Diferencia de medias normalizada  (|μ_fraud – μ_legit| / σ_pool)
mean_0 = df[df["Class"] == 0][pca_cols].mean()
mean_1 = df[df["Class"] == 1][pca_cols].mean()
std_pool = df[pca_cols].std()
diff_norm = ((mean_1 - mean_0) / std_pool).abs().sort_values(ascending=False)

print("\nTop 10 componentes PCA por diferencia normalizada de medias:")
print(diff_norm.head(10).to_string())

top_features = diff_norm.head(10).index.tolist()

# 5a: boxplots de las top 10 features
fig, axes = plt.subplots(2, 5, figsize=(22, 9))
axes = axes.ravel()
for i, feat in enumerate(top_features):
    data = [df[df["Class"] == 0][feat], df[df["Class"] == 1][feat]]
    bp = axes[i].boxplot(data, labels=["Legit", "Fraude"],
                         patch_artist=True, widths=0.5, showfliers=False)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[i].set_title(f"{feat}  (Δ={diff_norm[feat]:.2f})", fontsize=10)
    axes[i].tick_params(labelsize=9)

fig.suptitle("Top 10 componentes PCA más discriminantes (sin outliers)",
             fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "05a_top_pca_boxplots.png"),
            bbox_inches="tight")
plt.show()

# 5b: KDE de las top 6 features
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
axes = axes.ravel()
for i, feat in enumerate(top_features[:6]):
    for cls, color, label in [(0, "#2ecc71", "Legítima"),
                               (1, "#e74c3c", "Fraude")]:
        subset = df[df["Class"] == cls][feat]
        subset.plot.kde(ax=axes[i], color=color, label=label, linewidth=2)
    axes[i].set_title(feat, fontsize=11, fontweight="bold")
    axes[i].legend(fontsize=9)

fig.suptitle("KDE de las 6 componentes PCA más discriminantes",
             fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "05b_top_pca_kde.png"),
            bbox_inches="tight")
plt.show()

# 5c: heatmap de correlación V1-V28 (global)
print("\n⏳  Calculando correlaciones …")
fig, axes = plt.subplots(1, 2, figsize=(22, 9))
for ax, cls, title in [(axes[0], 0, "Legítimas (Class=0)"),
                        (axes[1], 1, "Fraudes (Class=1)")]:
    corr = df[df["Class"] == cls][pca_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                ax=ax, square=True, linewidths=0.3,
                cbar_kws={"shrink": 0.7, "label": "Correlación"},
                xticklabels=True, yticklabels=True)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.tick_params(labelsize=7)

fig.suptitle("Heatmap de correlación V1-V28 por clase",
             fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "05c_heatmap_corr_pca.png"),
            bbox_inches="tight")
plt.show()

# ──────────────────────────────────────────────────────────────────────
# 6 · t-SNE  (Visualización 2D)
# ──────────────────────────────────────────────────────────────────────
seccion("6 · VISUALIZACIÓN t-SNE 2D")

# Subsample para que t-SNE sea factible
N_SAMPLE = 10_000
np.random.seed(42)

# Estratificado: tomar todos los fraudes + muestra de legítimas
fraud_df = df[df["Class"] == 1]
legit_sample = df[df["Class"] == 0].sample(n=N_SAMPLE - len(fraud_df),
                                            random_state=42)
sample_df = pd.concat([fraud_df, legit_sample]).sample(frac=1, random_state=42)

feature_cols = pca_cols + ["Amount"]
X_sample = StandardScaler().fit_transform(sample_df[feature_cols])
y_sample = sample_df["Class"].values

print(f"  Muestra para t-SNE: {len(sample_df):,} transacciones "
      f"({len(fraud_df)} fraudes + {N_SAMPLE - len(fraud_df)} legítimas)")
print("⏳  Ejecutando t-SNE (esto puede tardar ~1-2 min) …")

tsne = TSNE(n_components=2, random_state=42, perplexity=30,
            n_iter=1000, learning_rate="auto", init="pca")
X_2d = tsne.fit_transform(X_sample)

fig, ax = plt.subplots(figsize=(12, 9))

# Primero legítimas (fondo)
mask_0 = y_sample == 0
ax.scatter(X_2d[mask_0, 0], X_2d[mask_0, 1], c="#2ecc71", alpha=0.25,
           s=8, label="Legítima", edgecolors="none")
# Fraudes encima
mask_1 = y_sample == 1
ax.scatter(X_2d[mask_1, 0], X_2d[mask_1, 1], c="#e74c3c", alpha=0.85,
           s=25, label="Fraude", edgecolors="black", linewidths=0.3,
           zorder=5)

ax.set_title("t-SNE 2D – Separabilidad de clases", fontsize=14,
             fontweight="bold")
ax.set_xlabel("t-SNE dim 1")
ax.set_ylabel("t-SNE dim 2")
ax.legend(fontsize=11, loc="upper right")
ax.set_xticks([])
ax.set_yticks([])

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "06_tsne_2d.png"), bbox_inches="tight")
plt.show()

# ──────────────────────────────────────────────────────────────────────
# 7 · RESUMEN Y CONCLUSIONES
# ──────────────────────────────────────────────────────────────────────
seccion("7 · RESUMEN Y CONCLUSIONES")

summary = f"""
HALLAZGOS CLAVE
───────────────
1. DESBALANCEO EXTREMO
   • Solo {counts[1]} fraudes de {len(df):,} txn → {pcts[1]:.3f} %
   • Ratio {ratio:.0f}:1
   • Métricas como accuracy son engañosas; usar AUPRC / F1

2. VARIABLE TIME
   • El dataset cubre ~{df['Time_hours'].max():.0f} h (~2 días)
   • Ambas clases muestran un patrón cíclico similar (picos diurnos,
     valles nocturnos)
   • Los fraudes se distribuyen de forma relativamente uniforme
     → NO se detecta un patrón temporal fuerte diferencial

3. VARIABLE AMOUNT
   • Las transacciones fraudulentas tienden a montos menores
     (mediana fraude: ${df[df['Class']==1]['Amount'].median():.2f}
      vs legítima: ${df[df['Class']==0]['Amount'].median():.2f})
   • Colas pesadas en ambas clases

4. COMPONENTES PCA
   • V14, V17, V12, V10, V16 muestran la mayor separación entre clases
   • Las correlaciones entre componentes difieren claramente por clase
   • Esto confirma que PCA capturó señal discriminante

5. t-SNE
   • Se observan clusters parcialmente separables de fraudes
   • Algunos fraudes se mezclan con legítimas → no trivialmente separable

RECOMENDACIONES PARA MODELADO
─────────────────────────────
• Aplicar técnicas de re-muestreo: SMOTE, undersampling, o ambos
• Usar modelos robustos a desbalanceo (XGBoost con scale_pos_weight,
  LightGBM con is_unbalance, etc.)
• Evaluar con AUPRC, Recall, Precision, F1 (NO accuracy)
• Considerar cost-sensitive learning dado el dominio
"""
print(summary)

# ─── Guardar resumen en archivo ───
with open(os.path.join(OUT_DIR, "resumen_eda.txt"), "w", encoding="utf-8") as f:
    f.write(summary)

# Limpiar columna temporal
df.drop(columns=["Time_hours"], inplace=True, errors="ignore")

print(f"\n Figuras guardadas en: {OUT_DIR}")
print("EDA completo.")
