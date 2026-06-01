"""
src/sentiment.py
----------------
Analyse de sentiment sur le corpus avec un modèle BERT pré-entraîné
(fine-tuné sur tweets tech — cardiffnlp/twitter-roberta-base-sentiment).

Produit :
  1. Sentiments prédits par post         (unified_clean.csv mis à jour)
  2. Distribution globale du sentiment   (sentiment_distribution.png)
  3. Sentiment par source                (sentiment_by_source.png)
  4. Sentiment par cluster BERT          (sentiment_by_cluster.png)
  5. Évolution du sentiment dans le temps(sentiment_over_time.png)
  6. Top posts positifs / négatifs       (top_posts.csv)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CHEMINS
# ─────────────────────────────────────────────
ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR  = os.path.join(ROOT, "data", "processed")
INPUT_CSV = os.path.join(PROC_DIR, "unified_clean.csv")
OUT_DIR   = os.path.join(PROC_DIR, "sentiment")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# PARAMÈTRES
# ─────────────────────────────────────────────
# Modèle fine-tuné sur tweets — adapté au langage social media
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MAX_TOKENS      = 512    # limite BERT
BATCH_SIZE      = 16

# Mapping labels → lisible
LABEL_MAP = {
    "positive": "Positif",
    "negative": "Négatif",
    "neutral":  "Neutre",
    "LABEL_0":  "Négatif",
    "LABEL_1":  "Neutre",
    "LABEL_2":  "Positif",
}

COLORS = {
    "Positif": "#2ECC71",
    "Neutre":  "#95A5A6",
    "Négatif": "#E74C3C",
}


# ─────────────────────────────────────────────
# 1. CHARGER LES DONNÉES
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text_clean"] = df["text_clean"].fillna("").astype(str)
    df["text"]       = df["text"].fillna("").astype(str)
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df[df["text_clean"].str.strip().str.len() > 10]
    print(f"[Sentiment] {len(df)} posts chargés")
    return df


# ─────────────────────────────────────────────
# 2. TRONQUER LE TEXTE (limite BERT 512 tokens)
# ─────────────────────────────────────────────
def truncate(text: str, max_words: int = 100) -> str:
    """Tronque à max_words mots pour rester dans la limite BERT."""
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text


# ─────────────────────────────────────────────
# 3. PRÉDIRE LES SENTIMENTS
# ─────────────────────────────────────────────
def predict_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Utilise le pipeline HuggingFace pour prédire
    le sentiment de chaque post.
    """
    print(f"\n[Sentiment] Chargement du modèle '{SENTIMENT_MODEL}' ...")
    print("[Sentiment] (Téléchargement ~500MB au premier lancement...)")

    classifier = pipeline(
        "sentiment-analysis",
        model=SENTIMENT_MODEL,
        truncation=True,
        max_length=MAX_TOKENS,
        batch_size=BATCH_SIZE,
        device=-1,   # CPU (mettre 0 si GPU disponible)
    )
    print("[Sentiment] Modèle prêt ✓")

    # Tronquer les textes
    # Encoder text original (pas lemmatisé) pour préserver les marqueurs de sentiment
    texts = df["text"].apply(lambda t: truncate(str(t), max_words=80)).tolist()

    print(f"[Sentiment] Analyse de {len(texts)} posts ...")
    results = []
    batch_size = BATCH_SIZE

    for i in range(0, len(texts), batch_size):
        batch   = texts[i:i + batch_size]
        preds   = classifier(batch)
        results.extend(preds)
        if (i // batch_size) % 5 == 0:
            print(f"  {min(i + batch_size, len(texts))}/{len(texts)} posts traités...")

    # Extraire labels et scores
    labels = [LABEL_MAP.get(r["label"], r["label"]) for r in results]
    scores = [round(r["score"], 4) for r in results]

    df = df.copy()
    df["sentiment"]       = labels
    df["sentiment_score"] = scores

    # Résumé
    print("\n[Sentiment] Distribution :")
    print(df["sentiment"].value_counts().to_string())

    return df


# ─────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────
def plot_distribution(df: pd.DataFrame):
    """Distribution globale du sentiment."""
    counts = df["sentiment"].value_counts()
    order  = ["Positif", "Neutre", "Négatif"]
    counts = counts.reindex([o for o in order if o in counts.index])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#F8F9FA")

    # Barplot
    bars = ax1.bar(counts.index, counts.values,
                   color=[COLORS[s] for s in counts.index],
                   alpha=0.85, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                 f"{val}\n({val/len(df)*100:.1f}%)",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.set_title("Distribution globale", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Nombre de posts")
    ax1.set_facecolor("#F8F9FA")
    ax1.spines[["top", "right"]].set_visible(False)

    # Pie chart
    ax2.pie(counts.values,
            labels=counts.index,
            colors=[COLORS[s] for s in counts.index],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 11})
    ax2.set_title("Répartition en %", fontsize=13, fontweight="bold")

    plt.suptitle("Analyse de sentiment — Corpus IA (Reddit + HackerNews)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "sentiment_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Sentiment] → {path}")


def plot_by_source(df: pd.DataFrame):
    """Sentiment par source."""
    order = ["Positif", "Neutre", "Négatif"]

    grouped = (
        df.groupby(["source", "sentiment"])
          .size()
          .unstack(fill_value=0)
    )
    # Normaliser en %
    grouped_pct = grouped.div(grouped.sum(axis=1), axis=0) * 100
    grouped_pct = grouped_pct.reindex(
        columns=[o for o in order if o in grouped_pct.columns]
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    x     = np.arange(len(grouped_pct))
    width = 0.25
    for i, col in enumerate(grouped_pct.columns):
        bars = ax.bar(x + i * width, grouped_pct[col],
                      width, label=col,
                      color=COLORS[col], alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            if h > 3:
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                        f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_title("Sentiment par source", fontsize=13, fontweight="bold")
    ax.set_ylabel("Pourcentage de posts (%)")
    ax.set_xticks(x + width)
    ax.set_xticklabels([s.capitalize() for s in grouped_pct.index], fontsize=11)
    ax.legend(title="Sentiment", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "sentiment_by_source.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Sentiment] → {path}")


def plot_by_cluster(df: pd.DataFrame):
    """Sentiment par cluster BERT."""
    if "bert_cluster" not in df.columns:
        print("[Sentiment] Colonne bert_cluster absente — skipping")
        return

    order   = ["Positif", "Neutre", "Négatif"]
    grouped = (
        df.groupby(["bert_cluster", "sentiment"])
          .size()
          .unstack(fill_value=0)
    )
    grouped_pct = grouped.div(grouped.sum(axis=1), axis=0) * 100
    grouped_pct = grouped_pct.reindex(
        columns=[o for o in order if o in grouped_pct.columns]
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    x     = np.arange(len(grouped_pct))
    width = 0.25
    for i, col in enumerate(grouped_pct.columns):
        ax.bar(x + i * width, grouped_pct[col],
               width, label=col,
               color=COLORS[col], alpha=0.85)

    cluster_labels = [f"C{c}" for c in grouped_pct.index]
    ax.set_title("Sentiment par cluster thématique BERT",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Pourcentage de posts (%)")
    ax.set_xticks(x + width)
    ax.set_xticklabels(cluster_labels, fontsize=11)
    ax.legend(title="Sentiment", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "sentiment_by_cluster.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Sentiment] → {path}")


def plot_over_time(df: pd.DataFrame):
    """Évolution mensuelle du sentiment."""
    df2 = df.dropna(subset=["created_at"]).copy()
    if df2.empty:
        print("[Sentiment] Pas de dates valides — skipping évolution temporelle")
        return

    df2["month"] = df2["created_at"].dt.to_period("M")
    grouped = (
        df2.groupby(["month", "sentiment"])
           .size()
           .unstack(fill_value=0)
    )
    grouped_pct = grouped.div(grouped.sum(axis=1), axis=0) * 100

    # Garder seulement les mois avec assez de posts
    grouped_pct = grouped_pct[grouped.sum(axis=1) >= 3]
    if grouped_pct.empty:
        print("[Sentiment] Pas assez de données temporelles")
        return

    order = ["Positif", "Neutre", "Négatif"]
    cols  = [o for o in order if o in grouped_pct.columns]

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    x = range(len(grouped_pct))
    for col in cols:
        ax.plot(x, grouped_pct[col],
                marker="o", linewidth=2,
                color=COLORS[col], label=col, alpha=0.9)
        ax.fill_between(x, grouped_pct[col], alpha=0.1, color=COLORS[col])

    ax.set_title("Évolution mensuelle du sentiment",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("% de posts")
    ax.set_xticks(list(x))
    ax.set_xticklabels(
        [str(p) for p in grouped_pct.index],
        rotation=45, ha="right", fontsize=8
    )
    ax.legend(fontsize=10)
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "sentiment_over_time.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Sentiment] → {path}")


def save_top_posts(df: pd.DataFrame, n: int = 10):
    """Sauvegarde les posts les plus positifs et négatifs."""
    rows = []
    for sentiment in ["Positif", "Négatif"]:
        subset = df[df["sentiment"] == sentiment].nlargest(n, "sentiment_score")
        for _, row in subset.iterrows():
            rows.append({
                "sentiment":  sentiment,
                "score":      row["sentiment_score"],
                "source":     row["source"],
                "title":      row.get("title", "")[:100],
                "text_clean": row["text_clean"][:150],
            })
    df_top = pd.DataFrame(rows)
    path   = os.path.join(OUT_DIR, "top_posts.csv")
    df_top.to_csv(path, index=False)
    print(f"[Sentiment] Top posts sauvegardés → {path}")

    print("\n[Sentiment] Exemples posts POSITIFS :")
    for _, r in df_top[df_top["sentiment"] == "Positif"].head(3).iterrows():
        print(f"  ({r['score']:.2f}) {r['title'][:70]}")
    print("\n[Sentiment] Exemples posts NÉGATIFS :")
    for _, r in df_top[df_top["sentiment"] == "Négatif"].head(3).iterrows():
        print(f"  ({r['score']:.2f}) {r['title'][:70]}")


# ─────────────────────────────────────────────
# 5. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def run():
    # ── Charger ──
    df = load_data(INPUT_CSV)

    # ── Prédire ──
    df = predict_sentiment(df)

    # ── Visualisations ──
    print("\n[Sentiment] Génération des visualisations ...")
    plot_distribution(df)
    plot_by_source(df)
    plot_by_cluster(df)
    plot_over_time(df)
    save_top_posts(df)

    # ── Sauvegarder ──
    df.to_csv(INPUT_CSV, index=False)
    print(f"\n[Sentiment] Colonnes 'sentiment' et 'sentiment_score' ajoutées → {INPUT_CSV}")

    print("\n" + "="*45)
    print(f"  ✅ Sentiment terminé")
    print(f"  Fichiers dans : {OUT_DIR}")
    print(f"  - sentiment_distribution.png")
    print(f"  - sentiment_by_source.png")
    print(f"  - sentiment_by_cluster.png")
    print(f"  - sentiment_over_time.png")
    print(f"  - top_posts.csv")
    print("="*45)

    return df


if __name__ == "__main__":
    run()