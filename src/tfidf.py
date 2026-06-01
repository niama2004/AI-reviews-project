"""
src/tfidf.py
------------
Applique TF-IDF sur le corpus nettoyé pour extraire :
  1. Top mots-clés global
  2. Top mots-clés par source (Reddit vs HackerNews)
  3. Matrice TF-IDF sauvegardée pour analyses suivantes
  4. Visualisations : barplots + wordclouds
"""

import os
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter

# ── wordcloud optionnel ──
try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False
    print("[TF-IDF] wordcloud non installé — pip install wordcloud pour les nuages de mots")

# ─────────────────────────────────────────────
# CHEMINS
# ─────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR   = os.path.join(ROOT, "data", "processed")
INPUT_CSV  = os.path.join(PROC_DIR, "unified_clean.csv")
OUT_DIR    = os.path.join(PROC_DIR, "tfidf")
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 1. CHARGER LES DONNÉES
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Nettoyer les NaN dans text_clean
    df["text_clean"] = df["text_clean"].fillna("").astype(str)
    df = df[df["text_clean"].str.strip().str.len() > 5]
    print(f"[TF-IDF] {len(df)} posts chargés")
    return df


# ─────────────────────────────────────────────
# 2. CONSTRUIRE LA MATRICE TF-IDF
# ─────────────────────────────────────────────
def build_tfidf(texts: list[str], max_features: int = 1000):
    """
    Construit la matrice TF-IDF.
    Retourne le vectorizer et la matrice.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),      # unigrammes ET bigrammes
        min_df=2,                 # mot présent dans au moins 2 docs
        max_df=0.85,              # ignorer les mots trop fréquents (>85% des docs)
        sublinear_tf=True,        # log(tf) au lieu de tf brut
    )
    matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()
    print(f"[TF-IDF] Vocabulaire : {len(feature_names)} termes")
    print(f"[TF-IDF] Matrice     : {matrix.shape[0]} docs × {matrix.shape[1]} termes")
    return vectorizer, matrix, feature_names


# ─────────────────────────────────────────────
# 3. EXTRAIRE LES TOP TERMES
# ─────────────────────────────────────────────
def top_terms_global(matrix, feature_names, n: int = 30) -> pd.DataFrame:
    """Top termes sur l'ensemble du corpus (score TF-IDF moyen)."""
    scores = np.asarray(matrix.mean(axis=0)).flatten()
    indices = scores.argsort()[::-1][:n]
    return pd.DataFrame({
        "term":  feature_names[indices],
        "score": scores[indices],
    })


def top_terms_by_source(df, feature_names, n: int = 20) -> dict:
    """Top termes par source (Reddit / HackerNews)."""
    results = {}
    for source in df["source"].unique():
        mask  = df["source"] == source
        texts = df.loc[mask, "text_clean"].tolist()

        vec = TfidfVectorizer(
            vocabulary=feature_names,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        mat = vec.fit_transform(texts)
        scores  = np.asarray(mat.mean(axis=0)).flatten()
        indices = scores.argsort()[::-1][:n]

        results[source] = pd.DataFrame({
            "term":  feature_names[indices],
            "score": scores[indices],
        })
        print(f"[TF-IDF] Top {n} termes — {source} ✓")

    return results


# ─────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────
def plot_barplot(df_terms: pd.DataFrame, title: str, color: str, ax):
    """Barplot horizontal des top termes."""
    ax.barh(
        df_terms["term"][::-1],
        df_terms["score"][::-1],
        color=color, alpha=0.85
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Score TF-IDF moyen", fontsize=10)
    ax.tick_params(axis="y", labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)


def plot_wordcloud(terms_dict: dict, title: str, ax):
    """Nuage de mots à partir d'un dict {term: score}."""
    if not HAS_WORDCLOUD:
        ax.text(0.5, 0.5, "pip install wordcloud",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return
    wc = WordCloud(
        width=600, height=300,
        background_color="white",
        colormap="viridis",
        max_words=80,
    ).generate_from_frequencies(terms_dict)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold")


def generate_visualizations(global_terms, source_terms):
    """Génère et sauvegarde toutes les visualisations TF-IDF."""

    colors = {
        "reddit":      "#FF6314",
        "hackernews":  "#FF6600",
        "global":      "#4A90D9",
    }

    # ── Figure 1 : Top termes global ──
    fig, ax = plt.subplots(figsize=(10, 8))
    plot_barplot(global_terms.head(25), "Top 25 termes — Corpus global", colors["global"], ax)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "top_terms_global.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[TF-IDF] Sauvegardé → {path}")

    # ── Figure 2 : Reddit vs HackerNews côte à côte ──
    sources = list(source_terms.keys())
    fig, axes = plt.subplots(1, len(sources), figsize=(14, 8))
    if len(sources) == 1:
        axes = [axes]
    for ax, source in zip(axes, sources):
        color = colors.get(source, "#888888")
        plot_barplot(
            source_terms[source].head(20),
            f"Top 20 termes — {source.capitalize()}",
            color, ax
        )
    plt.suptitle("Comparaison TF-IDF : Reddit vs HackerNews", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "top_terms_by_source.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[TF-IDF] Sauvegardé → {path}")

    # ── Figure 3 : Wordclouds ──
    fig, axes = plt.subplots(1, len(sources) + 1, figsize=(18, 5))
    # global
    global_dict = dict(zip(global_terms["term"], global_terms["score"]))
    plot_wordcloud(global_dict, "Global", axes[0])
    # par source
    for ax, source in zip(axes[1:], sources):
        d = dict(zip(source_terms[source]["term"], source_terms[source]["score"]))
        plot_wordcloud(d, source.capitalize(), ax)
    plt.suptitle("Nuages de mots TF-IDF", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "wordclouds.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[TF-IDF] Sauvegardé → {path}")


# ─────────────────────────────────────────────
# 5. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def run():
    # ── Charger ──
    df = load_data(INPUT_CSV)

    # ── TF-IDF global ──
    print("\n[TF-IDF] Construction de la matrice globale ...")
    vectorizer, matrix, feature_names = build_tfidf(
        df["text_clean"].tolist(), max_features=1000
    )

    # ── Top termes global ──
    global_terms = top_terms_global(matrix, feature_names, n=30)
    print(f"\n[TF-IDF] Top 10 termes globaux :")
    print(global_terms.head(10).to_string(index=False))

    # ── Top termes par source ──
    print("\n[TF-IDF] Extraction par source ...")
    source_terms = top_terms_by_source(df, feature_names, n=20)

    # ── Sauvegarde CSV ──
    global_terms.to_csv(os.path.join(OUT_DIR, "top_terms_global.csv"), index=False)
    for source, terms_df in source_terms.items():
        terms_df.to_csv(os.path.join(OUT_DIR, f"top_terms_{source}.csv"), index=False)

    # ── Visualisations ──
    print("\n[TF-IDF] Génération des visualisations ...")
    generate_visualizations(global_terms, source_terms)

    print("\n" + "="*45)
    print(f"   TF-IDF terminé")
    print(f"  Fichiers dans : {OUT_DIR}")
    print(f"  - top_terms_global.csv")
    for source in source_terms:
        print(f"  - top_terms_{source}.csv")
    print(f"  - top_terms_global.png")
    print(f"  - top_terms_by_source.png")
    print(f"  - wordclouds.png")
    print("="*45)

    return vectorizer, matrix, feature_names, global_terms, source_terms


if __name__ == "__main__":
    run()