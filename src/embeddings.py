"""
src/embeddings.py
-----------------
Entraîne Word2Vec sur le corpus nettoyé et visualise
l'espace sémantique avec t-SNE.

Produit :
  1. Modèle Word2Vec sauvegardé  (word2vec.model)
  2. Mots similaires à des termes IA clés  (similar_words.csv)
  3. Visualisation t-SNE interactive       (tsne_plot.png)
  4. Analogies sémantiques                 (analogies.csv)
"""

import os
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from gensim.models import Word2Vec
from sklearn.manifold import TSNE

# ─────────────────────────────────────────────
# CHEMINS
# ─────────────────────────────────────────────
ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR  = os.path.join(ROOT, "data", "processed")
INPUT_CSV = os.path.join(PROC_DIR, "unified_clean.csv")
OUT_DIR   = os.path.join(PROC_DIR, "embeddings")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# TERMES IA À ANALYSER
# ─────────────────────────────────────────────
AI_TERMS = [
    "model", "learn", "train", "neural",
    "openai", "google", "llm", "agent",
    "language", "image", "data", "code",
    "research", "paper", "deep", "transformer",
]

# Groupes de couleurs pour t-SNE
TERM_GROUPS = {
    "Modèles & Archi" : ["model", "neural", "transformer", "deep", "network", "layer"],
    "Entraînement"    : ["train", "learn", "learning", "training", "dataset", "datum"],
    "Industrie"       : ["openai", "google", "llm", "agent", "company", "product"],
    "Recherche"       : ["research", "paper", "result", "method", "performance"],
    "Applications"    : ["image", "code", "language", "generate", "text", "vision"],
}


# ─────────────────────────────────────────────
# 1. CHARGER LES TOKENS
# ─────────────────────────────────────────────
def load_tokens(path: str) -> tuple[pd.DataFrame, list[list[str]]]:
    df = pd.read_csv(path)
    df["tokens"] = df["tokens"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else []
    )
    sentences = df["tokens"].tolist()
    sentences = [s for s in sentences if len(s) >= 3]
    print(f"[Word2Vec] {len(sentences)} documents chargés")
    print(f"[Word2Vec] Taille vocab estimée : {len(set(w for s in sentences for w in s))} mots uniques")
    return df, sentences


# ─────────────────────────────────────────────
# 2. ENTRAÎNER WORD2VEC
# ─────────────────────────────────────────────
def train_word2vec(sentences: list[list[str]]) -> Word2Vec:
    """
    Entraîne Word2Vec sur le corpus.
    - vector_size : dimension des embeddings (100)
    - window      : contexte de 5 mots autour
    - min_count   : ignorer les mots rares (< 2 occurrences)
    - workers     : parallélisation
    - sg          : 1 = Skip-Gram, 0 = CBOW
    """
    print("[Word2Vec] Entraînement en cours ...")
    model = Word2Vec(
        sentences=sentences,
        vector_size=50,   # réduit : mieux adapté corpus ~600 posts
        window=5,
        min_count=3,      # ignorer les mots trop rares
        workers=4,
        sg=1,          # Skip-Gram (meilleur pour mots rares)
        epochs=30,        # plus d'itérations pour compenser la petite taille
    )
    model_path = os.path.join(OUT_DIR, "word2vec.model")
    model.save(model_path)
    print(f"[Word2Vec] Modèle entraîné — {len(model.wv)} mots dans le vocabulaire")
    print(f"[Word2Vec] Modèle sauvegardé → {model_path}")
    return model


# ─────────────────────────────────────────────
# 3. MOTS SIMILAIRES
# ─────────────────────────────────────────────
def extract_similar_words(model: Word2Vec, terms: list[str], topn: int = 8) -> pd.DataFrame:
    """Pour chaque terme IA, trouve les mots les plus proches."""
    rows = []
    print("\n[Word2Vec] Mots sémantiquement proches :")
    print("-" * 50)
    for term in terms:
        if term not in model.wv:
            print(f"  '{term}' — absent du vocabulaire")
            continue
        similars = model.wv.most_similar(term, topn=topn)
        print(f"  {term:15s} → {', '.join([w for w, _ in similars[:5]])}")
        for word, score in similars:
            rows.append({"query": term, "similar_word": word, "cosine_similarity": round(score, 4)})
    print("-" * 50)
    df_sim = pd.DataFrame(rows)
    path = os.path.join(OUT_DIR, "similar_words.csv")
    df_sim.to_csv(path, index=False)
    print(f"[Word2Vec] Sauvegardé → {path}")
    return df_sim


# ─────────────────────────────────────────────
# 4. ANALOGIES SÉMANTIQUES
# ─────────────────────────────────────────────
def test_analogies(model: Word2Vec) -> pd.DataFrame:
    """
    Teste des analogies du type :
    openai - gpt + llm = ?
    """
    analogies = [
        ("openai",  "gpt",      "google"),
        ("train",   "datum",    "learn"),
        ("model",   "neural",   "llm"),
        ("image",   "vision",   "language"),
    ]
    rows = []
    print("\n[Word2Vec] Analogies sémantiques :")
    print("-" * 50)
    for pos1, neg1, pos2 in analogies:
        # Vérifier que tous les mots sont dans le vocab
        if not all(w in model.wv for w in [pos1, neg1, pos2]):
            missing = [w for w in [pos1, neg1, pos2] if w not in model.wv]
            print(f"  {pos1} - {neg1} + {pos2} → mots manquants: {missing}")
            continue
        try:
            results = model.wv.most_similar(
                positive=[pos1, pos2], negative=[neg1], topn=3
            )
            result_str = ", ".join([f"{w}({s:.2f})" for w, s in results])
            print(f"  {pos1} - {neg1} + {pos2} = {result_str}")
            rows.append({
                "positive1": pos1, "negative": neg1, "positive2": pos2,
                "result": results[0][0], "score": round(results[0][1], 4)
            })
        except Exception as e:
            print(f"  Erreur analogie {pos1}-{neg1}+{pos2}: {e}")
    print("-" * 50)
    df_ana = pd.DataFrame(rows)
    if not df_ana.empty:
        df_ana.to_csv(os.path.join(OUT_DIR, "analogies.csv"), index=False)
    return df_ana


# ─────────────────────────────────────────────
# 5. VISUALISATION t-SNE
# ─────────────────────────────────────────────
def plot_tsne(model: Word2Vec, groups: dict, n_words: int = 120):
    """
    Réduit les embeddings à 2D avec t-SNE et affiche
    les mots colorés par groupe thématique.
    """
    print(f"\n[t-SNE] Préparation des embeddings ({n_words} mots) ...")

    vocab  = list(model.wv.key_to_index.keys())
    # Garder les n_words mots les plus fréquents
    words  = vocab[:n_words]
    vectors = np.array([model.wv[w] for w in words])

    # ── Réduction t-SNE ──
    print("[t-SNE] Réduction dimensionnelle en cours (peut prendre ~30s) ...")
    tsne = TSNE(
        n_components=2,
        perplexity=min(15, len(words) - 1),  # réduit pour petit corpus
        random_state=42,
        max_iter=1000,
        learning_rate="auto",
        init="pca",
    )
    coords = tsne.fit_transform(vectors)
    print("[t-SNE] Réduction terminée ✓")

    # ── Assigner les couleurs par groupe ──
    word_to_group = {}
    for group, terms in groups.items():
        for t in terms:
            if t in words:
                word_to_group[t] = group

    group_names  = list(groups.keys()) + ["Autres"]
    group_colors = cm.Set2(np.linspace(0, 1, len(group_names)))
    color_map    = {g: group_colors[i] for i, g in enumerate(group_names)}

    # ── Plot ──
    fig, ax = plt.subplots(figsize=(16, 11))
    ax.set_facecolor("#F8F9FA")
    fig.patch.set_facecolor("#F8F9FA")

    # Points
    for i, word in enumerate(words):
        group = word_to_group.get(word, "Autres")
        color = color_map[group]
        size  = 120 if word in word_to_group else 40
        alpha = 0.95 if word in word_to_group else 0.35
        ax.scatter(coords[i, 0], coords[i, 1],
                   color=color, s=size, alpha=alpha, zorder=3)

    # Labels
    for i, word in enumerate(words):
        group    = word_to_group.get(word, "Autres")
        fontsize = 11 if word in word_to_group else 7
        fontw    = "bold" if word in word_to_group else "normal"
        color    = color_map[group]
        ax.annotate(
            word,
            (coords[i, 0] + 0.5, coords[i, 1] + 0.5),
            fontsize=fontsize,
            fontweight=fontw,
            color=color,
            alpha=0.9,
        )

    # Légende
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=color_map[g], label=g)
        for g in group_names
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        fontsize=10,
        framealpha=0.9,
        title="Groupes thématiques",
        title_fontsize=11,
    )

    ax.set_title(
        "Espace sémantique Word2Vec — t-SNE\nDiscours IA (Reddit + HackerNews)",
        fontsize=15, fontweight="bold", pad=15
    )
    ax.set_xlabel("Dimension t-SNE 1", fontsize=11)
    ax.set_ylabel("Dimension t-SNE 2", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "tsne_plot.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[t-SNE] Sauvegardé → {path}")


# ─────────────────────────────────────────────
# 6. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def run():
    # ── Charger ──
    df, sentences = load_tokens(INPUT_CSV)

    # ── Entraîner Word2Vec ──
    model = train_word2vec(sentences)

    # ── Mots similaires ──
    available_terms = [t for t in AI_TERMS if t in model.wv]
    extract_similar_words(model, available_terms)

    # ── Analogies ──
    test_analogies(model)

    # ── t-SNE ──
    plot_tsne(model, TERM_GROUPS, n_words=120)

    print("\n" + "="*45)
    print(f"  ✅ Embeddings terminés")
    print(f"  Fichiers dans : {OUT_DIR}")
    print(f"  - word2vec.model")
    print(f"  - similar_words.csv")
    print(f"  - analogies.csv")
    print(f"  - tsne_plot.png")
    print("="*45)

    return model


if __name__ == "__main__":
    run()