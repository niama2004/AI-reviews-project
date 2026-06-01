"""
src/bert_embeddings.py
----------------------
Génère des embeddings contextuels avec sentence-transformers (BERT),
puis cluster les posts avec K-Means et visualise avec t-SNE/UMAP.

Différence clé vs Word2Vec :
  - Word2Vec  : un vecteur fixe par MOT  (hors contexte)
  - BERT      : un vecteur par PHRASE    (contexte complet)

Produit :
  1. Embeddings BERT sauvegardés          (bert_embeddings.npy)
  2. Labels de clusters                   (unified_clean.csv mis à jour)
  3. t-SNE des embeddings BERT            (bert_tsne.png)
  4. Mots représentatifs par cluster      (cluster_keywords.csv)
  5. Comparaison Word2Vec vs BERT         (comparison.png)
"""

import os
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

# ─────────────────────────────────────────────
# CHEMINS
# ─────────────────────────────────────────────
ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR  = os.path.join(ROOT, "data", "processed")
INPUT_CSV = os.path.join(PROC_DIR, "unified_clean.csv")
EMB_DIR   = os.path.join(PROC_DIR, "embeddings")
OUT_DIR   = os.path.join(PROC_DIR, "bert")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# PARAMÈTRES
# ─────────────────────────────────────────────
MODEL_NAME = "all-MiniLM-L6-v2"   # léger, rapide, excellent pour clustering
N_CLUSTERS = 5                      # nombre de clusters thématiques
BATCH_SIZE = 32


# ─────────────────────────────────────────────
# 1. CHARGER LES DONNÉES
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text_clean"] = df["text_clean"].fillna("").astype(str)
    df["text"]       = df["text"].fillna("").astype(str)
    df = df[df["text_clean"].str.strip().str.len() > 10]
    print(f"[BERT] {len(df)} posts chargés")
    return df


# ─────────────────────────────────────────────
# 2. GÉNÉRER LES EMBEDDINGS BERT
# ─────────────────────────────────────────────
def generate_embeddings(df: pd.DataFrame) -> np.ndarray:
    """
    Utilise sentence-transformers pour encoder chaque post.
    On encode text_clean (lemmatisé) pour cohérence avec le pipeline.
    """
    emb_path = os.path.join(OUT_DIR, "bert_embeddings.npy")

    # ── Charger si déjà calculé (gain de temps) ──
    if os.path.exists(emb_path):
        print(f"[BERT] Embeddings existants chargés → {emb_path}")
        embeddings = np.load(emb_path)
        if embeddings.shape[0] == len(df):
            return embeddings
        print("[BERT] Taille différente — recalcul ...")

    print(f"[BERT] Chargement du modèle '{MODEL_NAME}' ...")
    print("[BERT] (Premier lancement = téléchargement ~80MB, patiente...)")
    model = SentenceTransformer(MODEL_NAME)

    print(f"[BERT] Encodage de {len(df)} posts (batch_size={BATCH_SIZE}) ...")
    embeddings = model.encode(
        df["text_clean"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    np.save(emb_path, embeddings)
    print(f"[BERT] Embeddings sauvegardés → {emb_path}")
    print(f"[BERT] Shape : {embeddings.shape}  ({embeddings.shape[0]} posts × {embeddings.shape[1]} dims)")
    return embeddings


# ─────────────────────────────────────────────
# 3. CHOISIR LE MEILLEUR K (méthode du coude)
# ─────────────────────────────────────────────
def find_optimal_k(embeddings: np.ndarray, k_range: range) -> int:
    """
    Calcule l'inertie et le score silhouette pour chaque k.
    Sauvegarde le graphique du coude.
    """
    print("[BERT] Recherche du k optimal ...")
    emb_norm  = normalize(embeddings)
    inertias  = []
    sil_scores = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(emb_norm)
        inertias.append(km.inertia_)
        if k > 1:
            sil_scores.append(silhouette_score(emb_norm, labels, sample_size=min(500, len(emb_norm))))
        else:
            sil_scores.append(0)
        print(f"  k={k}  inertie={km.inertia_:.1f}  silhouette={sil_scores[-1]:.3f}")

    # ── Plot coude ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(list(k_range), inertias, "o-", color="#4A90D9")
    ax1.set_title("Méthode du coude", fontweight="bold")
    ax1.set_xlabel("Nombre de clusters k")
    ax1.set_ylabel("Inertie")
    ax1.grid(True, alpha=0.3)

    ax2.plot(list(k_range), sil_scores, "o-", color="#E74C3C")
    ax2.set_title("Score Silhouette", fontweight="bold")
    ax2.set_xlabel("Nombre de clusters k")
    ax2.set_ylabel("Score silhouette")
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Choix du nombre optimal de clusters", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "optimal_k.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[BERT] Graphique coude → {path}")

    best_k = list(k_range)[np.argmax(sil_scores)]
    print(f"[BERT] Meilleur k selon silhouette : {best_k}")
    return best_k


# ─────────────────────────────────────────────
# 4. CLUSTERING K-MEANS
# ─────────────────────────────────────────────
def cluster_embeddings(embeddings: np.ndarray, n_clusters: int) -> np.ndarray:
    """Applique K-Means sur les embeddings normalisés."""
    print(f"\n[BERT] Clustering K-Means avec k={n_clusters} ...")
    emb_norm = normalize(embeddings)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(emb_norm)

    # Distribution des clusters
    unique, counts = np.unique(labels, return_counts=True)
    print("[BERT] Distribution des clusters :")
    for c, n in zip(unique, counts):
        print(f"  Cluster {c} : {n} posts ({n/len(labels)*100:.1f}%)")

    sil = silhouette_score(emb_norm, labels, sample_size=min(500, len(emb_norm)))
    print(f"[BERT] Score silhouette final : {sil:.3f}")
    return labels


# ─────────────────────────────────────────────
# 5. MOTS REPRÉSENTATIFS PAR CLUSTER (TF-IDF)
# ─────────────────────────────────────────────
def cluster_keywords(df: pd.DataFrame, labels: np.ndarray, n_words: int = 8) -> pd.DataFrame:
    """Extrait les mots-clés TF-IDF de chaque cluster."""
    df = df.copy()
    df["cluster"] = labels
    rows = []

    print("\n[BERT] Mots représentatifs par cluster :")
    print("-" * 55)

    for cluster_id in sorted(df["cluster"].unique()):
        texts = df[df["cluster"] == cluster_id]["text_clean"].tolist()
        if not texts:
            continue
        vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
        mat = vec.fit_transform(texts)
        scores   = np.asarray(mat.mean(axis=0)).flatten()
        features = vec.get_feature_names_out()
        top_idx  = scores.argsort()[::-1][:n_words]
        keywords = [features[i] for i in top_idx]

        print(f"  Cluster {cluster_id} ({len(texts)} posts) : {', '.join(keywords)}")
        rows.append({
            "cluster":   cluster_id,
            "n_posts":   len(texts),
            "keywords":  ", ".join(keywords),
        })

    print("-" * 55)
    df_kw = pd.DataFrame(rows)
    path  = os.path.join(OUT_DIR, "cluster_keywords.csv")
    df_kw.to_csv(path, index=False)
    print(f"[BERT] Sauvegardé → {path}")
    return df_kw


# ─────────────────────────────────────────────
# 6. VISUALISATION t-SNE BERT
# ─────────────────────────────────────────────
def plot_bert_tsne(embeddings: np.ndarray, labels: np.ndarray,
                   df: pd.DataFrame, cluster_kw: pd.DataFrame):
    """t-SNE des embeddings BERT colorés par cluster et par source."""

    print("\n[BERT] Réduction t-SNE (peut prendre ~1min) ...")
    tsne = TSNE(
        n_components=2,
        perplexity=min(30, len(embeddings) - 1),
        random_state=42,
        max_iter=1000,
        learning_rate="auto",
        init="pca",
    )
    coords = tsne.fit_transform(embeddings)
    print("[BERT] t-SNE terminé ✓")

    colors = cm.Set2(np.linspace(0, 1, len(np.unique(labels))))

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor("#F8F9FA")

    # ── Plot 1 : coloré par cluster ──
    ax = axes[0]
    ax.set_facecolor("#F8F9FA")
    for i, cluster_id in enumerate(sorted(np.unique(labels))):
        mask = labels == cluster_id
        # Récupérer les keywords du cluster
        kw_row = cluster_kw[cluster_kw["cluster"] == cluster_id]
        kw_str = kw_row["keywords"].values[0][:30] + "..." if len(kw_row) > 0 else f"Cluster {cluster_id}"
        label  = f"C{cluster_id} : {kw_str}"
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            color=colors[i], alpha=0.7, s=25,
            label=label, zorder=3
        )
    ax.set_title("Clusters thématiques BERT", fontsize=13, fontweight="bold")
    ax.set_xlabel("Dimension t-SNE 1")
    ax.set_ylabel("Dimension t-SNE 2")
    ax.legend(fontsize=7, loc="upper left", framealpha=0.9,
              title="Clusters (top mots)", title_fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.3)

    # ── Plot 2 : coloré par source ──
    ax2 = axes[1]
    ax2.set_facecolor("#F8F9FA")
    source_colors = {"reddit": "#FF6314", "hackernews": "#0099CC"}
    for source, color in source_colors.items():
        mask = df["source"].values == source
        ax2.scatter(
            coords[mask, 0], coords[mask, 1],
            color=color, alpha=0.6, s=25,
            label=source.capitalize(), zorder=3
        )
    ax2.set_title("Distribution par source", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Dimension t-SNE 1")
    ax2.set_ylabel("Dimension t-SNE 2")
    ax2.legend(fontsize=10, loc="upper left", framealpha=0.9)
    ax2.grid(True, linestyle="--", alpha=0.3)

    plt.suptitle(
        "Embeddings BERT — Représentation sémantique des posts IA\n"
        f"Modèle : {MODEL_NAME} | {len(embeddings)} posts | {len(np.unique(labels))} clusters",
        fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "bert_tsne.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[BERT] t-SNE sauvegardé → {path}")


# ─────────────────────────────────────────────
# 7. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def run():
    # ── Charger ──
    df = load_data(INPUT_CSV)

    # ── Embeddings BERT ──
    embeddings = generate_embeddings(df)

    # ── Trouver k optimal ──
    best_k = find_optimal_k(embeddings, k_range=range(2, 9))
    print(f"\n[BERT] Utilisation de k={N_CLUSTERS} (paramètre fixé) — k optimal suggéré : {best_k}")

    # ── Clustering ──
    labels = cluster_embeddings(embeddings, N_CLUSTERS)

    # ── Keywords par cluster ──
    cluster_kw = cluster_keywords(df, labels)

    # ── Visualisation ──
    plot_bert_tsne(embeddings, labels, df, cluster_kw)

    # ── Sauvegarder les labels dans le CSV ──
    df["bert_cluster"] = labels
    df.to_csv(INPUT_CSV, index=False)
    print(f"\n[BERT] Colonne 'bert_cluster' ajoutée → {INPUT_CSV}")

    print("\n" + "="*45)
    print(f"  ✅ BERT embeddings terminés")
    print(f"  Fichiers dans : {OUT_DIR}")
    print(f"  - bert_embeddings.npy  (embeddings bruts)")
    print(f"  - optimal_k.png        (choix du k)")
    print(f"  - bert_tsne.png        (visualisation 2D)")
    print(f"  - cluster_keywords.csv (thèmes par cluster)")
    print("="*45)

    return embeddings, labels, df


if __name__ == "__main__":
    run()