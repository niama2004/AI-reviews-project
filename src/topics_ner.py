"""
src/topics_ner.py
-----------------
Deux analyses finales :
  1. BERTopic  — découverte automatique des thèmes du corpus
  2. NER spaCy — extraction des entités nommées (orgs, personnes, lieux)

Produit :
  - topic_keywords.csv         : mots-clés par topic BERTopic
  - topic_distribution.png     : distribution des topics
  - topic_over_time.png        : évolution des topics (si dates dispo)
  - ner_entities.csv           : entités extraites
  - ner_top_orgs.png           : top organisations mentionnées
  - ner_top_persons.png        : top personnes mentionnées
  - ner_by_source.png          : entités par source
"""

import os
import re
import ast
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import spacy
from collections import Counter
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CHEMINS
# ─────────────────────────────────────────────
ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR  = os.path.join(ROOT, "data", "processed")
INPUT_CSV = os.path.join(PROC_DIR, "unified_clean.csv")
BERT_EMB  = os.path.join(PROC_DIR, "bert", "bert_embeddings.npy")
OUT_DIR   = os.path.join(PROC_DIR, "topics_ner")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# PARAMÈTRES
# ─────────────────────────────────────────────
N_TOPICS     = 8     # nombre de topics BERTopic
MIN_TOPIC_SIZE = 10  # taille minimale d'un topic


# ─────────────────────────────────────────────
# 1. CHARGER LES DONNÉES
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text_clean"] = df["text_clean"].fillna("").astype(str)
    df["text"]       = df["text"].fillna("").astype(str)
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df[df["text_clean"].str.strip().str.len() > 10]
    print(f"[Topics/NER] {len(df)} posts chargés")
    return df


# ─────────────────────────────────────────────
# 2. BERTOPIC
# ─────────────────────────────────────────────
def run_bertopic(df: pd.DataFrame) -> tuple[BERTopic, list, pd.DataFrame]:
    """
    Entraîne BERTopic sur le corpus.
    Réutilise les embeddings BERT déjà calculés si disponibles.
    """
    texts = df["text_clean"].tolist()

    # ── Charger ou recalculer les embeddings ──
    if os.path.exists(BERT_EMB):
        print("[BERTopic] Chargement des embeddings BERT existants ...")
        embeddings = np.load(BERT_EMB)
        if embeddings.shape[0] != len(df):
            print("[BERTopic] Taille différente — recalcul ...")
            embeddings = None
    else:
        embeddings = None

    if embeddings is None:
        print("[BERTopic] Calcul des embeddings ...")
        model_st   = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model_st.encode(texts, show_progress_bar=True)

    # ── Entraîner BERTopic ──
    print(f"[BERTopic] Entraînement (nr_topics={N_TOPICS}) ...")
    topic_model = BERTopic(
        nr_topics=N_TOPICS,
        min_topic_size=MIN_TOPIC_SIZE,
        language="english",
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = topic_model.fit_transform(texts, embeddings)
    print(f"[BERTopic] {len(set(topics))} topics découverts")

    # ── Infos topics ──
    topic_info = topic_model.get_topic_info()
    print("\n[BERTopic] Topics découverts :")
    print("-" * 60)
    for _, row in topic_info.iterrows():
        if row["Topic"] == -1:
            continue
        words = ", ".join([w for w, _ in topic_model.get_topic(row["Topic"])[:6]])
        print(f"  Topic {row['Topic']:2d} ({row['Count']:3d} posts) : {words}")
    print("-" * 60)

    # ── Sauvegarder les keywords ──
    rows = []
    for _, row in topic_info.iterrows():
        if row["Topic"] == -1:
            continue
        words = topic_model.get_topic(row["Topic"])
        rows.append({
            "topic_id":   row["Topic"],
            "count":      row["Count"],
            "name":       row.get("Name", f"Topic_{row['Topic']}"),
            "keywords":   ", ".join([w for w, _ in words[:10]]),
            "top_scores": ", ".join([f"{s:.3f}" for _, s in words[:10]]),
        })
    df_topics = pd.DataFrame(rows)
    df_topics.to_csv(os.path.join(OUT_DIR, "topic_keywords.csv"), index=False)

    return topic_model, topics, df_topics


def plot_topic_distribution(df_topics: pd.DataFrame, topics: list):
    """Distribution des topics (nb posts par topic)."""
    df_plot = df_topics[df_topics["topic_id"] != -1].sort_values("count", ascending=True)
    if df_plot.empty:
        return

    colors = cm.Set3(np.linspace(0, 1, len(df_plot)))
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    bars = ax.barh(
        [f"T{row['topic_id']} : {row['keywords'][:45]}..." if len(row['keywords']) > 45
         else f"T{row['topic_id']} : {row['keywords']}"
         for _, row in df_plot.iterrows()],
        df_plot["count"],
        color=colors, alpha=0.85
    )
    for bar, val in zip(bars, df_plot["count"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                str(val), va="center", fontsize=9)

    ax.set_title("Distribution des topics BERTopic\nDiscours IA (Reddit + HackerNews)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Nombre de posts")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "topic_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[BERTopic] → {path}")


# ─────────────────────────────────────────────
# 3. NER avec spaCy
# ─────────────────────────────────────────────
def run_ner(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extrait les entités nommées du texte original (pas lemmatisé)
    pour préserver les noms propres.
    """
    print("\n[NER] Chargement du modèle spaCy ...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        raise OSError("Lance : python -m spacy download en_core_web_sm")

    # Désactiver ce qu'on n'utilise pas
    nlp.max_length = 2_000_000

    print(f"[NER] Extraction des entités sur {len(df)} posts ...")
    rows = []
    for idx, row in df.iterrows():
        text = row["text"][:1000]   # limiter pour performance
        doc  = nlp(text)
        for ent in doc.ents:
            if ent.label_ in ["ORG", "PERSON", "GPE", "PRODUCT", "NORP"]:
                rows.append({
                    "post_id":  idx,
                    "source":   row["source"],
                    "entity":   ent.text.strip(),
                    "label":    ent.label_,
                    "context":  text[max(0, ent.start_char-30):ent.end_char+30],
                })

    df_ner = pd.DataFrame(rows)

    # Nettoyage basique
    df_ner["entity"] = df_ner["entity"].str.strip()
    # Blacklist acronymes techniques mal classifiés par en_core_web_sm
    TECH_ACRONYMS = {
        "rl","cnn","bert","nlp","ml","dl","cv","api","gpu","cpu",
        "gan","llm","gpt","rnn","lstm","vae","svm","knn","pca",
        "ram","vram","sql","pdf","xxl","xml","json","html","css",
        "ddr","ddr5","m1","m2","tpu","fpga","cuda","mkl",
    }
    df_ner = df_ner[df_ner["entity"].str.len() > 1]
    df_ner = df_ner[~df_ner["entity"].str.lower().str.strip().isin(TECH_ACRONYMS)]
    df_ner = df_ner[~df_ner["entity"].str.lower().isin(
        ["i", "ai", "the", "a", "an", "it", "he", "she"]
    )]

    path = os.path.join(OUT_DIR, "ner_entities.csv")
    df_ner.to_csv(path, index=False)
    print(f"[NER] {len(df_ner)} entités extraites → {path}")

    # Résumé
    print("\n[NER] Top entités par type :")
    for label in ["ORG", "PERSON", "GPE", "PRODUCT"]:
        subset = df_ner[df_ner["label"] == label]
        if subset.empty:
            continue
        top = Counter(subset["entity"].str.lower()).most_common(5)
        print(f"  {label:8s} : {', '.join([f'{e}({n})' for e, n in top])}")

    return df_ner


def plot_ner_orgs(df_ner: pd.DataFrame):
    """Top organisations mentionnées."""
    orgs = df_ner[df_ner["label"] == "ORG"]
    if orgs.empty:
        return

    # Nettoyer et regrouper
    counts = Counter(orgs["entity"].str.lower().str.strip())
    # Filtrer les trop génériques
    ignore = {"ai", "ml", "dl", "the", "llm", "reddit", "hackernews"}
    counts = {k: v for k, v in counts.items() if k not in ignore and len(k) > 2}

    top_n  = 20
    top    = dict(sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_n])

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    colors = cm.Blues_r(np.linspace(0.3, 0.9, len(top)))
    bars = ax.barh(list(top.keys())[::-1], list(top.values())[::-1],
                   color=colors[::-1], alpha=0.9)
    for bar, val in zip(bars, list(top.values())[::-1]):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                str(val), va="center", fontsize=9)

    ax.set_title("Top organisations mentionnées (NER)\nDiscours IA",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Nombre de mentions")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "ner_top_orgs.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[NER] → {path}")


def plot_ner_persons(df_ner: pd.DataFrame):
    """Top personnes mentionnées."""
    persons = df_ner[df_ner["label"] == "PERSON"]
    if persons.empty:
        print("[NER] Aucune entité PERSON trouvée")
        return

    counts = Counter(persons["entity"].str.strip())
    top    = dict(sorted(counts.items(), key=lambda x: x[1], reverse=True)[:15])
    if not top:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    colors = cm.Oranges_r(np.linspace(0.3, 0.9, len(top)))
    ax.barh(list(top.keys())[::-1], list(top.values())[::-1],
            color=colors[::-1], alpha=0.9)

    ax.set_title("Top personnes mentionnées (NER)\nDiscours IA",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Nombre de mentions")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "ner_top_persons.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[NER] → {path}")


def plot_ner_by_source(df_ner: pd.DataFrame):
    """Top organisations par source."""
    top_orgs = (
        df_ner[df_ner["label"] == "ORG"]["entity"]
        .str.lower().str.strip()
        .value_counts()
        .head(12)
        .index.tolist()
    )
    if not top_orgs:
        return

    df_filtered = df_ner[
        (df_ner["label"] == "ORG") &
        (df_ner["entity"].str.lower().str.strip().isin(top_orgs))
    ].copy()
    df_filtered["entity_clean"] = df_filtered["entity"].str.lower().str.strip()

    pivot = (
        df_filtered.groupby(["entity_clean", "source"])
        .size()
        .unstack(fill_value=0)
    )
    pivot = pivot.loc[top_orgs[:12]]

    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    x     = np.arange(len(pivot))
    width = 0.35
    src_colors = {"reddit": "#FF6314", "hackernews": "#0099CC"}
    for i, source in enumerate(pivot.columns):
        color = src_colors.get(source, "#888888")
        ax.bar(x + i * width, pivot[source],
               width, label=source.capitalize(),
               color=color, alpha=0.85)

    ax.set_title("Organisations mentionnées par source",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(pivot.index, rotation=35, ha="right", fontsize=10)
    ax.set_ylabel("Nombre de mentions")
    ax.legend(fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "ner_by_source.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[NER] → {path}")


# ─────────────────────────────────────────────
# 4. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def run():
    df = load_data(INPUT_CSV)

    # ── BERTopic ──
    print("\n" + "="*45)
    print("  PARTIE 1 — BERTopic")
    print("="*45)
    topic_model, topics, df_topics = run_bertopic(df)
    df["topic_id"] = topics
    plot_topic_distribution(df_topics, topics)

    # ── NER ──
    print("\n" + "="*45)
    print("  PARTIE 2 — NER spaCy")
    print("="*45)
    df_ner = run_ner(df)
    plot_ner_orgs(df_ner)
    plot_ner_persons(df_ner)
    plot_ner_by_source(df_ner)

    # ── Sauvegarder ──
    df.to_csv(INPUT_CSV, index=False)

    print("\n" + "="*45)
    print(f"  ✅ Topics + NER terminés")
    print(f"  Fichiers dans : {OUT_DIR}")
    print(f"  - topic_keywords.csv")
    print(f"  - topic_distribution.png")
    print(f"  - ner_entities.csv")
    print(f"  - ner_top_orgs.png")
    print(f"  - ner_top_persons.png")
    print(f"  - ner_by_source.png")
    print("="*45)

    return topic_model, df_ner


if __name__ == "__main__":
    run()