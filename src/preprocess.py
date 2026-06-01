"""
src/preprocess.py  (v2 — optimisé)
-----------------
Nettoie et prépare le texte brut pour les étapes NLP suivantes.

Améliorations v2 :
  - Stopwords enrichis (datum, new, look, find, bruit corpus)
  - Filtre min_tokens augmenté (5 → 8)
  - Ajout Bag of Words explicite (exigence prof)
  - Stats corpus plus détaillées
"""

import os
import re
import ast
import pandas as pd
import numpy as np
import spacy
from tqdm import tqdm
from sklearn.feature_extraction.text import CountVectorizer

# ─────────────────────────────────────────────
# CHEMINS
# ─────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR    = os.path.join(ROOT, "data", "raw")
PROC_DIR   = os.path.join(ROOT, "data", "processed")
INPUT_CSV  = os.path.join(RAW_DIR,  "unified_raw.csv")
OUTPUT_CSV = os.path.join(PROC_DIR, "unified_clean.csv")

# ─────────────────────────────────────────────
# STOPWORDS SUPPLÉMENTAIRES (domaine IA) — v2
# ─────────────────────────────────────────────
EXTRA_STOPWORDS = {
    # Mots génériques conversationnels
    "like", "just", "use", "using", "used", "get", "got",
    "think", "know", "want", "make", "way", "good", "really",
    "would", "could", "also", "one", "even", "much", "well",
    "thing", "lot", "bit", "say", "come", "go", "take",
    "look", "find", "need", "try", "new", "work",
    "give", "show", "let", "put", "set", "run",
    # Bruit technique web
    "http", "https", "www", "com", "reddit", "deleted", "removed",
    "amp", "gt", "lt", "nan", "none", "post", "comment",
    # Artefacts spaCy (lemmes latins / aberrants)
    "datum",       # lemme de "data" — omniprésent et non-informatif
    # Bruit corpus spécifique détecté lors de l'analyse
    "ardms", "shel", "cod", "lmsoc", "cedille",
    "jukebox", "silverstein", "agentmail",
}


# ─────────────────────────────────────────────
# 1. NETTOYAGE BRUT (regex, avant spaCy)
# ─────────────────────────────────────────────
def clean_raw(text: str) -> str:
    """Supprime le bruit structurel du texte."""
    if not isinstance(text, str) or not text.strip():
        return ""
    # HTML tags
    text = re.sub(r"<[^>]+>",      " ", text)
    # URLs
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"www\.\S+",     " ", text)
    # Mentions Reddit u/ r/
    text = re.sub(r"u/\w+",        " ", text)
    text = re.sub(r"r/\w+",        " ", text)
    # Emojis et caractères non-ASCII
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    # Hashtags — garder le mot sans le #
    text = re.sub(r"#(\w+)",       r"\1", text)
    # Caractères spéciaux et chiffres isolés
    text = re.sub(r"[^a-zA-Z\s]",  " ", text)
    # Espaces multiples
    text = re.sub(r"\s+",          " ", text)
    return text.lower().strip()


# ─────────────────────────────────────────────
# 2. PIPELINE spaCy (tokenisation + lemmatisation)
# ─────────────────────────────────────────────
def build_spacy_pipeline():
    try:
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except OSError:
        raise OSError(
            "\n❌ Modèle spaCy introuvable.\n"
            "   Lance : python -m spacy download en_core_web_sm\n"
        )
    nlp.max_length = 2_000_000
    return nlp


def lemmatize(text: str, nlp, extra_stops: set) -> tuple:
    doc = nlp(text)
    tokens = [
        token.lemma_.lower()
        for token in doc
        if (
            not token.is_stop
            and not token.is_punct
            and not token.is_space
            and len(token.lemma_) > 2
            and token.lemma_.lower() not in extra_stops
        )
    ]
    return " ".join(tokens), tokens


# ─────────────────────────────────────────────
# 3. BAG OF WORDS (exigence obligatoire prof)
# ─────────────────────────────────────────────
def build_bow(texts: list, out_dir: str) -> None:
    """
    Construit la matrice Bag of Words et sauvegarde
    les top termes pour comparaison avec TF-IDF.
    """
    import matplotlib.pyplot as plt

    print("\n[Preprocess] Construction du Bag of Words ...")
    bow_vectorizer = CountVectorizer(
        max_features=500,
        min_df=2,
        max_df=0.90,
        ngram_range=(1, 1),
    )
    bow_matrix = bow_vectorizer.fit_transform(texts)
    vocab      = bow_vectorizer.get_feature_names_out()
    counts     = np.asarray(bow_matrix.sum(axis=0)).flatten()

    # Top 25 termes par fréquence brute
    top_idx   = counts.argsort()[::-1][:25]
    top_terms = vocab[top_idx]
    top_counts = counts[top_idx]

    # Sauvegarder CSV
    df_bow = pd.DataFrame({"term": top_terms, "count": top_counts})
    bow_path = os.path.join(out_dir, "bow_top_terms.csv")
    df_bow.to_csv(bow_path, index=False)

    # Visualisation
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top_terms[::-1], top_counts[::-1], color="#7B68EE", alpha=0.85)
    ax.set_title("Bag of Words — Top 25 termes (fréquence brute)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Fréquence totale dans le corpus")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    bow_img = os.path.join(out_dir, "bow_top_terms.png")
    plt.savefig(bow_img, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[Preprocess] BoW sauvegardé → {bow_path}")
    print(f"[Preprocess] BoW visualisation → {bow_img}")
    print(f"[Preprocess] Top 5 BoW : {', '.join(top_terms[:5])}")
    print(f"[Preprocess] Matrice BoW : {bow_matrix.shape[0]} docs × {bow_matrix.shape[1]} termes")


# ─────────────────────────────────────────────
# 4. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def run():
    os.makedirs(PROC_DIR, exist_ok=True)

    # ── Charger ──
    print(f"[Preprocess] Chargement de {INPUT_CSV} ...")
    df = pd.read_csv(INPUT_CSV)
    print(f"[Preprocess] {len(df)} posts chargés")

    # ── Charger spaCy ──
    print("[Preprocess] Chargement du modèle spaCy ...")
    nlp = build_spacy_pipeline()
    print("[Preprocess] Modèle prêt ✓")

    # ── Étape 1 : nettoyage regex ──
    print("[Preprocess] Étape 1/3 — nettoyage regex ...")
    df["text_raw_clean"] = df["text"].apply(clean_raw)

    # Filtre min tokens : augmenté 5 → 8
    before = len(df)
    df = df[df["text_raw_clean"].str.split().str.len() >= 8].copy()
    print(f"[Preprocess] {before - len(df)} posts supprimés (< 8 mots après nettoyage)")

    # ── Étape 2 : lemmatisation ──
    print(f"[Preprocess] Étape 2/3 — lemmatisation de {len(df)} posts ...")
    tqdm.pandas(desc="Lemmatisation")

    results = df["text_raw_clean"].progress_apply(
        lambda t: lemmatize(t, nlp, EXTRA_STOPWORDS)
    )
    df["text_clean"] = results.apply(lambda x: x[0])
    df["tokens"]     = results.apply(lambda x: x[1])

    # Filtre post-lemmatisation
    before = len(df)
    df = df[df["tokens"].apply(len) >= 5].copy()
    print(f"[Preprocess] {before - len(df)} posts supprimés (< 5 tokens après lemmatisation)")

    # ── Étape 3 : Bag of Words ──
    print("[Preprocess] Étape 3/3 — Bag of Words ...")
    build_bow(df["text_clean"].tolist(), PROC_DIR)

    # ── Statistiques détaillées ──
    token_counts = df["tokens"].apply(len)
    print(f"\n[Preprocess] ══ Stats corpus final ══")
    print(f"  Posts total    : {len(df)}")
    print(f"  Par source     :")
    print(df["source"].value_counts().to_string())
    print(f"\n  Tokens/post    :")
    print(f"    Moyenne  : {token_counts.mean():.0f}")
    print(f"    Médiane  : {token_counts.median():.0f}")
    print(f"    Min/Max  : {token_counts.min()} / {token_counts.max()}")
    vocab_size = len(set(w for tokens in df["tokens"] for w in tokens))
    print(f"  Vocabulaire    : {vocab_size} mots uniques")

    # ── Sauvegarde ──
    df.to_csv(OUTPUT_CSV, index=False)
    print("\n" + "="*45)
    print(f"  ✅ Données nettoyées → {OUTPUT_CSV}")
    print("="*45)

    return df


if __name__ == "__main__":
    run()