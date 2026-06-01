"""
src/ingest.py
-------------
Charge le CSV Kaggle (Reddit r/MachineLearning) + collecte Hacker News live,
unifie les deux sources, filtre les posts IA, et sauvegarde dans data/raw/unified_raw.csv
"""

import os
import requests
import pandas as pd
from tqdm import tqdm
from time import sleep
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# CHEMINS
# ─────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR    = os.path.join(ROOT, "data", "raw")
KAGGLE_CSV = os.path.join(RAW_DIR, "MachineLearning_reddit.csv")
OUTPUT_CSV = os.path.join(RAW_DIR, "unified_raw.csv")

# ─────────────────────────────────────────────
# MOTS-CLÉS FILTRE IA  (pour Hacker News)
# ─────────────────────────────────────────────
AI_KEYWORDS = [
    "llm", "gpt", "openai", "anthropic", "claude", "gemini",
    "mistral", "llama", "ai", "artificial intelligence",
    "machine learning", "deep learning", "transformer",
    "neural network", "chatgpt", "stable diffusion",
]


# ─────────────────────────────────────────────
# 1. CHARGER LE CSV KAGGLE (Reddit)
# ─────────────────────────────────────────────
def load_kaggle_reddit(path: str) -> pd.DataFrame:
    """
    Charge le CSV Kaggle et normalise les colonnes
    vers le schéma unifié du projet.
    """
    print(f"[Reddit] Chargement de {path} ...")
    df = pd.read_csv(path)

    print(f"[Reddit] Colonnes disponibles : {df.columns.tolist()}")
    print(f"[Reddit] {len(df)} lignes chargées")

    # ── Normalisation des noms de colonnes ──
    # Priorité : created_utc > created > timestamp (pour éviter les doublons)
    col_map = {
        "selftext":        "body",
        "text":            "body",
        "author":          "username",
        "author_fullname": "username",
        "ups":             "score",
        "comments":        "num_comments",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # ── Choisir la colonne de date (priorité décroissante) ──
    for date_col in ["created_utc", "created", "timestamp"]:
        if date_col in df.columns and "created_at" not in df.columns:
            df = df.rename(columns={date_col: "created_at"})
            break

    # ── Supprimer les colonnes de date résiduelles ──
    for leftover in ["created_utc", "created", "timestamp"]:
        if leftover in df.columns:
            df = df.drop(columns=[leftover])

    # ── Colonnes minimales obligatoires ──
    for col in ["title", "body", "username", "score", "num_comments", "created_at"]:
        if col not in df.columns:
            df[col] = None

    # ── Métadonnées source ──
    df["source"]    = "reddit"
    df["subreddit"] = df.get("subreddit", "MachineLearning")

    # ── Texte unifié (titre + corps) ──
    df["text"] = (
        df["title"].fillna("") + " " + df["body"].fillna("")
    ).str.strip()

    # ── Nettoyage basique ──
    df = df[df["text"].str.len() > 20]
    df["created_at"] = pd.to_datetime(df["created_at"], unit="s", errors="coerce")

    return df[[
        "source", "subreddit", "title", "body", "text",
        "username", "score", "num_comments", "created_at"
    ]]


# ─────────────────────────────────────────────
# 2. COLLECTER HACKER NEWS (live)
# ─────────────────────────────────────────────
HN_BASE = "https://hacker-news.firebaseio.com/v0"

def fetch_hn_top_ids(limit: int = 500) -> list:
    r = requests.get(f"{HN_BASE}/topstories.json", timeout=10)
    r.raise_for_status()
    return r.json()[:limit]

def fetch_hn_item(item_id: int) -> dict:
    r = requests.get(f"{HN_BASE}/item/{item_id}.json", timeout=10)
    r.raise_for_status()
    return r.json() or {}

def collect_hacker_news(limit: int = 500) -> pd.DataFrame:
    """
    Collecte les top stories de Hacker News,
    filtre sur les mots-clés IA, retourne un DataFrame unifié.
    """
    print(f"[HackerNews] Collecte de {limit} stories ...")
    ids     = fetch_hn_top_ids(limit)
    stories = []

    for sid in tqdm(ids, desc="HackerNews"):
        try:
            item = fetch_hn_item(sid)
        except Exception:
            continue

        if item.get("type") != "story":
            continue

        title = item.get("title", "") or ""
        body  = item.get("text",  "") or ""
        text  = (title + " " + body).lower()

        # ── Filtre IA ──
        if not any(kw in text for kw in AI_KEYWORDS):
            continue

        stories.append({
            "source":       "hackernews",
            "subreddit":    None,
            "title":        title,
            "body":         body,
            "text":         (title + " " + body).strip(),
            "username":     item.get("by",          ""),
            "score":        item.get("score",         0),
            "num_comments": item.get("descendants",   0),
            "created_at":   pd.to_datetime(item.get("time"), unit="s", errors="coerce"),
        })
        sleep(0.05)   # politesse API

    print(f"[HackerNews] {len(stories)} posts IA trouvés")
    return pd.DataFrame(stories)


# ─────────────────────────────────────────────
# 3. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def run():
    # ── Reddit ──
    if not os.path.exists(KAGGLE_CSV):
        raise FileNotFoundError(
            f"\n CSV Kaggle introuvable : {KAGGLE_CSV}\n"
            "→ Télécharge-le ici :\n"
            "  https://www.kaggle.com/datasets/mathurinache/reddit-machine-learning-posts\n"
            "  et place-le dans  data/raw/MachineLearning_reddit.csv\n"
        )
    df_reddit = load_kaggle_reddit(KAGGLE_CSV)

    # ── Hacker News ──
    try:
        df_hn = collect_hacker_news(limit=500)
    except Exception as e:
        print(f"[HackerNews] Erreur réseau : {e}  →  On continue sans HN.")
        df_hn = pd.DataFrame()

    # ── Fusion ──
    frames = [df_reddit]
    if not df_hn.empty:
        frames.append(df_hn)

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["text"])
    df = df[df["text"].str.len() > 20]

    # ── Sauvegarde ──
    os.makedirs(RAW_DIR, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    # ── Résumé ──
    print("\n" + "="*45)
    print(f"   Dataset unifié  →  {OUTPUT_CSV}")
    print(f"  Total posts       :  {len(df)}")
    print(f"\n  Par source :")
    print(df["source"].value_counts().to_string())
    print(f"\n  Période : {df['created_at'].min()}  →  {df['created_at'].max()}")
    print("="*45)

    return df


if __name__ == "__main__":
    run()