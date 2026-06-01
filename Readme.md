#  AI Discourse Analysis — Text Mining Pipeline

> Analysing public discourse on Artificial Intelligence across Reddit and Hacker News using a complete NLP pipeline: TF-IDF, Word2Vec, BERT embeddings, sentiment analysis, BERTopic, and Named Entity Recognition.

**Course:** DATA_INE2_2026 · Pr. EL ASRI Ikram · INPT  
**Dataset:** Reddit r/MachineLearning (Kaggle) + Hacker News API  
**Stack:** Python · spaCy · HuggingFace · BERTopic · scikit-learn · Streamlit

---

##  Table of Contents

- [Project Overview](#-project-overview)
- [Business Value](#-business-value)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Pipeline Steps](#-pipeline-steps)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [What's Next](#-whats-next)
- [Limitations](#-limitations)

---

##  Project Overview

Thousands of posts on Reddit and Hacker News discuss AI every day — but this data is raw, massive, and impossible to analyse manually. This project builds an end-to-end text mining pipeline that automatically extracts structured knowledge from this unstructured social media data.

**Research questions:**
- What are the dominant themes in public AI discourse?
- Is sentiment different between Reddit (researchers) and Hacker News (practitioners)?
- Which organisations and figures dominate the conversation?
- How has the tone around AI evolved from 2020 to 2026?

---

##  Business Value

This project replicates the work done by **Market Intelligence** teams at companies like Brandwatch and Sprinklr — transforming social noise into actionable strategic insights. Real-world applications include:

- **AI companies** (OpenAI, Google, Anthropic) monitoring public perception of their products in real time
- **Investors and VCs** gauging community traction before committing to AI startups
- **Journalists and think tanks** tracking how opinion on AI regulation, job displacement, and ethics evolves
- **HR and recruiters** using ML discourse signals to anticipate which skills will be in demand in 6 months

---

##  Architecture

![Pipeline Architecture](docs/architecture.png)

---

The pipeline is organised into 6 layers:

| Layer | Tools | Description |
|-------|-------|-------------|
| **Sources** | Reddit API, HackerNews API, NewsAPI, RSS | Multi-source data collection |
| **Ingestion** | Airflow, Great Expectations | Orchestration, validation, deduplication |
| **Storage** | PostgreSQL, dbt, S3 | Raw lake → star schema warehouse |
| **NLP / ML** | spaCy, HuggingFace, BERTopic | Full text mining pipeline |
| **Serving** | FastAPI, Streamlit, Docker | REST API + interactive dashboard |
| **Ops** | MLflow, Evidently AI, DVC | Monitoring, drift detection, versioning |

---

##  Dataset

| Source | Method | Posts | Period | Content |
|--------|--------|-------|--------|---------|
| Reddit r/MachineLearning | Kaggle CSV | 466 | 2020–2021 | Discussions, papers, projects |
| Hacker News | REST API (live) | 131 | 2026 | Tech news, industry debates |
| **Total (after cleaning)** | unified_raw.csv | **535** | 2020–2026 | Multi-source, deduplicated |

**Key corpus statistics after preprocessing:**
- Posts retained: 535 / 599 (89.3%)
- Average tokens per post: 56
- Median tokens per post: 36
- Unique vocabulary: 5,190 words
- BoW matrix: 535 docs × 500 terms

**Identified data issues:**
- Class imbalance: 82% Reddit vs 18% Hacker News
- Missing values: some Reddit posts have empty `body` fields
- Temporal bias: Reddit data from 2020–21, HN data from 2026
- Text noise: URLs, `u/` mentions, HTML tags, spaCy artefacts (`datum`)

---

##  Pipeline Steps

### Step 1 — Data Collection (`src/ingest.py`)

Loads the Kaggle Reddit CSV and collects live Hacker News stories via their public REST API (no key needed). Filters HN stories by AI-related keywords, unifies both sources into a single `unified_raw.csv`, and deduplicates by text hash.

```bash
python src/ingest.py
```

**Output:** `data/raw/unified_raw.csv` — 599 posts, 2 sources

---

### Step 2 — Text Preprocessing (`src/preprocess.py`)

A 3-stage cleaning pipeline applied to all posts:

| Stage | Operation | Tool |
|-------|-----------|------|
| 1 | Regex cleaning | HTML, URLs, `u/`, `r/`, emojis, hashtags, numbers | Python re |
| 2 | Tokenisation + stopword removal + lemmatisation | spaCy `en_core_web_sm` |
| 3 | Bag of Words matrix | scikit-learn `CountVectorizer` |

**Custom stopword list** includes generic words (`new`, `look`, `find`, `work`) and spaCy artefacts (`datum` — Latin lemma of "data"), plus corpus-specific noise (`ardms`, `shel`, `cod`).

**Posts filtered:** any post with fewer than 8 words after regex cleaning, or fewer than 5 tokens after lemmatisation.

```bash
python src/preprocess.py
```

**Output:** `data/processed/unified_clean.csv`, `data/processed/bow_top_terms.png`

---

### Step 3 — TF-IDF Analysis (`src/tfidf.py`)

Applies TF-IDF (Term Frequency – Inverse Document Frequency) to extract the most important keywords per source. Unlike Bag of Words (raw frequency), TF-IDF penalises terms that appear too often across all documents, surfacing terms that are distinctive to each source.

**Parameters:**
- `max_features=1000`, `ngram_range=(1,2)` (unigrams + bigrams)
- `min_df=2` (ignore hapax), `max_df=0.85` (ignore near-universal terms)
- `sublinear_tf=True` (log-scaling)

**Key finding:** Reddit vocabulary is academic (`model`, `paper`, `dataset`, `train`) while Hacker News vocabulary is industrial (`google`, `openai`, `llm`, `agent`). The two communities discuss the same topics with fundamentally different framings.

```bash
python src/tfidf.py
```

**Output:** `data/processed/tfidf/` — 3 CSV files + 3 charts (global barplot, source comparison, wordclouds)

---

### Step 4 — Word Embeddings (`src/embeddings.py`)

Trains a Word2Vec model (Skip-Gram) on the cleaned corpus, then reduces the 50-dimensional embedding space to 2D with t-SNE for visualisation. Groups words by thematic cluster (Models & Architecture, Training, Industry, Research, Applications).

**Parameters (v2 — optimised for small corpus):**
- `vector_size=50` (reduced from 100 — avoids overfitting on ~500 posts)
- `min_count=3`, `epochs=30`, `sg=1` (Skip-Gram)
- t-SNE: `perplexity=15`, `max_iter=1000`, `init=pca`

**Key finding:** The t-SNE map shows natural semantic clusters — `neural`, `network`, `layer`, `transformer` cluster together (architecture terms), while `learn`, `learning`, `deep` cluster separately (training terms). This confirms that Word2Vec has captured domain-relevant semantic structure.

**Known limitation:** With 535 posts, Word2Vec produces some spurious associations (e.g. `openai → anthropic, backbone, ipo`). This motivates the move to BERT contextual embeddings in the next step.

```bash
python src/embeddings.py
```

**Output:** `data/processed/embeddings/` — `word2vec.model`, `tsne_plot.png`, `similar_words.csv`, `analogies.csv`

---

### Step 5 — BERT Embeddings & Clustering (`src/bert_embeddings.py`)

Encodes every post as a 384-dimensional dense vector using `sentence-transformers/all-MiniLM-L6-v2` — a lightweight BERT variant optimised for sentence-level semantic similarity. Unlike Word2Vec (one fixed vector per word), BERT produces one vector per sentence, capturing full context.

**Key difference from Word2Vec:**

| | Word2Vec | BERT |
|--|----------|------|
| Unit | Single word | Full sentence |
| Context | None | Bidirectional |
| "bank" | One vector always | Different vector in "river bank" vs "bank account" |

**Clustering:** K-Means with k=5, evaluated with the silhouette score and elbow method. The low silhouette score (0.020) is expected — AI discourse posts naturally overlap in topic.

**5 clusters identified:**

| Cluster | Name | Representative keywords |
|---------|------|------------------------|
| C0 | Industry LLM | `llm`, `openai`, `agent`, `google` |
| C1 | Research & Code | `research`, `project`, `agent`, `code` |
| C2 | Deep Learning Practitioner | `pytorch`, `inference`, `gpu`, `training` |
| C3 | Vision & Generative | `image`, `gan`, `stylegan`, `video` |
| C4 | ML Fundamentals | `learn`, `dataset`, `machine`, `language` |

```bash
python src/bert_embeddings.py
```

**Output:** `data/processed/bert/` — `bert_embeddings.npy`, `bert_tsne.png`, `optimal_k.png`, `cluster_keywords.csv`

---

### Step 6 — Sentiment Analysis (`src/sentiment.py`)

Classifies every post as Positive / Neutral / Negative using `cardiffnlp/twitter-roberta-base-sentiment-latest` — a RoBERTa model fine-tuned on social media text. The original (non-lemmatised) text is encoded to preserve sentiment markers (`amazing`, `terrible`, `frustrated`).

**Results:**

| Sentiment | Count | Percentage |
|-----------|-------|------------|
| Neutral | 405 | 75.7% |
| Positive | 84 | 15.7% |
| Negative | 46 | 8.6% |

**Key findings:**
- Hacker News is significantly more negative (14.3%) than Reddit (4.9%) — HN community is more critical and sceptical of AI industry claims
- Reddit is more positive (10.1% vs 2.4%) — reflects the enthusiastic researcher demographic of r/MachineLearning
- Cluster C2 (Industry LLM: google, openai, agent) has the highest negativity (18%) — scepticism directed at large tech companies
- 75.7% neutral reflects the technical, factual nature of ML discourse — posts tend to be announcements and paper summaries rather than opinion pieces

```bash
python src/sentiment.py
```

**Output:** `data/processed/sentiment/` — 4 charts + `top_posts.csv`

---

### Step 7 — Topic Modeling & NER (`src/topics_ner.py`)

**Part 1 — BERTopic:** Discovers latent topics automatically by combining BERT embeddings + UMAP dimensionality reduction + HDBSCAN clustering. Reuses pre-computed embeddings from Step 5. No labels needed — fully unsupervised.

**7 topics discovered:**

| Topic | Posts | Keywords |
|-------|-------|----------|
| T0 | 158 | network, model, dataset, training, deep |
| T1 | 61 | agent, code, solution, request, learn |
| T2 | 39 | image, gan, paper, stylegan, font |
| T3 | 25 | openai, google, incident, railway, ipo |
| T4 | 21 | song, audio, evomusart, music, voice |
| T5 | 16 | image, annotation, label, frame, object |
| T6 | 11 | review, iclr, score, submission, reviewer |

T6 (ICLR peer review) is particularly notable — BERTopic isolated a niche academic discussion that no other method detected.

**Part 2 — Named Entity Recognition (spaCy):** Extracts ORG, PERSON, GPE, and PRODUCT entities from the original text. A blacklist of 30 technical acronyms (`rl`, `cnn`, `gpu`, `ram`, `sql`...) filters false positives that `en_core_web_sm` misclassifies as organisations.

**Top entities:**

| Type | Top entities |
|------|-------------|
| ORG | Google (15), PyTorch (15), MLOps (9), GPT-3 (9), Microsoft (6) |
| PERSON | Justin Marsico (3), Sam Altman... |
| GPE | US, Zurich, Reddit |
| PRODUCT | GitHub, M1, Apache 2.0 |

```bash
python src/topics_ner.py
```

**Output:** `data/processed/topics_ner/` — `topic_keywords.csv` + 4 NER charts

---

##  Results

### Summary table

| Method | Main result | Evaluation |
|--------|-------------|------------|
| Bag of Words | Top 25 raw frequency terms | ✅ Baseline established |
| TF-IDF | Reddit = academic, HN = industrial | ✅ Clear source differentiation |
| Word2Vec + t-SNE | 5 semantic clusters visible | ⚠️ Small corpus limits quality |
| BERT K-Means | 5 coherent thematic clusters | Silhouette: 0.020 (expected) |
| Sentiment BERT | HN 14% negative vs Reddit 5% | ✅ Significant source difference |
| BERTopic | 7 topics incl. ICLR peer review | ✅ Coherent, interpretable |
| NER spaCy | Google, PyTorch dominate | ⚠️ Blacklist required |

### Key insights

1. **Two distinct communities:** Reddit r/MachineLearning speaks the language of researchers (papers, datasets, training), while Hacker News speaks the language of practitioners (agents, products, companies, incidents).

2. **Sentiment asymmetry:** Hacker News is nearly 3× more negative than Reddit on AI topics. The most negative cluster is "Industry LLM" — scepticism is directed at large tech companies, not at AI research itself.

3. **Topic T6 (ICLR review)** emerged spontaneously from BERTopic without any labelling — confirming that the model captures genuine latent structure in the data.

4. **Google and PyTorch dominate** the organisational landscape of AI discourse, mentioned significantly more on Reddit than on Hacker News.

---

##  Project Structure

```
ai_discourse/
├── data/
│   ├── raw/
│   │   ├── MachineLearning_reddit.csv   # Kaggle source
│   │   └── unified_raw.csv              # merged + deduplicated
│   └── processed/
│       ├── unified_clean.csv            # after preprocessing (+ sentiment + cluster cols)
│       ├── bow_top_terms.csv / .png     # Bag of Words
│       ├── tfidf/                       # TF-IDF outputs
│       ├── embeddings/                  # Word2Vec + t-SNE
│       ├── bert/                        # BERT embeddings + clustering
│       ├── sentiment/                   # sentiment charts
│       └── topics_ner/                  # BERTopic + NER outputs
├── src/
│   ├── ingest.py                        # Step 1 — data collection
│   ├── preprocess.py                    # Step 2 — cleaning, BoW, lemmatisation
│   ├── tfidf.py                         # Step 3 — TF-IDF keyword extraction
│   ├── embeddings.py                    # Step 4 — Word2Vec + t-SNE
│   ├── bert_embeddings.py               # Step 5 — BERT + K-Means clustering
│   ├── sentiment.py                     # Step 6 — RoBERTa sentiment analysis
│   └── topics_ner.py                    # Step 7 — BERTopic + spaCy NER
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_tfidf.ipynb
│   ├── 03_embeddings.ipynb
│   ├── 04_bert.ipynb
│   └── 05_topics_sentiment.ipynb
├── docs/
│   └── architecture.png                 # pipeline architecture diagram
├── dashboard/                           # Streamlit app (planned)
├── dags/                                # Airflow DAGs (planned)
├── models/                              # dbt models (planned)
├── requirements.txt
├── .env                                 # API keys — never commit
├── .gitignore
└── README.md
```

---

##  Installation

**Prerequisites:** Python 3.10+

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/ai-discourse-analysis.git
cd ai-discourse-analysis

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Mac / Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download spaCy language model
python -m spacy download en_core_web_sm

# 5. Add your Kaggle dataset
# Download from: https://www.kaggle.com/datasets/mathurinache/reddit-machine-learning-posts
# Place at: data/raw/MachineLearning_reddit.csv
```

---

##  Usage

Run the full pipeline step by step:

```bash
# Step 1 — collect and merge data sources
python src/ingest.py

# Step 2 — clean text, build BoW
python src/preprocess.py

# Step 3 — TF-IDF keyword extraction
python src/tfidf.py

# Step 4 — Word2Vec embeddings + t-SNE
python src/embeddings.py

# Step 5 — BERT embeddings + K-Means clustering (~2 min, downloads ~80MB)
python src/bert_embeddings.py

# Step 6 — sentiment analysis (~5 min, downloads ~500MB on first run)
python src/sentiment.py

# Step 7 — BERTopic topic modeling + NER
python src/topics_ner.py
```

All outputs land in `data/processed/` organised by step.

---

##  What's Next

The following features are planned but not yet implemented:

### Data Engineering layer
- [ ] **Airflow DAG** — schedule the full pipeline to run daily, pick up new HN posts automatically
- [ ] **Great Expectations** — data quality checks at ingestion (schema validation, null checks, outlier detection)
- [ ] **PostgreSQL + dbt** — replace CSV files with a proper star schema warehouse (`fact_posts`, `dim_user`, `dim_date`, `dim_platform`, `dim_sentiment`)
- [ ] **NewsAPI + arXiv ingestion** — expand corpus from ~500 to ~5,000+ posts for more robust Word2Vec and BERTopic results

### ML improvements
- [ ] **HDBSCAN + UMAP** — replace K-Means clustering for BERT embeddings; better handles non-spherical cluster shapes and automatically determines the number of clusters
- [ ] **Fine-tuned sentiment model** — current `twitter-roberta` gives 75.7% neutral on technical posts; fine-tuning on ML-specific labelled data would improve discrimination
- [ ] **GloVe pre-trained vectors** — add as comparison baseline to Word2Vec to show the advantage of corpus-specific training
- [ ] **`en_core_web_trf`** — upgrade spaCy NER model from `sm` to the transformer variant for better entity recognition on technical text

### Serving & deployment
- [ ] **Streamlit dashboard** — interactive exploration of all results: filter by source, cluster, date range; live sentiment analysis of any input text
- [ ] **FastAPI endpoint** — REST API exposing `/analyse` (sentiment + NER + topic prediction for any input text) and `/insights` (pre-computed corpus statistics)
- [ ] **Docker Compose** — containerise the full stack (PostgreSQL + Airflow + FastAPI + Streamlit) for one-command deployment

### MLOps
- [ ] **MLflow experiment tracking** — log all hyperparameters, metrics, and model artefacts for every pipeline run
- [ ] **Evidently AI drift detection** — monitor if the topic distribution or sentiment distribution shifts over time and trigger retraining
- [ ] **DVC** — version control for datasets and trained models alongside the Git repository

---

##  Limitations

- **Small corpus (535 posts):** Word2Vec quality is limited — some semantic neighbours are spurious. A corpus of 5,000+ posts would produce significantly more robust embeddings.
- **Temporal imbalance:** Reddit data is from 2020–2021 and Hacker News data from 2026. Time-series sentiment analysis is therefore unreliable.
- **Source imbalance:** 82% Reddit vs 18% Hacker News. Comparative results should be interpreted with this imbalance in mind.
- **Sentiment model:** `twitter-roberta` is calibrated for short, expressive tweets. Technical ML posts are factual by nature — 75.7% neutral is expected but limits fine-grained sentiment analysis.
- **NER false positives:** `en_core_web_sm` misclassifies technical acronyms (`RL`, `CNN`, `BERT`) as PERSON entities. The blacklist filter handles the most common cases but a transformer-based NER model would be more accurate.

---

##  References

- Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP 2019*.
- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv:2203.05794*.
- Barbieri, F. et al. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification. *EMNLP Findings*.
- Mikolov, T. et al. (2013). Distributed Representations of Words and Phrases and their Compositionality. *NeurIPS 2013*.
- Kaggle dataset: [Reddit Machine Learning Posts](https://www.kaggle.com/datasets/mathurinache/reddit-machine-learning-posts)
- Hacker News API: [https://hacker-news.firebaseio.com](https://hacker-news.firebaseio.com)


---

*Project developed as part of the Text Mining module — DATA_INE2_2026 — INPT Rabat*