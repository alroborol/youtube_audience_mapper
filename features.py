"""
features.py — Build a numeric feature matrix from collected video data.

Features per video (all normalized to [0,1] or z-scored):
  ┌─ Engagement ─────────────────────────────────────────────────────────────┐
  │  engagement_rate   = (likes + comments) / views                          │
  │  comment_rate      = comments / views                                    │
  │  like_rate         = likes / views                                       │
  │  log_views         = log1p(view_count)  — scale-invariant reach          │
  └──────────────────────────────────────────────────────────────────────────┘
  ┌─ Semantic (384-dim compressed to 32) ───────────────────────────────────┐
  │  title + tags + description[:200] → sentence-transformer embedding      │
  │  PCA compressed to 32 dims before UMAP to reduce noise                  │
  └──────────────────────────────────────────────────────────────────────────┘
  ┌─ Sentiment ──────────────────────────────────────────────────────────────┐
  │  comment_sentiment_mean  = VADER compound score averaged over comments   │
  │  comment_sentiment_std   = spread (controversy signal)                   │
  └──────────────────────────────────────────────────────────────────────────┘
  ┌─ Duration ──────────────────────────────────────────────────────────────┐
  │  log_duration_secs  (log1p of total seconds)                             │
  └──────────────────────────────────────────────────────────────────────────┘
"""

import json
import re
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer

import config

# ISO 8601 duration → seconds
_ISO_RE = re.compile(
    r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", re.IGNORECASE
)

def parse_duration(duration_str: str) -> int:
    m = _ISO_RE.match(duration_str or "PT0S")
    if not m:
        return 0
    h, mn, s = (int(x) if x else 0 for x in m.groups())
    return h * 3600 + mn * 60 + s


def build_features(videos_path: str = config.VIDEOS_FILE):
    print("📂 Loading video data…")
    with open(videos_path) as f:
        videos = json.load(f)

    print(f"   {len(videos)} videos loaded")

    analyzer   = SentimentIntensityAnalyzer()
    embedder   = SentenceTransformer(config.EMBEDDING_MODEL)

    # ── Engagement features ────────────────────────────────────────────────────
    print("⚙  Computing engagement features…")
    engagement = []
    for v in videos:
        views    = max(v["view_count"], 1)
        likes    = v["like_count"]
        comments = v["comment_count"]
        duration = parse_duration(v.get("duration", "PT0S"))

        engagement.append([
            np.log1p(views),
            (likes + comments) / views,       # engagement_rate
            comments / views,                 # comment_rate
            likes / views,                    # like_rate
            np.log1p(duration),               # log_duration
        ])

    engagement = np.array(engagement, dtype=np.float32)

    # ── Sentiment features ─────────────────────────────────────────────────────
    print("💬 Computing comment sentiment…")
    sentiments = []
    for v in videos:
        scores = [
            analyzer.polarity_scores(c)["compound"]
            for c in v.get("comments_text", [])
            if c.strip()
        ]
        if scores:
            sentiments.append([np.mean(scores), np.std(scores)])
        else:
            sentiments.append([0.0, 0.0])

    sentiments = np.array(sentiments, dtype=np.float32)

    # ── Text embeddings ────────────────────────────────────────────────────────
    print("🔤 Generating title/tag embeddings…")
    texts = []
    for v in videos:
        tags = " ".join(v.get("tags", [])[:20])
        text = f"{v['title']} {tags} {v.get('description','')[:200]}"
        texts.append(text)

    embeddings = embedder.encode(texts, batch_size=64, show_progress_bar=True)
    # Compress 384 → 32 dims with PCA before UMAP (denoising)
    print("   PCA 384→32 dims…")
    pca = PCA(n_components=min(32, embeddings.shape[1]))
    embeddings_32 = pca.fit_transform(embeddings).astype(np.float32)
    print(f"   Explained variance: {pca.explained_variance_ratio_.sum():.1%}")

    # ── Combine & scale ────────────────────────────────────────────────────────
    print("🔗 Combining feature blocks…")
    # Weight blocks: embeddings carry most semantic signal, engagement + sentiment ground it
    scaler_eng  = StandardScaler()
    scaler_sent = StandardScaler()
    scaler_emb  = StandardScaler()

    eng_scaled  = scaler_eng.fit_transform(engagement)   # (N, 5)
    sent_scaled = scaler_sent.fit_transform(sentiments)  # (N, 2)
    emb_scaled  = scaler_emb.fit_transform(embeddings_32)  # (N, 32)

    # Upweight embeddings × 1.5, engagement × 1.0, sentiment × 0.8
    feature_matrix = np.hstack([
        emb_scaled  * 1.5,
        eng_scaled  * 1.0,
        sent_scaled * 0.8,
    ]).astype(np.float32)

    print(f"   Feature matrix shape: {feature_matrix.shape}")

    # ── Metadata for plotting ──────────────────────────────────────────────────
    metadata = [{
        "video_id":       v["video_id"],
        "title":          v["title"],
        "channel_title":  v["channel_title"],
        "view_count":     v["view_count"],
        "like_count":     v["like_count"],
        "comment_count":  v["comment_count"],
        "tags":           v.get("tags", [])[:10],
        "url":            f"https://youtu.be/{v['video_id']}",
        "sentiment_mean": float(sentiments[i][0]),
    } for i, v in enumerate(videos)]

    # ── Save ───────────────────────────────────────────────────────────────────
    Path(config.DATA_DIR).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.FEATURES_FILE, features=feature_matrix)
    with open(config.METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"✅ Features saved → {config.FEATURES_FILE}")
    return feature_matrix, metadata


if __name__ == "__main__":
    build_features()
