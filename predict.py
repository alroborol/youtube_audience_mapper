"""
predict.py — Given a new blog post (title + tags), predict audience reception
             by projecting it into the learned subgroup space.

Usage:
  python predict.py --title "Why AI will replace your job" --tags "AI,jobs,automation"

Output:
  - Predicted subgroup mix (% of each audience likely to read)
  - Sentiment forecast per subgroup
  - Overall reception score
"""

import argparse
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict

import config

# Subgroup sentiment priors: how each group typically reacts to relevant content
# Scale: -1 (hostile) → 0 (neutral) → 1 (enthusiastic)
SENTIMENT_PRIORS = {
    "AI Optimists":               0.8,
    "Wealth/Money Focused":       0.5,
    "Conservatives":             -0.2,
    "Evidence Pragmatists":       0.2,
    "Progressive/Social":         0.1,
    "Lifestyle/Self-Improvement": 0.3,
    "News Junkies":               0.4,
    "Noise":                      0.0,
}

CONTROVERSY_TOPICS = {
    "AI Optimists":               ["regulation", "job loss", "ban ai", "dangerous ai"],
    "Conservatives":              ["woke", "censorship", "socialism", "open borders"],
    "Progressive/Social":         ["capitalism", "musk", "trump", "deregulation"],
    "Wealth/Money Focused":       ["tax", "redistribute", "ubi"],
    "Evidence Pragmatists":       ["no evidence", "conspiracy", "miracle", "proven"],
}


def load_cluster_centroids(metadata_path: str = config.METADATA_FILE) -> dict:
    """Compute mean UMAP-2d position per cluster label."""
    with open(metadata_path) as f:
        metadata = json.load(f)

    groups = defaultdict(list)
    for m in metadata:
        groups[m["cluster_label"]].append([m["umap_x"], m["umap_y"]])

    return {
        label: np.mean(coords, axis=0)
        for label, coords in groups.items()
    }


def predict(title: str, tags: list[str], verbose: bool = True) -> dict:
    with open(config.REPORT_FILE) as f:
        report = json.load(f)

    embedder = SentenceTransformer(config.EMBEDDING_MODEL)

    # Embed the new post
    text = f"{title} {' '.join(tags)}"
    new_embedding = embedder.encode([text])

    # Load all video embeddings (from metadata) for similarity
    with open(config.METADATA_FILE) as f:
        metadata = json.load(f)

    # Find top-20 most similar videos by title/tag (proxy for embedding similarity)
    # We use cluster label distribution of nearest neighbours → audience mix
    video_texts  = [f"{m['title']} {' '.join(m.get('tags', []))}" for m in metadata]
    video_labels = [m["cluster_label"] for m in metadata]

    video_embeddings = embedder.encode(video_texts, batch_size=64, show_progress_bar=False)
    sims = cosine_similarity(new_embedding, video_embeddings)[0]

    top_k   = 30
    top_idx = np.argsort(sims)[::-1][:top_k]

    # Weight each neighbour by similarity score
    label_weights = defaultdict(float)
    for i in top_idx:
        label_weights[video_labels[i]] += float(sims[i])

    total_weight = sum(label_weights.values()) or 1.0
    audience_mix = {
        label: round(w / total_weight * 100, 1)
        for label, w in sorted(label_weights.items(), key=lambda x: -x[1])
    }

    # Controversy check
    text_lower = text.lower()
    controversy_flags = {}
    for subgroup, triggers in CONTROVERSY_TOPICS.items():
        hits = [t for t in triggers if t in text_lower]
        if hits:
            controversy_flags[subgroup] = hits

    # Reception forecast per subgroup
    reception = {}
    for label, pct in audience_mix.items():
        base    = SENTIMENT_PRIORS.get(label, 0.0)
        penalty = -0.3 * len(controversy_flags.get(label, []))
        score   = max(-1.0, min(1.0, base + penalty))
        reception[label] = {
            "audience_pct":    pct,
            "sentiment_score": round(score, 2),
            "controversial":   label in controversy_flags,
        }

    # Overall weighted sentiment
    overall = sum(
        v["audience_pct"] / 100 * v["sentiment_score"]
        for v in reception.values()
    )

    result = {
        "title":            title,
        "tags":             tags,
        "audience_mix":     audience_mix,
        "reception":        reception,
        "overall_sentiment": round(overall, 3),
        "controversy_flags": controversy_flags,
    }

    if verbose:
        print(f"\n📝 Post: \"{title}\"")
        print(f"   Tags: {', '.join(tags)}\n")
        print("📊 Predicted Audience Mix:")
        for label, pct in audience_mix.items():
            r     = reception[label]
            bar   = "█" * int(pct / 3)
            flag  = "⚠️ " if r["controversial"] else "   "
            score = r["sentiment_score"]
            mood  = "😍" if score > 0.5 else "🙂" if score > 0.1 else "😐" if score > -0.1 else "😤"
            print(f"  {flag}{label:<30} {pct:5.1f}%  {bar}  {mood} {score:+.2f}")

        print(f"\n🎯 Overall reception score: {overall:+.3f}  ", end="")
        print("(positive)" if overall > 0.1 else "(neutral)" if overall > -0.1 else "(controversial)")

        if controversy_flags:
            print(f"\n⚠️  Controversy triggers:")
            for sg, words in controversy_flags.items():
                print(f"  {sg}: [{', '.join(words)}]")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict blog post reception")
    parser.add_argument("--title", required=True, help="Blog post title")
    parser.add_argument("--tags",  default="",    help="Comma-separated topic tags")
    args = parser.parse_args()

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    predict(args.title, tags)
