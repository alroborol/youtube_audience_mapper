"""
model.py — UMAP dimensionality reduction + HDBSCAN clustering + auto-labeling.

Steps:
  1. Load feature matrix
  2. UMAP 10-dim (for HDBSCAN) + UMAP 2-dim (for plotting)
  3. HDBSCAN clustering on 10-dim embedding
  4. Auto-label each cluster from top TF-IDF keywords in titles + tags
  5. Map clusters to known audience archetypes
  6. Save enriched metadata + cluster report
"""

import json
import numpy as np
from collections import Counter, defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
import umap
import hdbscan

import config

# ── Known audience archetypes to match clusters against ───────────────────────
ARCHETYPES = {
    "AI Optimists":            ["ai", "gpt", "llm", "machine learning", "openai", "artificial intelligence",
                                 "chatgpt", "automation", "neural", "deep learning", "agi"],
    "Wealth/Money Focused":    ["money", "investing", "stocks", "crypto", "passive income", "wealth",
                                 "trading", "finance", "entrepreneur", "business", "roi", "income"],
    "Conservatives":           ["conservative", "freedom", "constitution", "maga", "election",
                                 "traditional", "liberty", "government", "taxes", "border", "second amendment"],
    "Evidence Pragmatists":    ["research", "study", "data", "science", "evidence", "analysis",
                                 "statistics", "experiment", "peer review", "facts", "methodology"],
    "Progressive/Social":      ["climate", "social justice", "diversity", "equity", "inclusion",
                                 "environment", "rights", "activism", "systemic", "marginalized"],
    "Lifestyle/Self-Improvement": ["productivity", "health", "fitness", "mindset", "habits",
                                    "morning routine", "wellness", "meditation", "self improvement"],
    "News Junkies":            ["news", "breaking", "politics", "election", "president", "congress",
                                 "media", "current events", "latest", "update", "today"],
}


def archetype_score(keywords: list[str], archetype_words: list[str]) -> float:
    """Fraction of top cluster keywords that overlap with archetype vocabulary."""
    kw_set = set(k.lower() for k in keywords)
    arch_set = set(archetype_words)
    if not kw_set:
        return 0.0
    return len(kw_set & arch_set) / len(kw_set)


def label_cluster(keywords: list[str]) -> tuple[str, float]:
    """Return (best_archetype_name, confidence_score) for a cluster."""
    scores = {
        name: archetype_score(keywords, words)
        for name, words in ARCHETYPES.items()
    }
    best = max(scores, key=scores.get)
    return best, scores[best]


def run_model(features_path: str = config.FEATURES_FILE,
              metadata_path: str = config.METADATA_FILE):

    print("📂 Loading features…")
    data     = np.load(features_path)
    features = data["features"]
    with open(metadata_path) as f:
        metadata = json.load(f)

    N = features.shape[0]
    print(f"   {N} videos, {features.shape[1]} features")

    # ── UMAP: 10-dim for clustering ────────────────────────────────────────────
    print("🗺  UMAP 10-dim (for clustering)…")
    reducer_10 = umap.UMAP(
        n_components=10,
        n_neighbors=config.UMAP_N_NEIGHBORS,
        min_dist=0.0,          # 0 = tighter clusters for HDBSCAN
        metric="cosine",
        random_state=42,
    )
    embedding_10 = reducer_10.fit_transform(features)

    # ── UMAP: 2-dim for plotting ───────────────────────────────────────────────
    print("🗺  UMAP 2-dim (for plotting)…")
    reducer_2 = umap.UMAP(
        n_components=2,
        n_neighbors=config.UMAP_N_NEIGHBORS,
        min_dist=config.UMAP_MIN_DIST,
        metric="cosine",
        random_state=42,
    )
    embedding_2 = reducer_2.fit_transform(features)

    # ── HDBSCAN clustering ─────────────────────────────────────────────────────
    print("🔍 HDBSCAN clustering…")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=config.HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=config.HDBSCAN_MIN_SAMPLES,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    cluster_labels = clusterer.fit_predict(embedding_10)

    n_clusters  = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise     = int((cluster_labels == -1).sum())
    print(f"   Found {n_clusters} clusters, {n_noise} noise points ({n_noise/N:.1%})")

    # ── TF-IDF keyword extraction per cluster ──────────────────────────────────
    print("🏷  Extracting cluster keywords…")
    cluster_docs = defaultdict(list)
    for i, label in enumerate(cluster_labels):
        if label == -1:
            continue
        m = metadata[i]
        text = f"{m['title']} {' '.join(m.get('tags', []))}"
        cluster_docs[label].append(text)

    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
    )
    all_docs    = [" ".join(cluster_docs[c]) for c in sorted(cluster_docs)]
    cluster_ids = sorted(cluster_docs.keys())

    tfidf_matrix = tfidf.fit_transform(all_docs)
    feature_names = np.array(tfidf.get_feature_names_out())

    cluster_keywords = {}
    for i, cid in enumerate(cluster_ids):
        top_idx = np.argsort(tfidf_matrix[i].toarray()[0])[::-1][:config.LABEL_TOP_KEYWORDS]
        cluster_keywords[cid] = feature_names[top_idx].tolist()

    # ── Label clusters → archetypes ────────────────────────────────────────────
    cluster_archetypes = {}
    for cid, kws in cluster_keywords.items():
        archetype, confidence = label_cluster(kws)
        cluster_archetypes[cid] = {
            "label":      archetype,
            "confidence": round(confidence, 3),
            "keywords":   kws,
        }

    # ── Compute % share ────────────────────────────────────────────────────────
    total_labeled = N - n_noise
    cluster_sizes = Counter(l for l in cluster_labels if l != -1)

    # Merge clusters that map to the same archetype
    archetype_counts = defaultdict(int)
    for cid, info in cluster_archetypes.items():
        archetype_counts[info["label"]] += cluster_sizes[cid]

    subgroup_report = []
    for archetype, count in sorted(archetype_counts.items(), key=lambda x: -x[1]):
        pct = count / N * 100
        subgroup_report.append({
            "subgroup":    archetype,
            "video_count": count,
            "percentage":  round(pct, 1),
        })

    # ── Enrich metadata with cluster info ──────────────────────────────────────
    for i, m in enumerate(metadata):
        cid = int(cluster_labels[i])
        m["cluster_id"]   = cid
        m["cluster_label"] = cluster_archetypes.get(cid, {}).get("label", "Noise")
        m["umap_x"]       = float(embedding_2[i, 0])
        m["umap_y"]       = float(embedding_2[i, 1])

    # ── Save ───────────────────────────────────────────────────────────────────
    with open(config.METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    report = {
        "n_videos":        N,
        "n_clusters":      n_clusters,
        "n_noise":         n_noise,
        "cluster_details": {
            str(cid): {**cluster_archetypes[cid], "size": cluster_sizes[cid]}
            for cid in cluster_ids
        },
        "subgroup_summary": subgroup_report,
    }
    with open(config.REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n📊 Subgroup summary:")
    for sg in subgroup_report:
        bar = "█" * int(sg["percentage"] / 2)
        print(f"  {sg['subgroup']:<30} {sg['percentage']:5.1f}%  {bar}")

    print(f"\n✅ Model saved → {config.METADATA_FILE}, {config.REPORT_FILE}")
    return metadata, report


if __name__ == "__main__":
    run_model()
