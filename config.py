import os

# ── YouTube API ────────────────────────────────────────────────────────────────
API_KEY = os.getenv("YOUTUBE_API_KEY", "YOUR_API_KEY_HERE")

# ── Collection settings ────────────────────────────────────────────────────────
VIDEOS_PER_CHANNEL = 20   # videos pulled per channel (max 50)
COMMENTS_PER_VIDEO = 30   # top comments fetched per video (for sentiment)

# ── Model settings ─────────────────────────────────────────────────────────────
# Sentence-transformer model for title/description embeddings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # fast, 384-dim, good quality

# UMAP
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST    = 0.1
UMAP_N_COMPONENTS = 2     # 2 = plot; use 10 before HDBSCAN for better clusters

# HDBSCAN
HDBSCAN_MIN_CLUSTER_SIZE = 12   # lower = more clusters; raise if too fragmented
HDBSCAN_MIN_SAMPLES      = 5

# How many top keywords to show per cluster label
LABEL_TOP_KEYWORDS = 8

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR       = "data"
OUTPUT_DIR     = "output"
VIDEOS_FILE    = f"{DATA_DIR}/videos.json"
FEATURES_FILE  = f"{DATA_DIR}/features.npz"
METADATA_FILE  = f"{DATA_DIR}/metadata.json"
PLOT_FILE      = f"{OUTPUT_DIR}/audience_map.html"
REPORT_FILE    = f"{OUTPUT_DIR}/subgroup_report.json"
