"""
plot.py — Interactive Plotly scatter map of audience subgroups.

Output: output/audience_map.html  (open in any browser)

Each dot = one YouTube video
  Color   = detected subgroup / cluster
  Size    = log(view_count)
  Hover   = title, channel, views, likes, sentiment, keywords
"""

import json
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from collections import defaultdict

import config

# Colorblind-friendly palette (max 10 clusters)
PALETTE = px.colors.qualitative.Safe


def build_plot(metadata_path: str = config.METADATA_FILE,
               report_path:   str = config.REPORT_FILE,
               out_path:      str = config.PLOT_FILE):

    with open(metadata_path) as f:
        metadata = json.load(f)
    with open(report_path) as f:
        report = json.load(f)

    # Group metadata by cluster label
    groups = defaultdict(list)
    for m in metadata:
        groups[m["cluster_label"]].append(m)

    fig = go.Figure()

    for idx, (label, items) in enumerate(sorted(groups.items())):
        xs      = [m["umap_x"]      for m in items]
        ys      = [m["umap_y"]      for m in items]
        sizes   = [max(6, np.log1p(m["view_count"]) * 1.5) for m in items]
        colors  = [m["sentiment_mean"] for m in items]

        hover = [
            f"<b>{m['title'][:70]}</b><br>"
            f"Channel: {m['channel_title']}<br>"
            f"Views: {m['view_count']:,}  Likes: {m['like_count']:,}  Comments: {m['comment_count']:,}<br>"
            f"Sentiment: {m['sentiment_mean']:+.2f}<br>"
            f"Tags: {', '.join(m.get('tags', [])[:5])}<br>"
            f"<a href='{m['url']}'>▶ Watch</a>"
            for m in items
        ]

        color = PALETTE[idx % len(PALETTE)]
        is_noise = label == "Noise"

        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="markers",
            name=f"{'⬚ ' if is_noise else ''}{label} ({len(items)})",
            marker=dict(
                size=sizes,
                color=color,
                opacity=0.3 if is_noise else 0.75,
                line=dict(width=0.5, color="white"),
            ),
            text=hover,
            hovertemplate="%{text}<extra></extra>",
        ))

    # ── Build subgroup summary table as annotation ─────────────────────────────
    summary = report["subgroup_summary"]
    table_text = "<b>Subgroup Summary</b><br>" + "<br>".join(
        f"{r['subgroup'][:22]:<22} {r['percentage']:5.1f}%"
        for r in summary
    )

    fig.add_annotation(
        text=table_text,
        align="left",
        showarrow=False,
        xref="paper", yref="paper",
        x=1.01, y=1.0,
        xanchor="left", yanchor="top",
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="#aaa",
        borderwidth=1,
        font=dict(family="monospace", size=11),
    )

    fig.update_layout(
        title=dict(
            text="🎯 YouTube Audience Landscape Map",
            font=dict(size=20),
            x=0.5,
        ),
        xaxis=dict(title="UMAP-1", showgrid=False, zeroline=False),
        yaxis=dict(title="UMAP-2", showgrid=False, zeroline=False),
        plot_bgcolor="#f8f8f8",
        paper_bgcolor="white",
        legend=dict(
            title="Subgroup",
            itemsizing="constant",
            bordercolor="#ddd",
            borderwidth=1,
        ),
        hovermode="closest",
        width=1200,
        height=750,
        margin=dict(r=280),
    )

    import os
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn")
    print(f"✅ Plot saved → {out_path}")
    return fig


if __name__ == "__main__":
    build_plot()
