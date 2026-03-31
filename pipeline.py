"""
pipeline.py — Run the full pipeline end-to-end.

  Step 1: collect   → data/videos.json
  Step 2: features  → data/features.npz + data/metadata.json
  Step 3: model     → output/subgroup_report.json  (clusters + labels)
  Step 4: plot      → output/audience_map.html     (interactive scatter)

Usage:
  python pipeline.py                        # full run
  python pipeline.py --skip-collect         # if you already have videos.json
  python pipeline.py --skip-collect --skip-features  # re-run model + plot only
"""

import argparse
import sys
from pathlib import Path

import config


def main():
    parser = argparse.ArgumentParser(description="YouTube Audience Mapper pipeline")
    parser.add_argument("--channels",       default="channels.txt")
    parser.add_argument("--skip-collect",   action="store_true")
    parser.add_argument("--skip-features",  action="store_true")
    parser.add_argument("--skip-model",     action="store_true")
    args = parser.parse_args()

    # ── Step 1: Collect ────────────────────────────────────────────────────────
    if not args.skip_collect:
        print("\n" + "="*60)
        print("STEP 1: Collecting YouTube data")
        print("="*60)
        if config.API_KEY == "YOUR_API_KEY_HERE":
            print("❌ Set YOUTUBE_API_KEY environment variable first:")
            print("   export YOUTUBE_API_KEY=your_key_here")
            sys.exit(1)
        from collect import collect
        with open(args.channels) as f:
            channels = f.readlines()
        collect(channels, config.VIDEOS_FILE)
    else:
        if not Path(config.VIDEOS_FILE).exists():
            print(f"❌ {config.VIDEOS_FILE} not found. Run without --skip-collect first.")
            sys.exit(1)
        print(f"⏭  Skipping collect — using {config.VIDEOS_FILE}")

    # ── Step 2: Features ───────────────────────────────────────────────────────
    if not args.skip_features:
        print("\n" + "="*60)
        print("STEP 2: Building feature matrix")
        print("="*60)
        from features import build_features
        build_features(config.VIDEOS_FILE)
    else:
        print(f"⏭  Skipping features — using {config.FEATURES_FILE}")

    # ── Step 3: Model ──────────────────────────────────────────────────────────
    if not args.skip_model:
        print("\n" + "="*60)
        print("STEP 3: UMAP + HDBSCAN clustering")
        print("="*60)
        from model import run_model
        run_model()

    # ── Step 4: Plot ───────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 4: Generating interactive plot")
    print("="*60)
    from plot import build_plot
    build_plot()

    print("\n" + "="*60)
    print("✅ Pipeline complete!")
    print(f"   Open in browser: {config.PLOT_FILE}")
    print(f"   Subgroup report: {config.REPORT_FILE}")
    print("\nTo predict reception of a new blog post:")
    print('  python predict.py --title "Your Post Title" --tags "ai,investing,future"')
    print("="*60)


if __name__ == "__main__":
    main()
