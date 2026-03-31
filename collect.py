"""
collect.py — Pull video stats + comments from YouTube Data API v3.

Quota cost estimate for 50 channels × 20 videos:
  channels.list      50  units  (1/channel)
  playlistItems.list 50  units  (1/channel)
  videos.list        20  units  (batched 50 at a time)
  commentThreads     1000 units (1/video)
  ─────────────────────────────
  Total:            ~1120 units  (well within 10k/day free quota)

Usage:
  python collect.py --channels channels.txt [--out data/videos.json]
"""

import argparse
import json
import os
import time
from pathlib import Path

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

import config


def build_service():
    return build("youtube", "v3", developerKey=config.API_KEY)


# ── Channel helpers ────────────────────────────────────────────────────────────

def resolve_channel_id(service, identifier: str) -> str | None:
    """Accept a channel ID (UC…) or a @handle / slug."""
    if identifier.startswith("UC"):
        return identifier
    # Try as handle
    handle = identifier.lstrip("@")
    resp = service.channels().list(
        part="id", forHandle=handle
    ).execute()
    items = resp.get("items", [])
    if items:
        return items[0]["id"]
    # Fall back to search
    resp = service.search().list(
        part="snippet", q=identifier, type="channel", maxResults=1
    ).execute()
    items = resp.get("items", [])
    return items[0]["snippet"]["channelId"] if items else None


def get_uploads_playlist(service, channel_id: str) -> str | None:
    resp = service.channels().list(
        part="contentDetails", id=channel_id
    ).execute()
    items = resp.get("items", [])
    if not items:
        return None
    return items[0]["contentDetails"]["relatedPlaylists"]["uploads"]


def get_video_ids(service, playlist_id: str, max_results: int) -> list[str]:
    video_ids = []
    page_token = None
    while len(video_ids) < max_results:
        resp = service.playlistItems().list(
            part="contentDetails",
            playlistId=playlist_id,
            maxResults=min(50, max_results - len(video_ids)),
            pageToken=page_token,
        ).execute()
        for item in resp.get("items", []):
            video_ids.append(item["contentDetails"]["videoId"])
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return video_ids


# ── Video stats ────────────────────────────────────────────────────────────────

def get_video_details(service, video_ids: list[str]) -> list[dict]:
    """Batch-fetch statistics + snippet for up to 50 video IDs at once."""
    results = []
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        resp = service.videos().list(
            part="snippet,statistics,contentDetails",
            id=",".join(batch),
        ).execute()
        for item in resp.get("items", []):
            stats = item.get("statistics", {})
            snippet = item.get("snippet", {})
            cd = item.get("contentDetails", {})
            results.append({
                "video_id":      item["id"],
                "title":         snippet.get("title", ""),
                "description":   snippet.get("description", "")[:500],
                "channel_id":    snippet.get("channelId", ""),
                "channel_title": snippet.get("channelTitle", ""),
                "category_id":   snippet.get("categoryId", "0"),
                "tags":          snippet.get("tags", []),
                "published_at":  snippet.get("publishedAt", ""),
                "duration":      cd.get("duration", "PT0S"),
                "view_count":    int(stats.get("viewCount", 0)),
                "like_count":    int(stats.get("likeCount", 0)),
                "comment_count": int(stats.get("commentCount", 0)),
                "comments_text": [],  # filled below
            })
    return results


# ── Comments ───────────────────────────────────────────────────────────────────

def get_top_comments(service, video_id: str, max_results: int) -> list[str]:
    try:
        resp = service.commentThreads().list(
            part="snippet",
            videoId=video_id,
            order="relevance",
            maxResults=min(max_results, 100),
        ).execute()
        return [
            item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
            for item in resp.get("items", [])
        ]
    except HttpError as e:
        if e.resp.status in (403, 404):
            return []   # comments disabled or video unavailable
        raise


# ── Main ───────────────────────────────────────────────────────────────────────

def collect(channel_identifiers: list[str], out_path: str):
    service = build_service()
    Path(config.DATA_DIR).mkdir(parents=True, exist_ok=True)

    all_videos: list[dict] = []
    seen_ids: set[str] = set()

    # Load existing data so we can resume interrupted runs
    if os.path.exists(out_path):
        with open(out_path) as f:
            all_videos = json.load(f)
        seen_ids = {v["video_id"] for v in all_videos}
        print(f"▶ Resuming — {len(all_videos)} videos already collected.")

    for idx, identifier in enumerate(channel_identifiers):
        identifier = identifier.strip()
        if not identifier or identifier.startswith("#"):
            continue

        print(f"\n[{idx+1}/{len(channel_identifiers)}] {identifier}")
        try:
            channel_id = resolve_channel_id(service, identifier)
            if not channel_id:
                print(f"  ✗ Could not resolve channel — skipping")
                continue

            playlist_id = get_uploads_playlist(service, channel_id)
            if not playlist_id:
                print(f"  ✗ No uploads playlist — skipping")
                continue

            video_ids = get_video_ids(service, playlist_id, config.VIDEOS_PER_CHANNEL)
            video_ids = [vid for vid in video_ids if vid not in seen_ids]
            print(f"  → {len(video_ids)} new videos to fetch")

            videos = get_video_details(service, video_ids)

            for v in videos:
                print(f"    fetching comments: {v['title'][:60]}")
                v["comments_text"] = get_top_comments(
                    service, v["video_id"], config.COMMENTS_PER_VIDEO
                )
                seen_ids.add(v["video_id"])
                all_videos.append(v)
                time.sleep(0.1)   # gentle rate limiting

            # Save after each channel (safe resume on quota errors)
            with open(out_path, "w") as f:
                json.dump(all_videos, f, indent=2)
            print(f"  ✓ Saved. Total so far: {len(all_videos)} videos")

        except HttpError as e:
            print(f"  ✗ API error {e.resp.status}: {e.error_details} — skipping channel")
            time.sleep(2)

    print(f"\n✅ Collection complete: {len(all_videos)} videos → {out_path}")
    return all_videos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect YouTube video data")
    parser.add_argument("--channels", default="channels.txt",
                        help="Text file with one channel handle/ID per line")
    parser.add_argument("--out", default=config.VIDEOS_FILE)
    args = parser.parse_args()

    with open(args.channels) as f:
        channels = f.readlines()

    collect(channels, args.out)
