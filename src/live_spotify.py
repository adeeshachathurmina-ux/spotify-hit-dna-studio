"""
Live Spotify Song Analyzer Helper (ReccoBeats Free API + Spotify Embed)
-----------------------------------------------------------------------
Allows our app to analyze ANY real-time Spotify track URL (even new releases
not present in the 81,198-track dataset) without needing a paid API key:
  1. Extracts the 22-character Spotify Track ID from any Spotify URL / URI.
  2. Checks our local dataset first; if not found, fetches live metadata &
     Audio DNA features from the free ReccoBeats REST API.
  3. Generates the official dark-mode Spotify Embed Player URL.
"""

import re
import pandas as pd
import requests

RECCOBEATS_BASE = "https://api.reccobeats.com/v1"
SPOTIFY_OEMBED = "https://open.spotify.com/oembed"
HEADERS = {"User-Agent": "SpotifyHitDNAStudio/1.0", "Accept": "application/json"}

EXAMPLE_LIVE_TRACKS = {
    "Die With A Smile — Lady Gaga & Bruno Mars": "https://open.spotify.com/track/2plbrEY59IikOBgBGLjaoe",
    "BIRDS OF A FEATHER — Billie Eilish": "https://open.spotify.com/track/6dOtVTDdiauQNBQEDOtlAB",
    "Espresso — Sabrina Carpenter": "https://open.spotify.com/track/2qSkIjg1o9h3YT9RAgYN75",
    "Blinding Lights — The Weeknd": "https://open.spotify.com/track/0VjIjW4GlUZAMYd2vXMi3b",
}


def extract_spotify_track_id(text: str) -> str | None:
    """Extract a 22-character Spotify Track ID from a URL, URI, or raw ID."""
    if not text:
        return None
    cleaned = text.strip()
    # Match open.spotify.com/track/<id> or spotify:track:<id>
    match = re.search(r"(?:track/|spotify:track:)([A-Za-z0-9]{22})", cleaned)
    if match:
        return match.group(1)
    # Match raw 22-character alphanumeric ID
    if re.fullmatch(r"[A-Za-z0-9]{22}", cleaned):
        return cleaned
    return None


def get_spotify_embed_url(track_id: str) -> str:
    """Return Spotify's official dark-theme embeddable audio player URL."""
    return f"https://open.spotify.com/embed/track/{track_id}?utm_source=generator&theme=0"


def fetch_spotify_oembed_title(track_id: str) -> str | None:
    """Fallback title lookup via Spotify's public oEmbed endpoint (no API key)."""
    try:
        url = f"{SPOTIFY_OEMBED}?url=https://open.spotify.com/track/{track_id}"
        resp = requests.get(url, headers=HEADERS, timeout=8)
        if resp.status_code == 200:
            return resp.json().get("title")
    except Exception:
        pass
    return None


def fetch_live_track_dna(track_id: str, local_df: pd.DataFrame | None = None) -> dict | None:
    """
    Fetch full track metadata + Audio DNA features for any Spotify track_id.
    Checks `local_df` first (instant); otherwise queries ReccoBeats Live REST API.
    Returns None if audio features are unavailable for this track.
    """
    # 1. Instant local catalog check first
    if local_df is not None:
        hit = local_df.loc[local_df["track_id"] == track_id]
        if not hit.empty:
            row = hit.iloc[0]
            return {
                "source": "Local 81k Dataset",
                "track_id": track_id,
                "track_name": str(row["track_name"]),
                "artists": str(row["artists"]),
                "popularity": int(row["popularity"]),
                "duration_min": float(row["duration_min"]),
                "track_genre": str(row["track_genre"]),
                "explicit": int(row["explicit"]),
                "danceability": float(row["danceability"]),
                "energy": float(row["energy"]),
                "valence": float(row["valence"]),
                "acousticness": float(row["acousticness"]),
                "instrumentalness": float(row["instrumentalness"]),
                "speechiness": float(row["speechiness"]),
                "liveness": float(row["liveness"]),
                "loudness": float(row["loudness"]),
                "tempo": float(row["tempo"]),
                "spotify_url": f"https://open.spotify.com/track/{track_id}",
            }

    # 2. Query ReccoBeats Free Live API (works for newer Spotify releases!)
    try:
        audio_resp = requests.get(
            f"{RECCOBEATS_BASE}/audio-features", params={"ids": track_id}, headers=HEADERS, timeout=10
        )
        audio_list = audio_resp.json().get("content", []) if audio_resp.status_code == 200 else []
        if not audio_list:
            return None
        audio = audio_list[0]

        track_resp = requests.get(
            f"{RECCOBEATS_BASE}/track", params={"ids": track_id}, headers=HEADERS, timeout=10
        )
        track_list = track_resp.json().get("content", []) if track_resp.status_code == 200 else []
        meta = track_list[0] if track_list else {}

        artists_str = ", ".join(a.get("name", "") for a in meta.get("artists", [])) or "Unknown Artist"
        title = meta.get("trackTitle") or fetch_spotify_oembed_title(track_id) or f"Spotify Track ({track_id})"
        duration_ms = meta.get("durationMs") or 210000

        return {
            "source": "Live ReccoBeats API",
            "track_id": track_id,
            "track_name": str(title),
            "artists": artists_str,
            "popularity": int(meta["popularity"]) if meta.get("popularity") is not None else None,
            "duration_min": round(float(duration_ms) / 60000.0, 2),
            "track_genre": None,
            "explicit": 0,
            "danceability": float(audio["danceability"]),
            "energy": float(audio["energy"]),
            "valence": float(audio["valence"]),
            "acousticness": float(audio["acousticness"]),
            "instrumentalness": float(audio["instrumentalness"]),
            "speechiness": float(audio["speechiness"]),
            "liveness": float(audio["liveness"]),
            "loudness": float(audio["loudness"]),
            "tempo": float(audio["tempo"]),
            "spotify_url": f"https://open.spotify.com/track/{track_id}",
        }
    except Exception:
        return None
