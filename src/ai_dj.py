"""
AI Mood DJ Engine (Global Multilingual Music Search + Built-in NLP + Optional Gemini)
-------------------------------------------------------------------------------------
Understands ANY mood, language, or culture — including English, Sinhala, Singlish,
Baila, Tamil, Hindi, K-Pop, Anime, etc.:
  1. Translates the user's prompt into exact Spotify Audio DNA (Built-in TF-IDF NLP AI
     or optional Google Gemini `gemini-helium` via `google-genai`).
  2. Automatically decides whether to:
     - Pull from our 81,198-track Spotify Dataset (for general global moods), OR
     - Run a Live Global Music Search (Apple iTunes Search API + Deezer API fallback —
       100% FREE, ZERO API Keys!) for Sinhala, Baila, Tamil, Hindi, regional styles,
       or specific artists not covered by the Kaggle CSV!
  3. Returns playable 30-second audio previews + album art + direct Spotify links.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
from urllib.parse import quote_plus
import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.recommender import MOOD_FEATURES

HEADERS = {"User-Agent": "SpotifyHitDNAStudio/2.0", "Accept": "application/json"}

# ---------------------------------------------------------------------------
# 1. Core Mood Archetypes (English + Singlish)
# ---------------------------------------------------------------------------
MOOD_ARCHETYPES = [
    {
        "title": "Deep Study & Late-Night Focus",
        "keywords": (
            "study studying exam finals coding programming work focus concentration reading library "
            "piano classical instrumental quiet calm no vocals lofi lo-fi late night 2am midnight "
            "padam karanawa padam exam ekata nishshabda focus wenna"
        ),
        "dna": {
            "danceability": 0.36, "energy": 0.22, "valence": 0.28,
            "acousticness": 0.82, "instrumentalness": 0.78, "speechiness": 0.04, "tempo": 92.0,
        },
        "genres": ["study", "piano", "ambient", "classical", "chill", "acoustic"],
        "reply": "Locked in for deep focus! I kept energy gentle, vocals minimal, and acoustic warmth high so you can concentrate.",
    },
    {
        "title": "High-Energy Gym & Workout Pump",
        "keywords": (
            "gym workout exercise running cardio lifting weights training pump hype energetic power "
            "intense adrenaline fast beast mode motivation sport fitness angry "
            "gym yanna workout karanna fast energetic power wegawath"
        ),
        "dna": {
            "danceability": 0.72, "energy": 0.90, "valence": 0.62,
            "acousticness": 0.05, "instrumentalness": 0.04, "speechiness": 0.09, "tempo": 140.0,
        },
        "genres": ["edm", "hip-hop", "rock", "metal", "electro", "work-out"],
        "reply": "Time to turn up the energy! Dialed Energy to 0.90 and Tempo to 140 BPM with high-drive tracks.",
    },
    {
        "title": "High-Energy Party & Dance Vibes",
        "keywords": (
            "party dance club friday night weekend friends celebration fun upbeat disco groovy "
            "dancing drinks turn up festival summer beach vibes lit pop hits baila kuthu nonstop "
            "party ekak dance karanna yaluwo ekka fun happy natanna baila"
        ),
        "dna": {
            "danceability": 0.88, "energy": 0.86, "valence": 0.88,
            "acousticness": 0.10, "instrumentalness": 0.02, "speechiness": 0.08, "tempo": 128.0,
        },
        "genres": ["dance", "pop", "party", "edm", "club", "disco", "house", "k-pop"],
        "reply": "Let's get the party started! High danceability, bright happy vibes, and energetic dance rhythms.",
    },
    {
        "title": "Rainy Evening Coffee & Acoustic Chill",
        "keywords": (
            "rain rainy evening coffee cafe chill relaxing soft acoustic guitar cozy home weekend "
            "peaceful mellow warm indie sunset breeze unwind stress relief calm "
            "wassa wahinawa coffee chill relax wenna nidahas"
        ),
        "dna": {
            "danceability": 0.52, "energy": 0.34, "valence": 0.38,
            "acousticness": 0.74, "instrumentalness": 0.10, "speechiness": 0.04, "tempo": 98.0,
        },
        "genres": ["chill", "acoustic", "indie", "singer-songwriter", "folk", "jazz"],
        "reply": "Pure cozy chill magic. Soft acoustic textures, laid-back tempo, and warm relaxing vocals.",
    },
    {
        "title": "Heartbreak, Sad & Emotional Reflection",
        "keywords": (
            "sad heartbroken breakup crying lonely depressed emotional miss you tears dark moody "
            "melancholic hurt alone midnight thoughts sorrow blues slow ballad "
            "duka dukai upset thaniyama adare nathi heartbreak viraha"
        ),
        "dna": {
            "danceability": 0.42, "energy": 0.28, "valence": 0.14,
            "acousticness": 0.70, "instrumentalness": 0.06, "speechiness": 0.04, "tempo": 88.0,
        },
        "genres": ["sad", "acoustic", "piano", "indie", "pop", "soul"],
        "reply": "Got you covered for deep emotional moments — tender slow tempo and heartfelt melodies.",
    },
    {
        "title": "Feel-Good Happy & Sunny Morning",
        "keywords": (
            "happy joy joyful cheerful sunny morning good mood smile smiling positive uplifting "
            "bright optimistic feel good sunshine fresh start "
            "sathutu sathutui happy mood ude dawasata"
        ),
        "dna": {
            "danceability": 0.74, "energy": 0.70, "valence": 0.88,
            "acousticness": 0.24, "instrumentalness": 0.02, "speechiness": 0.06, "tempo": 118.0,
        },
        "genres": ["happy", "pop", "indie-pop", "k-pop", "funk", "soul"],
        "reply": "Bringing pure sunshine to your day! Boosted Happiness (Valence 0.88) and feel-good rhythms.",
    },
    {
        "title": "Night Drive & Road Trip Cruise",
        "keywords": (
            "drive driving car road trip highway night drive cruise travel journey window down "
            "city lights synthwave electronic vibe cruising bike ride adventure "
            "car eke yanna trip road trip night drive travel"
        ),
        "dna": {
            "danceability": 0.66, "energy": 0.68, "valence": 0.48,
            "acousticness": 0.16, "instrumentalness": 0.12, "speechiness": 0.06, "tempo": 116.0,
        },
        "genres": ["synth-pop", "pop", "electronic", "indie", "rock", "house", "hip-hop"],
        "reply": "Windows down, city lights ahead! Balanced driving energy and crisp beats built for the open road.",
    },
    {
        "title": "Sleep, Meditation & Deep Calm",
        "keywords": (
            "sleep sleeping bedtime insomnia nap dream meditation yoga breathing spa ambient "
            "ultra calm peaceful quiet gentle soft lullaby rest tired exhausted "
            "ninda nidaganna mahansi nidahas shantha"
        ),
        "dna": {
            "danceability": 0.24, "energy": 0.12, "valence": 0.20,
            "acousticness": 0.90, "instrumentalness": 0.85, "speechiness": 0.03, "tempo": 74.0,
        },
        "genres": ["sleep", "ambient", "piano", "classical", "new-age"],
        "reply": "Slowing everything way down for restful calm — soft acoustic tones and peaceful ambient melodies.",
    },
    {
        "title": "Romantic & Love Songs",
        "keywords": (
            "romantic love romance date dinner couple crush sweet heart valentine slow dance "
            "r&b soul intimate candle dreamy affection adare premaya romantic love songs"
        ),
        "dna": {
            "danceability": 0.60, "energy": 0.44, "valence": 0.54,
            "acousticness": 0.48, "instrumentalness": 0.03, "speechiness": 0.05, "tempo": 96.0,
        },
        "genres": ["romance", "r-n-b", "soul", "pop", "acoustic", "jazz"],
        "reply": "Setting a warm romantic atmosphere — smooth vocal grooves and heartfelt melodies.",
    },
    {
        "title": "Rap, Hip-Hop & Confident Street Vibes",
        "keywords": (
            "rap hip hop hip-hop trap swagger confident boss hustle grind rap beats flow bars "
            "gaming esports focus badass urban bass heavy"
        ),
        "dna": {
            "danceability": 0.78, "energy": 0.74, "valence": 0.50,
            "acousticness": 0.10, "instrumentalness": 0.02, "speechiness": 0.28, "tempo": 130.0,
        },
        "genres": ["hip-hop", "rap", "trap", "r-n-b", "edm"],
        "reply": "Dialed up bold rhythmic flow, punchy rap delivery, and heavy bass energy.",
    },
]

# ---------------------------------------------------------------------------
# 2. Regional / Multilingual Global Music Profiles (Live iTunes + Deezer Search)
# ---------------------------------------------------------------------------
REGIONAL_STYLES = [
    {
        "id": "sinhala_baila",
        "title": "🇱🇰 Energetic Sinhala Baila & Sri Lankan Party Hits",
        "triggers": ["baila", "bayila", "gypsies", "m.s. fernando", "ms fernando", "desmond", "nonstop", "papare", "kaffiringa"],
        "requires_any": ["baila", "bayila", "gypsies", "fernando", "desmond", "papare", "nonstop"],
        "queries": ["The Gypsies Sri Lanka", "M S Fernando baila", "Sinhala Baila", "Bathiya Santhush"],
        "dna": {"danceability": 0.90, "energy": 0.90, "valence": 0.92, "acousticness": 0.22, "instrumentalness": 0.02, "speechiness": 0.08, "tempo": 136.0},
        "reply": "🔥 Baila time! I searched live global music catalogs for high-energy Sri Lankan Sinhala Baila classics & party hits (The Gypsies, M.S. Fernando, Bathiya & Santhush, and more)!",
    },
    {
        "id": "sinhala_rap",
        "title": "🇱🇰 Sinhala Rap & Sri Lankan Hip-Hop",
        "triggers": ["sinhala rap", "sri lankan rap", "costa", "drill team", "smokio", "ravi jay", "yohani", "iraj"],
        "queries": ["Yohani Sinhala", "Iraj Sinhala", "Bathiya Santhush rap", "Costa Sinhala"],
        "dna": {"danceability": 0.80, "energy": 0.78, "valence": 0.54, "acousticness": 0.12, "instrumentalness": 0.02, "speechiness": 0.26, "tempo": 128.0},
        "reply": "🎤 Bringing the Sri Lankan hip-hop & Sinhala rap energy live from global music catalogs!",
    },
    {
        "id": "sinhala_classic",
        "title": "🇱🇰 Classic Golden Sinhala Hits",
        "triggers": ["old sinhala", "classic sinhala", "parana sinhala", "amaradeva", "clarence", "jothipala", "milton", "kapuge", "victor ratnayake", "rookantha"],
        "queries": ["Milton Mallawarachchi", "Clarence Wijewardena", "H R Jothipala", "W D Amaradeva"],
        "dna": {"danceability": 0.48, "energy": 0.40, "valence": 0.48, "acousticness": 0.72, "instrumentalness": 0.04, "speechiness": 0.04, "tempo": 102.0},
        "reply": "✨ Curated timeless Sri Lankan golden Sinhala classics (Milton, Clarence, Jothipala, Amaradeva) live for you!",
    },
    {
        "id": "sinhala_romantic_chill",
        "title": "🇱🇰 Sinhala Romantic, Chill & Emotional Hits",
        "triggers": ["sinhala", "sri lankan", "srilankan", "lankan", "kasun kalhara", "sanuka", "dinesh gamage", "umaria", "sashika", "sindu"],
        "queries": ["Kasun Kalhara", "Bathiya Santhush", "Sanuka Wickramasinghe", "Rohana Weerasinghe"],
        "dna": {"danceability": 0.54, "energy": 0.44, "valence": 0.46, "acousticness": 0.58, "instrumentalness": 0.03, "speechiness": 0.04, "tempo": 104.0},
        "reply": "🎶 Found authentic Sri Lankan Sinhala favorites live (Kasun Kalhara, Bathiya & Santhush, Sanuka & more)!",
    },
    {
        "id": "tamil_energetic",
        "title": "🔥 Tamil Kuthu & Energetic Hits",
        "triggers": ["tamil", "kuthu", "anirudh", "kollywood", "ar rahman", "vijay", "dhanush"],
        "queries": ["Anirudh Ravichander", "A R Rahman Tamil", "Tamil Kuthu hits"],
        "dna": {"danceability": 0.84, "energy": 0.86, "valence": 0.80, "acousticness": 0.14, "instrumentalness": 0.02, "speechiness": 0.08, "tempo": 132.0},
        "reply": "🔥 Pulled live Tamil chart-toppers & high-energy Kuthu hits (Anirudh, A.R. Rahman & more)!",
    },
    {
        "id": "hindi_bollywood",
        "title": "🎬 Hindi & Bollywood Hits",
        "triggers": ["hindi", "bollywood", "arijit", "pritam", "shreya ghoshal", "punjabi", "ap dhillon", "diljit"],
        "queries": ["Arijit Singh Hindi", "Pritam Bollywood", "Bollywood hits"],
        "dna": {"danceability": 0.68, "energy": 0.64, "valence": 0.62, "acousticness": 0.34, "instrumentalness": 0.02, "speechiness": 0.05, "tempo": 116.0},
        "reply": "🎬 Fetched top live Hindi & Bollywood favorites (Arijit Singh, Pritam & more) directly for your vibe!",
    },
]

# Offline fallback Sinhala Baila / Classic tracks if user's internet blocks iTunes & Deezer
OFFLINE_SINHALA_FALLBACK = [
    {"track_name": "Kurumitto", "artists": "The Gypsies", "album": "Gypsies Baila Hits", "genre": "Sinhala Baila", "preview_url": "", "artwork": ""},
    {"track_name": "Lunu Dehi", "artists": "The Gypsies", "album": "Gypsies Baila Hits", "genre": "Sinhala Baila", "preview_url": "", "artwork": ""},
    {"track_name": "Sri Lanka Kollo Wasai", "artists": "The Gypsies", "album": "Gypsies Classics", "genre": "Sinhala Baila", "preview_url": "", "artwork": ""},
    {"track_name": "Signore", "artists": "The Gypsies", "album": "Gypsies Baila Hits", "genre": "Sinhala Baila", "preview_url": "", "artwork": ""},
    {"track_name": "Galkisse Hotale Langa", "artists": "M.S. Fernando", "album": "Baila Chakrawarthi", "genre": "Sinhala Baila", "preview_url": "", "artwork": ""},
    {"track_name": "Ranvan Watha", "artists": "M.S. Fernando", "album": "Baila Classics", "genre": "Sinhala Baila", "preview_url": "", "artwork": ""},
    {"track_name": "Kiri Kodu Hithata", "artists": "Bathiya & Santhush", "album": "BNS Hits", "genre": "Sinhala Pop/Baila", "preview_url": "", "artwork": ""},
    {"track_name": "Yanna Rata Wate", "artists": "Desmond de Silva", "album": "Baila Nonstop", "genre": "Sinhala Baila", "preview_url": "", "artwork": ""},
]

GENRE_ALIASES = {
    "kpop": "k-pop", "k-pop": "k-pop", "bts": "k-pop", "blackpink": "k-pop",
    "pop": "pop", "rock": "rock", "metal": "metal", "jazz": "jazz",
    "classical": "classical", "piano": "piano", "acoustic": "acoustic",
    "edm": "edm", "electronic": "electronic", "house": "house", "techno": "techno",
    "hip hop": "hip-hop", "hip-hop": "hip-hop", "rap": "hip-hop",
    "indie": "indie", "anime": "anime", "chill": "chill", "lofi": "study", "lo-fi": "study",
    "country": "country", "reggae": "reggae", "blues": "blues", "soul": "soul",
    "latin": "latin", "disco": "disco", "funk": "funk", "punk": "punk",
}

_VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
_ARCHETYPE_MATRIX = _VECTORIZER.fit_transform([a["keywords"] for a in MOOD_ARCHETYPES])


def _clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return round(float(max(low, min(high, val))), 2)


def _detect_explicit_genres(text: str, valid_genres: list[str]) -> list[str]:
    lower = text.lower()
    valid_set = set(valid_genres)
    found = []
    for alias, real_genre in GENRE_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", lower) and real_genre in valid_set:
            if real_genre not in found:
                found.append(real_genre)
    return found


def _detect_regional_profile(prompt: str) -> dict | None:
    """Detect Sinhala, Baila, Tamil, Hindi, or regional music requests."""
    lower = prompt.lower()

    # Special smart check: if prompt mentions BOTH sinhala AND energetic/party/dance/workout -> Sinhala Baila!
    has_sinhala = any(w in lower for w in ["sinhala", "sri lankan", "srilankan", "lankan", "sindu"])
    has_energy_party = any(w in lower for w in ["baila", "bayila", "energetic", "party", "dance", "fast", "workout", "gym", "natanna", "nonstop", "hype"])
    has_rap = any(w in lower for w in ["rap", "hip hop", "hip-hop", "drill", "trap"])
    has_old = any(w in lower for w in ["old", "classic", "parana", "amaradeva", "clarence", "jothipala", "milton"])

    if has_sinhala and has_energy_party:
        return REGIONAL_STYLES[0]  # sinhala_baila
    if has_sinhala and has_rap:
        return REGIONAL_STYLES[1]  # sinhala_rap
    if has_sinhala and has_old:
        return REGIONAL_STYLES[2]  # sinhala_classic

    for profile in REGIONAL_STYLES:
        if any(t in lower for t in profile["triggers"]):
            return profile
    return None


def _is_refinement_prompt(text: str) -> bool:
    lower = text.lower()
    cues = [
        "make it", "more ", "less ", "bit more", "a little", "faster", "slower",
        "happier", "sadder", "calmer", "louder", "softer", "higher energy", "lower energy",
        "no vocals", "more vocals", "clean only", "no explicit", "speed up", "slow down",
        "thawa ", "tikak ", "wedi", "adu",
    ]
    return any(c in lower for c in cues)


def _apply_modifiers(dna: dict[str, float], text: str) -> tuple[dict[str, float], list[str], bool]:
    lower = text.lower()
    updated = dict(dna)
    notes = []
    allow_explicit = True

    if any(w in lower for w in ["faster", "speed up", "quicker", "higher tempo", "wegawath"]):
        updated["tempo"] = _clamp(updated["tempo"] + 18.0, 65.0, 190.0)
        updated["energy"] = _clamp(updated["energy"] + 0.10)
        notes.append("boosted tempo & energy")
    if any(w in lower for w in ["slower", "slow down", "calmer", "softer", "gentle", "hemin"]):
        updated["tempo"] = _clamp(updated["tempo"] - 18.0, 65.0, 190.0)
        updated["energy"] = _clamp(updated["energy"] - 0.14)
        notes.append("slowed down tempo & softened energy")
    if any(w in lower for w in ["happier", "more upbeat", "cheerful", "positive", "brighter", "sathutu"]):
        updated["valence"] = _clamp(updated["valence"] + 0.22)
        updated["danceability"] = _clamp(updated["danceability"] + 0.10)
        notes.append("lifted happiness")
    if any(w in lower for w in ["sadder", "darker", "moodier", "emotional", "duka"]):
        updated["valence"] = _clamp(updated["valence"] - 0.22)
        updated["energy"] = _clamp(updated["energy"] - 0.08)
        notes.append("shifted toward emotional tones")
    if any(w in lower for w in ["more energetic", "higher energy", "hype", "harder", "pump"]):
        updated["energy"] = _clamp(updated["energy"] + 0.20)
        notes.append("cranked up energy")
    if any(w in lower for w in ["more acoustic", "unplugged", "guitar"]):
        updated["acousticness"] = _clamp(updated["acousticness"] + 0.25)
        updated["energy"] = _clamp(updated["energy"] - 0.10)
        notes.append("increased acoustic warmth")
    if any(w in lower for w in ["no vocals", "instrumental", "without lyrics", "no lyrics"]):
        updated["instrumentalness"] = _clamp(max(updated["instrumentalness"] + 0.35, 0.72))
        notes.append("focused on instrumental tracks")
    if any(w in lower for w in ["with vocals", "more vocals", "singing", "lyrics"]):
        updated["instrumentalness"] = _clamp(min(updated["instrumentalness"] - 0.35, 0.05))
        notes.append("prioritized vocal tracks")
    if any(w in lower for w in ["more dance", "danceable", "groovy"]):
        updated["danceability"] = _clamp(updated["danceability"] + 0.18)
        notes.append("increased danceability")
    if any(w in lower for w in ["clean only", "no explicit", "family friendly"]):
        allow_explicit = False
        notes.append("filtered out explicit tracks")

    return updated, notes, allow_explicit


# ---------------------------------------------------------------------------
# 3. Live Global Music Search (Apple iTunes Search API + Deezer Fallback)
# ---------------------------------------------------------------------------
def _search_itunes(term: str, limit: int = 5) -> list[dict]:
    """Query Apple iTunes free global music catalog (zero API key, 30s previews)."""
    try:
        resp = requests.get(
            "https://itunes.apple.com/search",
            params={"term": term, "media": "music", "entity": "song", "limit": limit},
            headers=HEADERS,
            timeout=8,
        )
        if resp.status_code != 200:
            return []
        rows = []
        for item in resp.json().get("results", []):
            title = item.get("trackName")
            artist = item.get("artistName")
            if not title or not artist:
                continue
            q_str = quote_plus(f"{title} {artist}")
            rows.append(
                {
                    "track_name": str(title),
                    "artists": str(artist),
                    "album": str(item.get("collectionName", "")),
                    "track_genre": str(item.get("primaryGenreName", "Global")),
                    "preview_url": str(item.get("previewUrl") or ""),
                    "artwork": str(item.get("artworkUrl100") or ""),
                    "spotify_url": f"https://open.spotify.com/search/{q_str}",
                    "source": "Live Global Search",
                }
            )
        return rows
    except Exception:
        return []


def _search_deezer(term: str, limit: int = 5) -> list[dict]:
    """Fallback free global catalog via Deezer public search API (30s MP3 previews)."""
    try:
        resp = requests.get(
            "https://api.deezer.com/search",
            params={"q": term, "limit": limit},
            headers=HEADERS,
            timeout=8,
        )
        if resp.status_code != 200:
            return []
        rows = []
        for item in resp.json().get("data", []):
            title = item.get("title")
            artist = item.get("artist", {}).get("name") if isinstance(item.get("artist"), dict) else None
            if not title or not artist:
                continue
            q_str = quote_plus(f"{title} {artist}")
            rows.append(
                {
                    "track_name": str(title),
                    "artists": str(artist),
                    "album": str(item.get("album", {}).get("title", "")),
                    "track_genre": "Global",
                    "preview_url": str(item.get("preview") or ""),
                    "artwork": str(item.get("album", {}).get("cover_medium") or ""),
                    "spotify_url": f"https://open.spotify.com/search/{q_str}",
                    "source": "Live Global Search",
                }
            )
        return rows
    except Exception:
        return []


def search_global_songs(queries: list[str], top_n: int = 12, fallback_baila: bool = False) -> pd.DataFrame:
    """
    Search live global music catalogs in parallel across multiple smart queries.
    Works for ANY language: Sinhala, Baila, Tamil, Hindi, K-Pop, Japanese, English!
    """
    all_rows: list[dict] = []
    per_query = max(4, (top_n // max(1, len(queries))) + 2)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_search_itunes, q, per_query) for q in queries[:4]]
        for fut in as_completed(futures):
            all_rows.extend(fut.result())

    # If iTunes returned too few tracks, also query Deezer in parallel
    if len(all_rows) < 6:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(_search_deezer, q, per_query) for q in queries[:3]]
            for fut in as_completed(futures):
                all_rows.extend(fut.result())

    # Deduplicate cleanly by (lowercase title, lowercase artist)
    seen = set()
    unique_rows = []
    for row in all_rows:
        key = (row["track_name"].strip().lower(), row["artists"].strip().lower())
        if key not in seen:
            seen.add(key)
            unique_rows.append(row)

    # Guarantee zero empty results for Sinhala Baila even if offline
    if not unique_rows and fallback_baila:
        for item in OFFLINE_SINHALA_FALLBACK:
            q_str = quote_plus(f"{item['track_name']} {item['artists']}")
            unique_rows.append(
                {
                    "track_name": item["track_name"],
                    "artists": item["artists"],
                    "album": item["album"],
                    "track_genre": item["genre"],
                    "preview_url": item["preview_url"],
                    "artwork": item["artwork"],
                    "spotify_url": f"https://open.spotify.com/search/{q_str}",
                    "source": "Curated Sinhala Catalog",
                }
            )

    if not unique_rows:
        return pd.DataFrame()
    return pd.DataFrame(unique_rows[:top_n])


# ---------------------------------------------------------------------------
# 4. Built-in NLP AI + Optional Google Gemini (`gemini-helium`)
# ---------------------------------------------------------------------------
def _run_nlp_mood_ai(
    prompt: str, valid_genres: list[str], previous_plan: dict | None = None
) -> dict:
    # Step 1: Check for regional / non-English / Sinhala / Baila / Tamil / Hindi request
    regional = _detect_regional_profile(prompt)
    if regional is not None:
        dna, notes, allow_exp = _apply_modifiers(regional["dna"], prompt)
        reply = regional["reply"]
        if notes:
            reply += f" Also {', '.join(notes)}."
        return {
            "vibe_title": regional["title"],
            "dj_reply": reply,
            "audio_dna": dna,
            "genres": [],
            "use_global_search": True,
            "search_queries": list(regional["queries"]),
            "fallback_baila": regional["id"] == "sinhala_baila",
            "allow_explicit": allow_exp,
            "engine": "Built-in NLP AI + Live Global Search",
        }

    explicit_genres = _detect_explicit_genres(prompt, valid_genres)

    # Step 2: Multi-turn refinement on previous plan
    if previous_plan is not None and _is_refinement_prompt(prompt):
        dna, notes, allow_exp = _apply_modifiers(previous_plan["audio_dna"], prompt)
        genres = explicit_genres if explicit_genres else previous_plan.get("genres", [])
        reply = (
            f"Got it! I refined your previous mix — {', '.join(notes)}."
            if notes
            else "Adjusted your playlist mix based on your follow-up request!"
        )
        return {
            "vibe_title": f"{previous_plan['vibe_title']} (Refined)",
            "dj_reply": reply,
            "audio_dna": dna,
            "genres": genres,
            "use_global_search": previous_plan.get("use_global_search", False),
            "search_queries": previous_plan.get("search_queries", []),
            "fallback_baila": previous_plan.get("fallback_baila", False),
            "allow_explicit": allow_exp and previous_plan.get("allow_explicit", True),
            "engine": previous_plan.get("engine", "Built-in NLP AI (TF-IDF)"),
        }

    # Step 3: Match against 10 core Mood Archetypes via TF-IDF Cosine Similarity
    q_vec = _VECTORIZER.transform([prompt])
    sims = cosine_similarity(q_vec, _ARCHETYPE_MATRIX).ravel()
    top_indices = np.argsort(sims)[::-1]
    best_idx = int(top_indices[0])
    second_idx = int(top_indices[1])

    if sims[best_idx] > 0:
        best = MOOD_ARCHETYPES[best_idx]
        if sims[second_idx] > 0 and sims[second_idx] >= 0.45 * sims[best_idx]:
            second = MOOD_ARCHETYPES[second_idx]
            w1, w2 = float(sims[best_idx]), float(sims[second_idx])
            base_dna = {
                f: round((best["dna"][f] * w1 + second["dna"][f] * w2) / (w1 + w2), 2)
                for f in MOOD_FEATURES
            }
            vibe_title = f"{best['title'].split('&')[0].strip()} × {second['title'].split('&')[0].strip()}"
            base_reply = f"I blended two vibes for you — {best['title']} + {second['title']}!"
            suggested_genres = [g for g in (best["genres"][:3] + second["genres"][:3]) if g in valid_genres]
        else:
            base_dna = dict(best["dna"])
            vibe_title = best["title"]
            base_reply = best["reply"]
            suggested_genres = [g for g in best["genres"] if g in valid_genres]
        use_global = False
        search_queries = []
    else:
        # User typed a specific song, artist, or foreign language not in our keywords -> Live Global Search!
        base_dna = {
            "danceability": 0.65, "energy": 0.64, "valence": 0.58,
            "acousticness": 0.28, "instrumentalness": 0.04, "speechiness": 0.06, "tempo": 118.0,
        }
        vibe_title = f"🌍 Live Global Mix: {prompt[:36]}"
        base_reply = f"Searching live global music catalogs directly for '{prompt}' so you can discover any artist, language, or style!"
        suggested_genres = []
        use_global = True
        search_queries = [prompt.strip()]

    final_dna, notes, allow_exp = _apply_modifiers(base_dna, prompt)
    if notes:
        base_reply += f" Also {', '.join(notes)}."

    chosen_genres = explicit_genres if explicit_genres else (suggested_genres if sims[best_idx] > 0.12 else [])
    return {
        "vibe_title": vibe_title,
        "dj_reply": base_reply,
        "audio_dna": final_dna,
        "genres": chosen_genres,
        "use_global_search": use_global,
        "search_queries": search_queries,
        "fallback_baila": False,
        "allow_explicit": allow_exp,
        "engine": "Built-in NLP AI + Live Global Search" if use_global else "Built-in NLP AI (TF-IDF)",
    }


def _run_gemini_mood_ai(
    prompt: str, valid_genres: list[str], api_key: str, previous_plan: dict | None = None
) -> dict | None:
    """Optional Google Gemini (`gemini-helium`) LLM upgrade with global search query generation."""
    try:
        from google import genai
        from pydantic import BaseModel, Field

        class MoodDNAPlan(BaseModel):
            vibe_title: str = Field(description="Catchy 3-7 word playlist title")
            dj_reply: str = Field(description="Friendly 2-sentence AI DJ response explaining the mix")
            danceability: float = Field(ge=0.0, le=1.0)
            energy: float = Field(ge=0.0, le=1.0)
            valence: float = Field(ge=0.0, le=1.0)
            acousticness: float = Field(ge=0.0, le=1.0)
            instrumentalness: float = Field(ge=0.0, le=1.0)
            speechiness: float = Field(ge=0.0, le=1.0)
            tempo: float = Field(ge=60.0, le=200.0)
            genres: list[str] = Field(description="0-4 genres from the allowed list for English/global catalog matching")
            use_global_search: bool = Field(
                description="Set true whenever the user asks for Sinhala, Baila, Tamil, Hindi, regional/non-English songs, or a specific artist"
            )
            search_queries: list[str] = Field(
                description="If use_global_search is true, provide 3-4 specific artist/song search queries (e.g., ['The Gypsies baila', 'M S Fernando baila'])"
            )
            allow_explicit: bool = Field(default=True)

        client = genai.Client(api_key=api_key)
        prev_context = f"\nPrevious Audio DNA: {previous_plan['audio_dna']}" if previous_plan else ""
        system_msg = (
            "You are a multilingual Spotify AI DJ (fluent in English, Sinhala, Singlish, Tamil, Hindi). "
            "Convert any user request into Spotify Audio DNA. If the user asks for Sinhala, Baila, Tamil, Hindi, "
            "any specific language/culture, or a specific artist, set use_global_search=true and return 3-4 iconic "
            "artist/style search queries in search_queries. Otherwise set use_global_search=false and pick 0-4 genres "
            f"from: {', '.join(valid_genres[:80])}."
        )
        interaction = client.interactions.create(
            model="gemini-helium",
            system_instruction=system_msg,
            input=f"User request: {prompt}{prev_context}",
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": MoodDNAPlan.model_json_schema(),
            },
        )
        parsed = MoodDNAPlan.model_validate_json(interaction.output_text)
        valid_set = set(valid_genres)
        clean_genres = [g for g in parsed.genres if g in valid_set][:4]

        return {
            "vibe_title": parsed.vibe_title,
            "dj_reply": parsed.dj_reply,
            "audio_dna": {
                "danceability": round(parsed.danceability, 2),
                "energy": round(parsed.energy, 2),
                "valence": round(parsed.valence, 2),
                "acousticness": round(parsed.acousticness, 2),
                "instrumentalness": round(parsed.instrumentalness, 2),
                "speechiness": round(parsed.speechiness, 2),
                "tempo": round(parsed.tempo, 1),
            },
            "genres": clean_genres,
            "use_global_search": parsed.use_global_search,
            "search_queries": parsed.search_queries[:4],
            "fallback_baila": "baila" in prompt.lower(),
            "allow_explicit": parsed.allow_explicit,
            "engine": "Google Gemini AI (gemini-helium) + Global Search"
            if parsed.use_global_search
            else "Google Gemini AI (gemini-helium)",
        }
    except Exception:
        return None


def generate_ai_mood_plan(
    prompt: str,
    valid_genres: list[str],
    previous_plan: dict | None = None,
    gemini_api_key: str | None = None,
) -> dict:
    """Main AI Mood DJ entry point (Google Gemini if key provided, else Built-in NLP + Global Search)."""
    key = (gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if key:
        gemini_result = _run_gemini_mood_ai(prompt, valid_genres, key, previous_plan)
        if gemini_result is not None:
            return gemini_result
    return _run_nlp_mood_ai(prompt, valid_genres, previous_plan)
