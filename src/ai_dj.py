"""
AI Mood DJ Engine (Built-in NLP AI + Optional Google Gemini `gemini-helium`)
----------------------------------------------------------------------------
Translates natural-language user prompts (English or Singlish) into exact
Spotify Audio DNA parameters + genres + DJ commentary, with multi-turn
refinement support (e.g., "make it faster and happier!").

Works 100% FREE out-of-the-box using Scikit-Learn TF-IDF + Cosine Similarity,
and automatically upgrades to Google Gemini (`gemini-helium` via `google-genai`)
whenever a GEMINI_API_KEY is supplied.
"""

import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.recommender import MOOD_FEATURES

# Curated natural-language archetypes (English + common Sri Lankan Singlish words)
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
        "reply": "Locked in for deep focus! I kept energy gentle, vocals minimal, and acoustic warmth high so your brain stays sharp without distractions.",
    },
    {
        "title": "High-Energy Gym & Workout Pump",
        "keywords": (
            "gym workout exercise running cardio lifting weights training pump hype energetic power "
            "intense adrenaline fast beast mode motivation sport running track fitness angry "
            "gym yanna workout karanna fast energetic power"
        ),
        "dna": {
            "danceability": 0.70, "energy": 0.90, "valence": 0.58,
            "acousticness": 0.05, "instrumentalness": 0.04, "speechiness": 0.09, "tempo": 140.0,
        },
        "genres": ["edm", "hip-hop", "rock", "metal", "electro", "work-out"],
        "reply": "Time to crush your workout! I dialed Energy up to 0.90 and Tempo to 140 BPM with punchy, high-drive beats to keep your adrenaline high.",
    },
    {
        "title": "Friday Night Dance & Party",
        "keywords": (
            "party dance club friday night weekend friends celebration fun upbeat disco groovy "
            "dancing drinks turn up festival summer beach vibes lit pop hits "
            "party ekak dance karanna yaluwo ekka fun happy"
        ),
        "dna": {
            "danceability": 0.86, "energy": 0.83, "valence": 0.86,
            "acousticness": 0.10, "instrumentalness": 0.02, "speechiness": 0.08, "tempo": 124.0,
        },
        "genres": ["dance", "pop", "party", "edm", "club", "disco", "house", "k-pop"],
        "reply": "Let's get the party started! High danceability (0.86), bright happy vibes (0.86), and an infectious 124 BPM club groove.",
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
        "reply": "Pure cozy rainy-day magic. Soft acoustic textures, laid-back tempo, and warm relaxing vocals perfect for unwinding with a cup of coffee.",
    },
    {
        "title": "Heartbreak, Sad & Emotional Reflection",
        "keywords": (
            "sad heartbroken breakup crying lonely depressed emotional miss you tears dark moody "
            "melancholic hurt alone midnight thoughts sorrow blues slow ballad "
            "duka dukai upset thaniyama adare nathi heartbreak"
        ),
        "dna": {
            "danceability": 0.42, "energy": 0.28, "valence": 0.14,
            "acousticness": 0.70, "instrumentalness": 0.06, "speechiness": 0.04, "tempo": 88.0,
        },
        "genres": ["sad", "acoustic", "piano", "indie", "pop", "soul"],
        "reply": "I've got you covered for those deep emotional moments. Low valence, tender slow tempo, and soulful heartfelt tracks.",
    },
    {
        "title": "Feel-Good Happy & Sunny Morning",
        "keywords": (
            "happy joy joyful cheerful sunny morning good mood smile smiling positive uplifting "
            "bright optimistic feel good sunshine fresh start energy coffee morning walk "
            "sathutu sathutui happy mood ude dawasata"
        ),
        "dna": {
            "danceability": 0.74, "energy": 0.70, "valence": 0.88,
            "acousticness": 0.24, "instrumentalness": 0.02, "speechiness": 0.06, "tempo": 118.0,
        },
        "genres": ["happy", "pop", "indie-pop", "k-pop", "funk", "soul"],
        "reply": "Bringing pure sunshine to your day! Boosted Happiness (Valence 0.88) and bouncy feel-good rhythms to lift your mood instantly.",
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
        "reply": "Windows down, city lights ahead! Balanced driving energy, crisp beat at 116 BPM, and atmospheric tracks built for the open road.",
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
        "reply": "Slowing everything way down for restful calm. Very low energy (0.12), soft acoustic tones, and peaceful ambient melodies.",
    },
    {
        "title": "Romantic & Candlelight Date Night",
        "keywords": (
            "romantic love romance date dinner couple crush sweet heart valentine slow dance "
            "r&b soul intimate candle dreamy affection "
            "adare romantic love songs couple"
        ),
        "dna": {
            "danceability": 0.60, "energy": 0.44, "valence": 0.52,
            "acousticness": 0.48, "instrumentalness": 0.03, "speechiness": 0.05, "tempo": 96.0,
        },
        "genres": ["romance", "r-n-b", "soul", "pop", "acoustic", "jazz"],
        "reply": "Setting a warm romantic atmosphere — smooth vocal grooves, gentle rhythm, and intimate acoustic-R&B warmth.",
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
        "reply": "Dialed up bold rhythmic flow, elevated speechiness (0.28), heavy bass energy, and crisp hip-hop bounce.",
    },
]

# Keyword aliases mapping user words to real genres in our 81,198 Spotify dataset
GENRE_ALIASES = {
    "kpop": "k-pop", "k-pop": "k-pop", "bts": "k-pop", "blackpink": "k-pop",
    "pop": "pop", "rock": "rock", "metal": "metal", "jazz": "jazz",
    "classical": "classical", "piano": "piano", "acoustic": "acoustic",
    "edm": "edm", "electronic": "electronic", "house": "house", "techno": "techno",
    "hip hop": "hip-hop", "hip-hop": "hip-hop", "rap": "hip-hop",
    "indie": "indie", "anime": "anime", "bollywood": "indian", "indian": "indian",
    "hindi": "indian", "chill": "chill", "lofi": "study", "lo-fi": "study",
    "country": "country", "reggae": "reggae", "blues": "blues", "soul": "soul",
    "latin": "latin", "disco": "disco", "funk": "funk", "punk": "punk",
}

# Pre-fit lightweight TF-IDF vectorizer over the 10 archetypes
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


def _is_refinement_prompt(text: str) -> bool:
    """Detect conversational follow-ups like 'make it faster', 'more acoustic', 'slower'."""
    lower = text.lower()
    cues = [
        "make it", "more ", "less ", "bit more", "a little", "faster", "slower",
        "happier", "sadder", "calmer", "louder", "softer", "higher energy", "lower energy",
        "no vocals", "more vocals", "clean only", "no explicit", "speed up", "slow down",
        "thawa ", "tikak ", "wedi", "adu",
    ]
    return any(c in lower for c in cues)


def _apply_modifiers(dna: dict[str, float], text: str) -> tuple[dict[str, float], list[str], bool]:
    """Adjust Audio DNA parameters based on natural-language modifiers."""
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
        notes.append("lifted happiness (valence)")
    if any(w in lower for w in ["sadder", "darker", "moodier", "emotional", "duka"]):
        updated["valence"] = _clamp(updated["valence"] - 0.22)
        updated["energy"] = _clamp(updated["energy"] - 0.08)
        notes.append("shifted toward deeper emotional tones")
    if any(w in lower for w in ["more energetic", "higher energy", "hype", "harder", "pump"]):
        updated["energy"] = _clamp(updated["energy"] + 0.20)
        notes.append("cranked up energy")
    if any(w in lower for w in ["more acoustic", "unplugged", "guitar"]):
        updated["acousticness"] = _clamp(updated["acousticness"] + 0.25)
        updated["energy"] = _clamp(updated["energy"] - 0.10)
        notes.append("increased acoustic warmth")
    if any(w in lower for w in ["no vocals", "instrumental", "without lyrics", "no lyrics", "music only"]):
        updated["instrumentalness"] = _clamp(max(updated["instrumentalness"] + 0.35, 0.72))
        notes.append("focused on instrumental tracks")
    if any(w in lower for w in ["with vocals", "more vocals", "singing", "lyrics"]):
        updated["instrumentalness"] = _clamp(min(updated["instrumentalness"] - 0.35, 0.05))
        notes.append("prioritized vocal tracks")
    if any(w in lower for w in ["more dance", "danceable", "groovy"]):
        updated["danceability"] = _clamp(updated["danceability"] + 0.18)
        notes.append("increased danceability")
    if any(w in lower for w in ["clean only", "no explicit", "family friendly", "kids"]):
        allow_explicit = False
        notes.append("filtered out explicit tracks")

    return updated, notes, allow_explicit


def _run_nlp_mood_ai(
    prompt: str, valid_genres: list[str], previous_plan: dict | None = None
) -> dict:
    """Built-in Zero-API-Key NLP Mood AI using TF-IDF + Cosine Similarity + Modifiers."""
    explicit_genres = _detect_explicit_genres(prompt, valid_genres)

    # Multi-turn refinement: tweak previous Audio DNA if user says "make it faster/happier..."
    if previous_plan is not None and _is_refinement_prompt(prompt):
        dna, notes, allow_exp = _apply_modifiers(previous_plan["audio_dna"], prompt)
        genres = explicit_genres if explicit_genres else previous_plan.get("genres", [])
        if notes:
            reply = f"Got it! I refined your previous mix — {', '.join(notes)}."
        else:
            reply = "Adjusted your playlist mix based on your follow-up request!"
        return {
            "vibe_title": f"{previous_plan['vibe_title']} (Refined)",
            "dj_reply": reply,
            "audio_dna": dna,
            "genres": genres,
            "allow_explicit": allow_exp and previous_plan.get("allow_explicit", True),
            "engine": "Built-in NLP AI (TF-IDF)",
        }

    # Match prompt against our 10 mood archetypes via TF-IDF Cosine Similarity
    q_vec = _VECTORIZER.transform([prompt])
    sims = cosine_similarity(q_vec, _ARCHETYPE_MATRIX).ravel()
    top_indices = np.argsort(sims)[::-1]
    best_idx = int(top_indices[0])
    second_idx = int(top_indices[1])

    if sims[best_idx] > 0:
        best = MOOD_ARCHETYPES[best_idx]
        # Blend top-2 vibes when prompt spans two moods (e.g., "sad rainy study")
        if sims[second_idx] > 0 and sims[second_idx] >= 0.45 * sims[best_idx]:
            second = MOOD_ARCHETYPES[second_idx]
            w1 = float(sims[best_idx])
            w2 = float(sims[second_idx])
            total_w = w1 + w2
            base_dna = {
                f: round((best["dna"][f] * w1 + second["dna"][f] * w2) / total_w, 2)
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
    else:
        # Sensible balanced default when prompt has completely novel words
        base_dna = {
            "danceability": 0.65, "energy": 0.62, "valence": 0.58,
            "acousticness": 0.28, "instrumentalness": 0.05, "speechiness": 0.06, "tempo": 115.0,
        }
        vibe_title = "Balanced Everyday Mix"
        base_reply = "I crafted a smooth, well-balanced Spotify mix tailored to your vibe. Try telling me to make it faster, calmer, happier, or more acoustic!"
        suggested_genres = []

    final_dna, notes, allow_exp = _apply_modifiers(base_dna, prompt)
    if notes:
        base_reply += f" Also {', '.join(notes)}."

    chosen_genres = explicit_genres if explicit_genres else (suggested_genres if sims[best_idx] > 0.12 else [])
    return {
        "vibe_title": vibe_title,
        "dj_reply": base_reply,
        "audio_dna": final_dna,
        "genres": chosen_genres,
        "allow_explicit": allow_exp,
        "engine": "Built-in NLP AI (TF-IDF)",
    }


def _run_gemini_mood_ai(
    prompt: str, valid_genres: list[str], api_key: str, previous_plan: dict | None = None
) -> dict | None:
    """
    Optional Google Gemini upgrade using the official `google-genai` SDK
    Interactions API with `gemini-helium` and Pydantic structured JSON output.
    """
    try:
        from google import genai
        from pydantic import BaseModel, Field

        class MoodDNAPlan(BaseModel):
            vibe_title: str = Field(description="Short catchy 3-6 word playlist vibe title")
            dj_reply: str = Field(description="Friendly 2-sentence AI DJ response explaining the audio DNA choices")
            danceability: float = Field(ge=0.0, le=1.0)
            energy: float = Field(ge=0.0, le=1.0)
            valence: float = Field(ge=0.0, le=1.0, description="Musical happiness from 0 (sad) to 1 (happy)")
            acousticness: float = Field(ge=0.0, le=1.0)
            instrumentalness: float = Field(ge=0.0, le=1.0)
            speechiness: float = Field(ge=0.0, le=1.0)
            tempo: float = Field(ge=60.0, le=200.0, description="Beats per minute (BPM)")
            genres: list[str] = Field(description="0 to 4 matching genres strictly from the allowed list")
            allow_explicit: bool = Field(default=True)

        client = genai.Client(api_key=api_key)
        prev_context = (
            f"\nPrevious playlist DNA for follow-up refinement: {previous_plan['audio_dna']}"
            if previous_plan
            else ""
        )
        system_msg = (
            "You are an expert Spotify AI DJ. Convert the user's mood, activity, or request "
            "(which may be in English, Sinhala, or Singlish) into exact Spotify Audio DNA numbers "
            f"and choose 0-4 genres strictly from this allowed list: {', '.join(valid_genres[:80])}."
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
            "allow_explicit": parsed.allow_explicit,
            "engine": "Google Gemini AI (gemini-helium)",
        }
    except Exception:
        return None


def generate_ai_mood_plan(
    prompt: str,
    valid_genres: list[str],
    previous_plan: dict | None = None,
    gemini_api_key: str | None = None,
) -> dict:
    """
    Main entry point for AI Mood DJ Mode.
    Uses Google Gemini (`gemini-helium`) if an API key is available, otherwise
    runs our fast, zero-key Built-in NLP Mood AI (TF-IDF + Cosine Similarity).
    """
    key = (gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if key:
        gemini_result = _run_gemini_mood_ai(prompt, valid_genres, key, previous_plan)
        if gemini_result is not None:
            return gemini_result
    return _run_nlp_mood_ai(prompt, valid_genres, previous_plan)
