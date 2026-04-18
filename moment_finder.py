# moment_finder.py
# Step 1 (local): Librosa finds the LOUDEST / most energetic moments in the audio.
# Step 2 (Groq):  LLaMA reads the transcript and picks the MOST INTERESTING moments.
# We combine both signals to find the best clips.

import numpy as np
import librosa
from groq import Groq
import json

from config import (
    GROQ_API_KEY, LLAMA_MODEL,
    TOP_N_MOMENTS, MIN_ENERGY_SECONDS,
    CLIP_DURATION, MAX_TOKENS_LLAMA
)

def find_energy_peaks(audio_path: str, top_n: int = TOP_N_MOMENTS) -> list[dict]:
    """
    Uses Librosa to find timestamps with highest audio energy.
    Returns list of {start, end, energy_score} dicts.
    Purely local — no API calls.
    """
    print("[moment_finder] Analyzing audio energy with Librosa...")

    # Load audio (mono, 22kHz is Librosa default)
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)

    # Compute RMS energy in short windows (like volume over time)
    frame_length = int(sr * 0.5)    # 0.5-second windows
    hop_length   = int(sr * 0.25)   # 0.25-second steps

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]

    # Smooth the energy curve so we get peaks, not noise spikes
    window = int(4 / 0.25)   # 4-second smoothing window
    rms_smooth = np.convolve(rms, np.ones(window) / window, mode="same")

    # Convert frame indices → seconds
    times = librosa.frames_to_time(np.arange(len(rms_smooth)), sr=sr, hop_length=hop_length)

    # Find local peaks (moments where energy is high)
    peaks = []
    step = int(CLIP_DURATION / 0.25)    # one peak per clip-length window at most
    for i in range(0, len(rms_smooth) - step, step // 2):
        window_slice = rms_smooth[i:i + step]
        peak_idx = i + np.argmax(window_slice)
        peak_time = times[peak_idx]

        clip_start = max(0, peak_time - CLIP_DURATION / 2)
        clip_end   = min(duration, clip_start + CLIP_DURATION)

        # Adjust start so we don't go past end
        if clip_end - clip_start < MIN_ENERGY_SECONDS:
            continue

        peaks.append({
            "start":        round(float(clip_start), 2),
            "end":          round(float(clip_end),   2),
            "energy_score": round(float(rms_smooth[peak_idx]), 6)
        })

    # Sort by energy, deduplicate overlapping windows, keep top N
    peaks.sort(key=lambda x: x["energy_score"], reverse=True)
    kept = []
    for p in peaks:
        overlap = any(
            abs(p["start"] - k["start"]) < CLIP_DURATION * 0.5
            for k in kept
        )
        if not overlap:
            kept.append(p)
        if len(kept) >= top_n:
            break

    print(f"[moment_finder] Found {len(kept)} energy peaks.")
    return kept


def find_viral_moments_llm(transcript: dict, energy_peaks: list[dict]) -> list[dict]:
    """
    Asks Groq LLaMA to pick the most viral/emotional moments from the transcript.
    Returns list of {start, end, reason} dicts with timestamps.
    """
    client = Groq(api_key=GROQ_API_KEY)

    # Build a compact version of the transcript to save tokens
    # We only send segment text + timestamps (not every word)
    segments_text = "\n".join(
        f"[{seg['start']:.1f}s - {seg['end']:.1f}s]: {seg['text']}"
        for seg in transcript["segments"]
    )

    # Also hint LLM about the high-energy windows
    energy_hint = "\n".join(
        f"High audio energy detected at {p['start']:.1f}s - {p['end']:.1f}s"
        for p in energy_peaks
    )

    prompt = f"""You are an expert short-form video editor. Your job is to find the BEST {TOP_N_MOMENTS} moments from a video transcript to turn into viral 60-second clips.

AUDIO ENERGY HINTS (loudest/most exciting moments):
{energy_hint}

TRANSCRIPT WITH TIMESTAMPS:
{segments_text[:3000]}  

INSTRUCTIONS:
- Pick {TOP_N_MOMENTS} moments that are emotional, surprising, funny, insightful, or would make someone stop scrolling.
- Each clip must be 30-60 seconds long.
- Prefer moments near the high-energy timestamps above.
- Output ONLY valid JSON, no extra text.

OUTPUT FORMAT (JSON array):
[
  {{
    "start": 12.5,
    "end": 68.0,
    "reason": "One sentence explaining why this moment is viral-worthy"
  }}
]"""

    print("[moment_finder] Asking LLaMA to find viral moments...")

    response = client.chat.completions.create(
        model=LLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_TOKENS_LLAMA,
        temperature=0.3   # lower = more consistent
    )

    raw = response.choices[0].message.content.strip()

    # Parse JSON safely
    try:
        # Sometimes LLM wraps in ```json ... ``` — strip that
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        moments = json.loads(raw)
        print(f"[moment_finder] LLaMA found {len(moments)} moments.")
        for m in moments:
            print(f"  → {m['start']}s - {m['end']}s: {m['reason']}")
        return moments
    except Exception as e:
        print(f"[moment_finder] JSON parse error: {e}. Falling back to energy peaks.")
        # Fallback: use energy peaks with a generic reason
        return [
            {
                "start":  p["start"],
                "end":    p["end"],
                "reason": f"High energy moment (score: {p['energy_score']:.4f})"
            }
            for p in energy_peaks
        ]


def find_moments(audio_path: str, transcript: dict) -> list[dict]:
    """Main function: combines Librosa + LLaMA to find best clip moments."""
    energy_peaks  = find_energy_peaks(audio_path)
    viral_moments = find_viral_moments_llm(transcript, energy_peaks)
    return viral_moments