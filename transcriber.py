# transcriber.py
# Sends audio to Groq Whisper and gets back timestamped words.
# Each word will know WHEN it was spoken — needed for syncing captions.

import os
from groq import Groq
from config import GROQ_API_KEY, WHISPER_MODEL

def transcribe_audio(audio_path: str) -> dict:
    """
    Takes path to a .wav audio file.
    Returns a dict with:
      - 'text'     : full transcript as a string
      - 'segments' : list of {start, end, text} dicts (sentence-level timing)
      - 'words'    : list of {start, end, word} dicts (word-level timing)
    """
    client = Groq(api_key=GROQ_API_KEY)

    print(f"[transcriber] Sending audio to Groq Whisper...")
    print(f"[transcriber] File: {audio_path} ({os.path.getsize(audio_path) / 1e6:.1f} MB)")

    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model=WHISPER_MODEL,
            file=audio_file,
            response_format="verbose_json",   # gives us timestamps
            timestamp_granularities=["word", "segment"]
        )

    # Parse the response into a clean structure
    segments = []
    for seg in response.segments:
        segments.append({
            "start": seg["start"],
            "end":   seg["end"],
            "text":  seg["text"].strip()
        })

    words = []
    if hasattr(response, "words") and response.words:
        for w in response.words:
            words.append({
                "start": w["start"],
                "end":   w["end"],
                "word":  w["word"].strip()
            })

    result = {
        "text":     response.text,
        "segments": segments,
        "words":    words
    }

    print(f"[transcriber] Transcribed {len(segments)} segments, {len(words)} words.")
    print(f"[transcriber] Preview: {response.text[:200]}...")
    return result