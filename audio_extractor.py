# audio_extractor.py
# Pulls the audio track out of a video file and saves it as a .wav file.
# Uses MoviePy — all local, no API calls.

import os
from moviepy.editor import VideoFileClip
from config import TEMP_DIR

def extract_audio(video_path: str) -> str:
    """
    Takes a video file path.
    Returns the path to the extracted .wav audio file.
    """
    # Create temp folder if it doesn't exist
    os.makedirs(TEMP_DIR, exist_ok=True)

    audio_path = os.path.join(TEMP_DIR, "extracted_audio.wav")

    print(f"[audio_extractor] Loading video: {video_path}")
    video = VideoFileClip(video_path)

    print(f"[audio_extractor] Extracting audio → {audio_path}")
    video.audio.write_audiofile(
        audio_path,
        fps=16000,      # 16kHz is enough for speech; keeps file small
        nbytes=2,       # 16-bit audio
        codec="pcm_s16le",
        logger=None     # silence MoviePy's verbose output
    )
    video.close()

    print(f"[audio_extractor] Done. Audio saved to {audio_path}")
    return audio_path