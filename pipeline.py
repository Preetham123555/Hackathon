# pipeline.py
# Connects all modules in order. Call run_pipeline() with a video path.
# Returns list of output clip paths.

import os
from config import TEMP_DIR, OUTPUT_DIR
from audio_extractor   import extract_audio
from transcriber        import transcribe_audio
from moment_finder      import find_moments
from face_cropper       import smart_crop_video
from caption_generator  import add_captions_to_video
from clip_exporter      import export_final_clip

def run_pipeline(video_path: str, progress_callback=None) -> list[str]:
    """
    Runs the full repurposing pipeline on a video file.
    progress_callback(step: int, message: str) is called at each step (for Streamlit UI).
    Returns a list of paths to the final output clips.
    """
    os.makedirs(TEMP_DIR,   exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    def update(step, msg):
        print(f"[pipeline] Step {step}: {msg}")
        if progress_callback:
            progress_callback(step, msg)

    # ── Step 1: Extract audio ──────────────────────────────────────────────────
    update(1, "Extracting audio from video...")
    audio_path = extract_audio(video_path)

    # ── Step 2: Transcribe ─────────────────────────────────────────────────────
    update(2, "Transcribing with Groq Whisper (this may take a minute)...")
    transcript = transcribe_audio(audio_path)

    # ── Step 3: Find best moments ──────────────────────────────────────────────
    update(3, "Finding viral/emotional peak moments...")
    moments = find_moments(audio_path, transcript)

    output_clips = []

    for i, moment in enumerate(moments):
        start = moment["start"]
        end   = moment["end"]
        reason = moment.get("reason", "")
        print(f"\n[pipeline] Processing clip {i+1}/{len(moments)}: {start:.1f}s → {end:.1f}s")
        print(f"           Reason: {reason}")

        # ── Step 4: Smart crop to 9:16 ────────────────────────────────────────
        update(4, f"Clip {i+1}: Smart cropping to 9:16 portrait...")
        cropped_path = os.path.join(TEMP_DIR, f"cropped_{i}.mp4")
        smart_crop_video(video_path, cropped_path, start, end)

        # ── Step 5: Add karaoke captions ─────────────────────────────────────
        update(5, f"Clip {i+1}: Adding karaoke captions...")
        captioned_path = os.path.join(TEMP_DIR, f"captioned_{i}.mp4")
        add_captions_to_video(
            cropped_path,
            captioned_path,
            transcript["words"],
            clip_start_sec=start
        )

        # ── Step 6: Export final clip ─────────────────────────────────────────
        update(6, f"Clip {i+1}: Exporting final MP4...")
        final_path = export_final_clip(
            captioned_path,
            video_path,
            start,
            end,
            clip_index=i
        )
        output_clips.append({"path": final_path, "reason": reason, "start": start, "end": end})

    update(7, f"Done! Generated {len(output_clips)} clips.")
    return output_clips