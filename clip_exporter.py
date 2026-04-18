# clip_exporter.py
# Final step: merges the captioned video frames with the original audio segment.
# Outputs a clean .mp4 file ready to post.

import os
from moviepy.editor import VideoFileClip, AudioFileClip
from config import OUTPUT_DIR, CLIP_DURATION

def export_final_clip(
    captioned_video_path: str,
    original_video_path:  str,
    start_sec:            float,
    end_sec:              float,
    clip_index:           int
) -> str:
    """
    Takes:
      - captioned_video_path: the OpenCV-processed video (no audio)
      - original_video_path:  the source video (to extract audio from)
      - start_sec, end_sec:   clip timing in the original video
      - clip_index:           used to name the output file

    Returns the path to the final .mp4 file.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, f"clip_{clip_index + 1:02d}.mp4")

    print(f"[clip_exporter] Merging video + audio for clip {clip_index + 1}...")

    # Load the captioned video (has no audio)
    video_clip = VideoFileClip(captioned_video_path)

    # Extract audio from the ORIGINAL video at the right timestamps
    duration = min(end_sec - start_sec, CLIP_DURATION)
 orig_clip = VideoFileClip(original_video_path)
    audio_clip = orig_clip.subclip(start_sec, start_sec + duration).audio

    # Trim video to match audio length (safety)
    if video_clip.duration > duration:
        video_clip = video_clip.subclip(0, duration)

    # Merge
    final = video_clip.set_audio(audio_clip)
    final.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        fps=video_clip.fps,
        logger=None   # suppress verbose output
    )

    video_clip.close()
    orig_clip.close()
    final.close()
    print(f"[clip_exporter] Final clip saved → {output_path}")
    return output_path