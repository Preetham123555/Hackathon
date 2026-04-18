# caption_generator.py
# Reads a cropped video + word timestamps.
# Burns karaoke-style captions: 3-4 words at a time, current word highlighted.
# All done locally with OpenCV — no API calls.

import cv2
import numpy as np
from config import (
    OUTPUT_WIDTH, OUTPUT_HEIGHT, FPS,
    CAPTION_FONT_SCALE, CAPTION_THICKNESS,
    CAPTION_COLOR, CAPTION_BG_COLOR, CAPTION_BG_ALPHA,
    CAPTION_POSITION_Y
)

# Group words into small caption "chunks" (3-4 words each)
def chunk_words(words: list[dict], chunk_size: int = 4) -> list[dict]:
    """
    Groups word-level timestamps into chunks of chunk_size words.
    Each chunk has: start, end, text, words (for highlighting).
    """
    chunks = []
    for i in range(0, len(words), chunk_size):
        group = words[i:i + chunk_size]
        chunks.append({
            "start": group[0]["start"],
            "end":   group[-1]["end"],
            "text":  " ".join(w["word"] for w in group),
            "words": group
        })
    return chunks


def draw_caption_on_frame(frame, chunk: dict, current_time: float):
    """
    Draws a caption chunk onto a frame.
    The current word (based on current_time) is highlighted in yellow.
    """
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX

    words_in_chunk = chunk["words"]
    full_text = chunk["text"]

    # Figure out which word is currently being spoken
    active_word_idx = -1
    for i, word in enumerate(words_in_chunk):
        if word["start"] <= current_time <= word["end"]:
            active_word_idx = i
            break

    # --- Draw background box behind the caption ---
    text_y = int(h * CAPTION_POSITION_Y)

    # Measure full text width
    (text_w, text_h), baseline = cv2.getTextSize(
        full_text, font, CAPTION_FONT_SCALE, CAPTION_THICKNESS
    )
    text_x = (w - text_w) // 2   # center horizontally

    pad = 12
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (text_x - pad, text_y - text_h - pad),
        (text_x + text_w + pad, text_y + baseline + pad),
        CAPTION_BG_COLOR,
        -1
    )
    cv2.addWeighted(overlay, CAPTION_BG_ALPHA, frame, 1 - CAPTION_BG_ALPHA, 0, frame)

    # --- Draw each word, highlighting the active one ---
    cursor_x = text_x
    for i, word in enumerate(words_in_chunk):
        word_text = word["word"] + (" " if i < len(words_in_chunk) - 1 else "")
        color = (0, 255, 255) if i == active_word_idx else CAPTION_COLOR  # yellow or white

        cv2.putText(
            frame,
            word_text,
            (cursor_x, text_y),
            font,
            CAPTION_FONT_SCALE,
            color,
            CAPTION_THICKNESS,
            cv2.LINE_AA
        )

        # Advance cursor by the width of this word
        (word_w, _), _ = cv2.getTextSize(word_text, font, CAPTION_FONT_SCALE, CAPTION_THICKNESS)
        cursor_x += word_w

    return frame


def add_captions_to_video(
    video_path: str,
    output_path: str,
    words: list[dict],
    clip_start_sec: float
):
    """
    Reads video_path (the cropped 9:16 video).
    Burns karaoke captions using the provided word timestamps.
    clip_start_sec offsets the timestamps (since words are from the full video).
    Writes result to output_path.
    """
    print(f"[caption_generator] Adding captions to {video_path}")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

    # Filter words to only those in this clip's time range
    clip_end_sec = clip_start_sec + 60   # rough max
    clip_words = [
        w for w in words
        if w["start"] >= clip_start_sec and w["end"] <= clip_end_sec + 5
    ]

    # Offset timestamps to be relative to clip start
    for w in clip_words:
        w = w.copy()
        w["start"] -= clip_start_sec
        w["end"]   -= clip_start_sec

    chunks = chunk_words(clip_words)

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        current_time = frame_idx / fps

        # Find which caption chunk applies right now
        active_chunk = None
        for chunk in chunks:
            if chunk["start"] <= current_time <= chunk["end"] + 0.3:
                active_chunk = chunk
                break

        if active_chunk:
            frame = draw_caption_on_frame(frame, active_chunk, current_time)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"[caption_generator] Captioned video saved → {output_path}")
    return output_path