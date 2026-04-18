# config.py
# Central place for all settings. Edit GROQ_API_KEY before running!

import os

# ── Groq API ──────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")  # set in environment before running

# ── Groq model names ──────────────────────────────────────────────────────────
WHISPER_MODEL = "whisper-large-v3"          # for transcription
LLAMA_MODEL   = "llama-3.1-8b-instant"      # for picking viral moments

# ── Output video settings ─────────────────────────────────────────────────────
OUTPUT_WIDTH   = 1080   # 9:16 portrait width  (pixels)
OUTPUT_HEIGHT  = 1920   # 9:16 portrait height (pixels)
CLIP_DURATION  = 60     # max seconds per output clip
FPS            = 30     # frames per second

# ── Caption style ─────────────────────────────────────────────────────────────
CAPTION_FONT_SCALE  = 2.0    # text size (increase if text looks small)
CAPTION_THICKNESS   = 4      # text boldness
CAPTION_COLOR       = (255, 255, 255)   # white text  (B, G, R in OpenCV)
CAPTION_BG_COLOR    = (0, 0, 0)         # black background behind text
CAPTION_BG_ALPHA    = 0.6               # background transparency (0=invisible, 1=solid)
CAPTION_POSITION_Y  = 0.75              # how far down the screen (0.75 = 75% from top)

# ── Moment detection ──────────────────────────────────────────────────────────
TOP_N_MOMENTS      = 3     # how many clip candidates to find
MIN_ENERGY_SECONDS = 5     # ignore audio bursts shorter than this
MAX_TOKENS_LLAMA   = 500   # keep LLM calls cheap

# ── Temp folder ───────────────────────────────────────────────────────────────
TEMP_DIR   = "temp"
OUTPUT_DIR = "output"