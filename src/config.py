"""
StoryForge Configuration
========================
Central configuration for model IDs, thresholds, and paths.
All magic numbers and settings are defined here for easy tuning.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(Path(__file__).parent.parent / ".env")

# =============================================================================
# Multi-Key Provider Configuration (Fallback Chain)
# =============================================================================
# Strategy: 6 Groq keys + 6 HuggingFace tokens = 12 fallback options
# Each key gets ~30 requests/minute, so 6 keys = ~180 rpm total
# If one key hits rate limit, automatically tries the next key

PROVIDERS = {
    # Groq Keys (Priority 1-6) - Fastest inference
    "groq_1": {
        "name": "Groq #1",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_1",
        "api_key": "",
        "enabled": True,
        "priority": 1
    },
    "groq_2": {
        "name": "Groq #2",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_2",
        "api_key": "",
        "enabled": True,
        "priority": 2
    },
    "groq_3": {
        "name": "Groq #3",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_3",
        "api_key": "",
        "enabled": True,
        "priority": 3
    },
    "groq_4": {
        "name": "Groq #4",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_4",
        "api_key": "",
        "enabled": True,
        "priority": 4
    },
    "groq_5": {
        "name": "Groq #5",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_5",
        "api_key": "",
        "enabled": True,
        "priority": 5
    },
    "groq_6": {
        "name": "Groq #6",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_6",
        "api_key": "",
        "enabled": True,
        "priority": 6
    },
    "groq_7": {
        "name": "Groq #7",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_7",
        "api_key": "",
        "enabled": True,
        "priority": 7
    },
    "groq_8": {
        "name": "Groq #8",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_8",
        "api_key": "",
        "enabled": True,
        "priority": 8
    },
    "groq_9": {
        "name": "Groq #9",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_9",
        "api_key": "",
        "enabled": True,
        "priority": 9
    },
    "groq_10": {
        "name": "Groq #10",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_10",
        "api_key": "",
        "enabled": True,
        "priority": 10
    },
    "groq_11": {
        "name": "Groq #11",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_11",
        "api_key": "",
        "enabled": True,
        "priority": 11
    },
    "groq_12": {
        "name": "Groq #12",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_12",
        "api_key": "",
        "enabled": True,
        "priority": 12
    },
    "groq_13": {
        "name": "Groq #13",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_13",
        "api_key": "",
        "enabled": True,
        "priority": 13
    },
    "groq_14": {
        "name": "Groq #14",
        "type": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY_14",
        "api_key": "",
        "enabled": True,
        "priority": 14
    },
    # HuggingFace Tokens (Priority 15-20) - Free fallback
    "huggingface_1": {
        "name": "HuggingFace #1",
        "type": "huggingface",
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "api_key_env": "HF_TOKEN_1",
        "api_key": "",
        "enabled": True,
        "priority": 15
    },
    "huggingface_2": {
        "name": "HuggingFace #2",
        "type": "huggingface",
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "api_key_env": "HF_TOKEN_2",
        "api_key": "",
        "enabled": True,
        "priority": 16
    },
    "huggingface_3": {
        "name": "HuggingFace #3",
        "type": "huggingface",
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "api_key_env": "HF_TOKEN_3",
        "api_key": "",
        "enabled": True,
        "priority": 17
    },
    "huggingface_4": {
        "name": "HuggingFace #4",
        "type": "huggingface",
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "api_key_env": "HF_TOKEN_4",
        "api_key": "",
        "enabled": True,
        "priority": 18
    },
    "huggingface_5": {
        "name": "HuggingFace #5",
        "type": "huggingface",
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "api_key_env": "HF_TOKEN_5",
        "api_key": "",
        "enabled": True,
        "priority": 19
    },
    "huggingface_6": {
        "name": "HuggingFace #6",
        "type": "huggingface",
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "api_key_env": "HF_TOKEN_6",
        "api_key": "",
        "enabled": True,
        "priority": 20
    }
}

# Current active provider (set dynamically)
ACTIVE_PROVIDER = "groq_1"

# =============================================================================
# Legacy Model IDs (for backward compatibility)
# =============================================================================
GENERATION_MODEL_ID = "llama-3.3-70b-versatile"

# Embedding model for similarity checks and RAG
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

# =============================================================================
# Temperature Settings per Node Type
# =============================================================================
# Lower temperature = more deterministic/focused output
# Higher temperature = more creative/varied output
TEMPERATURES = {
    "world_bible": 0.20,    # Structured, consistent world-building
    "outline": 0.20,        # Structured plot planning
    "scene": 0.30,          # Slightly more creative for prose
    "assembler": 0.20,      # Consistent stitching
    "validator": 0.0,       # Deterministic judgment
    "repair": 0.20,         # Focused fixes
}

# =============================================================================
# Anti-Hallucination Thresholds
# =============================================================================
# N-gram overlap settings
NGRAM_SIZE = 6                  # Size of n-grams to check
MAX_NGRAM_MATCHES = 2           # Max allowed matches before flagging copy_risk

# Embedding similarity threshold
# If cosine similarity > this value, flag as potential copy
EMBEDDING_SIMILARITY_THRESHOLD = 0.92

# Maximum auto-repair attempts per issue before escalating to human
MAX_REPAIR_ATTEMPTS = 2

# =============================================================================
# Generation Settings
# =============================================================================
MAX_TOKENS = {
    "world_bible": 1500,
    "outline": 1000,
    "scene": 800,
    "assembler": 3000,
    "validator": 500,
    "repair": 600,
}

# Scene target word count range (can be overridden at runtime)
SCENE_WORD_COUNT_MIN = 250
SCENE_WORD_COUNT_MAX = 350

# Total story target word count (default, can be overridden)
# Set to 1500 for balanced quality/length
TARGET_WORD_COUNT = 1500

# Number of beats in the story outline
NUM_BEATS = 5


def set_target_word_count(word_count: int):
    """
    Set the target word count for story generation.
    Adjusts scene word counts proportionally.
    """
    global TARGET_WORD_COUNT, SCENE_WORD_COUNT_MIN, SCENE_WORD_COUNT_MAX, MAX_TOKENS
    
    TARGET_WORD_COUNT = word_count
    
    # Calculate per-scene word count (5 beats)
    words_per_scene = word_count // NUM_BEATS
    
    # Set min/max range (±20%)
    SCENE_WORD_COUNT_MIN = int(words_per_scene * 0.8)
    SCENE_WORD_COUNT_MAX = int(words_per_scene * 1.2)
    
    # Adjust max tokens for assembler based on word count
    # Roughly 1.5 tokens per word
    MAX_TOKENS["assembler"] = max(3000, int(word_count * 1.5))
    MAX_TOKENS["scene"] = max(800, int(words_per_scene * 1.5))

# =============================================================================
# RAG Settings
# =============================================================================
# Number of snippets to retrieve from corpus
RAG_TOP_K = 6

# Number of retrieved snippets to include in prompts
MAX_REFS_IN_PROMPT = 3

# =============================================================================
# Paths (relative to project root)
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus_examples"
SOURCES_DIR = DATA_DIR / "sources"

# Output directories (can be overridden at runtime)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SCENES_DIR = OUTPUTS_DIR / "scenes"

# Output files
WORLD_BIBLE_PATH = OUTPUTS_DIR / "world_bible.json"
OUTLINE_PATH = OUTPUTS_DIR / "outline.json"
STORY_TXT_PATH = OUTPUTS_DIR / "story.txt"
STORY_PDF_PATH = OUTPUTS_DIR / "story.pdf"
VALIDATION_LOG_PATH = OUTPUTS_DIR / "validation_log.json"

# State files (saved after each node for recovery)
STATE_DIR = OUTPUTS_DIR / "states"


def set_output_dir(out_dir: str):
    """
    Set the output directory at runtime for timestamped runs.
    Updates all path variables to use the new output directory.
    """
    global OUTPUTS_DIR, SCENES_DIR, WORLD_BIBLE_PATH, OUTLINE_PATH
    global STORY_TXT_PATH, STORY_PDF_PATH, VALIDATION_LOG_PATH, STATE_DIR
    
    OUTPUTS_DIR = Path(out_dir)
    SCENES_DIR = OUTPUTS_DIR / "scenes"
    WORLD_BIBLE_PATH = OUTPUTS_DIR / "world_bible.json"
    OUTLINE_PATH = OUTPUTS_DIR / "outline.json"
    STORY_TXT_PATH = OUTPUTS_DIR / "story.txt"
    STORY_PDF_PATH = OUTPUTS_DIR / "story.pdf"
    VALIDATION_LOG_PATH = OUTPUTS_DIR / "validation_log.json"
    STATE_DIR = OUTPUTS_DIR / "states"
    
    # Ensure directories exist
    ensure_directories()


def ensure_directories():
    """Create all required directories if they don't exist."""
    for directory in [DATA_DIR, CORPUS_DIR, SOURCES_DIR, OUTPUTS_DIR, SCENES_DIR, STATE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def set_api_keys(groq_key: str = None, openai_key: str = None, 
                 google_key: str = None, hf_key: str = None):
    """Set API keys at runtime for all providers."""
    global GROQ_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY, HF_TOKEN, PROVIDERS
    
    if groq_key:
        GROQ_API_KEY = groq_key
        os.environ["GROQ_API_KEY"] = groq_key
        PROVIDERS["groq"]["api_key"] = groq_key
        
    if openai_key:
        OPENAI_API_KEY = openai_key
        os.environ["OPENAI_API_KEY"] = openai_key
        PROVIDERS["openai"]["api_key"] = openai_key
        
    if google_key:
        GOOGLE_API_KEY = google_key
        os.environ["GOOGLE_API_KEY"] = google_key
        PROVIDERS["gemini"]["api_key"] = google_key
        
    if hf_key:
        HF_TOKEN = hf_key
        os.environ["HF_TOKEN"] = hf_key
        PROVIDERS["huggingface"]["api_key"] = hf_key


def set_active_provider(provider: str):
    """Set the active provider for generation."""
    global ACTIVE_PROVIDER, GENERATION_MODEL_ID
    if provider in PROVIDERS:
        ACTIVE_PROVIDER = provider
        GENERATION_MODEL_ID = PROVIDERS[provider]["model"]


def get_available_providers():
    """Get list of providers with valid API keys."""
    available = []
    for key, provider in PROVIDERS.items():
        api_key = provider["api_key"] or os.getenv(provider["api_key_env"], "")
        if api_key:
            available.append((key, provider["name"], provider["model"]))
    return sorted(available, key=lambda x: PROVIDERS[x[0]]["priority"])
