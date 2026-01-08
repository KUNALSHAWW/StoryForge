"""
StoryForge Utility Functions
============================
Helper functions for I/O, logging, and anti-hallucination checks.
Each check is designed to catch potential issues early.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple
from collections import Counter

from src import config

# SpaCy for Named Entity Recognition
_spacy_nlp = None

def get_spacy_nlp():
    """
    Lazy load spaCy model. Downloads if not available.
    """
    global _spacy_nlp
    if _spacy_nlp is None:
        try:
            import spacy
            try:
                _spacy_nlp = spacy.load("en_core_web_sm")
            except OSError:
                # Model not found, download it
                import subprocess
                import sys
                print("Downloading spaCy model 'en_core_web_sm'...")
                subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
                _spacy_nlp = spacy.load("en_core_web_sm")
        except Exception as e:
            log({"event": "spacy_load_error", "error": str(e)})
            # Fallback to None - caller should handle gracefully
            _spacy_nlp = None
    return _spacy_nlp


# =============================================================================
# File I/O Helpers
# =============================================================================

def read_file(path: str) -> str:
    """Read text file contents. Returns empty string if file doesn't exist."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return ""
    except Exception as e:
        log({"event": "read_file_error", "path": path, "error": str(e)})
        return ""


def write_file(path: str, content: str) -> None:
    """Write content to file, creating directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    log({"event": "file_written", "path": str(path), "size": len(content)})


def load_json(path: str) -> Dict:
    """Load JSON file. Returns empty dict if file doesn't exist or is invalid."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        log({"event": "load_json_error", "path": path, "error": str(e)})
        return {}


def save_json(path: str, data: Dict) -> None:
    """Save dict as JSON file with pretty formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    log({"event": "json_saved", "path": str(path)})


# =============================================================================
# Logging
# =============================================================================

_log_buffer: List[Dict] = []


def log(obj: Dict) -> None:
    """
    Log an event with timestamp. Logs are buffered and written periodically.
    All prompts, model outputs, and checks are logged for debugging.
    """
    obj["timestamp"] = datetime.now().isoformat()
    _log_buffer.append(obj)
    
    # Write to file every 10 entries or on important events
    if len(_log_buffer) >= 10 or obj.get("event") in ["error", "check_failed", "human_review_needed"]:
        flush_logs()


def flush_logs() -> None:
    """Write buffered logs to file."""
    global _log_buffer
    if not _log_buffer:
        return
    
    log_path = config.VALIDATION_LOG_PATH
    
    # Load existing logs
    existing = []
    if log_path.exists():
        try:
            with open(log_path, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
                # Handle both list and dict formats
                if isinstance(loaded, list):
                    existing = loaded
                elif isinstance(loaded, dict):
                    existing = loaded.get("logs", [])
                else:
                    existing = []
        except json.JSONDecodeError:
            existing = []
    
    # Append new logs
    existing.extend(_log_buffer)
    
    # Write back
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)
    
    _log_buffer = []


def get_logs() -> List[Dict]:
    """Get all logs including buffered ones."""
    flush_logs()
    return load_json(str(config.VALIDATION_LOG_PATH)) or []


# =============================================================================
# N-gram Overlap Check
# =============================================================================

def extract_ngrams(text: str, n: int) -> Set[Tuple[str, ...]]:
    """
    Extract n-grams from text for overlap checking.
    Normalizes text to lowercase and removes punctuation.
    """
    # Normalize: lowercase, remove punctuation, split into words
    text = re.sub(r'[^\w\s]', '', text.lower())
    words = text.split()
    
    if len(words) < n:
        return set()
    
    # Create n-grams as tuples of words
    ngrams = set()
    for i in range(len(words) - n + 1):
        ngrams.add(tuple(words[i:i+n]))
    
    return ngrams


def check_ngram_overlap(generated: str, source: str, n: int = None, max_matches: int = None) -> Dict:
    """
    Check for n-gram overlap between generated text and source.
    Returns dict with overlap count and whether it passes the threshold.
    
    Why this matters: Catching verbatim or near-verbatim copying from the source
    helps ensure the transformation is genuinely creative.
    """
    n = n or config.NGRAM_SIZE
    max_matches = max_matches or config.MAX_NGRAM_MATCHES
    
    gen_ngrams = extract_ngrams(generated, n)
    src_ngrams = extract_ngrams(source, n)
    
    overlap = gen_ngrams & src_ngrams
    overlap_count = len(overlap)
    
    result = {
        "check": "ngram_overlap",
        "n": n,
        "overlap_count": overlap_count,
        "max_allowed": max_matches,
        "passed": overlap_count <= max_matches,
        "overlapping_phrases": [" ".join(ng) for ng in list(overlap)[:5]]  # Sample of overlaps
    }
    
    if not result["passed"]:
        log({"event": "check_failed", **result})
    
    return result


# =============================================================================
# Embedding Similarity Check
# =============================================================================

def check_embedding_similarity(
    generated_embedding: List[float],
    source_embeddings: List[List[float]],
    threshold: float = None
) -> Dict:
    """
    Check if generated text is too similar to any source paragraph.
    Uses cosine similarity between embeddings.
    
    Why this matters: Even if n-grams don't overlap, the semantic meaning
    might be too close to the original, indicating paraphrasing rather
    than true reimagining.
    """
    threshold = threshold or config.EMBEDDING_SIMILARITY_THRESHOLD
    
    max_similarity = 0.0
    most_similar_idx = -1
    
    for idx, src_emb in enumerate(source_embeddings):
        sim = cosine_similarity(generated_embedding, src_emb)
        if sim > max_similarity:
            max_similarity = sim
            most_similar_idx = idx
    
    result = {
        "check": "embedding_similarity",
        "max_similarity": round(max_similarity, 4),
        "threshold": threshold,
        "most_similar_paragraph": most_similar_idx,
        "passed": max_similarity <= threshold
    }
    
    if not result["passed"]:
        log({"event": "check_failed", **result})
    
    return result


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


# =============================================================================
# Named Entity Consistency Check
# =============================================================================

def check_entity_consistency(generated: str, world_bible: Dict) -> Dict:
    """
    Check that named entities in generated text match the World Bible.
    Flags any unknown proper nouns that might be hallucinations.
    Uses spaCy for proper Named Entity Recognition.
    
    Why this matters: Hallucinated character names or locations break
    story consistency and confuse readers.
    """
    # Extract known entities from World Bible
    known_entities = set()
    
    # Add character names (both original and new)
    for char in world_bible.get("character_mappings", []):
        known_entities.add(char.get("new_name", "").lower())
        known_entities.add(char.get("original_name", "").lower())
    
    # Add location names
    for loc in world_bible.get("locations", []):
        known_entities.add(loc.get("name", "").lower())
    
    # Add title
    known_entities.add(world_bible.get("title", "").lower())
    
    # Remove empty strings
    known_entities.discard("")
    
    # Use spaCy to extract Named Entities
    potential_entities = set()
    nlp = get_spacy_nlp()
    
    if nlp:
        # Use spaCy NER to find proper nouns
        doc = nlp(generated)
        for ent in doc.ents:
            # Focus on PERSON, ORG, GPE (geo-political entity), LOC, FAC (facility)
            if ent.label_ in ["PERSON", "ORG", "GPE", "LOC", "FAC", "PRODUCT", "EVENT"]:
                potential_entities.add(ent.text.lower())
    else:
        # Fallback to regex if spaCy failed to load
        log({"event": "spacy_unavailable", "message": "Using regex fallback for NER"})
        words = re.findall(r'\b[A-Z][a-z]+\b', generated)
        
        # Filter out common sentence starters and generic words
        common_words = {"The", "This", "That", "These", "Those", "It", "He", "She", "They", 
                        "We", "I", "You", "What", "When", "Where", "Why", "How", "If", "But",
                        "And", "Or", "So", "Yet", "For", "With", "From", "Into", "After",
                        "Before", "During", "Through", "Between", "Among", "Within"}
        
        for word in words:
            if word not in common_words:
                potential_entities.add(word.lower())
    
    # Find unknown entities
    unknown = potential_entities - known_entities
    
    result = {
        "check": "entity_consistency",
        "method": "spacy" if nlp else "regex_fallback",
        "known_entities": list(known_entities)[:10],  # Sample
        "unknown_entities": list(unknown),
        "passed": len(unknown) == 0
    }
    
    if not result["passed"]:
        log({"event": "check_failed", **result})
    
    return result


# =============================================================================
# JSON Parsing Helper
# =============================================================================

def parse_json_response(text: str) -> Dict:
    """
    Parse JSON from model response, handling common issues.
    Models sometimes include markdown code blocks or extra text.
    """
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Try to extract JSON from markdown code block
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    
    # Try to find JSON object or array in the text
    for pattern in [r'\{[\s\S]*\}', r'\[[\s\S]*\]']:
        match = re.search(pattern, text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                continue
    
    # Failed to parse
    log({"event": "json_parse_failed", "text_preview": text[:200]})
    return {"error": "Failed to parse JSON", "raw_text": text}


# =============================================================================
# Text Processing Helpers
# =============================================================================

def split_into_paragraphs(text: str) -> List[str]:
    """Split text into paragraphs for per-paragraph analysis."""
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    return paragraphs


def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())


def truncate_for_prompt(text: str, max_words: int = 500) -> str:
    """Truncate text to fit in prompt while preserving meaning."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return ' '.join(words[:max_words]) + "..."
