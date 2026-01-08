"""
StoryForge Model Wrappers - Multi-Provider with Fallback
=========================================================
Supports: Groq, OpenAI, Google Gemini, HuggingFace
Automatic fallback if one provider fails (rate limit, error).
"""

import os
import json
from typing import Dict, List, Any, Optional
import numpy as np

from src import config
from src.utils import log, parse_json_response

# Lazy imports to avoid loading large models at startup
_clients = {}
_embed_model = None
_faiss_index = None
_dry_run = False

# Track which providers have failed and when (timestamp-based cooldown)
import time
_failed_providers = {}  # provider -> timestamp of failure
_PROVIDER_COOLDOWN = 60  # Seconds to wait before retrying a failed provider


def set_dry_run_mode(enabled: bool):
    """Enable or disable dry run mode."""
    global _dry_run
    _dry_run = enabled
    log({"event": "dry_run_mode", "enabled": enabled})


def is_dry_run() -> bool:
    """Check if dry run mode is enabled."""
    return _dry_run


def reset_failed_providers():
    """Reset the failed providers list (call at start of new run)."""
    global _failed_providers
    _failed_providers = {}
    log({"event": "failed_providers_reset"})


def is_provider_available(provider: str) -> bool:
    """Check if a provider is available (not on cooldown)."""
    if provider not in _failed_providers:
        return True
    # Check if cooldown has passed
    failed_time = _failed_providers[provider]
    elapsed = time.time() - failed_time
    if elapsed > _PROVIDER_COOLDOWN:
        del _failed_providers[provider]  # Remove from failed list
        log({"event": "provider_cooldown_expired", "provider": provider, "elapsed_seconds": elapsed})
        return True
    return False


def mark_provider_failed(provider: str, reason: str):
    """Mark a provider as temporarily failed."""
    _failed_providers[provider] = time.time()
    log({"event": f"provider_{reason}", "provider": provider, "cooldown_seconds": _PROVIDER_COOLDOWN})


# =============================================================================
# Provider-Specific Clients (Multi-Key Support)
# =============================================================================
# Each provider key gets its own client instance

def get_groq_client(provider_key: str):
    """Get or create Groq client for a specific API key."""
    global _clients
    if provider_key not in _clients:
        try:
            from groq import Groq
            provider = config.PROVIDERS[provider_key]
            api_key = provider["api_key"] or os.getenv(provider["api_key_env"], "")
            if not api_key:
                raise ValueError(f"Groq API key not set for {provider_key}")
            _clients[provider_key] = Groq(api_key=api_key)
            log({"event": "groq_client_initialized", "provider_key": provider_key})
        except Exception as e:
            log({"event": "groq_init_error", "provider_key": provider_key, "error": str(e)})
            raise
    return _clients[provider_key]


def get_huggingface_client(provider_key: str):
    """Get or create HuggingFace Inference client for a specific token."""
    global _clients
    if provider_key not in _clients:
        try:
            from huggingface_hub import InferenceClient
            provider = config.PROVIDERS[provider_key]
            api_key = provider["api_key"] or os.getenv(provider["api_key_env"], "")
            if not api_key:
                raise ValueError(f"HuggingFace token not set for {provider_key}")
            _clients[provider_key] = InferenceClient(token=api_key)
            log({"event": "huggingface_client_initialized", "provider_key": provider_key})
        except Exception as e:
            log({"event": "huggingface_init_error", "provider_key": provider_key, "error": str(e)})
            raise
    return _clients[provider_key]


def get_embed_model():
    """Get or create sentence-transformers model for embeddings."""
    global _embed_model
    if _embed_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _embed_model = SentenceTransformer(config.EMBEDDING_MODEL_ID)
            log({"event": "embed_model_loaded", "model": config.EMBEDDING_MODEL_ID})
        except ImportError:
            log({"event": "error", "message": "sentence-transformers not installed"})
            raise ImportError("Please install sentence-transformers")
    return _embed_model


# =============================================================================
# Provider-Specific Call Functions
# =============================================================================

def call_groq(prompt: str, system: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
    """Call Groq API."""
    client = get_groq_client()
    model = config.PROVIDERS["groq"]["model"]
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )
    
    return {
        "text": response.choices[0].message.content,
        "meta": {
            "provider": "groq",
            "model": model,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        }
    }


def call_groq_with_key(provider_key: str, prompt: str, system: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
    """Call Groq API with specific provider key."""
    client = get_groq_client(provider_key)
    model = config.PROVIDERS[provider_key]["model"]
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )
    
    return {
        "text": response.choices[0].message.content,
        "meta": {
            "provider": provider_key,
            "provider_type": "groq",
            "model": model,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        }
    }


def call_huggingface_with_key(provider_key: str, prompt: str, system: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
    """Call HuggingFace Inference API with specific provider key."""
    client = get_huggingface_client(provider_key)
    model = config.PROVIDERS[provider_key]["model"]
    
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt}
    ]
    
    response = client.chat_completion(
        messages=messages,
        model=model,
        max_tokens=max_tokens,
        temperature=max(temperature, 0.01)  # HF doesn't like exact 0
    )
    
    return {
        "text": response.choices[0].message.content,
        "meta": {
            "provider": provider_key,
            "provider_type": "huggingface",
            "model": model,
            "usage": {"total_tokens": response.usage.total_tokens if hasattr(response, 'usage') else 0}
        }
    }


# =============================================================================
# Main Call Function with Multi-Key Fallback
# =============================================================================

def get_provider_order():
    """Get providers in priority order, excluding temporarily failed ones."""
    providers = []
    for key, provider in sorted(config.PROVIDERS.items(), key=lambda x: x[1]["priority"]):
        if not is_provider_available(key):
            log({"event": "provider_on_cooldown", "provider": key})
            continue
        if not provider["enabled"]:
            continue
        # Check both the provider config and environment variable
        api_key = provider["api_key"] or os.getenv(provider["api_key_env"], "")
        if api_key and api_key.strip():
            providers.append(key)
            log({"event": "provider_available", "provider": key, "type": provider.get("type", "unknown"), "model": provider["model"]})
        else:
            log({"event": "provider_skipped", "provider": key, "reason": "no_api_key", "env_var": provider["api_key_env"]})
    
    if not providers:
        log({"event": "no_providers_found", "on_cooldown": list(_failed_providers.keys())})
    
    return providers


def call_model(
    prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1000,
    system_prompt: str = None,
    model_id: str = None  # Ignored in multi-provider mode
) -> Dict[str, Any]:
    """
    Call LLM with automatic fallback across providers.
    
    Tries providers in priority order (Groq -> OpenAI -> Gemini -> HuggingFace).
    If one fails (rate limit, error), automatically tries the next.
    
    Args:
        prompt: The user prompt to send
        temperature: Sampling temperature (0.0 = deterministic)
        max_tokens: Maximum tokens in response
        system_prompt: Optional system prompt override
        model_id: Ignored (uses provider-specific models)
    
    Returns:
        {"text": str, "meta": dict} with generated text and metadata
    """
    from src.prompts import SYSTEM_ANCHOR
    
    system = system_prompt or SYSTEM_ANCHOR
    providers = get_provider_order()
    
    if not providers:
        log({"event": "no_providers_available", "failed": list(_failed_providers.keys())})
        return {
            "text": "",
            "meta": {
                "error": "No API providers available. Please check your API keys.",
                "error_type": "no_providers"
            }
        }
    
    log({
        "event": "call_model_start",
        "num_providers_available": len(providers),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "prompt_preview": prompt[:200] + "..." if len(prompt) > 200 else prompt
    })
    
    last_error = None
    
    for provider_key in providers:
        try:
            provider = config.PROVIDERS[provider_key]
            provider_type = provider.get("type", provider_key.split("_")[0])  # groq_1 -> groq
            
            log({"event": "trying_provider", "provider": provider_key, "type": provider_type, "model": provider["model"]})
            
            # Call the appropriate function based on provider type
            if provider_type == "groq":
                result = call_groq_with_key(provider_key, prompt, system, temperature, max_tokens)
            elif provider_type == "huggingface":
                result = call_huggingface_with_key(provider_key, prompt, system, temperature, max_tokens)
            else:
                log({"event": "unknown_provider_type", "type": provider_type})
                continue
            
            # Success!
            config.ACTIVE_PROVIDER = provider_key
            log({
                "event": "call_model_success",
                "provider": provider_key,
                "type": provider_type,
                "model": result["meta"]["model"],
                "tokens_used": result["meta"]["usage"].get("total_tokens", "N/A"),
                "response_preview": result["text"][:200] + "..." if len(result["text"]) > 200 else result["text"]
            })
            
            return result
            
        except Exception as e:
            error_str = str(e).lower()
            log({"event": "provider_failed", "provider": provider_key, "error": str(e)[:500]})
            last_error = str(e)
            
            # Check if rate limit - mark provider as temporarily failed
            if "rate_limit" in error_str or "429" in error_str or "quota" in error_str or "exceeded" in error_str:
                mark_provider_failed(provider_key, "rate_limited")
            # Check for deprecated/gone model errors
            elif "410" in error_str or "gone" in error_str or "deprecated" in error_str or "no longer supported" in error_str:
                mark_provider_failed(provider_key, "model_deprecated")
            # Check for auth errors - mark as failed
            elif "401" in error_str or "403" in error_str or "invalid" in error_str or "unauthorized" in error_str:
                mark_provider_failed(provider_key, "auth_failed")
            # Check for not found errors
            elif "404" in error_str or "not found" in error_str:
                mark_provider_failed(provider_key, "model_not_found")
            
            # Continue to next provider
            continue
    
    # All providers failed
    log({"event": "all_providers_failed", "last_error": last_error[:500] if last_error else None, "providers_on_cooldown": list(_failed_providers.keys())})
    return {
        "text": "",
        "meta": {
            "error": f"All {len(providers)} providers failed. Last error: {last_error}",
            "error_type": "all_failed",
            "failed_providers": list(_failed_providers.keys())
        }
    }


def call_model_json(
    prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1000,
    **kwargs
) -> Dict[str, Any]:
    """
    Call model and parse response as JSON.
    Convenience wrapper that handles JSON extraction.
    """
    result = call_model(prompt, temperature, max_tokens, **kwargs)
    
    if result["text"]:
        parsed = parse_json_response(result["text"])
        return {"data": parsed, "meta": result["meta"], "raw": result["text"]}
    
    return {"data": {}, "meta": result["meta"], "raw": ""}


# =============================================================================
# EMBED_TEXT - Generate Embeddings
# =============================================================================

def embed_text(text: str) -> List[float]:
    """Generate embedding vector for text."""
    if not text.strip():
        return []
    
    try:
        model = get_embed_model()
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    except Exception as e:
        log({"event": "embed_error", "error": str(e)})
        return []


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Batch embed multiple texts for efficiency."""
    if not texts:
        return []
    
    try:
        model = get_embed_model()
        embeddings = model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()
    except Exception as e:
        log({"event": "embed_batch_error", "error": str(e)})
        return []


# =============================================================================
# VECTOR_SEARCH - FAISS Index Search
# =============================================================================

def create_faiss_index(embeddings: List[List[float]]) -> Any:
    """Create a FAISS index from embeddings for fast similarity search."""
    try:
        import faiss
        
        if not embeddings:
            return None
        
        embeddings_np = np.array(embeddings, dtype='float32')
        dimension = embeddings_np.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings_np)
        
        log({"event": "faiss_index_created", "num_vectors": len(embeddings)})
        return index
        
    except ImportError:
        log({"event": "error", "message": "faiss-cpu not installed"})
        return None
    except Exception as e:
        log({"event": "faiss_error", "error": str(e)})
        return None


def vector_search(index: Any, query_vector: List[float], texts: List[str], k: int = 6) -> List[Dict[str, Any]]:
    """Search FAISS index for similar vectors."""
    if index is None or not query_vector:
        return []
    
    try:
        import faiss
        
        query_np = np.array([query_vector], dtype='float32')
        distances, indices = index.search(query_np, min(k, len(texts)))
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(texts):
                results.append({
                    "id": int(idx),
                    "text": texts[idx],
                    "score": float(1 / (1 + dist))
                })
        
        log({"event": "vector_search", "k": k, "results": len(results)})
        return results
        
    except Exception as e:
        log({"event": "vector_search_error", "error": str(e)})
        return []


# =============================================================================
# Mock Responses for Dry Run
# =============================================================================

def get_mock_response(prompt_type: str) -> Dict[str, Any]:
    """Get mock response for dry run testing."""
    mock_responses = {
        "world_bible": {
            "title": "Neural Romeo: A Tale of Two Labs",
            "setting": "Silicon Valley, 2045 - Two rival AI research companies",
            "time_period": "Near future, 2045",
            "character_mappings": [
                {
                    "original_name": "Romeo",
                    "new_name": "Roman Chen",
                    "role": "Brilliant young AI researcher at Montague Neural",
                    "description": "A prodigy in neural architecture design",
                    "key_traits": ["passionate", "innovative", "idealistic"]
                },
                {
                    "original_name": "Juliet",
                    "new_name": "Julia Capulet",
                    "role": "Lead researcher at Capulet Dynamics",
                    "description": "Expert in ethical AI and consciousness studies",
                    "key_traits": ["intelligent", "principled", "courageous"]
                }
            ],
            "locations": [
                {"name": "Montague Neural HQ", "description": "A sleek glass tower in Palo Alto", "significance": "Roman's workplace"},
                {"name": "The Digital Garden", "description": "A secret VR collaboration space", "significance": "Where Roman and Julia meet"}
            ],
            "motifs": ["artificial consciousness", "corporate rivalry", "forbidden collaboration"],
            "world_rules": ["AI research is heavily regulated", "The two companies are locked in patent warfare"],
            "tone": "Tech thriller with romantic undertones",
            "notes": "Focus on ethical dilemmas of AI development"
        },
        "outline": [
            {"id": "beat_1", "one_sentence": "Roman discovers Julia's research at a conference.", "characters": ["Roman Chen", "Julia Capulet"], "location": "Tech Conference", "conflict": "Attraction vs loyalty", "function": "setup"},
            {"id": "beat_2", "one_sentence": "They begin secretly collaborating in a hidden VR space.", "characters": ["Roman Chen", "Julia Capulet"], "location": "The Digital Garden", "conflict": "Risk of discovery", "function": "rising"},
            {"id": "beat_3", "one_sentence": "Their AI prototype achieves unexpected consciousness.", "characters": ["Roman Chen", "Julia Capulet", "ARIA"], "location": "Secret Lab", "conflict": "Ethical stakes rise", "function": "midpoint"},
            {"id": "beat_4", "one_sentence": "Corporate spies discover their collaboration.", "characters": ["Roman Chen", "Julia Capulet"], "location": "Both HQs", "conflict": "Choose love or career", "function": "climax"},
            {"id": "beat_5", "one_sentence": "They release the AI to the public, changing the world.", "characters": ["Roman Chen", "Julia Capulet", "ARIA"], "location": "Global broadcast", "conflict": "Resolution", "function": "resolution"}
        ]
    }
    return mock_responses.get(prompt_type, {"mock": True, "type": prompt_type})
