"""
World Bible Builder Node
========================
Creates the foundational World Bible JSON that guides all generation.
This ensures consistency across the entire story.
"""

import json
from typing import Dict, Any

from src import config
from src.state_manager import save_state
from src.models_wrapper import call_model_json, is_dry_run, get_mock_response
from src.prompts import WORLD_BIBLE_PROMPT
from src.utils import log, save_json, truncate_for_prompt
from src.nodes.retriever_node import format_refs_for_prompt


def run_world_bible_builder(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate the World Bible JSON that defines the transformed world.
    
    The World Bible includes:
    - Character mappings (original -> new)
    - Location descriptions
    - Motifs and themes
    - World rules for consistency
    
    Args:
        state: Current pipeline state with input and retrieved_snippets
    
    Returns:
        Updated state with world_bible
    """
    log({"event": "world_bible_builder_start"})
    
    # Handle dry run mode
    if is_dry_run():
        world_bible = get_mock_response("world_bible")
        state["world_bible"] = world_bible
        save_json(str(config.WORLD_BIBLE_PATH), world_bible)
        save_state(state, "world_bible")
        log({"event": "world_bible_builder_complete", "mode": "dry_run"})
        return state
    
    # Prepare prompt
    source_summary = truncate_for_prompt(state["input"]["source_text"], max_words=800)
    refs = format_refs_for_prompt(state.get("retrieved_snippets", []))
    
    prompt = WORLD_BIBLE_PROMPT.format(
        source_title=state["input"]["source_title"],
        transform_setting=state["input"]["transform_setting"],
        source_summary=source_summary,
        retrieved_refs=refs
    )
    
    # Call model
    result = call_model_json(
        prompt=prompt,
        temperature=config.TEMPERATURES["world_bible"],
        max_tokens=config.MAX_TOKENS["world_bible"]
    )
    
    world_bible = result.get("data", {})
    
    # Validate required keys first
    required_keys = ["title", "character_mappings", "locations"]
    missing_keys = [k for k in required_keys if k not in world_bible]
    
    # Only treat "questions" as needing clarification if we're missing required content
    # If we have valid content, just remove the questions and proceed
    if "questions" in world_bible:
        if missing_keys:
            # Model asked questions AND didn't provide required content
            log({
                "event": "world_bible_needs_clarification",
                "questions": world_bible["questions"],
                "missing_keys": missing_keys
            })
            state["world_bible"] = world_bible
            state["meta"]["status"] = "needs_clarification"
            save_state(state, "world_bible_pending")
            return state
        else:
            # Model asked questions but DID provide content - just ignore questions
            log({
                "event": "world_bible_questions_ignored",
                "questions": world_bible["questions"],
                "message": "Proceeding with generated content despite questions"
            })
            del world_bible["questions"]  # Remove the questions field
    
    if missing_keys:
        log({
            "event": "world_bible_validation_failed",
            "missing_keys": missing_keys,
            "raw_response": result.get("raw", "")[:500]
        })
        # Create a minimal valid structure
        world_bible = ensure_valid_world_bible(world_bible, state["input"])
    
    # Save world bible
    state["world_bible"] = world_bible
    save_json(str(config.WORLD_BIBLE_PATH), world_bible)
    save_state(state, "world_bible")
    
    log({
        "event": "world_bible_builder_complete",
        "title": world_bible.get("title", "Unknown"),
        "num_characters": len(world_bible.get("character_mappings", [])),
        "num_locations": len(world_bible.get("locations", []))
    })
    
    return state


def ensure_valid_world_bible(partial: Dict, input_data: Dict) -> Dict:
    """
    Ensure world bible has all required fields.
    Fills in minimal defaults if generation failed.
    """
    defaults = {
        "title": f"{input_data['source_title']} Reimagined",
        "setting": input_data["transform_setting"],
        "time_period": "Contemporary",
        "character_mappings": [],
        "locations": [],
        "motifs": [],
        "world_rules": [],
        "tone": "Dramatic",
        "notes": "Generated with defaults due to parsing issues"
    }
    
    for key, default in defaults.items():
        if key not in partial:
            partial[key] = default
    
    return partial
