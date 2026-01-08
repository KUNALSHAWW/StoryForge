"""
Assembler Node
==============
Stitches generated scenes into a cohesive 2-3 page story.
"""

import json
from typing import Dict, Any

from src import config
from src.state_manager import save_state
from src.models_wrapper import call_model_json, is_dry_run
from src.prompts import ASSEMBLER_PROMPT
from src.utils import log, write_file


def run_assembler(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Assemble all scenes into a cohesive narrative.
    
    The assembler:
    1. Adds smooth transitions between scenes
    2. Ensures consistent voice and tone
    3. Adds connecting prose where needed
    
    Args:
        state: Current pipeline state with scenes
    
    Returns:
        Updated state with assembled_text
    """
    log({"event": "assembler_start", "num_scenes": len(state["scenes"])})
    
    # Collect scene texts
    scene_texts = []
    for i, scene in enumerate(state["scenes"]):
        beat_id = scene.get("beat_id", f"Scene {i+1}")
        text = scene.get("scene_text", "")
        scene_texts.append(f"--- {beat_id.upper()} ---\n\n{text}")
    
    combined_scenes = "\n\n".join(scene_texts)
    
    # Handle dry run mode
    if is_dry_run():
        assembled = assemble_dry_run(state["scenes"], state["world_bible"])
        state["assembled_text"] = assembled
        write_file(str(config.STORY_TXT_PATH), assembled)
        save_state(state, "assembler")
        log({"event": "assembler_complete", "mode": "dry_run"})
        return state
    
    # Prepare prompt
    prompt = ASSEMBLER_PROMPT.format(
        world_bible_json=json.dumps(state["world_bible"], indent=2),
        scenes_text=combined_scenes
    )
    
    # Call model
    result = call_model_json(
        prompt=prompt,
        temperature=config.TEMPERATURES["assembler"],
        max_tokens=config.MAX_TOKENS["assembler"]
    )
    
    data = result.get("data", {})
    
    # Extract assembled text
    if isinstance(data, dict):
        assembled = data.get("assembled_text", "")
        edits = data.get("edits", [])
    else:
        assembled = result.get("raw", combined_scenes)
        edits = []
    
    # Fallback to combined scenes if assembly failed
    if not assembled.strip():
        log({"event": "assembler_fallback", "reason": "Empty response"})
        assembled = combined_scenes
    
    state["assembled_text"] = assembled
    state["assembly_edits"] = edits
    
    # Save to file
    write_file(str(config.STORY_TXT_PATH), assembled)
    save_state(state, "assembler")
    
    log({
        "event": "assembler_complete",
        "word_count": len(assembled.split()),
        "num_edits": len(edits)
    })
    
    return state


def assemble_dry_run(scenes: list, world_bible: Dict) -> str:
    """Create a simple assembled story for dry run mode."""
    
    title = world_bible.get("title", "Untitled Story")
    
    parts = [f"# {title}\n"]
    
    # Add a brief introduction
    setting = world_bible.get("setting", "a transformed world")
    parts.append(f"*A story set in {setting}*\n\n---\n")
    
    # Add each scene
    for i, scene in enumerate(scenes):
        scene_text = scene.get("scene_text", f"[Scene {i+1} content]")
        
        # Add a simple transition for non-first scenes
        if i > 0:
            parts.append("\n* * *\n\n")
        
        parts.append(scene_text)
        parts.append("\n")
    
    # Add ending
    parts.append("\n---\n\n*The End*")
    
    return "\n".join(parts)
