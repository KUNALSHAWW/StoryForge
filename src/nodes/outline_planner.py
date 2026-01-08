"""
Outline Planner Node
====================
Creates a 5-beat story outline based on the World Bible.
"""

import json
from typing import Dict, Any, List

from src import config
from src.state_manager import save_state
from src.models_wrapper import call_model_json, is_dry_run, get_mock_response
from src.prompts import OUTLINE_PROMPT
from src.utils import log, save_json, truncate_for_prompt


def run_outline_planner(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate a 5-beat story outline based on the World Bible.
    
    Each beat includes:
    - id: beat_1 through beat_5
    - one_sentence: What happens
    - characters: Who's involved
    - location: Where it happens
    - conflict: The tension
    - function: Story role (setup/rising/climax/etc)
    
    Args:
        state: Current pipeline state with world_bible
    
    Returns:
        Updated state with outline
    """
    log({"event": "outline_planner_start"})
    
    # Handle dry run mode
    if is_dry_run():
        outline = get_mock_response("outline")
        state["outline"] = outline
        save_json(str(config.OUTLINE_PATH), outline)
        save_state(state, "outline")
        log({"event": "outline_planner_complete", "mode": "dry_run"})
        return state
    
    # Prepare prompt
    world_bible_json = json.dumps(state["world_bible"], indent=2)
    source_structure = truncate_for_prompt(state["input"]["source_text"], max_words=400)
    
    prompt = OUTLINE_PROMPT.format(
        world_bible_json=world_bible_json,
        source_structure=source_structure
    )
    
    # Call model
    result = call_model_json(
        prompt=prompt,
        temperature=config.TEMPERATURES["outline"],
        max_tokens=config.MAX_TOKENS["outline"]
    )
    
    outline = result.get("data", [])
    
    # The response might be an object with an "outline" key or a direct array
    if isinstance(outline, dict):
        outline = outline.get("outline", outline.get("beats", []))
    
    # Validate we have exactly 5 beats
    if not isinstance(outline, list) or len(outline) != config.NUM_BEATS:
        log({
            "event": "outline_validation_warning",
            "expected_beats": config.NUM_BEATS,
            "actual_beats": len(outline) if isinstance(outline, list) else 0
        })
        outline = ensure_valid_outline(outline, state["world_bible"])
    
    # Validate each beat has required keys
    outline = [ensure_valid_beat(beat, i) for i, beat in enumerate(outline)]
    
    # Save outline
    state["outline"] = outline
    save_json(str(config.OUTLINE_PATH), outline)
    save_state(state, "outline")
    
    log({
        "event": "outline_planner_complete",
        "num_beats": len(outline),
        "beats": [b.get("function", "unknown") for b in outline]
    })
    
    return state


def ensure_valid_outline(partial: Any, world_bible: Dict) -> List[Dict]:
    """
    Ensure outline has exactly 5 valid beats.
    Creates minimal defaults if generation failed.
    """
    if isinstance(partial, list) and len(partial) >= 5:
        return partial[:5]
    
    # Get character names from world bible
    characters = [c.get("new_name", "Protagonist") 
                  for c in world_bible.get("character_mappings", [])][:2]
    if not characters:
        characters = ["Protagonist", "Deuteragonist"]
    
    # Get location from world bible
    locations = [l.get("name", "Main Setting") 
                 for l in world_bible.get("locations", [])]
    if not locations:
        locations = ["Main Setting"]
    
    default_beats = [
        {
            "id": "beat_1",
            "one_sentence": f"{characters[0]} is introduced in their world.",
            "characters": characters[:1],
            "location": locations[0] if locations else "Opening scene",
            "conflict": "Status quo established",
            "function": "setup"
        },
        {
            "id": "beat_2",
            "one_sentence": f"{characters[0]} meets {characters[1] if len(characters) > 1 else 'a key figure'}.",
            "characters": characters,
            "location": locations[0] if locations else "Meeting place",
            "conflict": "Attraction and obstacles",
            "function": "rising"
        },
        {
            "id": "beat_3",
            "one_sentence": "The central conflict intensifies.",
            "characters": characters,
            "location": locations[-1] if locations else "Conflict zone",
            "conflict": "Stakes are raised",
            "function": "rising"
        },
        {
            "id": "beat_4",
            "one_sentence": "Crisis point - everything comes to a head.",
            "characters": characters,
            "location": locations[0] if locations else "Crisis location",
            "conflict": "Maximum tension",
            "function": "climax"
        },
        {
            "id": "beat_5",
            "one_sentence": "Resolution and aftermath.",
            "characters": characters,
            "location": locations[0] if locations else "Final setting",
            "conflict": "Resolution of main conflict",
            "function": "resolution"
        }
    ]
    
    # Merge any valid beats from partial
    if isinstance(partial, list):
        for i, beat in enumerate(partial[:5]):
            if isinstance(beat, dict):
                for key in beat:
                    if key in default_beats[i]:
                        default_beats[i][key] = beat[key]
    
    return default_beats


def ensure_valid_beat(beat: Dict, index: int) -> Dict:
    """Ensure a single beat has all required keys."""
    required = {
        "id": f"beat_{index + 1}",
        "one_sentence": "Scene description pending",
        "characters": [],
        "location": "Unknown",
        "conflict": "Conflict pending",
        "function": ["setup", "rising", "rising", "climax", "resolution"][min(index, 4)]
    }
    
    for key, default in required.items():
        if key not in beat:
            beat[key] = default
    
    return beat
