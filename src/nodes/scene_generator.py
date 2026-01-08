"""
Scene Generator Node
====================
Generates individual scenes for each beat with quality checks.
Includes n-gram, embedding, and entity consistency checks.
"""

import json
from pathlib import Path
from typing import Dict, Any, List

from src import config
from src.state_manager import save_state
from src.models_wrapper import call_model_json, is_dry_run, embed_text, embed_texts
from src.prompts import SCENE_PROMPT
from src.utils import (
    log, save_json, 
    check_ngram_overlap, check_embedding_similarity, check_entity_consistency,
    word_count
)
from src.nodes.retriever_node import format_refs_for_prompt


def run_scene_generator(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate scenes for each beat in the outline.
    
    For each scene:
    1. Generate prose with LLM
    2. Run quality checks (n-gram, embedding, entity)
    3. Trigger repair if checks fail
    
    Args:
        state: Current pipeline state with world_bible and outline
    
    Returns:
        Updated state with scenes
    """
    log({"event": "scene_generator_start", "num_beats": len(state["outline"])})
    
    # Ensure scenes directory exists
    config.SCENES_DIR.mkdir(parents=True, exist_ok=True)
    
    scenes = []
    previous_summary = "This is the opening of the story."
    
    # Prepare source embeddings for similarity check
    source_paragraphs = state["input"]["source_text"].split('\n\n')
    source_paragraphs = [p.strip() for p in source_paragraphs if p.strip()]
    
    # Only embed source if not in dry run mode
    if not is_dry_run() and source_paragraphs:
        source_embeddings = embed_texts(source_paragraphs[:20])  # Limit for performance
    else:
        source_embeddings = []
    
    for beat in state["outline"]:
        beat_id = beat.get("id", f"beat_{len(scenes) + 1}")
        
        log({"event": "generating_scene", "beat_id": beat_id})
        
        # Generate scene
        scene_result = generate_single_scene(
            beat=beat,
            world_bible=state["world_bible"],
            previous_summary=previous_summary,
            retrieved_snippets=state.get("retrieved_snippets", [])
        )
        
        # Run quality checks
        checks = run_scene_checks(
            scene_text=scene_result.get("scene_text", ""),
            source_text=state["input"]["source_text"],
            source_embeddings=source_embeddings,
            world_bible=state["world_bible"]
        )
        
        scene_result["checks"] = checks
        scene_result["beat_id"] = beat_id
        
        # Check if any check failed
        failed_checks = [c for c in checks if not c.get("passed", True)]
        
        if failed_checks:
            log({
                "event": "scene_checks_failed",
                "beat_id": beat_id,
                "failed": [c["check"] for c in failed_checks]
            })
            scene_result["needs_repair"] = True
            scene_result["failed_checks"] = failed_checks
        else:
            scene_result["needs_repair"] = False
        
        # Save scene to file
        scene_path = config.SCENES_DIR / f"{beat_id}.json"
        save_json(str(scene_path), scene_result)
        
        scenes.append(scene_result)
        
        # Update previous summary for continuity
        scene_text = scene_result.get("scene_text", "")
        if scene_text:
            previous_summary = scene_text[:200] + "..."
    
    state["scenes"] = scenes
    save_state(state, "scenes")
    
    log({
        "event": "scene_generator_complete",
        "num_scenes": len(scenes),
        "needs_repair": sum(1 for s in scenes if s.get("needs_repair", False))
    })
    
    return state


def generate_single_scene(
    beat: Dict,
    world_bible: Dict,
    previous_summary: str,
    retrieved_snippets: List[Dict]
) -> Dict[str, Any]:
    """Generate a single scene for one beat."""
    
    # Handle dry run mode
    if is_dry_run():
        return {
            "scene_text": f"[Dry run scene for {beat.get('id', 'unknown')}] "
                         f"{beat.get('one_sentence', 'Scene content would be generated here.')} "
                         "The characters move through the scene with purpose and emotion. "
                         "Dialogue and action blend together as the story unfolds. " * 5,
            "anchors": ["character_name", "location"],
            "uncertainties": []
        }
    
    # Prepare prompt
    refs = format_refs_for_prompt(retrieved_snippets)
    
    prompt = SCENE_PROMPT.format(
        world_bible_json=json.dumps(world_bible, indent=2),
        beat_json=json.dumps(beat, indent=2),
        previous_summary=previous_summary,
        refs=refs
    )
    
    # Call model
    result = call_model_json(
        prompt=prompt,
        temperature=config.TEMPERATURES["scene"],
        max_tokens=config.MAX_TOKENS["scene"]
    )
    
    scene = result.get("data", {})
    
    # Ensure required keys
    if "scene_text" not in scene:
        scene["scene_text"] = result.get("raw", beat.get("one_sentence", ""))
    
    if "anchors" not in scene:
        scene["anchors"] = []
    
    if "uncertainties" not in scene:
        scene["uncertainties"] = []
    
    # Check word count
    wc = word_count(scene["scene_text"])
    if wc < config.SCENE_WORD_COUNT_MIN:
        scene["uncertainties"].append(f"Scene is short ({wc} words, target: {config.SCENE_WORD_COUNT_MIN}-{config.SCENE_WORD_COUNT_MAX})")
    
    return scene


def run_scene_checks(
    scene_text: str,
    source_text: str,
    source_embeddings: List[List[float]],
    world_bible: Dict
) -> List[Dict]:
    """Run all quality checks on a generated scene."""
    
    checks = []
    
    # 1. N-gram overlap check
    ngram_result = check_ngram_overlap(scene_text, source_text)
    checks.append(ngram_result)
    
    # 2. Embedding similarity check (if embeddings available)
    if source_embeddings:
        scene_embedding = embed_text(scene_text)
        if scene_embedding:
            embed_result = check_embedding_similarity(scene_embedding, source_embeddings)
            checks.append(embed_result)
    
    # 3. Entity consistency check
    entity_result = check_entity_consistency(scene_text, world_bible)
    checks.append(entity_result)
    
    return checks
