"""
StoryForge State Manager
========================
Handles saving and loading pipeline state between nodes.
State is persisted after each node for crash recovery and debugging.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

from src import config
from src.utils import log


def create_initial_state() -> Dict[str, Any]:
    """
    Create a fresh state dictionary with all expected keys.
    This is the starting point for every pipeline run.
    """
    return {
        "meta": {
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "current_node": "initialized",
            "status": "running"
        },
        "input": {
            "source_title": "",
            "source_text": "",
            "transform_setting": ""
        },
        "retrieved_snippets": [],
        "world_bible": {},
        "outline": [],
        "scenes": [],
        "assembled_text": "",
        "validation": {
            "scores": {},
            "issues": [],
            "decision": ""
        },
        "repair_history": [],
        "final_text": ""
    }


def save_state(state: Dict[str, Any], node_name: str) -> None:
    """
    Save state after a node completes.
    Creates a timestamped backup for debugging.
    
    Args:
        state: Current pipeline state
        node_name: Name of the node that just completed
    """
    # Update metadata
    state["meta"]["last_updated"] = datetime.now().isoformat()
    state["meta"]["current_node"] = node_name
    
    # Ensure state directory exists
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save to node-specific file (for recovery)
    node_state_path = config.STATE_DIR / f"state_{node_name}.json"
    with open(node_state_path, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    
    # Also save to "current" state file
    current_state_path = config.STATE_DIR / "state_current.json"
    with open(current_state_path, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    
    log({
        "event": "state_saved",
        "node": node_name,
        "path": str(node_state_path)
    })


def load_state(node_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Load state from disk.
    
    Args:
        node_name: If provided, load state from after this specific node.
                  If None, load the most recent state.
    
    Returns:
        The loaded state dict, or a fresh state if no saved state exists.
    """
    if node_name:
        state_path = config.STATE_DIR / f"state_{node_name}.json"
    else:
        state_path = config.STATE_DIR / "state_current.json"
    
    if not state_path.exists():
        log({"event": "state_not_found", "path": str(state_path)})
        return create_initial_state()
    
    try:
        with open(state_path, 'r', encoding='utf-8') as f:
            state = json.load(f)
        log({"event": "state_loaded", "path": str(state_path)})
        return state
    except json.JSONDecodeError as e:
        log({"event": "state_load_error", "path": str(state_path), "error": str(e)})
        return create_initial_state()


def validate_state(state: Dict[str, Any]) -> bool:
    """
    Validate that state has all required keys.
    Used as a sanity check before proceeding.
    """
    required_keys = ["meta", "input", "world_bible", "outline", "scenes"]
    
    for key in required_keys:
        if key not in state:
            log({"event": "state_validation_failed", "missing_key": key})
            return False
    
    return True


def mark_state_complete(state: Dict[str, Any]) -> Dict[str, Any]:
    """Mark the pipeline as successfully completed."""
    state["meta"]["status"] = "completed"
    state["meta"]["completed_at"] = datetime.now().isoformat()
    return state


def mark_state_failed(state: Dict[str, Any], error: str) -> Dict[str, Any]:
    """Mark the pipeline as failed with error details."""
    state["meta"]["status"] = "failed"
    state["meta"]["error"] = error
    state["meta"]["failed_at"] = datetime.now().isoformat()
    return state
