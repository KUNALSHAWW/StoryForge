"""
Repair Node
===========
Fixes specific issues identified by the validator.
Allows up to 2 auto-retry attempts before escalating to human.
"""

import json
from typing import Dict, Any, List

from src import config
from src.state_manager import save_state
from src.models_wrapper import call_model_json, is_dry_run
from src.prompts import REPAIR_PROMPT
from src.utils import log, check_ngram_overlap, check_entity_consistency


def run_repair_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Attempt to repair issues identified by the validator.
    
    For each issue:
    1. Generate a targeted fix using LLM
    2. Verify the fix with local checks
    3. If still failing after max attempts, mark for human review
    
    Args:
        state: Current pipeline state with validation issues
    
    Returns:
        Updated state with repaired text or human review requests
    """
    log({"event": "repair_node_start"})
    
    # Initialize repair_metrics if not exists (for accurate stats tracking)
    if "repair_metrics" not in state:
        state["repair_metrics"] = {
            "total_attempts": 0,
            "successful_repairs": 0,
            "failed_repairs": 0,
            "history": []
        }
    
    # Increment total attempts counter
    state["repair_metrics"]["total_attempts"] += 1
    
    issues = state.get("validation", {}).get("issues", [])
    
    if not issues:
        log({"event": "repair_node_skip", "reason": "No issues to repair"})
        return state
    
    assembled = state.get("assembled_text", "")
    repaired_text = assembled
    repair_history = []
    human_review_needed = []
    
    for issue in issues:
        issue_type = issue.get("issue_type", "unknown")
        
        log({"event": "repairing_issue", "type": issue_type})
        
        # Attempt repair
        repair_result = attempt_repair(
            text=repaired_text,
            issue=issue,
            world_bible=state["world_bible"],
            source_text=state["input"]["source_text"]
        )
        
        if repair_result["success"]:
            repaired_text = repair_result["fixed_text"]
            repair_history.append({
                "issue": issue,
                "fix_applied": repair_result["explanation"],
                "attempts": repair_result["attempts"]
            })
        else:
            # Mark for human review
            human_review_needed.append({
                "issue": issue,
                "attempts": repair_result["attempts"],
                "last_error": repair_result.get("error", "Unable to auto-fix")
            })
    
    # Update state
    state["assembled_text"] = repaired_text
    state["repair_history"] = repair_history
    state["human_review_needed"] = human_review_needed
    
    # Update repair metrics for accurate stats reporting
    state["repair_metrics"]["successful_repairs"] += len(repair_history)
    state["repair_metrics"]["failed_repairs"] += len(human_review_needed)
    state["repair_metrics"]["history"].append({
        "attempt": state["repair_metrics"]["total_attempts"],
        "issues_fixed": len(repair_history),
        "issues_failed": len(human_review_needed)
    })
    
    save_state(state, "repair")
    
    log({
        "event": "repair_node_complete",
        "issues_fixed": len(repair_history),
        "human_review_needed": len(human_review_needed),
        "total_repair_attempts": state["repair_metrics"]["total_attempts"]
    })
    
    return state


def attempt_repair(
    text: str,
    issue: Dict,
    world_bible: Dict,
    source_text: str,
    max_attempts: int = None
) -> Dict[str, Any]:
    """
    Attempt to fix a specific issue.
    
    Returns:
        {success: bool, fixed_text: str, explanation: str, attempts: int}
    """
    max_attempts = max_attempts or config.MAX_REPAIR_ATTEMPTS
    
    # Handle dry run
    if is_dry_run():
        return {
            "success": True,
            "fixed_text": text,
            "explanation": "[Dry run] Issue would be fixed here",
            "attempts": 1
        }
    
    issue_description = issue.get("description", str(issue))
    fix_prompt = issue.get("fix_prompt", f"Fix this issue: {issue_description}")
    
    for attempt in range(1, max_attempts + 1):
        log({"event": "repair_attempt", "attempt": attempt, "issue": issue_description[:100]})
        
        # Generate fix
        prompt = REPAIR_PROMPT.format(
            world_bible_json=json.dumps(world_bible, indent=2),
            original_text=text[:3000],
            issue_description=issue_description,
            fix_prompt=fix_prompt
        )
        
        result = call_model_json(
            prompt=prompt,
            temperature=config.TEMPERATURES["repair"],
            max_tokens=config.MAX_TOKENS["repair"]
        )
        
        data = result.get("data", {})
        fixed_text = data.get("fixed_text", "")
        explanation = data.get("change_explanation", "Unknown changes")
        
        if not fixed_text:
            continue
        
        # Verify the fix with local checks
        if verify_fix(fixed_text, source_text, world_bible, issue):
            return {
                "success": True,
                "fixed_text": fixed_text,
                "explanation": explanation,
                "attempts": attempt
            }
    
    return {
        "success": False,
        "fixed_text": text,
        "explanation": "",
        "attempts": max_attempts,
        "error": f"Failed to fix after {max_attempts} attempts"
    }


def verify_fix(fixed_text: str, source_text: str, world_bible: Dict, original_issue: Dict) -> bool:
    """
    Verify that the fix resolved the original issue.
    Runs the relevant check based on issue type.
    """
    issue_type = original_issue.get("issue_type", "")
    
    if "ngram" in issue_type:
        result = check_ngram_overlap(fixed_text, source_text)
        return result.get("passed", False)
    
    if "entity" in issue_type:
        result = check_entity_consistency(fixed_text, world_bible)
        return result.get("passed", False)
    
    # For other issue types, assume fix is valid if text was generated
    return bool(fixed_text.strip())


def ask_human(issues: List[Dict]) -> Dict[str, Any]:
    """
    Prepare a human review request.
    In a real implementation, this would pause for human input.
    
    Returns:
        {decision: str, notes: str}
    """
    log({
        "event": "human_review_needed",
        "num_issues": len(issues),
        "issues": [i.get("issue", {}).get("issue_type", "unknown") for i in issues]
    })
    
    # In this implementation, we just return a placeholder
    # A full implementation would use the ASK_HUMAN tool
    return {
        "decision": "pending_human_review",
        "notes": "Issues require manual review",
        "issues": issues
    }
