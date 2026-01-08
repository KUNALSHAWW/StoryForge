"""
Validator Node
==============
Validates the assembled story with rule-based checks and LLM judgment.
"""

import json
from typing import Dict, Any, List

from src import config
from src.state_manager import save_state
from src.models_wrapper import call_model_json, is_dry_run, embed_text, embed_texts
from src.prompts import VALIDATOR_PROMPT
from src.utils import (
    log, save_json, split_into_paragraphs,
    check_ngram_overlap, check_embedding_similarity, check_entity_consistency
)


def run_validator(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate the assembled story.
    
    Runs:
    1. Rule-based checks (n-gram, embeddings, entities)
    2. LLM judge for quality scores
    
    Args:
        state: Current pipeline state with assembled_text
    
    Returns:
        Updated state with validation results
    """
    log({"event": "validator_start"})
    
    assembled = state.get("assembled_text", "")
    
    if not assembled.strip():
        log({"event": "validator_error", "reason": "No assembled text"})
        state["validation"] = {
            "scores": {},
            "issues": [{"issue_type": "empty", "description": "No story text to validate"}],
            "decision": "revision_needed"
        }
        save_state(state, "validator")
        return state
    
    # Run rule-based checks
    rule_checks = run_rule_checks(
        assembled_text=assembled,
        source_text=state["input"]["source_text"],
        world_bible=state["world_bible"]
    )
    
    # Run LLM judge
    if is_dry_run():
        llm_judgment = get_mock_judgment()
    else:
        llm_judgment = run_llm_judge(
            assembled_text=assembled,
            source_title=state["input"]["source_title"],
            transform_setting=state["input"]["transform_setting"],
            world_bible=state["world_bible"]
        )
    
    # Combine results
    validation = {
        "rule_checks": rule_checks,
        "scores": llm_judgment.get("scores", {}),
        "issues": llm_judgment.get("issues", []),
        "decision": determine_decision(rule_checks, llm_judgment),
        "summary": llm_judgment.get("summary", "Validation complete")
    }
    
    # Add any rule check failures as issues
    for check in rule_checks:
        if not check.get("passed", True):
            validation["issues"].append({
                "issue_type": check["check"],
                "description": f"Failed {check['check']} check",
                "details": check
            })
    
    state["validation"] = validation
    
    # Save validation log
    save_json(str(config.VALIDATION_LOG_PATH), {
        "validation": validation,
        "timestamp": state["meta"]["last_updated"]
    })
    
    save_state(state, "validator")
    
    log({
        "event": "validator_complete",
        "decision": validation["decision"],
        "num_issues": len(validation["issues"]),
        "scores": validation["scores"]
    })
    
    return state


def run_rule_checks(assembled_text: str, source_text: str, world_bible: Dict) -> List[Dict]:
    """Run rule-based validation checks."""
    
    checks = []
    
    # N-gram overlap on full text
    ngram_result = check_ngram_overlap(assembled_text, source_text)
    checks.append(ngram_result)
    
    # Entity consistency
    entity_result = check_entity_consistency(assembled_text, world_bible)
    checks.append(entity_result)
    
    # Per-paragraph embedding check (sample for performance)
    paragraphs = split_into_paragraphs(assembled_text)
    source_paragraphs = split_into_paragraphs(source_text)[:20]
    
    if paragraphs and source_paragraphs and not is_dry_run():
        # Check a sample of paragraphs
        sample_paras = paragraphs[:5] + paragraphs[-3:] if len(paragraphs) > 8 else paragraphs
        
        for i, para in enumerate(sample_paras):
            if len(para.split()) > 20:  # Only check substantial paragraphs
                para_embedding = embed_text(para)
                if para_embedding:
                    source_embeddings = embed_texts(source_paragraphs)
                    if source_embeddings:
                        embed_result = check_embedding_similarity(para_embedding, source_embeddings)
                        embed_result["paragraph_index"] = i
                        checks.append(embed_result)
    
    return checks


def run_llm_judge(
    assembled_text: str,
    source_title: str,
    transform_setting: str,
    world_bible: Dict
) -> Dict:
    """Run LLM judge for quality scoring."""
    
    prompt = VALIDATOR_PROMPT.format(
        source_title=source_title,
        transform_setting=transform_setting,
        world_bible_json=json.dumps(world_bible, indent=2),
        assembled_text=assembled_text[:4000]  # Limit length for context window
    )
    
    result = call_model_json(
        prompt=prompt,
        temperature=config.TEMPERATURES["validator"],
        max_tokens=config.MAX_TOKENS["validator"]
    )
    
    judgment = result.get("data", {})
    
    # Ensure required structure
    if "scores" not in judgment:
        judgment["scores"] = {
            "thematic_fidelity": 3,
            "coherence": 3,
            "copy_risk": 4,
            "cultural_sensitivity": 4,
            "overall_readiness": 3
        }
    
    if "issues" not in judgment:
        judgment["issues"] = []
    
    if "decision" not in judgment:
        # Infer decision from scores
        avg_score = sum(judgment["scores"].values()) / len(judgment["scores"])
        judgment["decision"] = "accept" if avg_score >= 3.5 else "revision_needed"
    
    return judgment


def get_mock_judgment() -> Dict:
    """Return mock judgment for dry run mode."""
    return {
        "scores": {
            "thematic_fidelity": 4,
            "coherence": 4,
            "copy_risk": 5,
            "cultural_sensitivity": 5,
            "overall_readiness": 4
        },
        "issues": [],
        "decision": "accept",
        "summary": "Dry run validation passed. Story appears ready for review."
    }


def determine_decision(rule_checks: List[Dict], llm_judgment: Dict) -> str:
    """Determine final decision based on checks and judgment."""
    
    # If any critical rule check failed, need revision
    critical_failures = [
        c for c in rule_checks 
        if not c.get("passed", True) and c.get("check") in ["ngram_overlap", "embedding_similarity"]
    ]
    
    if critical_failures:
        return "revision_needed"
    
    # Calculate average score for decision
    scores = llm_judgment.get("scores", {})
    if scores:
        avg_score = sum(scores.values()) / len(scores)
        coherence = scores.get("coherence", 0)
        
        # RELAXED THRESHOLD: Accept 3.8+ average with coherence >= 3.5
        # A good story (4/5 scores) should pass validation
        if avg_score >= 3.8 and coherence >= 3.5:
            return "approved"
        elif avg_score >= 3.0:
            return "revision_needed"
        else:
            return "failed"
    
    # Fallback to LLM judgment if no scores
    return llm_judgment.get("decision", "revision_needed")
