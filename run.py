#!/usr/bin/env python3
"""
StoryForge - Story Transformation Pipeline
==========================================

CLI entry point that orchestrates the pipeline nodes in sequence.

Usage:
    python run.py --source_title "Romeo and Juliet" --transform "rival AI research labs" --out_dir outputs/
    python run.py --dry-run --source_title "Sample" --transform "test"

Author: StoryForge Assistant
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
from typing import Iterator, Tuple, Dict, Any

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src import config
from src.models_wrapper import set_dry_run_mode, reset_failed_providers
from src.state_manager import save_state
from src.utils import log, flush_logs

# Import all nodes
from src.nodes.input_node import run_input_node
from src.nodes.retriever_node import run_retriever_node
from src.nodes.world_bible_builder import run_world_bible_builder
from src.nodes.outline_planner import run_outline_planner
from src.nodes.scene_generator import run_scene_generator
from src.nodes.assembler import run_assembler
from src.nodes.validator import run_validator
from src.nodes.repair_node import run_repair_node
from src.nodes.exporter import run_exporter, print_final_summary


def main():
    """Main entry point for the StoryForge pipeline."""
    
    parser = argparse.ArgumentParser(
        description="StoryForge: Transform classic stories into new universes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --source_title "Romeo and Juliet" --transform "rival AI research labs"
  python run.py --source_title "Frankenstein" --source_text_path data/sources/frankenstein.txt --transform "biotech startup"
  python run.py --dry-run --source_title "Test" --transform "test setting"
        """
    )
    
    parser.add_argument(
        "--source_title",
        required=True,
        help="Title of the source work (e.g., 'Romeo and Juliet')"
    )
    
    parser.add_argument(
        "--source_text_path",
        help="Path to source text file (optional - uses built-in summaries for known works)"
    )
    
    parser.add_argument(
        "--transform",
        required=True,
        help="Desired transformation setting (e.g., 'rival AI research labs')"
    )
    
    parser.add_argument(
        "--out_dir",
        default="outputs",
        help="Output directory (default: outputs/)"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run in dry-run mode (mock LLM responses for testing)"
    )
    
    parser.add_argument(
        "--enable-rag",
        action="store_true",
        help="Enable RAG retrieval from corpus (default: disabled)"
    )
    
    parser.add_argument(
        "--groq-api-key",
        help="Groq API key (can also set GROQ_API_KEY env var)"
    )
    
    parser.add_argument(
        "--hf-token",
        help="HuggingFace token for embeddings (can also set HF_TOKEN env var)"
    )
    
    args = parser.parse_args()
    
    # Create timestamped output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamped_dir = Path(args.out_dir) / f"run_{timestamp}"
    timestamped_dir.mkdir(parents=True, exist_ok=True)
    
    # Check for API keys (unless dry run)
    # With multi-key setup, we just need at least one working key
    if not args.dry_run:
        import os
        has_groq = any(os.getenv(f"GROQ_API_KEY_{i}") for i in range(1, 7))
        has_hf = any(os.getenv(f"HF_TOKEN_{i}") for i in range(1, 7))
        if not has_groq and not has_hf:
            print("ERROR: No API keys found. Set GROQ_API_KEY_1 or HF_TOKEN_1 in .env file.")
            print("       Or use --dry-run for testing without API.")
            sys.exit(1)
        print(f"🔑 API Keys: {6 if has_groq else 0} Groq + {6 if has_hf else 0} HuggingFace loaded")
    
    # Set dry run mode
    set_dry_run_mode(args.dry_run)
    
    # Ensure directories exist
    config.ensure_directories()
    
    print("=" * 60)
    print("🎭 StoryForge - Story Transformation Pipeline")
    print("=" * 60)
    print(f"📚 Source: {args.source_title}")
    print(f"🌍 Transform: {args.transform}")
    print(f"📁 Output: {timestamped_dir}")
    if args.dry_run:
        print("🧪 Mode: DRY RUN (mock responses)")
    print("=" * 60)
    print()
    
    try:
        # Run pipeline with generator
        state = None
        for step_name, step_state in run_pipeline_generator(
            source_title=args.source_title,
            source_text_path=args.source_text_path,
            transform_setting=args.transform,
            out_dir=str(timestamped_dir),
            enable_rag=args.enable_rag
        ):
            print(f"✓ {step_name}")
            state = step_state
        
        # Print summary
        if state:
            summary = print_final_summary(state)
            print(summary)
        
        # Flush logs
        flush_logs()
        
        # Exit based on result
        if state and state["meta"]["status"] == "completed":
            if state.get("human_review_needed"):
                print("\n⚠️  Pipeline completed but some issues need human review.")
                sys.exit(2)
            else:
                print("\n✅ Pipeline completed successfully!")
                sys.exit(0)
        else:
            print(f"\n❌ Pipeline failed: {state['meta'].get('error', 'Unknown error')}")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user")
        flush_logs()
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ Pipeline error: {e}")
        log({"event": "pipeline_error", "error": str(e)})
        flush_logs()
        raise


def run_pipeline_generator(
    source_title: str,
    source_text_path: str = None,
    transform_setting: str = "",
    out_dir: str = "outputs",
    enable_rag: bool = False,
    target_word_count: int = 1000
) -> Iterator[Tuple[str, Dict[Any, Any]]]:
    """
    Run the complete StoryForge pipeline with yielded status updates.
    Yields (step_name, state) tuples for progress tracking.
    
    Pipeline steps:
    1. InputNode - Parse inputs
    2. RetrieverNode - Optional RAG
    3. WorldBibleBuilder - Create world document
    4. OutlinePlanner - Create 5-beat outline
    5. SceneGenerator - Generate scenes
    6. Assembler - Stitch scenes together
    7. Validator - Check quality
    8. RepairNode - Fix issues
    9. Exporter - Output files
    """
    
    # Set the output directory for this run
    config.set_output_dir(out_dir)
    
    # Set target word count
    config.set_target_word_count(target_word_count)
    
    # Reset failed providers at start of new run
    reset_failed_providers()
    
    # Step 1: Input
    state = run_input_node(
        source_title=source_title,
        source_text_path=source_text_path,
        transform_setting=transform_setting,
        out_dir=out_dir
    )
    yield ("📥 Step 1/9: Processing input", state)
    
    # Step 2: Retriever (optional)
    state = run_retriever_node(state, enable_rag=enable_rag)
    yield ("🔍 Step 2/9: Checking RAG corpus", state)
    
    # Step 3: World Bible
    state = run_world_bible_builder(state)
    yield ("📖 Step 3/9: Building World Bible", state)
    
    if state["meta"].get("status") == "needs_clarification":
        yield ("❓ World Bible needs clarification", state)
        return
    
    # Step 4: Outline
    state = run_outline_planner(state)
    yield ("📝 Step 4/9: Creating outline", state)
    
    # Step 5: Scenes
    state = run_scene_generator(state)
    yield ("🎬 Step 5/9: Generating scenes", state)
    
    # Step 6: Assembly
    state = run_assembler(state)
    yield ("📚 Step 6/9: Assembling story", state)
    
    # Step 7: Validation
    state = run_validator(state)
    yield ("✅ Step 7/9: Validating", state)
    
    # Step 8: Repair (if needed) - with retry logic
    max_repair_attempts = 3
    repair_attempt = 0
    
    while state["validation"].get("decision") == "revision_needed" and repair_attempt < max_repair_attempts:
        repair_attempt += 1
        state = run_repair_node(state)
        yield (f"🔧 Step 8/9: Repair attempt {repair_attempt}/{max_repair_attempts}", state)
        
        # Re-validate after repairs
        state = run_validator(state)
        yield (f"✅ Re-validating after repair {repair_attempt}", state)
        
        # Check if we should stop
        if state["validation"].get("decision") == "accept":
            break
    
    if repair_attempt == 0:
        yield ("✓  Step 8/9: No repairs needed", state)
    
    # CRITICAL: Block export if validation still failing after all repair attempts
    if state["validation"].get("decision") == "revision_needed":
        state["meta"]["status"] = "validation_failed"
        state["meta"]["error"] = f"Story failed validation after {max_repair_attempts} repair attempts. Scores: {state['validation'].get('scores', {})}. Issues: {[i.get('description', str(i)) for i in state['validation'].get('issues', [])]}"
        state["human_review_needed"] = True
        yield ("❌ Validation failed - blocking export (human review required)", state)
        # Still export but mark as draft
        state["export_as_draft"] = True
        state = run_exporter(state)
        yield ("📤 Step 9/9: Exporting as DRAFT (needs review)", state)
        return
    
    # Step 9: Export (only if validation passed)
    state = run_exporter(state)
    yield ("📤 Step 9/9: Exporting final story", state)


def run_pipeline(
    source_title: str,
    source_text_path: str = None,
    transform_setting: str = "",
    out_dir: str = "outputs",
    enable_rag: bool = False
) -> dict:
    """
    Run the complete StoryForge pipeline (blocking version).
    Returns the final state.
    """
    state = None
    for step_name, step_state in run_pipeline_generator(
        source_title=source_title,
        source_text_path=source_text_path,
        transform_setting=transform_setting,
        out_dir=out_dir,
        enable_rag=enable_rag
    ):
        state = step_state
    return state


if __name__ == "__main__":
    main()
