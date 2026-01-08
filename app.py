#!/usr/bin/env python3
"""
StoryForge - Streamlit Dashboard
=================================

A modern UI for running the story transformation pipeline and browsing history.

Usage:
    streamlit run app.py
"""

# Suppress TensorFlow/Keras warnings before any imports
import os
import warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF info/warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Load environment variables
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

import streamlit as st
import json
import sys
from datetime import datetime
from typing import List, Dict, Optional

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src import config
from src.models_wrapper import set_dry_run_mode
from run import run_pipeline_generator

# Page config
st.set_page_config(
    page_title="StoryForge Dashboard",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .status-success {
        padding: 1rem;
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        margin: 1rem 0;
    }
    .status-warning {
        padding: 1rem;
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        margin: 1rem 0;
    }
    .status-error {
        padding: 1rem;
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Helper Functions
# =============================================================================

def get_history_runs() -> List[str]:
    """Get list of timestamped run directories."""
    outputs_dir = Path("outputs")
    if not outputs_dir.exists():
        return []
    
    runs = []
    for item in outputs_dir.iterdir():
        if item.is_dir() and item.name.startswith("run_"):
            runs.append(item.name)
    
    # Sort by timestamp (newest first)
    runs.sort(reverse=True)
    return runs


def format_run_timestamp(run_name: str) -> str:
    """Convert run_20260108_143022 to human-readable format."""
    try:
        timestamp = run_name.replace("run_", "")
        dt = datetime.strptime(timestamp, "%Y%m%d_%H%M%S")
        return dt.strftime("%B %d, %Y at %I:%M %p")
    except:
        return run_name


def load_run_artifacts(run_name: str) -> Dict[str, any]:
    """Load all artifacts from a run directory."""
    run_path = Path("outputs") / run_name
    
    artifacts = {
        "story": None,
        "world_bible": None,
        "outline": None,
        "validation_log": None,
        "final_report": None
    }
    
    # Load story
    story_path = run_path / "story.txt"
    if story_path.exists():
        with open(story_path, 'r', encoding='utf-8') as f:
            artifacts["story"] = f.read()
    
    # Load JSONs
    for key, filename in [
        ("world_bible", "world_bible.json"),
        ("outline", "outline.json"),
        ("validation_log", "validation_log.json"),
        ("final_report", "final_report.json")
    ]:
        file_path = run_path / filename
        if file_path.exists():
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    artifacts[key] = json.load(f)
            except json.JSONDecodeError:
                artifacts[key] = {"error": f"Failed to parse {filename}"}
    
    return artifacts


def check_rag_corpus() -> bool:
    """Check if RAG corpus has any files."""
    corpus_path = Path("data/corpus_examples")
    if not corpus_path.exists():
        return False
    
    # Check for .txt files
    txt_files = list(corpus_path.glob("*.txt"))
    return len(txt_files) > 0


# =============================================================================
# Sidebar
# =============================================================================

st.sidebar.markdown("# 🎭 StoryForge")
st.sidebar.markdown("### Control Center")

# Mode selector
mode = st.sidebar.radio(
    "Mode",
    ["🆕 New Run", "📚 View History"],
    index=0
)

st.sidebar.markdown("---")

# Configuration (only for New Run mode)
if mode == "🆕 New Run":
    st.sidebar.markdown("### ⚙️ Configuration")
    
    # API Keys - Multi-Provider Support
    with st.sidebar.expander("🔑 API Keys (Multi-Provider)", expanded=True):
        st.markdown("""
        **Fallback Order:** Groq → OpenAI → Gemini → HuggingFace
        
        Keys are auto-loaded from `.env` file. Override below if needed.
        """)
        
        # Get pre-loaded keys from environment
        env_groq = os.getenv("GROQ_API_KEY", "")
        env_openai = os.getenv("OPENAI_API_KEY", "")
        env_gemini = os.getenv("GOOGLE_API_KEY", "")
        env_hf = os.getenv("HF_TOKEN", "")
        
        groq_key = st.text_input(
            "Groq API Key (Priority 1)",
            value=env_groq,
            type="password",
            help="Fastest - llama-3.3-70b-versatile"
        )
        
        openai_key = st.text_input(
            "OpenAI API Key (Priority 2)",
            value=env_openai,
            type="password",
            help="Most reliable - gpt-4o-mini"
        )
        
        gemini_key = st.text_input(
            "Google Gemini API Key (Priority 3)",
            value=env_gemini,
            type="password",
            help="Good context - gemini-1.5-flash"
        )
        
        hf_key = st.text_input(
            "HuggingFace Token (Priority 4)",
            value=env_hf,
            type="password",
            help="Free tier - Mixtral-8x7B"
        )
        
        # Count available providers
        available_count = sum([bool(groq_key), bool(openai_key), bool(gemini_key), bool(hf_key)])
        if available_count > 0:
            st.success(f"✓ {available_count} provider(s) configured")
        else:
            st.warning("⚠ Enter at least one API key")
    
    # RAG Toggle with Educational Guide
    enable_rag = st.sidebar.toggle(
        "Enable RAG",
        value=False,
        help="Use Retrieval Augmented Generation"
    )
    
    # RAG Educational Guide
    with st.sidebar.expander("ℹ️ Using RAG: A Guide", expanded=enable_rag):
        st.markdown("""
        **When to enable RAG:**
        - ✅ You have specific source material (PDFs/Txts) in `data/corpus_examples/`
        - ✅ You want the story to reference or draw from these sources
        - ✅ You need the AI to stay grounded in specific content
        
        **When to disable RAG:**
        - ❌ Pure creative writing from scratch
        - ❌ No source material available
        - ❌ You want maximum creative freedom
        
        **Current Status:**
        """)
        
        if check_rag_corpus():
            st.success("✓ RAG corpus detected with source files")
        else:
            st.warning("⚠ No source files found in `data/corpus_examples/`")
    
    # Dry Run Mode
    dry_run = st.sidebar.checkbox(
        "🧪 Dry Run (Mock Mode)",
        value=False,
        help="Test without calling any API"
    )

else:  # History mode
    st.sidebar.markdown("### 📚 History Browser")
    history_runs = get_history_runs()
    
    if history_runs:
        selected_run = st.sidebar.selectbox(
            "Select Run",
            history_runs,
            format_func=format_run_timestamp
        )
    else:
        st.sidebar.warning("No history runs found")
        selected_run = None


# =============================================================================
# Main Content
# =============================================================================

if mode == "🆕 New Run":
    st.markdown('<h1 class="main-header">🎭 StoryForge: Story Transformation</h1>', 
                unsafe_allow_html=True)
    st.markdown("---")
    
    # Input Section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📝 Story Details")
        
        source_title = st.text_input(
            "Source Story Title",
            placeholder="e.g., Romeo and Juliet",
            help="The title of the classic story to transform"
        )
        
        premise = st.text_area(
            "Transformation Setting",
            height=150,
            placeholder="e.g., Transform into rival AI research labs competing for AGI breakthrough",
            help="Describe the new setting/universe for the transformation"
        )
    
    with col2:
        st.markdown("### 🎨 Style Options")
        
        genre = st.text_input(
            "Genre/Tone",
            placeholder="e.g., Sci-Fi Thriller",
            help="Optional: Specify genre or tone"
        )
        
        word_count = st.number_input(
            "Target Word Count",
            min_value=500,
            max_value=5000,
            value=1000,
            step=100,
            help="Approximate length of the output story"
        )
    
    # Validation and Generate Button
    st.markdown("---")
    
    # Pre-flight checks
    can_run = True
    error_messages = []
    
    if not source_title:
        error_messages.append("⚠️ Source story title is required")
        can_run = False
    
    if not premise:
        error_messages.append("⚠️ Transformation setting is required")
        can_run = False
    
    if not dry_run and not any([groq_key, openai_key, gemini_key, hf_key]):
        error_messages.append("⚠️ At least one API key is required (or enable Dry Run mode)")
        can_run = False
    
    if enable_rag and not check_rag_corpus():
        error_messages.append("⚠️ RAG is enabled but no source files found in `data/corpus_examples/`")
        can_run = False
    
    # Display errors
    if error_messages:
        for msg in error_messages:
            st.warning(msg)
    
    # Generate Button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        generate_button = st.button(
            "🚀 Generate Story",
            type="primary",
            disabled=not can_run,
            use_container_width=True
        )
    
    # Run Pipeline
    if generate_button:
        # Set all API keys
        config.set_api_keys(
            groq_key=groq_key if groq_key else None,
            openai_key=openai_key if openai_key else None,
            google_key=gemini_key if gemini_key else None,
            hf_key=hf_key if hf_key else None
        )
        
        # Reset failed providers for new run
        from src.models_wrapper import reset_failed_providers
        reset_failed_providers()
        
        # Set dry run mode
        set_dry_run_mode(dry_run)
        
        # Create timestamped output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("outputs") / f"run_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Progress tracking
        st.markdown("---")
        st.markdown("### 🔄 Pipeline Progress")
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        provider_status = st.empty()  # Show active provider
        log_container = st.container()
        
        # Run pipeline
        try:
            step_count = 0
            total_steps = 10  # 9 steps + potential re-validation
            final_state = None
            pipeline_completed = False
            
            for step_name, state in run_pipeline_generator(
                source_title=source_title,
                source_text_path=None,
                transform_setting=premise,
                out_dir=str(output_dir),
                enable_rag=enable_rag,
                target_word_count=word_count  # Pass word count to pipeline
            ):
                step_count += 1
                progress = min(step_count / total_steps, 1.0)  # Cap at 1.0
                progress_bar.progress(progress)
                status_text.markdown(f"**{step_name}**")
                
                # Show active provider
                active = getattr(config, 'ACTIVE_PROVIDER', None)
                if active:
                    provider_status.info(f"🤖 Using: **{active.upper()}** ({config.PROVIDERS.get(active, {}).get('model', 'unknown')})")
                
                with log_container:
                    st.text(f"✓ {step_name}")
                
                final_state = state
                
                # Check for provider errors
                if state.get("meta", {}).get("error_type") == "all_failed":
                    st.error("❌ All API providers failed. Please check your API keys.")
                    break
                
                # Check if pipeline needs to stop early
                if state.get("meta", {}).get("status") == "needs_clarification":
                    break
            
            # Check final status
            if final_state and final_state.get("meta", {}).get("status") == "needs_clarification":
                # Pipeline stopped - needs clarification
                progress_bar.progress(step_count / total_steps)
                status_text.markdown("**⚠️ Pipeline Paused - Clarification Needed**")
                
                st.warning("⚠️ The World Bible builder needs clarification. This typically happens in dry-run mode or when the source story isn't recognized.")
                
                st.info("""
                **What to do:**
                1. Make sure you're using a well-known story title (e.g., "Romeo and Juliet", "Hamlet", "Frankenstein")
                2. If using dry-run mode, this is expected behavior - the mock LLM can't generate real content
                3. Provide your Groq API key and disable dry-run mode for actual story generation
                """)
                
            elif final_state and final_state.get("meta", {}).get("status") == "completed":
                # Success!
                progress_bar.progress(1.0)
                status_text.markdown("**✅ Generation Complete!**")
                
                st.success("🎉 Story generated successfully!")
                pipeline_completed = True
            else:
                # Unknown state
                progress_bar.progress(step_count / total_steps)
                status_text.markdown("**⚠️ Pipeline finished with unknown status**")
                st.warning(f"Pipeline finished but status is: {final_state.get('meta', {}).get('status', 'unknown') if final_state else 'no state'}")
            
            # Show results only if we have artifacts
            st.markdown("---")
            st.markdown("### 📊 Results")
            
            # Load and display artifacts
            artifacts = load_run_artifacts(f"run_{timestamp}")
            
            # Display tabs
            tab1, tab2, tab3, tab4 = st.tabs(["📖 Story", "🌍 World Bible", "📝 Outline", "📊 Logs & Data"])
            
            with tab1:
                if artifacts["story"]:
                    st.markdown("### The Generated Story")
                    st.markdown(artifacts["story"])
                else:
                    st.warning("Story file not found")
            
            with tab2:
                if artifacts["world_bible"]:
                    st.markdown("### World Bible")
                    st.json(artifacts["world_bible"])
                else:
                    st.warning("World Bible not found")
            
            with tab3:
                if artifacts["outline"]:
                    st.markdown("### Story Outline")
                    
                    # Display beats nicely - outline is a list of beats
                    beats = artifacts["outline"] if isinstance(artifacts["outline"], list) else artifacts["outline"].get("beats", [])
                    for i, beat in enumerate(beats, 1):
                        with st.expander(f"Beat {i}: {beat.get('one_sentence', beat.get('title', 'Untitled'))[:50]}...", expanded=True):
                            st.markdown(f"**Summary:** {beat.get('one_sentence', 'N/A')}")
                            st.markdown(f"**Location:** {beat.get('location', 'N/A')}")
                            st.markdown(f"**Characters:** {', '.join(beat.get('characters', []))}")
                            st.markdown(f"**Conflict:** {beat.get('conflict', 'N/A')}")
                else:
                    st.warning("Outline not found")
            
            with tab4:
                col_data1, col_data2 = st.columns(2)
                
                with col_data1:
                    st.markdown("### Validation Log")
                    if artifacts["validation_log"]:
                        st.json(artifacts["validation_log"])
                    else:
                        st.info("No validation log")
                
                with col_data2:
                    st.markdown("### RAG Data")
                    if enable_rag and final_state:
                        retrieved = final_state.get("retrieved_snippets", [])
                        if retrieved:
                            st.markdown(f"**Retrieved {len(retrieved)} snippets:**")
                            for idx, snippet in enumerate(retrieved[:5], 1):
                                st.text_area(f"Snippet {idx}", snippet, height=100)
                        else:
                            st.info("No snippets retrieved")
                    else:
                        st.info("RAG was not enabled")
        
        except Exception as e:
            error_str = str(e)
            
            # Check for rate limit errors
            if "rate_limit" in error_str.lower() or "429" in error_str:
                st.error("🚫 **Rate Limit Reached!**")
                st.warning("""
                **Your Groq API has hit its daily token limit.**
                
                **Options:**
                1. ⏰ Wait 10-15 minutes and try again
                2. 🔄 Try tomorrow when your quota resets
                3. 💳 Upgrade to Groq Dev Tier for more tokens: [console.groq.com](https://console.groq.com/settings/billing)
                4. 🧪 Use **Dry Run mode** to test without API calls
                """)
            else:
                st.error(f"❌ Pipeline Error: {error_str}")
                st.exception(e)

else:  # History mode
    st.markdown('<h1 class="main-header">📚 Story History Browser</h1>', 
                unsafe_allow_html=True)
    st.markdown("---")
    
    if not selected_run:
        st.info("👈 No history runs found. Generate your first story to see it here!")
    else:
        # Display run metadata
        st.markdown(f"### 🗓️ Run: {format_run_timestamp(selected_run)}")
        st.caption(f"Directory: `outputs/{selected_run}`")
        
        # Load artifacts
        artifacts = load_run_artifacts(selected_run)
        
        # Display tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📖 Story", "🌍 World Bible", "📝 Outline", "📊 Logs & Data"])
        
        with tab1:
            if artifacts["story"]:
                st.markdown("### The Generated Story")
                
                # Word count
                word_count = len(artifacts["story"].split())
                st.info(f"📏 Word Count: {word_count}")
                
                st.markdown("---")
                st.markdown(artifacts["story"])
                
                # Download button
                st.download_button(
                    "⬇️ Download Story",
                    artifacts["story"],
                    file_name=f"{selected_run}_story.txt",
                    mime="text/plain"
                )
            else:
                st.warning("Story file not found")
        
        with tab2:
            if artifacts["world_bible"]:
                st.markdown("### World Bible")
                
                wb = artifacts["world_bible"]
                
                # Display key sections
                if "title" in wb:
                    st.subheader(wb["title"])
                
                if "character_mappings" in wb:
                    st.markdown("#### 👥 Characters")
                    for char in wb["character_mappings"]:
                        with st.expander(f"{char.get('new_name', 'Unknown')} (from {char.get('original_name', 'Unknown')})"):
                            st.markdown(f"**Role:** {char.get('role', 'N/A')}")
                            st.markdown(f"**Description:** {char.get('description', 'N/A')}")
                
                if "locations" in wb:
                    st.markdown("#### 🗺️ Locations")
                    for loc in wb["locations"]:
                        st.markdown(f"- **{loc.get('name', 'Unknown')}:** {loc.get('description', 'N/A')}")
                
                # Raw JSON
                with st.expander("📋 View Raw JSON"):
                    st.json(wb)
            else:
                st.warning("World Bible not found")
        
        with tab3:
            if artifacts["outline"]:
                st.markdown("### Story Outline")
                
                # Outline is a list of beats directly
                beats = artifacts["outline"] if isinstance(artifacts["outline"], list) else artifacts["outline"].get("beats", [])
                
                # Visual timeline
                st.markdown("#### 📊 Beat Structure")
                for i, beat in enumerate(beats, 1):
                    progress = i / max(len(beats), 1)
                    st.progress(progress)
                    
                    with st.expander(f"Beat {i}/{len(beats)}: {beat.get('one_sentence', beat.get('title', 'Untitled'))[:40]}...", expanded=False):
                        st.markdown(f"**Summary:** {beat.get('one_sentence', 'N/A')}")
                        st.markdown(f"**Location:** {beat.get('location', 'N/A')}")
                        st.markdown(f"**Characters:** {', '.join(beat.get('characters', []))}")
                        st.markdown(f"**Conflict:** {beat.get('conflict', 'N/A')}")
                        st.markdown(f"**Function:** {beat.get('function', 'N/A')}")
                
                # Raw JSON
                with st.expander("📋 View Raw JSON"):
                    st.json(artifacts["outline"])
            else:
                st.warning("Outline not found")
        
        with tab4:
            st.markdown("### 📊 Validation & Data Logs")
            
            col_log1, col_log2 = st.columns(2)
            
            with col_log1:
                st.markdown("#### ✅ Validation Results")
                if artifacts["validation_log"]:
                    # Parse validation log
                    val_log = artifacts["validation_log"]
                    
                    if isinstance(val_log, list):
                        # Show recent validation checks
                        checks = [log for log in val_log if log.get("event") == "check_failed"]
                        
                        if checks:
                            st.warning(f"⚠️ {len(checks)} validation issues detected")
                            for check in checks[-5:]:  # Show last 5
                                st.json(check)
                        else:
                            st.success("✅ All validation checks passed!")
                    
                    with st.expander("📋 Full Validation Log"):
                        st.json(val_log)
                else:
                    st.info("No validation log available")
            
            with col_log2:
                st.markdown("#### 📈 Final Report")
                if artifacts["final_report"]:
                    report = artifacts["final_report"]
                    
                    st.metric("Status", report.get("status", "Unknown"))
                    
                    if "word_count" in report:
                        st.metric("Word Count", report["word_count"])
                    
                    with st.expander("📋 Full Report"):
                        st.json(report)
                else:
                    st.info("No final report available")


# =============================================================================
# Footer
# =============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>🎭 <strong>StoryForge</strong> - Transform Classic Stories into New Universes</p>
    <p style='font-size: 0.8rem;'>Built with Streamlit • Powered by LLMs</p>
</div>
""", unsafe_allow_html=True)
