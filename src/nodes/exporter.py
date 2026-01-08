"""
Exporter Node
=============
Exports final story and logs to output formats (txt, pdf).
"""

from pathlib import Path
from typing import Dict, Any

from src import config
from src.state_manager import save_state, mark_state_complete
from src.utils import log, write_file, save_json, flush_logs


def run_exporter(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Export the final story and artifacts.
    
    Creates:
    - story.txt - Final story text (or story_DRAFT.txt if validation failed)
    - story.pdf - PDF version
    - final_report.json - Summary report
    
    Args:
        state: Current pipeline state with final_text or assembled_text
    
    Returns:
        Updated state marked as complete
    """
    is_draft = state.get("export_as_draft", False)
    log({"event": "exporter_start", "is_draft": is_draft})
    
    # Ensure output directory exists
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Get final text (prefer final_text if repairs were made)
    final_text = state.get("final_text") or state.get("assembled_text", "")
    
    # Add DRAFT warning if validation failed
    if is_draft:
        draft_warning = """
================================================================================
⚠️  DRAFT - VALIDATION FAILED ⚠️
================================================================================
This story did NOT pass quality validation. Issues detected:
{issues}

Validation Scores:
{scores}

This output requires human review and editing before use.
================================================================================

""".format(
            issues="\n".join([f"  - {i.get('description', str(i))}" for i in state.get("validation", {}).get("issues", [])]),
            scores="\n".join([f"  - {k}: {v}/5" for k, v in state.get("validation", {}).get("scores", {}).items()])
        )
        final_text = draft_warning + final_text
    
    if not final_text.strip():
        log({"event": "exporter_warning", "message": "No story text to export"})
    
    # 1. Save story.txt
    story_txt_path = config.STORY_TXT_PATH
    write_file(str(story_txt_path), final_text)
    
    # 2. Create PDF
    story_pdf_path = config.STORY_PDF_PATH
    create_pdf(final_text, state["world_bible"], str(story_pdf_path))
    
    # 3. Create final report
    report = create_final_report(state)
    save_json(str(config.OUTPUTS_DIR / "final_report.json"), report)
    
    # 4. Flush all logs
    flush_logs()
    
    # Mark state as complete
    state["final_text"] = final_text
    state["export_paths"] = {
        "story_txt": str(story_txt_path),
        "story_pdf": str(story_pdf_path),
        "world_bible": str(config.WORLD_BIBLE_PATH),
        "outline": str(config.OUTLINE_PATH),
        "validation_log": str(config.VALIDATION_LOG_PATH)
    }
    
    state = mark_state_complete(state)
    save_state(state, "exporter")
    
    log({
        "event": "exporter_complete",
        "paths": state["export_paths"]
    })
    
    return state


def create_pdf(text: str, world_bible: Dict, output_path: str) -> bool:
    """
    Create a PDF from the story text.
    Uses fpdf2 for simple PDF generation.
    """
    try:
        from fpdf import FPDF
        
        pdf = FPDF()
        pdf.add_page()
        
        # Try to use a Unicode-capable font, fall back to default if not available
        try:
            pdf.add_font('DejaVu', '', 'DejaVuSans.ttf', uni=True)
            pdf.set_font('DejaVu', size=12)
        except:
            pdf.set_font('Helvetica', size=12)
        
        # Title
        title = world_bible.get("title", "Untitled Story")
        pdf.set_font_size(18)
        pdf.cell(0, 10, title, ln=True, align='C')
        pdf.ln(10)
        
        # Setting subtitle
        setting = world_bible.get("setting", "")
        if setting:
            pdf.set_font_size(10)
            # Truncate setting for subtitle
            subtitle = setting[:100] + "..." if len(setting) > 100 else setting
            pdf.cell(0, 8, subtitle, ln=True, align='C')
            pdf.ln(10)
        
        # Story text
        pdf.set_font_size(11)
        
        # Handle text encoding - replace problematic characters
        safe_text = text.encode('latin-1', errors='replace').decode('latin-1')
        
        # Split into paragraphs and add to PDF
        paragraphs = safe_text.split('\n')
        for para in paragraphs:
            if para.strip():
                pdf.multi_cell(0, 6, para.strip())
                pdf.ln(3)
        
        # Save PDF
        pdf.output(output_path)
        log({"event": "pdf_created", "path": output_path})
        return True
        
    except ImportError:
        log({"event": "pdf_error", "message": "fpdf2 not installed, skipping PDF"})
        # Create a placeholder text file instead
        write_file(output_path.replace('.pdf', '_no_pdf.txt'), 
                   f"PDF generation skipped (fpdf2 not installed)\n\n{text}")
        return False
    except Exception as e:
        log({"event": "pdf_error", "message": str(e)})
        return False


def create_final_report(state: Dict[str, Any]) -> Dict[str, Any]:
    """Create a summary report of the pipeline run."""
    
    validation = state.get("validation", {})
    scores = validation.get("scores", {})
    
    # Get repair metrics properly (fix for repairs_performed showing 0)
    repair_metrics = state.get("repair_metrics", {})
    total_repairs = repair_metrics.get("total_attempts", 0)
    # Fallback to repair_history length if repair_metrics not populated
    if total_repairs == 0:
        total_repairs = len(state.get("repair_history", []))
    
    return {
        "status": state["meta"].get("status", "unknown"),
        "source_title": state["input"]["source_title"],
        "transform_setting": state["input"]["transform_setting"],
        "final_title": state["world_bible"].get("title", ""),
        
        "stats": {
            "num_beats": len(state.get("outline", [])),
            "num_scenes": len(state.get("scenes", [])),
            "word_count": len(state.get("assembled_text", "").split()),
            "repairs_made": total_repairs
        },
        
        "validation_summary": {
            "decision": validation.get("decision", ""),
            "scores": scores,
            "num_issues": len(validation.get("issues", []))
        },
        
        "human_review_needed": bool(state.get("human_review_needed", False)),
        
        "created_at": state["meta"].get("created_at", ""),
        "completed_at": state["meta"].get("completed_at", "")
    }


def print_final_summary(state: Dict[str, Any]) -> str:
    """Generate a user-friendly summary for console output."""
    
    report = create_final_report(state)
    scores = report["validation_summary"]["scores"]
    
    lines = [
        "",
        "=" * 60,
        "✨ StoryForge Pipeline Complete!",
        "=" * 60,
        "",
        f"📖 Story: {report['final_title']}",
        f"   From: {report['source_title']} → {report['transform_setting']}",
        "",
        f"📊 Stats:",
        f"   - Scenes: {report['stats']['num_scenes']}",
        f"   - Words: {report['stats']['word_count']}",
        f"   - Repairs: {report['stats']['repairs_made']}",
        "",
        f"✅ Validation: {report['validation_summary']['decision'].upper()}",
    ]
    
    if scores:
        lines.append("   Scores:")
        for key, value in scores.items():
            emoji = "✓" if value >= 4 else "△" if value >= 3 else "✗"
            lines.append(f"     {emoji} {key.replace('_', ' ').title()}: {value}/5")
    
    if report["human_review_needed"]:
        lines.append("")
        lines.append("⚠️  Some issues require human review")
    
    lines.extend([
        "",
        f"📁 Output files:",
        f"   - {state.get('export_paths', {}).get('story_txt', 'outputs/story.txt')}",
        f"   - {state.get('export_paths', {}).get('story_pdf', 'outputs/story.pdf')}",
        "",
        "=" * 60,
    ])
    
    return "\n".join(lines)
