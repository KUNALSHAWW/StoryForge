"""
Input Node
==========
Reads CLI arguments and initializes the pipeline state.
This is the first node in the pipeline.
"""

from pathlib import Path
from typing import Dict, Any

from src.state_manager import create_initial_state, save_state
from src.utils import read_file, log


def run_input_node(
    source_title: str,
    source_text_path: str = None,
    source_text: str = None,
    transform_setting: str = "",
    out_dir: str = "outputs"
) -> Dict[str, Any]:
    """
    Initialize pipeline state from CLI arguments.
    
    Args:
        source_title: Title of the source work (e.g., "Romeo and Juliet")
        source_text_path: Path to source text file (optional if source_text provided)
        source_text: Direct source text content (optional if path provided)
        transform_setting: Desired transformation (e.g., "rival AI research labs")
        out_dir: Output directory path
    
    Returns:
        Initialized state dictionary
    """
    log({"event": "input_node_start", "source_title": source_title})
    
    # Create fresh state
    state = create_initial_state()
    
    # Load source text
    if source_text:
        text_content = source_text
    elif source_text_path:
        text_content = read_file(source_text_path)
        if not text_content:
            log({"event": "warning", "message": f"Could not read source file: {source_text_path}"})
            # Provide a default summary for well-known works
            text_content = get_default_source_summary(source_title)
    else:
        # Use default summary for well-known works
        text_content = get_default_source_summary(source_title)
    
    # Populate input section
    state["input"] = {
        "source_title": source_title,
        "source_text": text_content,
        "transform_setting": transform_setting,
        "out_dir": out_dir
    }
    
    # Save state after this node
    save_state(state, "input")
    
    log({
        "event": "input_node_complete",
        "source_title": source_title,
        "transform_setting": transform_setting,
        "source_length": len(text_content)
    })
    
    return state


def get_default_source_summary(title: str) -> str:
    """
    Provide default summaries for well-known public domain works.
    This allows the pipeline to work without needing the full source text.
    """
    summaries = {
        "romeo and juliet": """
Romeo and Juliet is a tragedy by William Shakespeare about two young lovers 
whose deaths ultimately reconcile their feuding families.

Key Plot Points:
- The Montagues and Capulets are rival families in Verona
- Romeo (Montague) and Juliet (Capulet) meet at a ball and fall in love instantly
- They marry secretly with Friar Laurence's help
- Romeo kills Juliet's cousin Tybalt in a duel and is exiled
- Juliet takes a sleeping potion to fake her death and escape with Romeo
- Romeo, believing Juliet dead, takes poison
- Juliet wakes, finds Romeo dead, and stabs herself
- The families reconcile over their children's bodies

Key Characters:
- Romeo: Young Montague, passionate and impulsive
- Juliet: Young Capulet, intelligent and determined
- Mercutio: Romeo's witty friend
- Tybalt: Juliet's aggressive cousin
- Friar Laurence: The friar who helps the lovers
- The Nurse: Juliet's confidante
- Lord/Lady Montague and Capulet: The feuding parents

Themes: Forbidden love, fate vs. free will, youth vs. age, love vs. hate
""",
        "frankenstein": """
Frankenstein by Mary Shelley tells the story of Victor Frankenstein, a scientist
who creates a sapient creature through an unorthodox experiment.

Key Plot Points:
- Victor Frankenstein becomes obsessed with creating life
- He succeeds but is horrified by the creature and abandons it
- The creature, rejected by society, becomes vengeful
- The creature kills Victor's brother William
- Victor creates then destroys a female companion for the creature
- The creature kills Victor's bride Elizabeth
- Victor pursues the creature to the Arctic where he dies

Key Characters:
- Victor Frankenstein: The ambitious scientist
- The Creature: Victor's creation, intelligent but monstrous
- Elizabeth: Victor's adopted sister and bride
- Henry Clerval: Victor's best friend

Themes: Dangerous knowledge, creation and responsibility, isolation, nature vs. nurture
""",
        "cinderella": """
Cinderella is a classic fairy tale about a young woman who overcomes
mistreatment to find love and happiness.

Key Plot Points:
- Cinderella's mother dies, father remarries a cruel stepmother
- Stepmother favors her own daughters, treats Cinderella as servant
- A royal ball is announced; Cinderella forbidden to attend
- Fairy godmother appears, transforms Cinderella for the ball
- Cinderella dances with the prince but must leave at midnight
- She leaves behind a glass slipper
- Prince searches kingdom for the slipper's owner
- Slipper fits Cinderella; she marries the prince

Key Characters:
- Cinderella: Kind, patient, hardworking
- Stepmother: Cruel and vain
- Stepsisters: Jealous and petty
- Fairy Godmother: Magical helper
- The Prince: Noble and determined

Themes: Kindness prevails, justice, transformation, inner beauty
"""
    }
    
    # Return matching summary or generic placeholder
    title_lower = title.lower().strip()
    for key, summary in summaries.items():
        if key in title_lower or title_lower in key:
            return summary
    
    return f"[Source text not available for '{title}'. Please provide source text via --source_text_path]"
