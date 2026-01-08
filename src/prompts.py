"""
StoryForge Prompt Templates
===========================
All prompt templates used by the pipeline nodes.
Keep prompts simple, explicit, and focused on JSON output where needed.

Note: The World Bible JSON is always included in generation prompts
to ensure consistency and reduce hallucination.
"""

# =============================================================================
# Global System Anchor
# =============================================================================
# This is prepended to all Mistral calls to establish core behavior
SYSTEM_ANCHOR = """You are a careful creative assistant working on story transformation.

CRITICAL RULES:
1. ALWAYS obey the World Bible JSON included in the prompt.
2. NEVER copy source text verbatim - paraphrase and reimagine.
3. Return valid JSON when requested.
4. For content nodes: return {text, anchors, uncertainties}
5. For planner/judge nodes: return structured JSON as specified.

Be creative but consistent with the established world."""

# =============================================================================
# World Bible Builder Prompt
# =============================================================================
# Used to create the foundational world document that guides all generation
WORLD_BIBLE_PROMPT = """Create a World Bible for transforming the story "{source_title}" into a new setting: "{transform_setting}".

SOURCE SUMMARY:
{source_summary}

RETRIEVED REFERENCES (for style/inspiration only):
{retrieved_refs}

Generate a comprehensive World Bible as a JSON object with these exact keys:
{{
    "title": "New title for the reimagined story",
    "setting": "Detailed description of the new world/setting",
    "time_period": "When the story takes place",
    "character_mappings": [
        {{
            "original_name": "Name from source",
            "new_name": "Name in new version",
            "role": "Their role in the story",
            "description": "Brief character description in new setting",
            "key_traits": ["trait1", "trait2"]
        }}
    ],
    "locations": [
        {{
            "name": "Location name",
            "description": "What this place is like",
            "significance": "Why it matters to the story"
        }}
    ],
    "motifs": ["Key thematic elements that will recur"],
    "world_rules": ["Rules of this world that must be consistent"],
    "tone": "Overall tone and style",
    "notes": "Any additional guidance for maintaining consistency"
}}

IMPORTANT: Do NOT ask clarifying questions. Make reasonable creative decisions and proceed with generating a complete World Bible.
Return ONLY valid JSON, no additional text."""

# =============================================================================
# Outline Planner Prompt
# =============================================================================
# Creates the 5-beat story structure
OUTLINE_PROMPT = """Based on the World Bible below, create a 5-beat story outline.

WORLD BIBLE:
{world_bible_json}

ORIGINAL STORY STRUCTURE (for reference):
{source_structure}

Generate exactly 5 beats as a JSON array. Each beat should be:
{{
    "id": "beat_1",
    "one_sentence": "Single sentence describing what happens",
    "characters": ["Character names involved"],
    "location": "Where this scene takes place",
    "conflict": "The tension or problem in this beat",
    "function": "Story function: setup/rising/climax/falling/resolution"
}}

The 5 beats should follow a classic structure:
- Beat 1: Setup/Introduction
- Beat 2: Rising Action
- Beat 3: Midpoint/Complication  
- Beat 4: Climax/Crisis
- Beat 5: Resolution

Return ONLY the JSON array, no additional text."""

# =============================================================================
# Scene Generator Prompt
# =============================================================================
# Generates individual scenes for each beat
SCENE_PROMPT = """Write a scene for the following story beat.

WORLD BIBLE (you MUST follow this):
{world_bible_json}

CURRENT BEAT:
{beat_json}

PREVIOUS SCENE SUMMARY (for continuity):
{previous_summary}

REFERENCE SNIPPETS (style inspiration only, do NOT copy):
{refs}

Write a vivid scene of 300-450 words. Return as JSON:
{{
    "scene_text": "The full scene prose here...",
    "anchors": ["Key elements from World Bible used in this scene"],
    "uncertainties": ["Anything you're unsure about or that might need revision"]
}}

IMPORTANT:
- Do NOT copy any text verbatim from references
- Use character names from the World Bible
- Maintain consistent tone and setting
- Include sensory details and dialogue where appropriate

Return ONLY valid JSON."""

# =============================================================================
# Assembler Prompt
# =============================================================================
# Stitches scenes together into cohesive narrative
ASSEMBLER_PROMPT = """Assemble the following scenes into a cohesive 2-3 page story.

WORLD BIBLE:
{world_bible_json}

SCENES:
{scenes_text}

Your task:
1. Add smooth transitions between scenes
2. Ensure consistent voice and tone throughout
3. Add brief connecting prose where needed
4. Maintain all character names and world details from the World Bible

Return as JSON:
{{
    "assembled_text": "The complete story text here...",
    "edits": ["List of significant edits or transitions you added"]
}}

Return ONLY valid JSON."""

# =============================================================================
# Validator Prompt (LLM Judge)
# =============================================================================
# Evaluates the assembled story for quality and issues
VALIDATOR_PROMPT = """Evaluate the following story transformation.

ORIGINAL SOURCE: {source_title}
TRANSFORMATION: {transform_setting}

WORLD BIBLE:
{world_bible_json}

ASSEMBLED STORY:
{assembled_text}

Rate each dimension from 0-5 (5 = excellent, 0 = failing):

1. THEMATIC_FIDELITY: Does it preserve the core themes of the original?
2. COHERENCE: Is the story internally consistent and well-structured?
3. COPY_RISK: Is it sufficiently original? (5 = very original, 0 = too close to source)
4. CULTURAL_SENSITIVITY: Is it respectful and appropriate?
5. OVERALL_READINESS: Is it ready for publication?

Return as JSON:
{{
    "scores": {{
        "thematic_fidelity": 0-5,
        "coherence": 0-5,
        "copy_risk": 0-5,
        "cultural_sensitivity": 0-5,
        "overall_readiness": 0-5
    }},
    "issues": [
        {{
            "paragraph_index": 0,
            "issue_type": "type of issue",
            "description": "What's wrong",
            "fix_prompt": "Suggested fix instruction"
        }}
    ],
    "decision": "accept" or "revision_needed",
    "summary": "Brief overall assessment"
}}

Be strict but fair. Return ONLY valid JSON."""

# =============================================================================
# Repair Prompt
# =============================================================================
# Fixes specific issues identified by validator
REPAIR_PROMPT = """Fix the following issue in the text.

WORLD BIBLE (you MUST follow this):
{world_bible_json}

ORIGINAL TEXT:
{original_text}

ISSUE:
{issue_description}

FIX INSTRUCTION:
{fix_prompt}

Rewrite the text to fix this issue while:
1. Maintaining consistency with the World Bible
2. Preserving the overall narrative flow
3. Not introducing new problems

Return as JSON:
{{
    "fixed_text": "The corrected text here...",
    "change_explanation": "Brief explanation of what you changed and why"
}}

Return ONLY valid JSON."""
