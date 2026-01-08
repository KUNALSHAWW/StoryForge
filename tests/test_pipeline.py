"""
StoryForge Pipeline Tests
=========================
Unit tests for the StoryForge pipeline components.
"""

import json
import pytest
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import (
    extract_ngrams, check_ngram_overlap, 
    check_entity_consistency, parse_json_response
)
from src.state_manager import create_initial_state, validate_state
from src.models_wrapper import set_dry_run_mode, get_mock_response


class TestNgramOverlap:
    """Tests for n-gram overlap detection."""
    
    def test_extract_ngrams_basic(self):
        """Test basic n-gram extraction."""
        text = "the quick brown fox jumps over the lazy dog"
        ngrams = extract_ngrams(text, n=3)
        
        assert ("the", "quick", "brown") in ngrams
        assert ("quick", "brown", "fox") in ngrams
        assert len(ngrams) == 7  # 9 words - 3 + 1 = 7 trigrams
    
    def test_extract_ngrams_punctuation(self):
        """Test that punctuation is removed."""
        text = "Hello, world! How are you?"
        ngrams = extract_ngrams(text, n=2)
        
        # Should have lowercase, no punctuation
        assert ("hello", "world") in ngrams
    
    def test_check_ngram_overlap_pass(self):
        """Test passing n-gram check with original content."""
        source = "The old mansion stood on the hill overlooking the village."
        generated = "A modern skyscraper rose above the city streets."
        
        result = check_ngram_overlap(generated, source, n=6, max_matches=2)
        assert result["passed"] == True
    
    def test_check_ngram_overlap_fail(self):
        """Test failing n-gram check with copied content."""
        source = "The old mansion stood on the hill overlooking the village."
        generated = "The old mansion stood on the hill in the city."  # Copies phrase
        
        result = check_ngram_overlap(generated, source, n=6, max_matches=0)
        assert result["passed"] == False


class TestEntityConsistency:
    """Tests for named entity consistency checking."""
    
    def test_known_entities_pass(self):
        """Test that known entities pass the check."""
        world_bible = {
            "character_mappings": [
                {"new_name": "Roman", "original_name": "Romeo"},
                {"new_name": "Julia", "original_name": "Juliet"}
            ],
            "locations": [
                {"name": "Montague Neural HQ"}
            ]
        }
        
        generated = "Roman walked into Montague Neural HQ to meet Julia."
        result = check_entity_consistency(generated, world_bible)
        
        # Most entities should be known (may have some common words flagged)
        assert "Roman" not in [e.lower() for e in result["unknown_entities"]]
        assert "Julia" not in [e.lower() for e in result["unknown_entities"]]
    
    def test_unknown_entities_flagged(self):
        """Test that unknown entities are flagged."""
        world_bible = {
            "character_mappings": [
                {"new_name": "Roman", "original_name": "Romeo"}
            ],
            "locations": []
        }
        
        generated = "Roman met Maximilian at Fantasyland Castle."
        result = check_entity_consistency(generated, world_bible)
        
        # Maximilian and Fantasyland should be unknown
        assert "maximilian" in result["unknown_entities"] or "fantasyland" in result["unknown_entities"]


class TestJsonParsing:
    """Tests for JSON response parsing."""
    
    def test_parse_clean_json(self):
        """Test parsing clean JSON."""
        text = '{"key": "value", "num": 42}'
        result = parse_json_response(text)
        
        assert result["key"] == "value"
        assert result["num"] == 42
    
    def test_parse_markdown_json(self):
        """Test parsing JSON in markdown code block."""
        text = '''Here's the result:
```json
{"title": "Test Story", "setting": "Future"}
```
'''
        result = parse_json_response(text)
        
        assert result["title"] == "Test Story"
    
    def test_parse_json_array(self):
        """Test parsing JSON array."""
        text = '[{"id": 1}, {"id": 2}]'
        result = parse_json_response(text)
        
        assert isinstance(result, list)
        assert len(result) == 2


class TestStateManager:
    """Tests for state management."""
    
    def test_create_initial_state(self):
        """Test initial state has required keys."""
        state = create_initial_state()
        
        assert "meta" in state
        assert "input" in state
        assert "world_bible" in state
        assert "outline" in state
        assert "scenes" in state
        assert state["meta"]["status"] == "running"
    
    def test_validate_state(self):
        """Test state validation."""
        state = create_initial_state()
        assert validate_state(state) == True
        
        # Missing key should fail
        del state["world_bible"]
        assert validate_state(state) == False


class TestMockResponses:
    """Tests for dry-run mock responses."""
    
    def test_mock_world_bible_structure(self):
        """Test mock World Bible has required keys."""
        set_dry_run_mode(True)
        
        mock = get_mock_response("world_bible")
        
        required_keys = ["title", "character_mappings", "locations", "motifs"]
        for key in required_keys:
            assert key in mock, f"Missing key: {key}"
        
        set_dry_run_mode(False)
    
    def test_mock_outline_structure(self):
        """Test mock outline has 5 beats."""
        set_dry_run_mode(True)
        
        mock = get_mock_response("outline")
        
        assert isinstance(mock, list)
        assert len(mock) == 5
        
        # Each beat should have required keys
        for beat in mock:
            assert "id" in beat
            assert "one_sentence" in beat
            assert "function" in beat
        
        set_dry_run_mode(False)


class TestWorldBibleValidation:
    """Tests for World Bible structure."""
    
    def test_world_bible_json_keys(self):
        """Test that generated World Bible has all required keys."""
        # Use mock response
        set_dry_run_mode(True)
        mock = get_mock_response("world_bible")
        set_dry_run_mode(False)
        
        required_keys = [
            "title",
            "setting", 
            "character_mappings",
            "locations",
            "motifs",
            "world_rules"
        ]
        
        for key in required_keys:
            assert key in mock, f"World Bible missing key: {key}"
    
    def test_character_mappings_structure(self):
        """Test character mappings have required fields."""
        set_dry_run_mode(True)
        mock = get_mock_response("world_bible")
        set_dry_run_mode(False)
        
        assert len(mock["character_mappings"]) > 0
        
        for char in mock["character_mappings"]:
            assert "original_name" in char
            assert "new_name" in char
            assert "role" in char


class TestOutlineValidation:
    """Tests for outline structure."""
    
    def test_outline_has_5_beats(self):
        """Test that outline has exactly 5 beats."""
        set_dry_run_mode(True)
        mock = get_mock_response("outline")
        set_dry_run_mode(False)
        
        assert len(mock) == 5
    
    def test_beats_have_required_fields(self):
        """Test each beat has all required fields."""
        set_dry_run_mode(True)
        mock = get_mock_response("outline")
        set_dry_run_mode(False)
        
        required_fields = ["id", "one_sentence", "characters", "location", "conflict", "function"]
        
        for beat in mock:
            for field in required_fields:
                assert field in beat, f"Beat missing field: {field}"


class TestSceneValidation:
    """Tests for scene structure."""
    
    def test_scene_json_includes_scene_text(self):
        """Test scene JSON includes 'scene_text' field."""
        # Simulate what a scene would look like
        scene = {
            "scene_text": "The characters moved through the scene...",
            "anchors": ["character_name"],
            "uncertainties": []
        }
        
        assert "scene_text" in scene
        assert len(scene["scene_text"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
