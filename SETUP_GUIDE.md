# StoryForge Setup Guide

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- ✅ Streamlit (for the dashboard)
- ✅ spaCy (for NER)
- ✅ All other required packages

### 2. Download spaCy Model

The spaCy model will auto-download on first use, but you can manually download it:

```bash
python -m spacy download en_core_web_sm
```

### 3. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

This will open a browser window at `http://localhost:8501`

---

## What Changed? (Production-Ready Upgrades)

### ✅ Fixed: NER Implementation
**Before:** Used fragile regex that flagged "The" and "It" as entities  
**After:** Uses spaCy's proper Named Entity Recognition

**File:** `src/utils.py`
- Replaced `re.findall(r'\b[A-Z][a-z]+\b', generated)` with spaCy NER
- Auto-downloads model if missing
- Graceful fallback to regex if spaCy fails

---

### ✅ Fixed: History Support
**Before:** Overwrote `outputs/` on every run  
**After:** Creates timestamped folders like `outputs/run_20260108_143022/`

**Files:** `run.py`
- Every execution creates a unique folder
- Enables browsing past runs without data loss
- Supports the History tab in Streamlit

---

### ✅ New: Streamlit Dashboard
**File:** `app.py`

**Features:**
1. **New Run Mode:**
   - Input story premise and settings
   - Toggle RAG with educational guide
   - Real-time progress tracking
   - Live validation logs

2. **History Browser:**
   - View all past runs
   - Browse World Bible, Outline, Story
   - Download artifacts
   - See validation issues

3. **Educational Guides:**
   - "When to use RAG?" guide
   - Pre-flight validation checks
   - Warning if RAG enabled but no corpus files

4. **Professional UI:**
   - Tabs for organizing content
   - Progress bars during generation
   - Color-coded status messages
   - Responsive layout

---

## Testing the Fixes

### Test 1: NER with spaCy
```python
from src.utils import check_entity_consistency

world_bible = {
    "character_mappings": [
        {"new_name": "Alice", "original_name": "Original"}
    ],
    "locations": [{"name": "Lab"}]
}

text = "Alice walked to the Lab. The building was tall."

result = check_entity_consistency(text, world_bible)
print(result["method"])  # Should be "spacy"
print(result["unknown_entities"])  # Should NOT include "The"
```

### Test 2: Timestamped Outputs
```bash
python run.py --source_title "Test" --transform "test" --dry-run
```

Check `outputs/` - you should see a new `run_YYYYMMDD_HHMMSS/` folder.

### Test 3: Streamlit Dashboard
```bash
streamlit run app.py
```

- Toggle RAG → See the guide expand
- Enter invalid inputs → See validation warnings
- Try History mode → Browse past runs

---

## RAG Setup (Optional)

If you want to use RAG:

1. Add `.txt` files to `data/corpus_examples/`
2. In the Streamlit UI, enable "RAG" toggle
3. The guide will confirm if corpus is detected

---

## Why These Changes Matter for Your Interview

### 1. **Professional Engineering:**
   - **Before:** "We'll use spaCy" (but used regex)
   - **After:** Actually uses spaCy with proper error handling

### 2. **Data Integrity:**
   - **Before:** History lost on every run
   - **After:** Persistent timestamped archives

### 3. **User Experience:**
   - **Before:** Command-line only
   - **After:** Professional UI with guides and validation

### 4. **Production-Ready:**
   - Error handling (spaCy download, missing files)
   - Educational content (RAG guide)
   - Progress tracking (yield-based generator)
   - Observability (history browser)

---

## Running the Old Way (CLI)

The CLI still works:

```bash
python run.py --source_title "Romeo and Juliet" --transform "AI research labs" --groq-api-key YOUR_KEY
```

Now outputs to `outputs/run_TIMESTAMP/` instead of `outputs/`.

---

## Next Steps

1. **Test the dashboard:**
   ```bash
   streamlit run app.py
   ```

2. **Generate a story** (with your API key)

3. **Browse history** to see the timestamped folders

4. **Check the spaCy NER** is working (look for `"method": "spacy"` in logs)

---

## Troubleshooting

### spaCy model download fails
```bash
pip install spacy
python -m spacy download en_core_web_sm
```

### Streamlit not found
```bash
pip install streamlit
```

### Port already in use
```bash
streamlit run app.py --server.port 8502
```

---

**You're ready to impress the reviewers! 🚀**
