<div align="center">

# 🎭 StoryForge

### **AI-Powered Story Transformation Pipeline**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/Architecture-LangGraph%20Style-FF6B6B?style=for-the-badge)](https://langchain.com)
[![Groq](https://img.shields.io/badge/LLM-Groq%20LLaMA%2070B-00D4AA?style=for-the-badge)](https://groq.com)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

*Transform classic public-domain literature into entirely new universes while preserving narrative essence*

[**Quick Start**](#-quick-start) · [**Architecture**](#-system-architecture) · [**Features**](#-key-features) · [**Documentation**](#-detailed-node-documentation)

---

</div>

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Pipeline Workflow](#-pipeline-workflow-9-stage-dag)
- [Quick Start](#-quick-start)
- [Installation Guide](#-installation-guide)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Configuration](#-configuration)
- [RAG (Retrieval-Augmented Generation)](#-rag-retrieval-augmented-generation)
- [Anti-Hallucination System](#-anti-hallucination-system)
- [Detailed Node Documentation](#-detailed-node-documentation)
- [Streamlit Dashboard](#-streamlit-dashboard)
- [Testing](#-testing)
- [Sample Output](#-sample-output)
- [Troubleshooting](#-troubleshooting)
- [Technical Specifications](#-technical-specifications)

---

## 🎯 Overview

**StoryForge** is a production-grade, modular AI pipeline engineered to reimagine classic literary works into completely new settings while preserving their thematic core. Built on a **LangGraph-inspired Directed Acyclic Graph (DAG)** architecture, the system ensures:

- ✅ **Creative transformation** without verbatim copying
- ✅ **Narrative consistency** through a centralized World Bible
- ✅ **Quality assurance** via multi-layered validation
- ✅ **Human-in-the-loop** escalation for edge cases

### 🔮 What It Does

| Input | Transformation | Output |
|-------|----------------|--------|
| *Romeo and Juliet* | "rival AI research labs" | A story about two AI researchers from competing labs who fall in love |
| *Frankenstein* | "biotech startup" | A narrative about a founder who creates an experimental life form |
| *Pride and Prejudice* | "Silicon Valley tech scene" | A tale of romance amid startup culture and VC drama |

### 💡 Why StoryForge?

> Traditional LLM story generation suffers from hallucination, inconsistency, and potential copyright concerns. StoryForge addresses these through a **structured pipeline** with built-in guardrails, validation loops, and automated repair mechanisms.

---

## ✨ Key Features

### 🏗️ Architecture
- **9-Node Pipeline**: Modular DAG with clear separation of concerns
- **State Management**: Persistent checkpoints for debugging and recovery
- **Multi-Provider Fallback**: Automatic failover between Groq, OpenAI, Gemini, and HuggingFace

### � RAG (Retrieval-Augmented Generation)
- **FAISS Vector Search**: Efficient similarity-based retrieval
- **Corpus Support**: Custom text files for style/domain inspiration
- **Smart Chunking**: Automatic ~200 word chunking at paragraph boundaries
- **Reference Labeling**: REF_1, REF_2, REF_3 format for prompt injection

### �🛡️ Anti-Hallucination System
- **N-gram Overlap Detection**: Prevents verbatim copying (6-gram analysis)
- **Embedding Similarity Checks**: Semantic plagiarism detection using cosine similarity
- **Entity Consistency Validation**: spaCy NER ensures character/location consistency
- **LLM-as-Judge**: Secondary model evaluation with 5-dimension scoring

### 🔄 Self-Healing Pipeline
- **Automated Repair Node**: Up to 3 retry attempts for failed validations
- **Human Review Escalation**: Graceful degradation when auto-fix fails
- **Export Gating**: Stories blocked from "approved" status until validation passes

### 🖥️ User Interface
- **Streamlit Dashboard**: Modern web UI for generation and history browsing
- **CLI Mode**: Full-featured command-line interface for automation
- **Real-time Progress**: Live updates during pipeline execution

---

## 🏛️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           STORYFORGE ARCHITECTURE                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────┐    ┌─────────┐    ┌─────────────┐    ┌──────────────┐        │
│   │  INPUT  │───▶│RETRIEVER│───▶│ WORLD BIBLE │───▶│   OUTLINE    │        │
│   │  NODE   │    │  (RAG)  │    │   BUILDER   │    │   PLANNER    │        │
│   └─────────┘    └─────────┘    └─────────────┘    └──────────────┘        │
│        │              │               │                   │                 │
│        ▼              ▼               ▼                   ▼                 │
│   ┌─────────────────────────────────────────────────────────────────┐      │
│   │                      SHARED STATE MANAGER                        │      │
│   │         (JSON persistence with timestamped checkpoints)          │      │
│   └─────────────────────────────────────────────────────────────────┘      │
│        │                                                                    │
│        ▼                                                                    │
│   ┌─────────────┐    ┌───────────┐    ┌───────────────┐                   │
│   │    SCENE    │───▶│ ASSEMBLER │───▶│   VALIDATOR   │                   │
│   │  GENERATOR  │    │           │    │  (LLM Judge)  │                   │
│   └─────────────┘    └───────────┘    └───────────────┘                   │
│                                              │                              │
│                                              ▼                              │
│                          ┌──────────────────────────────────┐              │
│                          │     VALIDATION DECISION GATE     │              │
│                          └──────────────────────────────────┘              │
│                            │                    │                           │
│                     ✅ PASS │                    │ ❌ FAIL                   │
│                            ▼                    ▼                           │
│                     ┌──────────┐          ┌──────────┐                     │
│                     │ EXPORTER │          │  REPAIR  │──┐                  │
│                     └──────────┘          │   NODE   │  │ (max 3 attempts) │
│                            │              └──────────┘  │                   │
│                            ▼                    │       │                   │
│                     ┌──────────┐                └───────┘                   │
│                     │  OUTPUT  │                    │                       │
│                     │ (story,  │              ⚠️ Human Review               │
│                     │  report) │              (if still failing)            │
│                     └──────────┘                                            │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 🔌 Multi-Provider LLM Support

```
┌────────────────────────────────────────────────────┐
│              PROVIDER FALLBACK CHAIN               │
├────────────────────────────────────────────────────┤
│                                                    │
│   Priority 1-14: Groq (llama-3.3-70b-versatile)   │
│         ↓ (on rate limit/error)                   │
│   Priority 15-20: HuggingFace (Qwen2.5-72B)       │
│         ↓ (on failure)                            │
│   60-second cooldown → retry failed provider      │
│                                                    │
└────────────────────────────────────────────────────┘
```

---

## 🔄 Pipeline Workflow (9-Stage DAG)

```
📥 INPUT → 🔍 RETRIEVER → 📖 WORLD BIBLE → 📝 OUTLINE → 🎬 SCENES → 📚 ASSEMBLER → ✅ VALIDATOR → 🔧 REPAIR → 📤 EXPORTER
```

| Stage | Node | Function | Output |
|-------|------|----------|--------|
| 1 | **InputNode** | Parse CLI/UI arguments, load source text | Initial state object |
| 2 | **RetrieverNode** | Optional RAG from corpus (FAISS + embeddings) | Retrieved context snippets |
| 3 | **WorldBibleBuilder** | Generate comprehensive world document | Character mappings, locations, rules |
| 4 | **OutlinePlanner** | Create 5-beat narrative structure | JSON array of story beats |
| 5 | **SceneGenerator** | Generate prose for each beat | Individual scene JSONs |
| 6 | **Assembler** | Stitch scenes with transitions | Cohesive narrative text |
| 7 | **Validator** | Rule-based + LLM quality checks | Validation scores & issues |
| 8 | **RepairNode** | Auto-fix identified issues | Repaired text or escalation |
| 9 | **Exporter** | Write final outputs | story.txt, report.json, artifacts |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10 or higher
- At least one LLM API key (Groq recommended)

### 30-Second Setup

```bash
# 1. Clone and navigate
cd takehome_rewrite

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create .env file with your API key(s)
echo "GROQ_API_KEY_1=your-groq-api-key" > .env

# 4. Run the pipeline
python run.py --source_title "Romeo and Juliet" --transform "rival AI research labs"
```

### 🧪 Test Without API Keys (Dry Run)

```bash
python run.py --dry-run --source_title "Romeo and Juliet" --transform "cyberpunk Tokyo"
```

---

## 📦 Installation Guide

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd takehome_rewrite
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Dependencies include:**
| Package | Purpose |
|---------|---------|
| `groq` | Primary LLM provider (Groq API) |
| `sentence-transformers` | Embedding generation for similarity checks |
| `faiss-cpu` | Vector database for RAG retrieval |
| `spacy` | Named Entity Recognition |
| `streamlit` | Web dashboard UI |
| `fpdf2` | PDF export capability |
| `torch` | Deep learning backend |
| `python-dotenv` | Environment variable management |

### Step 4: Download spaCy Model

```bash
python -m spacy download en_core_web_sm
```

> 💡 **Note:** The model will auto-download on first use if not present.

### Step 5: Configure API Keys

Create a `.env` file in the project root:

```env
# Primary Groq keys (can add up to 14 for rate limit handling)
GROQ_API_KEY_1=gsk_xxxxxxxxxxxxxxxxxxxx
GROQ_API_KEY_2=gsk_xxxxxxxxxxxxxxxxxxxx

# Fallback HuggingFace tokens (optional)
HF_TOKEN_1=hf_xxxxxxxxxxxxxxxxxxxx

# Optional: Other providers
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxx
GOOGLE_API_KEY=xxxxxxxxxxxxxxxxxxxx
```

> 🔑 **Get API Keys:**
> - Groq: [console.groq.com](https://console.groq.com) (Free tier available)
> - HuggingFace: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

---

## 💻 Usage

### CLI Mode

```bash
# Basic usage
python run.py --source_title "Romeo and Juliet" --transform "rival AI research labs"

# With custom output directory
python run.py --source_title "Frankenstein" --transform "biotech startup" --out_dir outputs/frankenstein

# Enable RAG retrieval (requires corpus files)
python run.py --source_title "Pride and Prejudice" --transform "Silicon Valley" --enable-rag

# Dry run for testing
python run.py --dry-run --source_title "Test Story" --transform "test setting"
```

**CLI Arguments:**

| Argument | Required | Description |
|----------|----------|-------------|
| `--source_title` | ✅ | Title of the source work |
| `--transform` | ✅ | Target transformation setting |
| `--source_text_path` | ❌ | Path to custom source text file |
| `--out_dir` | ❌ | Output directory (default: `outputs/`) |
| `--enable-rag` | ❌ | Enable RAG retrieval from corpus |
| `--dry-run` | ❌ | Run without API calls (mock mode) |

### Streamlit Dashboard

```bash
streamlit run app.py
```

Opens a browser at `http://localhost:8501` with:
- 🆕 **New Run Mode**: Configure and execute transformations
- 📚 **History Browser**: View past runs and artifacts
- 📊 **Validation Reports**: Detailed quality assessments

---

## 📁 Project Structure

```
takehome_rewrite/
│
├── 🚀 run.py                    # CLI entry point - orchestrates pipeline
├── 🖥️ app.py                    # Streamlit dashboard UI
├── 📋 requirements.txt          # Python dependencies
├── 🔐 .env                      # API keys (create this)
│
├── 📂 src/                      # Core source code
│   ├── __init__.py
│   ├── config.py               # Central configuration (thresholds, models, paths)
│   ├── prompts.py              # All LLM prompt templates
│   ├── utils.py                # Utility functions (I/O, logging, checks)
│   ├── state_manager.py        # Pipeline state persistence
│   ├── models_wrapper.py       # Multi-provider LLM wrapper with fallback
│   │
│   └── 📂 nodes/               # Pipeline nodes (each is a discrete unit)
│       ├── __init__.py
│       ├── input_node.py       # Stage 1: Parse inputs
│       ├── retriever_node.py   # Stage 2: RAG retrieval
│       ├── world_bible_builder.py  # Stage 3: World document
│       ├── outline_planner.py  # Stage 4: 5-beat structure
│       ├── scene_generator.py  # Stage 5: Scene prose
│       ├── assembler.py        # Stage 6: Narrative stitching
│       ├── validator.py        # Stage 7: Quality checks
│       ├── repair_node.py      # Stage 8: Auto-fix issues
│       └── exporter.py         # Stage 9: Output files
│
├── 📂 data/
│   ├── corpus_examples/        # RAG corpus (optional .txt files)
│   └── sources/                # Source text files
│
├── 📂 outputs/                  # Generated outputs
│   └── run_YYYYMMDD_HHMMSS/   # Timestamped run directories
│       ├── story.txt          # Final story
│       ├── world_bible.json   # World document
│       ├── outline.json       # Story structure
│       ├── final_report.json  # Execution metrics
│       ├── validation_log.json
│       ├── scenes/            # Individual beat files
│       └── states/            # Pipeline state snapshots
│
└── 📂 tests/
    └── test_pipeline.py        # Unit tests
```

---

## ⚙️ Configuration

All configuration lives in `src/config.py` for easy tuning:

### Anti-Hallucination Thresholds

| Parameter | Default | Description |
|-----------|---------|-------------|
| `NGRAM_SIZE` | 6 | Word window for overlap detection |
| `MAX_NGRAM_MATCHES` | 2 | Max allowed n-gram overlaps before flagging |
| `EMBEDDING_SIMILARITY_THRESHOLD` | 0.92 | Cosine similarity ceiling (semantic check) |
| `MAX_REPAIR_ATTEMPTS` | 2 | Auto-fix attempts before human escalation |

### Temperature Settings (per Node)

| Node | Temperature | Rationale |
|------|-------------|-----------|
| World Bible | 0.20 | Low - needs consistency |
| Outline | 0.20 | Low - structured planning |
| Scene Generation | 0.30 | Slightly higher - creative prose |
| Assembler | 0.20 | Low - coherent stitching |
| Validator | 0.00 | Deterministic - objective judgment |
| Repair | 0.20 | Low - focused fixes |

### Token Limits

| Node | Max Tokens | Purpose |
|------|------------|---------|
| World Bible | 1500 | Comprehensive world doc |
| Outline | 1000 | 5-beat structure |
| Scene | 800 | Individual beat prose |
| Assembler | 3000 | Full story assembly |
| Validator | 500 | Judgment output |

### Generation Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TARGET_WORD_COUNT` | 1500 | Total story word count |
| `NUM_BEATS` | 5 | Story structure beats |
| `SCENE_WORD_COUNT_MIN` | 250 | Minimum words per scene |
| `SCENE_WORD_COUNT_MAX` | 350 | Maximum words per scene |

---

## � RAG (Retrieval-Augmented Generation)

StoryForge includes an **optional RAG system** for enhancing story generation with contextual references from a custom corpus.

### What is RAG?

RAG combines the power of retrieval systems with LLM generation. Instead of relying solely on the model's training data, RAG:

1. **Retrieves** relevant text snippets from a curated corpus
2. **Augments** the generation prompts with this context
3. **Generates** more informed and stylistically consistent output

### How StoryForge Uses RAG

```
┌─────────────────────────────────────────────────────────────────┐
│                     RAG PIPELINE FLOW                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   📂 Corpus Files                                               │
│   (data/corpus_examples/*.txt)                                  │
│            │                                                    │
│            ▼                                                    │
│   ┌─────────────────┐                                          │
│   │  Text Chunking  │  Split into ~200 word chunks             │
│   └─────────────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│   ┌─────────────────┐                                          │
│   │   Embeddings    │  sentence-transformers (all-MiniLM-L6-v2)│
│   └─────────────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│   ┌─────────────────┐                                          │
│   │   FAISS Index   │  CPU-based vector similarity search      │
│   └─────────────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│   ┌─────────────────┐                                          │
│   │  Query Search   │  "Romeo and Juliet" + "AI research labs" │
│   └─────────────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│   ┌─────────────────┐                                          │
│   │  Top-K Results  │  REF_1, REF_2, REF_3 snippets           │
│   └─────────────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│   📝 Injected into World Bible & Scene Generation Prompts      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Enabling RAG

**CLI:**
```bash
python run.py --source_title "Romeo and Juliet" --transform "rival AI research labs" --enable-rag
```

**Streamlit Dashboard:**
- Toggle the "Enable RAG" switch in the sidebar
- Dashboard shows educational guide: "When to use RAG?"

### Setting Up the Corpus

1. **Create corpus directory** (already exists):
   ```
   data/corpus_examples/
   ```

2. **Add reference texts** (.txt files):
   ```bash
   # Example: Add writing style samples
   data/corpus_examples/
   ├── scifi_samples.txt          # Sci-fi writing examples
   ├── romance_dialogue.txt       # Dialogue patterns
   ├── tech_descriptions.txt      # Technical writing samples
   └── narrative_structures.txt   # Story structure examples
   ```

3. **Supported formats:**
   - `.txt` files - Split into ~200 word chunks automatically
   - `.json` files - Loaded as structured examples (limited to 1000 chars)

### RAG Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `RAG_TOP_K` | 6 | Number of snippets to retrieve |
| `MAX_REFS_IN_PROMPT` | 3 | Snippets included in prompts |
| `CORPUS_DIR` | `data/corpus_examples/` | Corpus location |

### How References Appear in Prompts

Retrieved snippets are labeled and injected into generation prompts:

```
RETRIEVED REFERENCES (for style/inspiration only):
REF_1: The laboratory hummed with the quiet intensity of late-night research...
REF_2: Dr. Chen's fingers flew across the holographic interface...
REF_3: In the world of competitive AI development, trust was a commodity...
```

> ⚠️ **Important:** References are for **style inspiration only**. The anti-hallucination system ensures no verbatim copying occurs.

### When to Use RAG

| Use Case | RAG Recommended? |
|----------|------------------|
| Specific writing style needed | ✅ Yes |
| Domain-specific vocabulary | ✅ Yes |
| First-time generation | ❌ Optional |
| Quick prototyping | ❌ No (slower) |
| No corpus available | ❌ No |

### RAG vs No-RAG Comparison

| Aspect | Without RAG | With RAG |
|--------|-------------|----------|
| Speed | Faster | Slightly slower (embedding time) |
| Style | Model's default | Influenced by corpus |
| Consistency | Good | Better (with good corpus) |
| Setup | None required | Corpus files needed |

---

## �🛡️ Anti-Hallucination System

StoryForge employs a **three-layer defense** against hallucination and plagiarism:

### Layer 1: N-gram Overlap Detection

```python
# Detects verbatim copying of 6+ consecutive words
def check_ngram_overlap(generated, source, n=6, max_matches=2):
    """
    Extracts n-grams from both texts and computes intersection.
    Fails if overlap exceeds threshold.
    """
```

**How it works:**
1. Normalize both texts (lowercase, remove punctuation)
2. Extract all 6-word sequences
3. Compute set intersection
4. Flag if more than 2 matches found

### Layer 2: Embedding Similarity Check

```python
# Detects semantic plagiarism via vector similarity
def check_embedding_similarity(generated_embedding, source_embeddings, threshold=0.92):
    """
    Uses sentence-transformers to embed paragraphs.
    Computes cosine similarity against source.
    """
```

**How it works:**
1. Embed generated paragraphs using `all-MiniLM-L6-v2`
2. Compute cosine similarity against source paragraph embeddings
3. Flag if any similarity exceeds 0.92

### Layer 3: Entity Consistency Validation

```python
# Ensures characters/locations match World Bible
def check_entity_consistency(generated, world_bible):
    """
    Uses spaCy NER to extract named entities.
    Validates against World Bible definitions.
    """
```

**How it works:**
1. Extract named entities using spaCy's `en_core_web_sm`
2. Compare against World Bible character/location names
3. Flag unknown entities as potential hallucinations

### LLM-as-Judge (Secondary Validation)

The Validator node also employs an LLM to score the output on 5 dimensions:

| Dimension | Description | Scale |
|-----------|-------------|-------|
| **Thematic Fidelity** | Preserves original themes | 0-5 |
| **Coherence** | Internal consistency | 0-5 |
| **Copy Risk** | Originality score | 0-5 |
| **Cultural Sensitivity** | Appropriateness | 0-5 |
| **Overall Readiness** | Publication-ready | 0-5 |

---

## 📚 Detailed Node Documentation

### 1. InputNode (`src/nodes/input_node.py`)

**Purpose:** Initialize pipeline state from CLI arguments or UI inputs.

**Features:**
- Loads source text from file or uses built-in summaries for known works
- Supports "Romeo and Juliet", "Frankenstein", "Pride and Prejudice" out of the box
- Creates initial state object with metadata

**Input:** CLI arguments or Streamlit form data
**Output:** Initialized state dictionary

---

### 2. RetrieverNode (`src/nodes/retriever_node.py`)

**Purpose:** Optional RAG (Retrieval-Augmented Generation) from a corpus.

**Features:**
- Uses FAISS for efficient vector similarity search
- Retrieves top-K relevant snippets from corpus
- Provides style inspiration without copying

**Configuration:**
- `RAG_TOP_K`: Number of snippets to retrieve (default: 6)
- `MAX_REFS_IN_PROMPT`: Snippets included in prompts (default: 3)

---

### 3. WorldBibleBuilder (`src/nodes/world_bible_builder.py`)

**Purpose:** Generate the foundational World Bible that ensures consistency.

**Output Structure:**
```json
{
  "title": "Code of Love",
  "setting": "A futuristic city called New Techon...",
  "time_period": "2087",
  "character_mappings": [
    {
      "original_name": "Romeo",
      "new_name": "Axel Rodriguez",
      "role": "AI researcher at NovaSpire",
      "description": "Brilliant but impulsive...",
      "key_traits": ["passionate", "innovative"]
    }
  ],
  "locations": [
    {
      "name": "NovaSpire Lab",
      "description": "A gleaming research facility...",
      "significance": "Where Axel works"
    }
  ],
  "motifs": ["forbidden love", "technology vs humanity"],
  "world_rules": ["AIs must have ethical constraints"],
  "tone": "Romantic drama with sci-fi elements"
}
```

---

### 4. OutlinePlanner (`src/nodes/outline_planner.py`)

**Purpose:** Create a 5-beat narrative structure.

**Story Structure:**
| Beat | Function | Example |
|------|----------|---------|
| Beat 1 | Setup/Introduction | Characters meet at a gala |
| Beat 2 | Rising Action | Secret relationship begins |
| Beat 3 | Midpoint/Complication | Discovery by antagonist |
| Beat 4 | Climax/Crisis | Major confrontation |
| Beat 5 | Resolution | Final outcome |

---

### 5. SceneGenerator (`src/nodes/scene_generator.py`)

**Purpose:** Generate prose for each beat with real-time quality checks.

**Per-Scene Processing:**
1. Generate 300-450 word scene
2. Run n-gram overlap check
3. Run entity consistency check
4. Run embedding similarity check (sampled)
5. Mark for repair if any check fails

---

### 6. Assembler (`src/nodes/assembler.py`)

**Purpose:** Stitch scenes into a cohesive narrative.

**Actions:**
- Add smooth transitions between scenes
- Ensure consistent voice and tone
- Maintain World Bible compliance
- Output complete story text

---

### 7. Validator (`src/nodes/validator.py`)

**Purpose:** Comprehensive quality assessment.

**Validation Pipeline:**
```
Rule-Based Checks
      │
      ├── N-gram Overlap (full text)
      ├── Entity Consistency
      └── Embedding Similarity (sampled paragraphs)
      │
      ▼
LLM Judge Evaluation
      │
      ├── Thematic Fidelity Score
      ├── Coherence Score
      ├── Copy Risk Score
      ├── Cultural Sensitivity Score
      └── Overall Readiness Score
      │
      ▼
Decision: ACCEPT or REVISION_NEEDED
```

---

### 8. RepairNode (`src/nodes/repair_node.py`)

**Purpose:** Auto-fix identified issues.

**Repair Strategy:**
1. Parse issue type and location
2. Generate targeted fix using LLM
3. Verify fix with local checks
4. Retry up to `MAX_REPAIR_ATTEMPTS` times
5. Escalate to human review if still failing

---

### 9. Exporter (`src/nodes/exporter.py`)

**Purpose:** Write final outputs to disk.

**Output Files:**
| File | Contents |
|------|----------|
| `story.txt` | Final narrative text |
| `world_bible.json` | World document |
| `outline.json` | 5-beat structure |
| `final_report.json` | Execution metrics and scores |
| `validation_log.json` | Detailed validation data |
| `scenes/*.json` | Individual beat files |
| `states/*.json` | Pipeline state snapshots |

---

## 🖥️ Streamlit Dashboard

Launch with:
```bash
streamlit run app.py
```

### Features

#### 🆕 New Run Mode
- Configure source title and transformation
- Toggle RAG with educational guide
- Multi-provider API key management
- Real-time progress tracking with live validation logs

#### 📚 History Browser
- Browse all past runs (timestamped directories)
- View World Bible, Outline, and Story tabs
- Download artifacts (JSON, TXT)
- See validation scores and issues

#### 📊 Validation Reports
- Color-coded pass/fail indicators
- 5-dimension score visualization
- Issue-by-issue breakdown
- Repair history tracking

---

## 🧪 Testing

### Run All Tests

```bash
python -m pytest tests/test_pipeline.py -v
```

### Test Categories

| Test Class | Coverage |
|------------|----------|
| `TestNgramOverlap` | N-gram extraction and overlap detection |
| `TestEntityConsistency` | Entity validation against World Bible |
| `TestJsonParsing` | JSON response parsing robustness |
| `TestStateManager` | State creation and persistence |
| `TestDryRun` | Mock response generation |

### Example Test Run

```bash
# Run specific test class
python -m pytest tests/test_pipeline.py::TestNgramOverlap -v

# Run with coverage
python -m pytest tests/test_pipeline.py --cov=src
```

---

## 📖 Sample Output

### Example: Romeo & Juliet → Rival AI Research Labs

**Command:**
```bash
python run.py --source_title "Romeo and Juliet" --transform "rival AI research labs" --enable-rag
```

**Console Output:**
```
🔑 API Keys: 6 Groq + 6 HuggingFace loaded
============================================================
🎭 StoryForge - Story Transformation Pipeline
============================================================
📚 Source: Romeo and Juliet
🌍 Transform: rival AI research labs
📁 Output: outputs\run_20260108_105953
============================================================

✓ 📥 Step 1/9: Processing input
✓ 🔍 Step 2/9: Checking RAG corpus
✓ 📖 Step 3/9: Building World Bible
✓ 📝 Step 4/9: Creating outline
✓ 🎬 Step 5/9: Generating scenes
✓ 📚 Step 6/9: Assembling story
✓ ✅ Step 7/9: Validating
✓ ✓  Step 8/9: No repairs needed
✓ 📤 Step 9/9: Exporting final story

============================================================
✨ StoryForge Pipeline Complete!
============================================================

📖 Story: Code of Love
   From: Romeo and Juliet → rival AI research labs

📊 Stats:
   - Scenes: 5
   - Words: 2216
   - Repairs: 0

✅ Validation: APPROVED
   Scores:
     ✓ Thematic Fidelity: 4/5
     ✓ Coherence: 4/5
     ✓ Copy Risk: 4/5
     ✓ Cultural Sensitivity: 5/5
     ✓ Overall Readiness: 4/5

📁 Output files:
   - outputs\run_20260108_105953\story.txt
   - outputs\run_20260108_105953\story.pdf
```

**Generated World Bible (excerpt):**
```json
{
  "title": "Code of Love",
  "setting": "New Techon, a sprawling metropolis where AI research labs compete...",
  "character_mappings": [
    {
      "original_name": "Romeo",
      "new_name": "Axel Rodriguez",
      "role": "Lead AI researcher at NovaSpire Labs",
      "key_traits": ["passionate", "brilliant", "impulsive"]
    },
    {
      "original_name": "Juliet",
      "new_name": "Lena Kim",
      "role": "Chief scientist at Eclipse AI",
      "key_traits": ["intelligent", "determined", "compassionate"]
    }
  ]
}
```

**Generated Story (excerpt):**
> The neon glow of New Techon's skyline reflected off the rain-slicked streets as Axel Rodriguez stepped out of NovaSpire Labs. His mind raced with the day's breakthroughs—the quantum neural network was finally stable. But tonight wasn't about algorithms...
>
> Across the city, in the gleaming towers of Eclipse AI, Lena Kim watched the same rain fall. Their labs were rivals, locked in a bitter race for AGI supremacy. But when their eyes met at the underground tech conference last month, something had shifted...

**Validation Report:**
```json
{
  "scores": {
    "thematic_fidelity": 4,
    "coherence": 4,
    "copy_risk": 4,
    "cultural_sensitivity": 5,
    "overall_readiness": 4
  },
  "decision": "approved",
  "num_issues": 0
}
```

---

## 🔧 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `No API keys found` | Create `.env` file with `GROQ_API_KEY_1=your-key` |
| `spaCy model not found` | Run `python -m spacy download en_core_web_sm` |
| `Rate limit exceeded` | Add more API keys to `.env` (supports up to 14 Groq keys) |
| `Validation keeps failing` | Check `validation_log.json` for specific issues |
| `ImportError: torch` | Ensure PyTorch is installed: `pip install torch` |

### Debug Mode

Enable detailed logging by checking the validation log:
```bash
cat outputs/run_*/validation_log.json
```

### Dry Run Testing

Always test with dry run first:
```bash
python run.py --dry-run --source_title "Test" --transform "test"
```

---

## 📊 Technical Specifications

### Performance Benchmarks

| Metric | Value |
|--------|-------|
| Average generation time | 2-5 minutes |
| Tokens per story | ~3,000-5,000 |
| API calls per run | 8-15 (varies by repair needs) |
| Supported concurrent keys | Up to 20 |

### System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| Python | 3.10 | 3.11+ |
| RAM | 4 GB | 8 GB |
| Storage | 500 MB | 1 GB |
| Network | Required | Fast connection |

### Model Specifications

| Component | Model | Provider |
|-----------|-------|----------|
| Text Generation | llama-3.3-70b-versatile | Groq |
| Fallback Generation | Qwen2.5-72B-Instruct | HuggingFace |
| Embeddings | all-MiniLM-L6-v2 | sentence-transformers |
| NER | en_core_web_sm | spaCy |

---

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- Built with [LangGraph](https://langchain.com) architectural patterns
- Powered by [Groq](https://groq.com) for ultra-fast inference
- NER by [spaCy](https://spacy.io)
- Embeddings by [sentence-transformers](https://www.sbert.net)

---

<div align="center">

**Built with ❤️ for creative AI storytelling**

[⬆ Back to Top](#-storyforge)

</div>
