"""
Retriever Node
==============
Optional RAG component that retrieves relevant snippets from a corpus.
Uses FAISS for efficient similarity search.
"""

from pathlib import Path
from typing import Dict, Any, List

from src import config
from src.state_manager import save_state
from src.models_wrapper import embed_text, embed_texts, create_faiss_index, vector_search
from src.utils import log, read_file


def run_retriever_node(state: Dict[str, Any], enable_rag: bool = True) -> Dict[str, Any]:
    """
    Retrieve relevant snippets from corpus for context.
    
    This is optional - if no corpus exists or RAG is disabled,
    the pipeline continues without retrieved snippets.
    
    Args:
        state: Current pipeline state
        enable_rag: Whether to enable RAG retrieval
    
    Returns:
        Updated state with retrieved_snippets
    """
    log({"event": "retriever_node_start", "rag_enabled": enable_rag})
    
    if not enable_rag:
        state["retrieved_snippets"] = []
        save_state(state, "retriever")
        log({"event": "retriever_node_skip", "reason": "RAG disabled"})
        return state
    
    # Check if corpus exists
    corpus_dir = config.CORPUS_DIR
    if not corpus_dir.exists() or not any(corpus_dir.iterdir()):
        state["retrieved_snippets"] = []
        save_state(state, "retriever")
        log({"event": "retriever_node_skip", "reason": "No corpus found"})
        return state
    
    # Load corpus documents
    corpus_texts = load_corpus(corpus_dir)
    
    if not corpus_texts:
        state["retrieved_snippets"] = []
        save_state(state, "retriever")
        return state
    
    # Create embeddings for corpus
    corpus_embeddings = embed_texts(corpus_texts)
    
    if not corpus_embeddings:
        state["retrieved_snippets"] = []
        save_state(state, "retriever")
        log({"event": "retriever_node_error", "reason": "Failed to embed corpus"})
        return state
    
    # Create FAISS index
    index = create_faiss_index(corpus_embeddings)
    
    # Create query from source + transform
    query = f"{state['input']['source_title']} {state['input']['transform_setting']}"
    query_embedding = embed_text(query)
    
    # Search for relevant snippets
    results = vector_search(index, query_embedding, corpus_texts, k=config.RAG_TOP_K)
    
    # Store results in state
    state["retrieved_snippets"] = results
    
    save_state(state, "retriever")
    
    log({
        "event": "retriever_node_complete",
        "num_snippets": len(results),
        "top_score": results[0]["score"] if results else 0
    })
    
    return state


def load_corpus(corpus_dir: Path) -> List[str]:
    """
    Load all text files from corpus directory.
    Each file is treated as one document for retrieval.
    """
    texts = []
    
    for file_path in corpus_dir.glob("*.txt"):
        content = read_file(str(file_path))
        if content.strip():
            # Split large documents into chunks for better retrieval
            chunks = chunk_text(content, max_words=200)
            texts.extend(chunks)
    
    # Also load any JSON files (might have structured examples)
    for file_path in corpus_dir.glob("*.json"):
        content = read_file(str(file_path))
        if content.strip():
            texts.append(content[:1000])  # Limit JSON size
    
    log({"event": "corpus_loaded", "num_chunks": len(texts)})
    return texts


def chunk_text(text: str, max_words: int = 200) -> List[str]:
    """
    Split text into chunks of roughly max_words size.
    Tries to split at paragraph boundaries.
    """
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    
    chunks = []
    current_chunk = []
    current_word_count = 0
    
    for para in paragraphs:
        para_words = len(para.split())
        
        if current_word_count + para_words > max_words and current_chunk:
            chunks.append('\n\n'.join(current_chunk))
            current_chunk = [para]
            current_word_count = para_words
        else:
            current_chunk.append(para)
            current_word_count += para_words
    
    if current_chunk:
        chunks.append('\n\n'.join(current_chunk))
    
    return chunks


def format_refs_for_prompt(snippets: List[Dict], max_refs: int = 3) -> str:
    """
    Format retrieved snippets for inclusion in prompts.
    Labels them REF_1, REF_2, etc as specified.
    """
    if not snippets:
        return "[No reference snippets available]"
    
    formatted = []
    for i, snippet in enumerate(snippets[:max_refs]):
        formatted.append(f"REF_{i+1}: {snippet['text'][:500]}...")
    
    return "\n\n".join(formatted)
