# RAG System

## Overview

This repository implements a production-oriented Retrieval-Augmented Generation (RAG) system in Python.

Architecture flow:

- PDF ingestion using PyMuPDF
- Text preprocessing and normalization
- Chunking with fixed overlap and recursive segmentation
- Embedding generation using interchangeable models
- FAISS vector store for dense retrieval
- Redis store for chunk metadata and source citations
- BM25 sparse retrieval and dense retrieval fusion via RRF
- Context construction with duplicate removal and citation assembly
- Prompt engineering for grounding answers
- LLM integration for answer generation

System diagram:

```text
PDF files
   |
   v
PyMuPDF extraction -> preprocessor -> chunker -> embeddings
   |                                 \
   v                                  > FAISS vector store
  Redis metadata store <-------------/

User query -> query preprocessor -> embedding ->
   BM25 retriever + dense retriever -> RRF fusion ->
   context builder -> prompt template -> LLM -> final answer
```

## Key components

- `pdf_ingestion/` - PDF extraction, preprocessing, and chunking
- `embeddings/` - Embedding model abstraction
- `storage/` - FAISS and Redis storage wrappers
- `retrieval/` - BM25, dense retrieval, and hybrid fusion
- `context/` - Context assembly and windowing
- `prompt/` - Structured prompt templates
- `llm/` - Pluggable LLM generation
- `rag_system.py` - End-to-end pipeline orchestration
- `main.py` - CLI entrypoint

## Usage

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Place PDFs under `data/pdfs/`.

3. Build the index:

```bash
python main.py --build
```

4. Query the system:

```bash
python main.py --query "What is the main topic of the document?"
```

## Configuration

Configuration values can be overridden via environment variables:

- `RAG_PDF_FOLDER`
- `RAG_FAISS_INDEX_PATH`
- `RAG_REDIS_HOST`
- `RAG_REDIS_PORT`
- `RAG_EMBEDDING_MODEL`
- `RAG_LLM_MODEL`
- `RAG_CHUNK_SIZE`
- `RAG_CHUNK_OVERLAP`
- `RAG_TOP_K`
- `RAG_MAX_CONTEXT_TOKENS`

## Deployment recommendations

- Run Redis in a separate service or container.
- Use FAISS index backed by disk and rebuild only when documents change.
- Choose a GPU-enabled LLM for production throughput.
- Keep the embedding model and LLM configurable for future model swaps.
- Add reranking or rerankers as a downstream extension.

## Sample code

```python
from rag_system import RAGPipeline

pipeline = RAGPipeline()
pipeline.build_index()
answer = pipeline.answer_query("Explain the most relevant point.")
print(answer["answer"])
```
