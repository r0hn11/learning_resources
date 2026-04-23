# RAG and Grounding

> *Cross-references: [[06_large_language_models]], [[09_prompt_engineering]], [[14_ai_agents_and_tool_use]], [[15_embeddings_and_vector_databases]]*

## Overview

Retrieval-Augmented Generation (RAG) is a technique that enhances language model outputs by dynamically retrieving relevant information from an external knowledge base and incorporating it into the model's context before generating a response. It is the most widely deployed pattern for enterprise generative AI applications, addressing the fundamental limitations of parametric knowledge stored in model weights: stale information, hallucination under uncertainty, and inability to cite specific sources.

The architectural insight is clean: language models excel at synthesis, reasoning, and generation; databases excel at storage, retrieval, and consistency. RAG combines both strengths. The model need not memorize every fact — it retrieves relevant facts on demand and generates informed responses from that retrieved context. This also provides a crucial engineering property: the knowledge base can be updated without retraining the model.

RAG has evolved significantly from its introduction (Lewis et al., 2020). The naive retrieve-then-read pipeline has been augmented with query understanding, query transformation, hybrid search, re-ranking, contextual compression, multi-hop retrieval, and agentic retrieval loops. Production RAG systems are sophisticated pipelines with many components that must be tuned and evaluated as a system, not just as individual parts. The quality of a RAG system is often determined more by retrieval quality than by the language model used for generation.

## Core RAG Architecture

The canonical RAG pipeline:

```
1. User Query → Query Embedding (embedding model)
2. Query Embedding → Vector Search (top-k nearest neighbors in vector DB)
3. Retrieved Documents → Context Assembly (with the original query)
4. Context + Query → Language Model → Generated Response
```

### Document Ingestion Pipeline (Offline)

Before RAG can retrieve, documents must be processed and indexed:

```
Raw Documents (PDF, Word, HTML, Markdown, DB records)
  ↓ [Document Loader]
Parsed Text
  ↓ [Text Splitter / Chunker]
Chunks (sized appropriately for embedding model)
  ↓ [Embedding Model]
Vector Embeddings
  ↓ [Vector Database + Metadata Index]
Searchable Index
```

Each step introduces failure modes that degrade downstream retrieval quality. PDF parsing is notoriously unreliable (columns, tables, figures). Chunking strategy dramatically affects recall. Embedding model choice determines semantic search quality. These are engineering problems that require systematic testing and optimization.

### Query Processing (Online)

```
User Query
  ↓ [Query Analysis] → intent classification, entity extraction
  ↓ [Query Transformation] → rewriting, expansion, decomposition
  ↓ [Retrieval] → vector search, keyword search, hybrid
  ↓ [Re-ranking] → cross-encoder re-scoring
  ↓ [Context Assembly] → filtering, deduplication, ordering
  ↓ [Generation] → LLM with retrieved context
  ↓ [Post-processing] → citation extraction, fact-checking
```

## Why RAG Matters

RAG addresses four fundamental limitations of parametric LLM knowledge:

**Hallucination reduction**: When a model's parametric knowledge is insufficient or uncertain, it tends to hallucinate plausible-sounding but incorrect information. RAG grounds responses in retrieved documents — the model has explicit text to work from rather than relying on imprecise memory.

**Knowledge freshness**: Model weights encode knowledge from training time. Information from after the training cutoff does not exist in the model's parametric memory. External knowledge bases can be updated continuously — no retraining required.

**Domain specificity and proprietary knowledge**: Internal documents, product specifications, customer data, and regulatory requirements that were never in the training data can be made available through RAG without fine-tuning.

**Source attribution and verifiability**: RAG enables responses to cite specific source documents, enabling users to verify claims and auditors to trace AI decisions. Essential for regulated industries (finance, healthcare, legal) and for building user trust.

**Cost efficiency**: RAG is substantially cheaper than fine-tuning for injecting knowledge that changes over time or is highly domain-specific. A fine-tuned model requires retraining every time knowledge changes; a RAG knowledge base can be updated incrementally.

## Chunking Strategies

The quality of chunking is often the biggest determinant of RAG system performance. Chunks that are too large have low retrieval precision (retrieved chunks contain much irrelevant text); chunks that are too small lose context needed for coherent answers.

**Fixed-size chunking**: Split text at every N characters/tokens with an overlap of M tokens. Simple, fast, but semantically blind — may split mid-sentence or mid-concept. Overlap (typically 10-20% of chunk size) reduces boundary artifacts.

**Sentence/paragraph splitting**: Split at natural language boundaries (sentence ends, paragraph breaks). Produces semantically coherent chunks at the cost of variable size. Generally superior to fixed-size for prose documents.

**Recursive splitting**: Apply a hierarchy of splitters — try to split on double newlines first, then single newlines, then sentences, then words. Respects document structure while staying within token limits.

**Semantic chunking**: Embed consecutive sentence pairs and split where the cosine similarity drops significantly, indicating a topic transition. Produces topically coherent chunks at the cost of computational overhead.

**Document-specific strategies**:
- Code: split on function/class boundaries
- Legal documents: split on section/clause boundaries
- Tables: keep table rows together; optionally serialize to text with column headers repeated
- Q&A format: keep question-answer pairs together

**Parent-child chunking**: Create small chunks (256 tokens) for high-precision retrieval, but store parent chunks (1024 tokens) in a separate store. At retrieval time, retrieve small chunks for precision, then return the parent context for completeness. Used in LangChain's ParentDocumentRetriever.

**Optimal chunk size**: Typically 256-1024 tokens for embedding. The optimal value depends on: embedding model context length, query length, and task (question answering vs. summarization). Empirical testing with your specific dataset is required.

## Retrieval Strategies

### Dense Retrieval (Vector Search)

Embed the query with the same model used to embed documents. Search the vector database for the k nearest neighbors by cosine similarity. Captures semantic meaning: "cardiovascular disease" and "heart condition" retrieve similar documents.

**Limitations**: Dense retrieval struggles with exact keyword matching, rare terms, proper nouns, and highly specific numerical values. A medical question about "aspirin 325mg dosing" may fail to retrieve documents with "acetylsalicylic acid 325mg" despite being semantically equivalent at the token level.

### Sparse Retrieval (Keyword Search / BM25)

TF-IDF or BM25 weighting for traditional keyword search. Exact and near-exact term matching. Excellent for proper nouns, product codes, specific terminology, and short queries with distinctive keywords.

**BM25**: Probabilistic relevance model that extends TF-IDF with document length normalization and saturation of term frequency. The standard baseline for keyword retrieval.

### Hybrid Search (Dense + Sparse)

Combine dense and sparse retrieval signals for best results — the standard for production RAG:

```python
dense_results = vector_db.search(query_embedding, top_k=20)
sparse_results = bm25_index.search(query_text, top_k=20)
hybrid_results = reciprocal_rank_fusion(dense_results, sparse_results)
# or weighted combination of scores
```

**Reciprocal Rank Fusion (RRF)**: Combine ranked lists by computing `1/(rank + k)` for each document in each list and summing. Simple, parameter-free, robust to different score scales.

Hybrid search consistently outperforms either dense or sparse retrieval alone across most benchmarks and use cases.

### Re-ranking

After initial retrieval (fast but imprecise), apply a more expensive but more accurate re-ranking model to re-score the top-k candidates:

**Cross-encoder re-rankers**: Process the (query, document) pair jointly in a single forward pass, producing a relevance score. Much more accurate than bi-encoder retrieval (which processes query and document separately) but too slow for large-scale retrieval. Used as a second stage: retrieve top 50, re-rank, return top 5.

Popular re-ranking models: Cohere Rerank, BGE Reranker, cross-encoder/ms-marco-MiniLM models.

**LLM re-ranking**: Use an LLM to score relevance with a prompt. More expensive but can incorporate complex relevance criteria.

## Query Transformation

Transforming the user's query before retrieval often dramatically improves recall:

**Query rewriting**: Rephrase the query for better retrieval. "What's our refund policy?" → "product return and refund policy terms and conditions." Addresses differences in language between user queries and document language.

**HyDE (Hypothetical Document Embedding)**: Generate a hypothetical answer to the query using an LLM, then embed the hypothetical answer as the query vector. The hypothetical answer's language often better matches the document space than the original question. Works surprisingly well despite using a hallucinated document.

**Query expansion**: Generate alternative formulations, synonyms, and related terms. Embed each separately and merge results. Increases recall at some cost to precision.

**Sub-question decomposition**: Break complex multi-part questions into atomic sub-questions. Retrieve separately for each sub-question. Critical for multi-hop reasoning: "What is the population of the city where the CEO of [company] was born?" requires decomposing into (1) who is the CEO, (2) where were they born, (3) what is the population of that city.

**Step-back prompting**: For specific questions, first retrieve for a more general version. "What caused the 2023 SVB bank failure?" → first retrieve for "bank failure causes and risk factors," then for the specific event.

## Advanced RAG Patterns

### Agentic RAG

The model iteratively decides when and what to retrieve rather than performing a single fixed retrieval:

1. Read user query
2. Decide: is more information needed? What information?
3. Execute targeted retrieval
4. Read retrieved documents
5. Decide: sufficient to answer? If not, refine query and retrieve again
6. Generate final response from accumulated context

More expensive (multiple LLM calls) but handles complex queries that require multiple rounds of information gathering.

### Graph RAG (Microsoft)

Build a knowledge graph from the document corpus: extract entities and relationships, create a graph database. At query time, combine vector search (for local semantic retrieval) with graph traversal (for global contextual understanding and multi-hop reasoning).

Graph RAG excels at: queries requiring synthesis across many documents, understanding entity relationships, and global summarization tasks where local vector search is insufficient.

### Self-RAG

Train the model to generate reflection tokens: `[Retrieve]` (whether to retrieve), `[IsRel]` (whether retrieved docs are relevant), `[IsSup]` (whether the generation is supported by retrieved docs), `[IsUse]` (whether the response is useful). The model self-evaluates the need for retrieval and the quality of its own outputs.

### Corrective RAG (CRAG)

Evaluate retrieval quality explicitly. If retrieved documents are assessed as "ambiguous" or "incorrect" for the query, fall back to web search to supplement local knowledge. Robustness to gaps in the local knowledge base.

## Contextual Compression

Retrieved documents often contain relevant sections plus irrelevant background. Contextual compression extracts only the relevant portions before including them in the LLM's context, reducing noise and token usage:

```python
# Retrieve full document
retrieved_docs = vector_db.search(query, top_k=5)

# Compress to relevant excerpts
for doc in retrieved_docs:
    relevant_portion = llm.extract_relevant(query, doc.content)
    # Only include relevant_portion in context, not full doc
```

## Implementation: Real-World Scenarios

### 1. Enterprise Knowledge Base Q&A System

```python
"""
Production enterprise knowledge base RAG system.
Implements: hybrid search, re-ranking, context compression, citation extraction.
Designed for internal knowledge management (HR policies, technical docs, SOPs).
"""
import anthropic
import json
from dataclasses import dataclass
from typing import Optional

client = anthropic.Anthropic()


@dataclass
class Document:
    doc_id: str
    title: str
    content: str
    source: str
    last_updated: str
    metadata: dict


@dataclass
class RAGResponse:
    answer: str
    citations: list[dict]
    confidence: float
    retrieved_doc_ids: list[str]
    can_answer: bool
    follow_up_questions: list[str]


# Simulated vector DB interface — replace with Pinecone/Weaviate/Qdrant in production
class SimpleVectorDB:
    def __init__(self):
        self.documents: list[Document] = []

    def add_document(self, doc: Document):
        self.documents.append(doc)

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        """Placeholder — implement with actual embedding-based search."""
        # In production: embed query, cosine similarity search
        return self.documents[:top_k]


def transform_query_for_retrieval(
    query: str,
    conversation_history: list[dict] = None,
) -> list[str]:
    """
    Generate multiple query variants for better retrieval coverage.
    Handles query rewriting, expansion, and decontextualization.
    """
    history_context = ""
    if conversation_history:
        history_context = f"\nConversation history:\n{json.dumps(conversation_history[-3:])}"

    prompt = f"""Transform this user query for document retrieval.

<query>{query}</query>
{history_context}

Generate 3 search query variants optimized for document retrieval:
1. Keyword-focused (BM25): key terms, synonyms, related concepts
2. Semantically expanded: broader context, related topics
3. Decontextualized: if this is a follow-up, make it standalone

Return JSON:
{{
  "original": "{query}",
  "keyword_query": "<for BM25 search>",
  "semantic_query": "<for dense retrieval>",
  "standalone_query": "<full standalone version>"
}}"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}]
    )

    return json.loads(response.content[0].text)


def compress_and_extract_relevant(
    query: str,
    document: Document,
    max_chars: int = 800,
) -> Optional[str]:
    """
    Extract only the relevant portion of a document for the query.
    Returns None if document is not relevant to the query.
    """
    if len(document.content) <= max_chars:
        return document.content  # Short enough to use as-is

    prompt = f"""Extract only the portions of this document relevant to the query.
If nothing is relevant, return null.
Maximum {max_chars} characters.

<query>{query}</query>
<document title="{document.title}">{document.content[:3000]}</document>

Return JSON: {{"relevant_excerpt": "<extracted relevant text or null>", "is_relevant": <true|false>}}"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )

    result = json.loads(response.content[0].text)
    return result.get("relevant_excerpt") if result.get("is_relevant") else None


def generate_grounded_answer(
    query: str,
    retrieved_docs: list[Document],
    compressed_contents: dict[str, str],
) -> RAGResponse:
    """
    Generate a grounded, cited answer from retrieved documents.
    """
    if not any(compressed_contents.values()):
        return RAGResponse(
            answer="I don't have information about this topic in my knowledge base.",
            citations=[],
            confidence=0.0,
            retrieved_doc_ids=[],
            can_answer=False,
            follow_up_questions=[],
        )

    # Build context from compressed relevant excerpts
    context_parts = []
    for doc in retrieved_docs:
        content = compressed_contents.get(doc.doc_id)
        if content:
            context_parts.append(
                f"<source id='{doc.doc_id}' title='{doc.title}' updated='{doc.last_updated}'>\n{content}\n</source>"
            )

    context = "\n\n".join(context_parts)

    system = """You are a precise knowledge base assistant.
Answer questions strictly based on the provided sources.
Every factual claim must be supported by a cited source.
If the sources don't fully answer the question, acknowledge the gap explicitly."""

    prompt = f"""<sources>
{context}
</sources>

<question>{query}</question>

Provide a complete, accurate answer with citations. Return JSON:
{{
  "answer": "<comprehensive answer with inline citations using [source_id] format>",
  "citations": [
    {{"source_id": "<doc_id>", "excerpt": "<supporting text max 100 chars>", "claim": "<what this supports>"}}
  ],
  "confidence": <0.0-1.0>,
  "can_answer": <true|false>,
  "gaps": ["<information that would be helpful but is missing>"],
  "follow_up_questions": ["<related question the knowledge base could answer>"]
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": prompt}]
    )

    data = json.loads(response.content[0].text)

    return RAGResponse(
        answer=data["answer"],
        citations=data.get("citations", []),
        confidence=data.get("confidence", 0.0),
        retrieved_doc_ids=[d.doc_id for d in retrieved_docs],
        can_answer=data.get("can_answer", False),
        follow_up_questions=data.get("follow_up_questions", []),
    )


def full_rag_pipeline(
    query: str,
    vector_db: SimpleVectorDB,
    conversation_history: list[dict] = None,
    top_k_retrieve: int = 10,
    top_k_final: int = 5,
) -> RAGResponse:
    """Full RAG pipeline: query transform → retrieve → compress → generate."""

    # Step 1: Query transformation
    query_variants = transform_query_for_retrieval(query, conversation_history)

    # Step 2: Retrieval (in production: run all variants, merge, deduplicate)
    retrieved = vector_db.search(query_variants.get("semantic_query", query), top_k=top_k_retrieve)

    # Step 3: Contextual compression
    compressed = {}
    for doc in retrieved:
        compressed[doc.doc_id] = compress_and_extract_relevant(query, doc)

    # Step 4: Filter to documents with relevant content
    relevant_docs = [d for d in retrieved if compressed.get(d.doc_id)][:top_k_final]

    # Step 5: Grounded generation
    return generate_grounded_answer(query, relevant_docs, compressed)
```

### 2. Multi-Document Research Synthesis

```python
"""
Synthesize findings across multiple documents for research and due diligence.
Implements hierarchical RAG for handling large document sets that exceed
the context window when combined.
"""
import anthropic
import json
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class DocumentSummary:
    doc_id: str
    title: str
    key_facts: list[str]
    relevant_to_query: bool
    relevance_score: float


def summarize_document_for_synthesis(
    document_content: str,
    research_question: str,
    doc_title: str = "Unknown",
) -> DocumentSummary:
    """
    Create a targeted summary of a document focused on the research question.
    Used for first-pass processing of large document sets.
    """
    prompt = f"""Analyze this document in relation to the research question.

<research_question>{research_question}</research_question>
<document title="{doc_title}">{document_content[:6000]}</document>

Return JSON:
{{
  "relevant_to_question": <true|false>,
  "relevance_score": <0.0-1.0>,
  "key_facts": ["<fact 1 relevant to research question>", "<fact 2>", "<fact 3>"],
  "supporting_evidence": ["<direct quotes or paraphrases supporting key facts>"],
  "contradicting_evidence": ["<any evidence that contradicts or complicates the question>"],
  "data_gaps": ["<relevant information this document does not address>"]
}}"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=768,
        messages=[{"role": "user", "content": prompt}]
    )

    data = json.loads(response.content[0].text)

    return DocumentSummary(
        doc_id=doc_title.replace(" ", "_").lower(),
        title=doc_title,
        key_facts=data.get("key_facts", []),
        relevant_to_query=data.get("relevant_to_question", False),
        relevance_score=data.get("relevance_score", 0.0),
    )


def synthesize_research_findings(
    research_question: str,
    document_summaries: list[DocumentSummary],
) -> dict:
    """
    Synthesize findings from multiple document summaries into a coherent research response.
    Second pass of hierarchical RAG: synthesize compressed document summaries.
    """
    relevant_summaries = [s for s in document_summaries if s.relevant_to_query]

    if not relevant_summaries:
        return {"synthesis": "No relevant documents found.", "confidence": 0.0}

    summaries_text = json.dumps([
        {"title": s.title, "key_facts": s.key_facts, "relevance": s.relevance_score}
        for s in sorted(relevant_summaries, key=lambda x: x.relevance_score, reverse=True)
    ], indent=2)

    prompt = f"""Synthesize research findings to answer the question.

<research_question>{research_question}</research_question>

<document_summaries>
{summaries_text}
</document_summaries>

Provide a comprehensive synthesis. Return JSON:
{{
  "synthesis": "<comprehensive answer synthesizing all documents>",
  "key_conclusions": ["<conclusion 1>", "<conclusion 2>"],
  "evidence_strength": "<strong|moderate|weak|conflicting>",
  "areas_of_agreement": ["<point where multiple sources agree>"],
  "areas_of_disagreement": ["<point where sources conflict>"],
  "gaps_in_evidence": ["<important aspect not addressed by available documents>"],
  "confidence": <0.0-1.0>,
  "recommended_additional_sources": ["<type of source that would strengthen this research>"]
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}]
    )

    return json.loads(response.content[0].text)
```

## Notes and Gaps

- **Embedding model evaluation**: The source mentions embedding models but doesn't cover how to evaluate and select them for specific domains. MTEB (Massive Text Embedding Benchmark) is the standard evaluation suite. Fine-tuning embedding models for domain-specific retrieval can provide significant gains.
- **Semantic caching**: Caching LLM responses for semantically similar queries (using embedding similarity to match cached responses) can reduce API costs 30-70% in production. Not mentioned in source.
- **Hybrid search implementation details**: The specific implementation of RRF, the choice of BM25 parameters (k1, b), and when to prefer which retrieval mode are important practical details.
- **Evaluation of RAG systems**: RAGAS (Retrieval Augmented Generation Assessment) framework for measuring faithfulness, answer relevance, context recall, and context precision. Essential for production monitoring.
- **RAG for structured data**: Querying databases and spreadsheets via natural language (text-to-SQL, text-to-pandas) is a related pattern with distinct implementation requirements.
- **Metadata filtering**: Using document metadata (date, author, department, document type) to pre-filter the search space before embedding search — critical for access control and relevance in enterprise settings.

## See Also

- [[06_large_language_models]]
- [[09_prompt_engineering]]
- [[14_ai_agents_and_tool_use]]
- [[15_embeddings_and_vector_databases]]
- [[16_model_evaluation_and_benchmarks]]
- [[17_mlops_and_deployment]]

---

## Hybrid Search

The existing section introduces hybrid search at the concept level. This section covers the implementation mechanics of combining dense and sparse retrieval, including Reciprocal Rank Fusion and production integration with LanceDB/Qdrant.

### Dense + Sparse: Why Neither Alone Suffices

**Dense retrieval** (embedding similarity) captures semantic relationships but struggles with: rare proper nouns ("Schrödinger's cat experiment at CERN 2023"), exact version numbers ("PyTorch 2.3.1 release notes"), product codes ("SKU-X88-42C"), and specific numerical values. The embedding space maps meaning, not exact character sequences.

**Sparse retrieval** (BM25/TF-IDF) excels at exact term matching but fails with paraphrasing, synonyms, and semantic equivalence: "cardiovascular disease" and "heart condition" are orthogonal in TF-IDF space despite identical medical meaning.

Hybrid search combines both signals. The empirical result is robust: hybrid retrieval outperforms either method alone on virtually all retrieval benchmarks and across query types.

### Reciprocal Rank Fusion (RRF)

RRF (Cormack et al., 2009) merges ranked result lists without requiring score normalization. Given k ranked lists, the RRF score for document d is:

```
RRF_score(d) = Σ_{i=1..k} 1 / (rank_i(d) + K)
```

Where `rank_i(d)` is document d's rank in list i (1-indexed), and `K` is a constant (typically 60) that dampens the influence of top-ranked documents and prevents outlier behavior. If a document does not appear in list i, it contributes 0 to that term.

RRF is parameter-free (K is not tuned per query), robust to different score scales between dense and sparse retrievers, and consistently outperforms weighted score combination in practice.

```python
from dataclasses import dataclass
from typing import Optional

@dataclass
class RetrievalResult:
    doc_id: str
    content: str
    score: float
    source: str  # "dense", "sparse", or "hybrid"


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],   # each list is ordered doc_ids
    K: int = 60,
) -> list[tuple[str, float]]:
    """
    Merge multiple ranked lists using Reciprocal Rank Fusion.
    Returns list of (doc_id, rrf_score) sorted descending.
    """
    scores: dict[str, float] = {}
    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank + K)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search_pipeline(
    query: str,
    dense_index,    # vector DB client (Qdrant, LanceDB, Pinecone, etc.)
    sparse_index,   # BM25 index (bm25s, rank_bm25, Elasticsearch, etc.)
    embedding_fn,   # callable: str -> list[float]
    top_k_each: int = 20,
    top_k_final: int = 5,
    K: int = 60,
) -> list[RetrievalResult]:
    """
    Hybrid search: retrieve from dense and sparse indices, fuse with RRF.
    """
    # Dense retrieval
    query_embedding = embedding_fn(query)
    dense_hits = dense_index.search(query_embedding, limit=top_k_each)
    dense_ids = [hit.id for hit in dense_hits]

    # Sparse retrieval (BM25)
    sparse_hits = sparse_index.search(query, k=top_k_each)
    sparse_ids = [hit.doc_id for hit in sparse_hits]

    # Fuse rankings
    fused = reciprocal_rank_fusion([dense_ids, sparse_ids], K=K)

    # Build result objects
    doc_store = {**{h.id: h for h in dense_hits}, **{h.doc_id: h for h in sparse_hits}}
    results = []
    for doc_id, rrf_score in fused[:top_k_final]:
        doc = doc_store.get(doc_id)
        results.append(RetrievalResult(
            doc_id=doc_id,
            content=getattr(doc, "content", ""),
            score=rrf_score,
            source="hybrid",
        ))
    return results


# --- Qdrant hybrid search example ---
# Qdrant supports sparse vectors natively (SPLADE, BM42)

def qdrant_hybrid_search(
    client,           # qdrant_client.QdrantClient
    collection_name: str,
    query: str,
    dense_embedding: list[float],
    sparse_indices: list[int],    # from a sparse encoder like SPLADE
    sparse_values: list[float],
    limit: int = 5,
) -> list[dict]:
    """
    Qdrant's native hybrid search with dense + sparse vectors + RRF fusion.
    Requires Qdrant >= 1.7 with sparse vector support enabled.
    """
    from qdrant_client.models import (
        NamedVector, NamedSparseVector, SparseVector, SearchRequest, Prefetch
    )

    # Qdrant handles RRF fusion server-side with the query API
    results = client.query_points(
        collection_name=collection_name,
        prefetch=[
            Prefetch(
                query=dense_embedding,
                using="dense",
                limit=20,
            ),
            Prefetch(
                query=SparseVector(indices=sparse_indices, values=sparse_values),
                using="sparse",
                limit=20,
            ),
        ],
        query={"fusion": "rrf"},   # Qdrant applies RRF server-side
        limit=limit,
    )
    return [{"id": r.id, "score": r.score, "payload": r.payload}
            for r in results.points]
```

---

## Semantic Caching

Semantic caching reduces LLM API costs by serving cached responses to semantically equivalent queries without making a new API call. Unlike exact-match caching (which misses paraphrase variations), semantic caching uses embedding similarity to detect when a new query is "close enough" to a previously answered query that the cached response is still valid.

### Threshold-Based Hit Detection

The cache stores (query_embedding, response) pairs. For each incoming query:
1. Embed the query
2. Compute cosine similarity against all cached query embeddings
3. If best similarity ≥ threshold (typically 0.90-0.95): return the cached response
4. Otherwise: call the LLM, cache the result

**Threshold selection** is the critical engineering decision:
- Too high (0.98): Cache misses on semantically equivalent paraphrases; low hit rate
- Too low (0.80): Cache hits on semantically different questions; incorrect responses served
- Typical production: 0.90-0.93 for FAQ-style queries; 0.95+ for factual lookups; lower thresholds only for domains with very narrow query distributions

**Context sensitivity**: The same question can have different correct answers in different contexts (user's location, date, account status). Semantic cache entries should be scoped by context identifiers — the cache key is effectively `(context_hash, query_embedding)`.

### GPTCache Architecture

GPTCache is an open-source semantic cache framework with a modular architecture:

```
Incoming Query
  ↓ [Pre-processor] → query normalization, PII redaction
  ↓ [Embedding Generator] → vectorize query
  ↓ [Cache Storage] → check similarity index (FAISS, Milvus, Redis)
  ↓ if HIT: [Post-processor] → return cached response
  ↓ if MISS: [LLM] → generate response
  ↓ [Cache Eviction] → LRU, LFU, or TTL-based eviction
  ↓ [Cache Writer] → store (embedding, response) pair
```

```python
import json
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import faiss

@dataclass
class CacheEntry:
    query: str
    response: str
    embedding: np.ndarray
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    hit_count: int = 0
    context_key: str = ""    # scope cache entries by user/session/context


class SemanticCache:
    """
    Production-grade semantic cache using FAISS for fast similarity search.
    Supports: TTL expiration, LRU eviction, context scoping, hit rate tracking.
    """
    def __init__(
        self,
        embedding_dim: int = 1536,
        similarity_threshold: float = 0.92,
        max_entries: int = 10_000,
        ttl_seconds: int = 3600,
    ):
        self.threshold = similarity_threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds

        # FAISS index for fast ANN search over cached embeddings
        self.index = faiss.IndexFlatIP(embedding_dim)  # Inner product (cosine on normalized vecs)
        self.entries: list[CacheEntry] = []

        # Stats
        self.hits = 0
        self.misses = 0

    def _normalize(self, embedding: np.ndarray) -> np.ndarray:
        """L2-normalize for cosine similarity via inner product."""
        norm = np.linalg.norm(embedding)
        return embedding / (norm + 1e-10)

    def get(self, query_embedding: np.ndarray,
            context_key: str = "") -> Optional[str]:
        """
        Look up query in cache. Returns cached response or None.
        Filters by context_key and TTL.
        """
        if len(self.entries) == 0:
            self.misses += 1
            return None

        norm_emb = self._normalize(query_embedding).reshape(1, -1).astype(np.float32)
        similarities, indices = self.index.search(norm_emb, k=min(10, len(self.entries)))

        now = time.time()
        for sim, idx in zip(similarities[0], indices[0]):
            if idx < 0 or idx >= len(self.entries):
                continue
            entry = self.entries[idx]

            # Check: context match, TTL, similarity threshold
            if (entry.context_key == context_key
                    and (now - entry.created_at) < self.ttl_seconds
                    and float(sim) >= self.threshold):
                entry.hit_count += 1
                entry.last_accessed = now
                self.hits += 1
                return entry.response

        self.misses += 1
        return None

    def put(self, query: str, query_embedding: np.ndarray,
            response: str, context_key: str = "") -> None:
        """Store a query-response pair. Evicts LRU entries if at capacity."""
        if len(self.entries) >= self.max_entries:
            # Evict least recently accessed entry
            oldest_idx = min(range(len(self.entries)),
                           key=lambda i: self.entries[i].last_accessed)
            self.entries.pop(oldest_idx)
            # Rebuild FAISS index (simple approach; production uses ID-based deletion)
            self.index.reset()
            if self.entries:
                all_embs = np.stack([e.embedding for e in self.entries]).astype(np.float32)
                self.index.add(all_embs)

        entry = CacheEntry(query=query, response=response,
                          embedding=self._normalize(query_embedding),
                          context_key=context_key)
        self.entries.append(entry)
        norm_emb = entry.embedding.reshape(1, -1).astype(np.float32)
        self.index.add(norm_emb)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def stats(self) -> dict:
        return {"hit_rate": f"{self.hit_rate:.1%}", "hits": self.hits,
                "misses": self.misses, "cache_size": len(self.entries)}
```

---

## Advanced RAG Patterns

Beyond naive retrieve-and-read, several advanced patterns significantly improve RAG quality in specific scenarios.

### HyDE: Hypothetical Document Embedding

Standard RAG encodes the user's *question* and searches for *documents*. The problem: questions and documents are stylistically dissimilar — a question is short, interrogative, and informal; a relevant document excerpt is long, declarative, and formal. This query-document mismatch reduces dense retrieval recall.

HyDE (Gao et al., 2022) closes this gap by generating a *hypothetical answer* to the question first, then embedding the hypothetical answer for retrieval:

```
Question: "What are the side effects of metformin in elderly patients?"
  ↓ LLM generates hypothetical answer (may be partially hallucinated but stylistically correct):
"Metformin in elderly patients can cause lactic acidosis, vitamin B12 deficiency,
and gastrointestinal side effects including nausea and diarrhea. Renal function
should be monitored as metformin is contraindicated with eGFR < 30..."
  ↓ Embed hypothetical answer → search document corpus
  ↓ Retrieved documents are stylistically similar to the hypothetical answer
  ↓ Use retrieved documents (not hypothetical answer) for final generation
```

The hallucinated content in the hypothetical answer is irrelevant — only its embedding is used. The embedding captures the correct *style and terminology* of a proper answer, enabling retrieval of documents that a question embedding would miss.

### FLARE: Forward-Looking Active Retrieval

FLARE (Jiang et al., 2023) integrates retrieval into the generation process rather than performing a single upfront retrieval. The model generates text until it becomes uncertain, then retrieves at that point using the generated text as the query:

1. Begin generating the response
2. Monitor generation confidence (token probabilities)
3. When a low-probability token is encountered: pause, use the generated-so-far text as a retrieval query
4. Retrieve relevant documents, inject them into context
5. Regenerate from the low-confidence point with the retrieved context
6. Continue until complete

FLARE is particularly effective for: long-form generation requiring diverse facts, questions where the needed retrieval query is only clear mid-answer, and multi-hop reasoning.

### Self-RAG: Model Decides When to Retrieve

Self-RAG (Asai et al., 2023) trains the model to generate special reflection tokens that control the retrieval process:
- `[Retrieve]`: Should I retrieve for the next segment?
- `[IsRel]`: Are the retrieved documents relevant to this query?
- `[IsSup]`: Is this sentence supported by the retrieved documents?
- `[IsUse]`: Is this overall response useful?

By generating these tokens, the model decides dynamically whether retrieval is needed, evaluates document relevance, and self-critiques support for its own claims. This enables efficient retrieval — skipping it when the model's parametric knowledge suffices — and explicit groundedness checking.

### Corrective RAG (CRAG)

CRAG (Yan et al., 2024) adds an evaluation step after retrieval that grades document quality:
- **Correct**: Retrieved documents clearly answer the query → proceed with generation
- **Ambiguous**: Documents partially relevant → use query decomposition to retrieve more specifically
- **Incorrect**: Documents not relevant → fall back to web search or broad knowledge search

CRAG prevents the common failure mode where irrelevant retrieved documents confuse the generator, causing hallucinations that would not have occurred without any retrieval context.

```python
import anthropic
import json
from enum import Enum

client = anthropic.Anthropic()


class DocumentGrade(str, Enum):
    CORRECT = "correct"
    AMBIGUOUS = "ambiguous"
    INCORRECT = "incorrect"


def grade_retrieved_documents(
    query: str,
    retrieved_docs: list[dict],
    model: str = "claude-haiku-4-5",
) -> tuple[DocumentGrade, str]:
    """
    CRAG: Grade relevance of retrieved documents to the query.
    Returns grade and reasoning.
    """
    docs_text = "\n\n".join([
        f"[Doc {i+1}]: {doc.get('content', '')[:500]}"
        for i, doc in enumerate(retrieved_docs[:5])
    ])

    prompt = f"""Grade the relevance of these retrieved documents to the query.

<query>{query}</query>

<retrieved_documents>
{docs_text}
</retrieved_documents>

Grade: "correct" if documents clearly answer the query, "ambiguous" if partially relevant,
"incorrect" if documents are not relevant to answering the query.

Return JSON: {{"grade": "correct|ambiguous|incorrect", "reasoning": "<one sentence>"}}"""

    result = json.loads(client.messages.create(
        model=model, max_tokens=128,
        messages=[{"role": "user", "content": prompt}]
    ).content[0].text)

    return DocumentGrade(result["grade"]), result["reasoning"]


def hyde_query(question: str, model: str = "claude-haiku-4-5") -> str:
    """
    HyDE: Generate a hypothetical answer to use as the retrieval query.
    The generated answer's embedding is used for retrieval, not the question's.
    """
    prompt = f"""Write a brief, factual answer to this question as if you had
access to a comprehensive knowledge base. Focus on key facts and terminology.
The answer may be incomplete but should use appropriate domain vocabulary.

Question: {question}

Answer (2-4 sentences):"""

    return client.messages.create(
        model=model, max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    ).content[0].text


def corrective_rag_pipeline(
    query: str,
    vector_db,          # has .search(embedding, limit) method
    embedding_fn,       # str -> list[float]
    web_search_fn=None, # fallback when local docs are insufficient
    top_k: int = 5,
) -> dict:
    """
    CRAG pipeline: retrieve → grade → conditionally fallback → generate.
    """
    # Standard retrieval
    query_emb = embedding_fn(query)
    retrieved = vector_db.search(query_emb, limit=top_k)

    # Grade retrieved documents
    grade, grade_reasoning = grade_retrieved_documents(query, retrieved)

    supplemental_docs = []
    retrieval_strategy = "local_dense"

    if grade == DocumentGrade.CORRECT:
        # Good retrieval — proceed with local docs
        final_docs = retrieved

    elif grade == DocumentGrade.AMBIGUOUS:
        # Partial match — try HyDE for better retrieval
        hypothetical = hyde_query(query)
        hyde_emb = embedding_fn(hypothetical)
        hyde_retrieved = vector_db.search(hyde_emb, limit=top_k)
        final_docs = retrieved + hyde_retrieved  # merge; deduplicate in production
        retrieval_strategy = "local_hyde"

    else:  # INCORRECT
        # Local knowledge base insufficient — fall back to web search
        if web_search_fn:
            supplemental_docs = web_search_fn(query)
            final_docs = supplemental_docs
            retrieval_strategy = "web_fallback"
        else:
            final_docs = []
            retrieval_strategy = "no_retrieval"

    # Generate answer from final document set
    context = "\n\n".join([
        f"[Source]: {doc.get('content', '')[:600]}"
        for doc in final_docs[:5]
    ])

    answer = client.messages.create(
        model="claude-opus-4-5", max_tokens=1024,
        messages=[{"role": "user", "content":
            f"Answer based on these sources:\n\n{context}\n\nQuestion: {query}"}]
    ).content[0].text

    return {
        "answer": answer,
        "retrieval_strategy": retrieval_strategy,
        "document_grade": grade.value,
        "grade_reasoning": grade_reasoning,
        "docs_used": len(final_docs),
    }
```
