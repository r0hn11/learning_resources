# Embeddings and Vector Databases

> *Cross-references: [[04_nlp_fundamentals]], [[12_rag_and_grounding]], [[14_ai_agents_and_tool_use]]*

## Overview

Embeddings are the fundamental infrastructure of semantic AI applications: dense numerical representations of data (text, images, audio, code) in a high-dimensional space where geometric proximity encodes semantic similarity. The sentence "The customer is unhappy" and "The client expressed dissatisfaction" occupy similar positions in embedding space despite sharing no words. This mathematical encoding of meaning enables a class of capabilities unavailable to keyword systems: semantic search, content recommendation, near-duplicate detection, clustering, and retrieval-augmented generation.

Vector databases are specialized storage and retrieval systems optimized for the specific query pattern that embeddings require: given a query vector, find the k vectors in the database that are closest by some similarity metric. This approximate nearest neighbor (ANN) search problem has been studied extensively in computational geometry, and modern vector database implementations solve it with remarkable efficiency — sub-millisecond queries over billions of vectors on a single machine.

The importance of this infrastructure to generative AI is difficult to overstate. RAG systems, which are the dominant pattern for enterprise AI deployment, are entirely dependent on fast, accurate embedding retrieval. The quality of the embedding model determines retrieval quality; the quality of retrieval determines generation quality. Organizations that build high-quality embedding infrastructure have a durable advantage in AI application quality that cannot be purchased from an LLM provider.

## What Embeddings Encode

Modern embedding models are trained on massive text corpora using contrastive or generative objectives that cause semantically related content to be proximate in the embedding space:

**Semantic similarity**: "dog" and "canine" are nearby; "bank" (financial) and "bank" (river) are far apart (in a contextual embedding from a sentence like "she deposited money at the bank" vs. "he sat on the river bank").

**Logical relationships**: Question-answer pairs, paraphrase pairs, and translation pairs of the same content in different languages cluster together in multilingual embedding spaces.

**Topic and domain**: Documents on machine learning cluster separately from documents on medieval history, enabling topic-based retrieval and clustering.

**Formality and style**: Some embedding models capture register differences — technical writing vs. casual text vs. formal legal language occupy different regions of the space.

**Code semantics**: Code embedding models (CodeBERT, StarCoder embeddings) encode function-level semantics — two functions that do the same thing in different languages or styles are close in embedding space.

## Similarity Metrics

Three common metrics for comparing embeddings:

**Cosine Similarity**: Measures the angle between two vectors, ignoring magnitude:
```
cos(A, B) = (A · B) / (||A|| · ||B||)
```
Range: [-1, 1]. Most common for text embeddings. Invariant to vector magnitude — normalized and unnormalized embeddings give the same similarity. OpenAI, Anthropic, and Cohere all recommend cosine similarity for their embedding models.

**Dot Product**: The inner product of two vectors. Equivalent to cosine similarity when vectors are normalized. Not invariant to magnitude — useful when magnitude is semantically meaningful (longer, more specific documents may appropriately have higher magnitude).

**Euclidean Distance (L2)**: Straight-line distance between two vectors in high-dimensional space. Computationally expensive for very high-dimensional spaces; less commonly used for text embeddings but standard for image embeddings.

For approximate nearest neighbor search, the choice of metric affects which ANN algorithm is optimal. Most implementations support all three.

## Embedding Models

Embedding models are encoder models (typically BERT-class transformers) trained with a loss that makes similar content proximate:

**Contrastive learning**: Train pairs of (anchor, positive, negative) examples so that anchor-positive similarity exceeds anchor-negative similarity by a margin. The model learns to produce embeddings where similar meaning = close proximity.

**Knowledge distillation**: Train a smaller model to match the embeddings of a larger, stronger model. Enables efficient inference-time embeddings.

**Bi-encoder architecture**: Independently encode query and document into the same embedding space. Fast — both can be precomputed or computed in parallel. Quality is bounded by the ability to encode complex relevance signals without seeing both inputs together.

### Major Embedding Models (2024-2025)

| Model | Provider | Dimensions | Context | Strengths |
|-------|---------|-----------|---------|-----------|
| text-embedding-3-small | OpenAI | 1536 (variable) | 8,191 tokens | Cost-efficient, dimension reduction |
| text-embedding-3-large | OpenAI | 3072 (variable) | 8,191 tokens | Top-tier quality, flexible dimensions |
| voyage-3 | Voyage AI | 1024 | 32,000 tokens | Best retrieval quality on MTEB |
| voyage-code-3 | Voyage AI | 1024 | 32,000 tokens | Best for code retrieval |
| embed-english-v3 | Cohere | 1024 | 512 tokens | Efficient, good multilingual |
| BGE-M3 | BAAI | 1024 | 8,192 tokens | Strong open-source, multilingual |
| E5-large-v2 | Microsoft | 1024 | 512 tokens | Strong open, instruction-following |
| GTE-Qwen2-7B | Alibaba | 3584 | 32,768 tokens | Top open-source, long context |
| nomic-embed-text-v1.5 | Nomic | 768 | 8,192 tokens | Open, efficient, local deployment |

**OpenAI's Matryoshka embeddings**: text-embedding-3 models support variable-length output dimensions (via truncation). A 1536-dimensional embedding can be truncated to 256 dimensions while retaining most semantic quality — useful for reducing storage and query costs.

**MTEB (Massive Text Embedding Benchmark)**: The standard evaluation suite covering retrieval, classification, clustering, semantic similarity, and reranking across 56 datasets in 112 languages. The reference benchmark for comparing embedding model quality.

## Vector Database Architecture

Vector databases specialize in ANN (Approximate Nearest Neighbor) search — finding the k most similar vectors to a query vector among millions or billions of indexed vectors, faster than exact search allows.

### Approximate Nearest Neighbor Algorithms

**HNSW (Hierarchical Navigable Small World)**: The dominant algorithm for high-performance ANN search.
- Builds a hierarchical graph where each vector is a node; edges connect nearby vectors
- Upper layers form coarse navigation graphs; lower layers provide fine-grained proximity
- Query: start at the top level, greedily navigate toward the query vector, descend to fine-grained layers
- Achieves recall > 0.99 at very high query speeds (milliseconds for millions of vectors)
- Memory-intensive: stores the graph structure in addition to vectors

**IVF (Inverted File Index)**: Partition-based approach
- Cluster vectors into k Voronoi cells at index time
- At query time, identify the nearest cluster centroids, then exhaustively search those clusters
- Memory-efficient but requires tuning the number of clusters and probes per query
- Good for very large datasets where HNSW memory is prohibitive

**Product Quantization (PQ)**: Lossy compression of vectors
- Split each vector into M subvectors, quantize each to one of k² centroids
- Reduces vector size from d × 4 bytes (float32) to M × log₂(k²) bits
- Enables storing billions of vectors in memory; moderate recall loss
- Often combined with HNSW or IVF for memory-quality tradeoff

**ScaNN (Google)**: Combines quantization with sophisticated partitioning and scoring. Achieves top performance on standard ANN benchmarks (ANN-benchmarks.com).

### Vector Database Systems

**Pinecone**: Fully managed, serverless vector database. Developer-friendly API. Automatic scaling — no infrastructure management. Supports metadata filtering, hybrid search (dense + sparse), namespaces for multi-tenancy. Best for teams that want to focus on application rather than infrastructure.

**Weaviate**: Open-source, multi-modal vector database. Built-in vectorization modules (can embed text and images directly). GraphQL and REST APIs. BM25 + vector hybrid search built-in. Complex object models with cross-references between collections.

**Qdrant**: High-performance, written in Rust. Advanced payload filtering (filter by metadata fields before or during vector search). On-disk indexing for datasets larger than RAM. Quantization support (scalar quantization, product quantization). Strong performance benchmarks.

**Chroma**: Lightweight, open-source, embedded or server mode. Ideal for prototyping and small-scale applications. Minimal setup. Python-native API.

**pgvector**: PostgreSQL extension that adds vector column types and ANN indexing. Use your existing PostgreSQL infrastructure — no new systems to manage. Best when your data is already in Postgres and you want to add vector capabilities without introducing new infrastructure.

**Milvus**: Open-source, distributed vector database. Designed for production scale (billions of vectors). Complex query language. GPU acceleration support. Strong for organizations with existing infrastructure engineering capacity.

**OpenSearch / Elasticsearch with k-NN**: Extend existing search infrastructure with vector capabilities. Hybrid search across dense vectors and full-text naturally integrated.

### Metadata Filtering

Vector similarity search alone is rarely sufficient in production. Metadata filtering restricts the search space before or during ANN search:

```
Find the 5 most similar vectors to [query_vector]
WHERE department = "engineering"
AND date > "2024-01-01"
AND access_level <= user.access_level
```

Pre-filtering: filter the dataset by metadata first, then run ANN on the filtered subset. Can degrade recall if the filter significantly reduces dataset size.

Post-filtering: run ANN search on full dataset, then filter results by metadata. May miss relevant results if the pre-filter would have returned fewer than k results.

Hybrid filtering: some vector DBs (Qdrant, Weaviate, Pinecone) implement smarter approaches that balance the two based on selectivity.

### Hybrid Search

Combining dense embedding search with sparse keyword search typically outperforms either alone:

**BM25** (Best Match 25): Probabilistic term frequency-based retrieval. Excellent for: exact keyword matches, proper nouns, product codes, specific technical terms. Indexable in Apache Lucene (Elasticsearch, OpenSearch) or lightweight implementations like `bm25s`.

**Fusion strategies**:
- Reciprocal Rank Fusion (RRF): `score(d) = Σ 1/(k + rank(d, list_i))`. Simple, parameter-free, robust.
- Weighted sum: `score(d) = α · dense_score + (1-α) · sparse_score`. Requires tuning α.
- Cross-encoder re-ranking on the merged list: most accurate but highest latency.

Weaviate has built-in hybrid search. Pinecone has sparse-dense hybrid. For other vector DBs, maintain parallel BM25 and dense indices and merge in application code.

## Building a High-Quality Embedding Pipeline

### Preprocessing for Embedding

**Text cleaning**: Normalize unicode, remove excessive whitespace, handle encoding artifacts. Preserve meaningful structure (markdown headers, code blocks) that embedding models can use.

**Document-level context enrichment**: Prepend section headers, document titles, or metadata to chunks before embedding. "Finance Q3 Report: " + chunk_text produces better embeddings than the chunk alone.

**Instruction-following embeddings**: Models like E5 and Instructor accept task instructions: `"Represent this document for retrieval: "` prefix produces embeddings optimized for retrieval; `"Represent this question: "` for query embeddings. Can significantly improve retrieval quality.

**Embedding model context limits**: All embedding models have maximum input lengths (often 512 or 8192 tokens). Truncation silently loses information; splitting and pooling multiple embeddings is an alternative for long documents.

### Embedding Quality Evaluation

Before deploying to production, evaluate embedding quality on your specific domain and retrieval task:

**Retrieval metrics**:
- Recall@k: Fraction of relevant documents in the top-k results
- MRR@k (Mean Reciprocal Rank): Accounts for position of first relevant result
- NDCG@k (Normalized Discounted Cumulative Gain): Weighted by relevance and position

**Ground truth creation**:
- Human annotation: expert raters judge relevance of retrieved documents
- LLM-generated: use GPT-4 to generate question-answer pairs from documents, use questions as queries and documents as ground truth
- Historical data: clickthrough data, past user searches and document interactions

## Implementation: Real-World Scenarios

### 1. Domain-Specific Semantic Search Engine

```python
"""
Build a semantic search engine for technical documentation.
Demonstrates end-to-end embedding pipeline: ingest, embed, index, search.
Optimized for code and technical content.
"""
import anthropic
import json
from dataclasses import dataclass
from typing import Optional
import hashlib

client = anthropic.Anthropic()


@dataclass
class SearchResult:
    doc_id: str
    title: str
    excerpt: str
    relevance_score: float
    metadata: dict


# Simulated vector store — replace with Pinecone/Weaviate/Qdrant in production
class InMemoryVectorStore:
    """Minimal vector store for demonstration. Use a real vector DB in production."""

    def __init__(self):
        self.documents: list[dict] = []
        self.embeddings: list[list[float]] = []

    def add(self, doc_id: str, text: str, embedding: list[float], metadata: dict):
        self.documents.append({"id": doc_id, "text": text, "metadata": metadata})
        self.embeddings.append(embedding)

    def search(self, query_embedding: list[float], top_k: int = 5, metadata_filter: dict = None) -> list[dict]:
        """Cosine similarity search with optional metadata filtering."""
        import math

        def cosine_sim(a, b):
            dot = sum(x*y for x, y in zip(a, b))
            mag_a = math.sqrt(sum(x**2 for x in a))
            mag_b = math.sqrt(sum(x**2 for x in b))
            return dot / (mag_a * mag_b + 1e-10)

        scored = []
        for i, (doc, emb) in enumerate(zip(self.documents, self.embeddings)):
            # Apply metadata filter if provided
            if metadata_filter:
                if not all(doc["metadata"].get(k) == v for k, v in metadata_filter.items()):
                    continue
            score = cosine_sim(query_embedding, emb)
            scored.append((score, i))

        scored.sort(reverse=True)
        return [
            {**self.documents[i], "score": score}
            for score, i in scored[:top_k]
        ]


def get_embedding(text: str, model: str = "voyage-3") -> list[float]:
    """
    Get embedding for text. In production, use the embedding model's dedicated API.
    This demonstrates the pattern; use voyage, openai, or cohere embedding APIs.
    """
    # Placeholder — in production, call embedding API:
    # import voyageai; client = voyageai.Client(); result = client.embed([text], model="voyage-3")
    # return result.embeddings[0]

    # Mock embedding for demonstration (random values)
    import random
    random.seed(hash(text) % 2**32)
    return [random.gauss(0, 1) for _ in range(1024)]


def ingest_documentation(
    documents: list[dict],
    vector_store: InMemoryVectorStore,
    batch_size: int = 16,
) -> dict:
    """
    Ingest documents into the vector store.
    documents: [{"id": str, "title": str, "content": str, "metadata": dict}]
    """
    ingested = 0
    errors = []

    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        for doc in batch:
            try:
                # Enrich text with title for better retrieval
                text_to_embed = f"{doc['title']}\n\n{doc['content']}"
                embedding = get_embedding(text_to_embed)

                doc_id = doc.get("id") or hashlib.md5(doc["content"].encode()).hexdigest()[:8]
                vector_store.add(doc_id, doc["content"], embedding, {
                    "title": doc["title"],
                    **doc.get("metadata", {})
                })
                ingested += 1
            except Exception as e:
                errors.append({"doc_id": doc.get("id"), "error": str(e)})

    return {"ingested": ingested, "errors": len(errors), "error_details": errors}


def semantic_search(
    query: str,
    vector_store: InMemoryVectorStore,
    top_k: int = 5,
    metadata_filter: Optional[dict] = None,
    generate_answer: bool = True,
) -> dict:
    """
    Semantic search with optional answer generation.
    """
    query_embedding = get_embedding(query)
    results = vector_store.search(query_embedding, top_k=top_k, metadata_filter=metadata_filter)

    search_results = [
        SearchResult(
            doc_id=r["id"],
            title=r["metadata"].get("title", "Untitled"),
            excerpt=r["text"][:300] + "..." if len(r["text"]) > 300 else r["text"],
            relevance_score=r["score"],
            metadata=r["metadata"],
        )
        for r in results
    ]

    response = {
        "query": query,
        "results": [
            {
                "doc_id": r.doc_id,
                "title": r.title,
                "excerpt": r.excerpt,
                "score": round(r.relevance_score, 4),
            }
            for r in search_results
        ]
    }

    if generate_answer and results:
        # RAG: generate answer from retrieved context
        context = "\n\n".join([
            f"[{r.title}]\n{r['text'][:800]}"
            for r in results
        ])

        answer_response = client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=512,
            messages=[{
                "role": "user",
                "content": f"Answer this question based on the documentation:\n\n{context}\n\nQuestion: {query}"
            }]
        )
        response["generated_answer"] = answer_response.content[0].text

    return response
```

### 2. Duplicate Detection and Content Clustering

```python
"""
Detect near-duplicate content and cluster documents by topic.
Applications: knowledge base deduplication, customer feedback clustering,
support ticket routing, content recommendation.
"""
import anthropic
import json
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class ClusteringResult:
    num_clusters: int
    clusters: list[dict]    # [{cluster_id, theme, doc_ids, representative_doc}]
    near_duplicates: list[dict]  # [{doc_id_1, doc_id_2, similarity_score}]
    singleton_docs: list[str]   # Doc IDs that didn't cluster with anything


def analyze_clusters_with_llm(
    cluster_samples: list[dict],
) -> list[dict]:
    """
    Use LLM to generate semantic labels and summaries for discovered clusters.
    Takes a sample of documents from each cluster and generates human-readable themes.
    """
    prompt = f"""Analyze these document clusters and provide semantic labels.

Clusters (showing sample documents):
{json.dumps(cluster_samples, indent=2)}

For each cluster, generate:
- A concise theme label (3-7 words)
- A one-sentence description of what these documents share
- Suggested action (keep|deduplicate|review|split)

Return JSON array:
[
  {{
    "cluster_id": <integer>,
    "theme": "<concise label>",
    "description": "<one sentence>",
    "action": "<keep|deduplicate|review|split>",
    "rationale": "<why this action>"
  }}
]"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}]
    )

    return json.loads(response.content[0].text)


def classify_support_ticket(
    ticket_text: str,
    existing_categories: list[dict],
    similarity_threshold: float = 0.82,
) -> dict:
    """
    Route a new support ticket by comparing to existing ticket clusters.
    Returns the most relevant category and representative past tickets.
    """
    # In production: embed ticket_text and find nearest cluster centroid
    ticket_embedding = get_embedding(ticket_text)  # Using function from above

    prompt = f"""A new support ticket has been submitted. Route it to the appropriate category.

Ticket: {ticket_text}

Available categories:
{json.dumps(existing_categories, indent=2)}

Return JSON:
{{
  "assigned_category": "<category name>",
  "confidence": <0.0-1.0>,
  "reasoning": "<why this category>",
  "is_new_category": <true|false: true if ticket doesn't fit any existing category>,
  "suggested_new_category": "<name if is_new_category is true>",
  "priority": "<low|medium|high|critical>",
  "escalation_required": <true|false>
}}"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}]
    )

    return json.loads(response.content[0].text)
```

### 3. Real-Time Semantic Caching for LLM API Optimization

```python
"""
Semantic cache for LLM API calls: cache responses by semantic similarity,
not just exact string match. Dramatically reduces API costs for applications
where users ask similar questions in different phrasings.
"""
import anthropic
import json
import hashlib
import time
from dataclasses import dataclass
from typing import Optional

client = anthropic.Anthropic()


@dataclass
class CacheEntry:
    query: str
    response: str
    embedding: list[float]
    created_at: float
    hit_count: int
    model_used: str
    tokens_saved: int


class SemanticCache:
    """
    Semantic cache using embedding similarity to match cached responses.
    Cache hit when query embedding similarity > threshold.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.92,
        max_entries: int = 1000,
        ttl_seconds: int = 3600,
    ):
        self.threshold = similarity_threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.cache: list[CacheEntry] = []
        self.total_hits = 0
        self.total_misses = 0
        self.tokens_saved = 0

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        import math
        dot = sum(x*y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x**2 for x in a))
        mag_b = math.sqrt(sum(x**2 for x in b))
        return dot / (mag_a * mag_b + 1e-10)

    def get(self, query: str) -> Optional[tuple[str, float]]:
        """
        Look up query in cache. Returns (cached_response, similarity_score)
        or None if no cache hit.
        Expires stale entries.
        """
        now = time.time()
        query_embedding = get_embedding(query)

        best_match = None
        best_similarity = 0.0

        for entry in self.cache:
            # Check TTL
            if now - entry.created_at > self.ttl_seconds:
                continue

            similarity = self._cosine_similarity(query_embedding, entry.embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = entry

        if best_match and best_similarity >= self.threshold:
            best_match.hit_count += 1
            self.total_hits += 1
            return best_match.response, best_similarity

        self.total_misses += 1
        return None

    def put(self, query: str, response: str, model: str, output_tokens: int):
        """Store a query-response pair in the cache."""
        embedding = get_embedding(query)

        entry = CacheEntry(
            query=query,
            response=response,
            embedding=embedding,
            created_at=time.time(),
            hit_count=0,
            model_used=model,
            tokens_saved=0,
        )

        self.cache.append(entry)

        # Evict oldest entries if at capacity
        if len(self.cache) > self.max_entries:
            self.cache.sort(key=lambda e: e.hit_count, reverse=True)
            self.cache = self.cache[:self.max_entries]

    def stats(self) -> dict:
        total = self.total_hits + self.total_misses
        return {
            "hit_rate": f"{self.total_hits / max(total, 1) * 100:.1f}%",
            "total_hits": self.total_hits,
            "total_misses": self.total_misses,
            "cache_size": len(self.cache),
            "avg_hit_count": sum(e.hit_count for e in self.cache) / max(len(self.cache), 1),
        }


# Global cache instance
semantic_cache = SemanticCache(similarity_threshold=0.92, ttl_seconds=7200)


def cached_completion(
    query: str,
    system: str = "",
    model: str = "claude-opus-4-5",
    max_tokens: int = 1024,
) -> dict:
    """
    Make an LLM completion with semantic caching.
    Returns cached response if a sufficiently similar query was cached.
    """
    cache_result = semantic_cache.get(query)

    if cache_result:
        cached_response, similarity = cache_result
        return {
            "response": cached_response,
            "source": "cache",
            "similarity": round(similarity, 4),
            "cost_saved": True,
        }

    # Cache miss — call the API
    kwargs = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": query}]}
    if system:
        kwargs["system"] = system

    api_response = client.messages.create(**kwargs)
    response_text = api_response.content[0].text

    # Store in cache
    semantic_cache.put(query, response_text, model, api_response.usage.output_tokens)

    return {
        "response": response_text,
        "source": "api",
        "input_tokens": api_response.usage.input_tokens,
        "output_tokens": api_response.usage.output_tokens,
        "cost_saved": False,
    }
```

## Notes and Gaps

- **Embedding fine-tuning**: The source doesn't cover fine-tuning embedding models on domain-specific data. This is often the highest-leverage improvement for retrieval quality in specialized domains: medical, legal, technical documentation.
- **Matryoshka Representation Learning (MRL)**: Training embeddings so that shorter prefixes of the full embedding vector retain useful information — enabling flexible dimension tradeoffs at query time.
- **ColBERT and late interaction models**: A different embedding paradigm where query and document tokens interact at matching time rather than being compressed to a single vector. Often achieves higher retrieval quality at higher computational cost.
- **Multi-vector representations**: Storing multiple embeddings per document (one per chunk, per sentence, or via multi-vector models like ColBERT) for more granular retrieval.
- **ANN benchmark analysis**: The ANN-benchmarks.com results provide quantitative guidance on algorithm choice for specific accuracy/speed tradeoffs. Important for infrastructure sizing decisions.
- **Vector database cost modeling**: Storage costs (dimensions × num_vectors × 4 bytes), query costs, and index construction costs vary significantly across databases and hosting options. Important for budget planning.

## See Also

- [[04_nlp_fundamentals]]
- [[12_rag_and_grounding]]
- [[13_multimodal_ai]]
- [[16_model_evaluation_and_benchmarks]]
- [[17_mlops_and_deployment]]

---

## Hybrid Search Architecture

The existing section covers hybrid search at the conceptual level. This section details production implementation across multiple backends, including Elasticsearch/OpenSearch with ELSER, Qdrant's sparse vector support, and a complete pipeline with RRF reranking.

### BM25 Sparse Index Alongside Dense Vector Index

In production hybrid search systems, dense and sparse indices are maintained in parallel:

**Dense index**: Standard vector database (Pinecone, Qdrant, Weaviate, LanceDB) storing normalized embedding vectors with HNSW indexing. Queried by embedding the query and performing ANN search.

**Sparse index**: Inverted index over tokenized document text. Classical implementations use BM25 scoring (Okapi BM25) which extends TF-IDF with:
- **Saturation function**: Additional occurrences of a term contribute diminishing returns (parameterized by `k1`, typically 1.2-2.0)
- **Document length normalization**: Penalizes longer documents for raw term counts (parameterized by `b`, typically 0.75)

BM25 score for document d given query q:
```
BM25(d, q) = Σ_{t∈q} IDF(t) · (tf(t,d) · (k1+1)) / (tf(t,d) + k1·(1-b + b·|d|/avgdl))
```

**Learned sparse representations** (SPLADE, BM42): Neural models that produce sparse high-dimensional vectors (most dimensions zero, but the non-zero dimensions are learned rather than raw term counts). These capture semantic relationships while maintaining the interpretability and exact-match strengths of sparse retrieval. Supported natively in Qdrant and Pinecone.

### Elasticsearch/OpenSearch with ELSER

Elastic's ELSER (Elastic Learned Sparse EncodeR) is a learned sparse encoder trained on MS MARCO for retrieval. It produces sparse token-weight vectors that can be indexed in Elasticsearch's existing inverted index infrastructure alongside BM25 fields:

```python
# Elasticsearch hybrid search pattern (using the official Python client)
from elasticsearch import Elasticsearch

def elasticsearch_hybrid_search(
    es: Elasticsearch,
    index_name: str,
    query_text: str,
    query_embedding: list[float],
    elser_model_id: str = ".elser_model_2",
    dense_field: str = "embedding",
    top_k: int = 10,
) -> list[dict]:
    """
    Elasticsearch hybrid search combining:
    1. Dense kNN search on embedding field
    2. Sparse ELSER search
    3. BM25 text search
    Scores combined with Reciprocal Rank Fusion.
    """
    response = es.search(
        index=index_name,
        body={
            "retriever": {
                "rrf": {
                    "retrievers": [
                        # Dense vector kNN
                        {"knn": {
                            "field": dense_field,
                            "query_vector": query_embedding,
                            "num_candidates": 50,
                            "k": top_k,
                        }},
                        # ELSER learned sparse
                        {"standard": {
                            "query": {
                                "sparse_vector": {
                                    "field": "ml.tokens",
                                    "inference_id": elser_model_id,
                                    "query": query_text,
                                }
                            }
                        }},
                        # BM25 full-text
                        {"standard": {
                            "query": {"match": {"content": query_text}}
                        }},
                    ],
                    "window_size": 50,
                    "rank_constant": 60,
                }
            },
            "size": top_k,
        }
    )
    return [{"id": h["_id"], "score": h["_score"], "source": h["_source"]}
            for h in response["hits"]["hits"]]
```

### Qdrant Sparse Vectors Support

Qdrant supports sparse vectors natively since version 1.7, enabling server-side hybrid search with RRF fusion:

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, SparseVectorParams, Distance,
    SparseVector, PointStruct, SparseIndexParams,
)

def setup_qdrant_hybrid_collection(
    client: QdrantClient,
    collection_name: str,
    dense_dim: int = 1536,
):
    """Create a Qdrant collection with both dense and sparse vector support."""
    client.create_collection(
        collection_name=collection_name,
        vectors_config={"dense": VectorParams(size=dense_dim, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams(
            index=SparseIndexParams(on_disk=False)
        )},
    )


def upsert_document_qdrant(
    client: QdrantClient,
    collection_name: str,
    doc_id: int,
    content: str,
    dense_embedding: list[float],
    sparse_indices: list[int],    # from SPLADE or BM25 tokenization
    sparse_values: list[float],
    payload: dict,
):
    """Insert a document with both dense and sparse vectors."""
    client.upsert(
        collection_name=collection_name,
        points=[PointStruct(
            id=doc_id,
            vector={
                "dense": dense_embedding,
                "sparse": SparseVector(indices=sparse_indices, values=sparse_values),
            },
            payload={**payload, "content": content},
        )]
    )


def qdrant_hybrid_search_with_rrf(
    client: QdrantClient,
    collection_name: str,
    query_dense_embedding: list[float],
    query_sparse_indices: list[int],
    query_sparse_values: list[float],
    limit: int = 5,
    prefetch_limit: int = 20,
) -> list[dict]:
    """
    Full hybrid search with server-side RRF fusion in Qdrant.
    Requires Qdrant >= 1.10 for the query API.
    """
    from qdrant_client.models import Prefetch, FusionQuery, Fusion

    results = client.query_points(
        collection_name=collection_name,
        prefetch=[
            Prefetch(
                query=query_dense_embedding,
                using="dense",
                limit=prefetch_limit,
            ),
            Prefetch(
                query=SparseVector(indices=query_sparse_indices, values=query_sparse_values),
                using="sparse",
                limit=prefetch_limit,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=limit,
        with_payload=True,
    )
    return [{"id": r.id, "score": r.score, "payload": r.payload}
            for r in results.points]


def full_hybrid_pipeline(
    query: str,
    qdrant_client: QdrantClient,
    collection_name: str,
    dense_embedding_fn,          # str -> list[float]
    sparse_encoder,              # str -> (indices: list[int], values: list[float])
    reranker=None,               # optional cross-encoder reranker
    top_k: int = 5,
    prefetch_k: int = 20,
) -> list[dict]:
    """
    Complete hybrid search pipeline:
    1. Encode query to dense embedding
    2. Encode query to sparse representation
    3. Qdrant hybrid search with RRF fusion
    4. Optional cross-encoder reranking for precision
    """
    dense_emb = dense_embedding_fn(query)
    sparse_idx, sparse_val = sparse_encoder(query)

    candidates = qdrant_hybrid_search_with_rrf(
        qdrant_client, collection_name,
        dense_emb, sparse_idx, sparse_val,
        limit=prefetch_k,
    )

    if reranker and candidates:
        # Cross-encoder reranking: score (query, document) pairs jointly
        pairs = [(query, c["payload"].get("content", "")) for c in candidates]
        rerank_scores = reranker.predict(pairs)
        candidates = [
            {**c, "rerank_score": float(s)}
            for c, s in zip(candidates, rerank_scores)
        ]
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

    return candidates[:top_k]
```
