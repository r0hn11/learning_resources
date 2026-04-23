# NLP Fundamentals

> *Cross-references: [[03_neural_networks_deep_learning]], [[05_transformer_architecture]], [[06_large_language_models]], [[15_embeddings_and_vector_databases]]*

## Overview

Natural Language Processing (NLP) is the discipline of enabling computers to understand, interpret, and generate human language. It is the field from which modern large language models emerged, and its foundational concepts — tokenization, embeddings, language modeling, and decoding — remain the essential substrate on which all generative text AI operates. A practitioner who understands these foundations can reason about model behavior, diagnose failure modes, and make principled engineering decisions.

The history of NLP traces a clear arc: from hand-crafted rules and statistical n-gram models in the 1980s-2000s, to shallow neural word embeddings (Word2Vec, GloVe) in the 2010s, to deep contextual representations (ELMo, BERT) in 2018, to the autoregressive Transformer models (GPT series, Claude, LLaMA) that now dominate the field. At each transition, the key advance was learning richer representations of language from larger corpora, with less hand-engineering.

What makes language uniquely hard for machines is its combinatorial infinity, context-dependence, ambiguity, and grounding in world knowledge. "I saw a man on a hill with a telescope" has multiple syntactic parses. "The bank can guarantee deposits" has two meanings. "He said he would help" requires tracking reference chains. Modern LLMs handle these challenges by learning distributional statistics over massive corpora — not by symbolic reasoning, but by internalizing which token sequences are probable given context.

## Tokenization

Before a language model can process text, it must be converted to a sequence of discrete integer tokens from a fixed vocabulary. This conversion — tokenization — is the first and most foundational step in any NLP pipeline.

The choice of tokenization algorithm involves a tradeoff between vocabulary size (larger vocabulary = fewer tokens per sentence but more memory for embedding tables) and coverage (the tokenizer must handle any input string, including rare words, code, foreign languages, and special characters).

| Method | Mechanism | Vocabulary Size | Pros | Cons |
|--------|-----------|-----------------|------|------|
| **Word-level** | Split on whitespace/punctuation | 50K-500K | Intuitive | Cannot handle OOV words; huge vocab |
| **Character-level** | Each character = one token | ~100 | Zero OOV | Very long sequences; poor semantics |
| **BPE** | Iteratively merge most frequent byte pairs | 32K-128K | Good balance | Language-specific, requires pretokenization |
| **WordPiece** | Like BPE but likelihood-based merges | 30K | Used by BERT | Less flexible than BPE for new domains |
| **SentencePiece** | Treats input as raw bytes; language-agnostic | 32K-64K | Works for any language/script | Slightly more complex to implement |

### Byte Pair Encoding (BPE)

BPE is the dominant tokenization algorithm for GPT-class models. The algorithm:
1. Start with a vocabulary of individual characters (or bytes)
2. Count all adjacent symbol pair frequencies in the corpus
3. Merge the most frequent pair into a new vocabulary symbol
4. Repeat until reaching the target vocabulary size

The result is a vocabulary that efficiently encodes common subwords as single tokens while still being able to represent any input. GPT-4 uses a 100K BPE vocabulary. "Generative" might tokenize as `["Gener", "ative"]`; "transformers" as `["transform", "ers"]`.

**Practical implications**:
- Code and uncommon words use more tokens than natural English, affecting cost and context length
- A rule of thumb: 1 token ≈ 4 characters ≈ 0.75 words in English
- Language efficiency varies: Chinese text often requires fewer tokens per concept than English in BPE tokenizers trained on English-heavy corpora
- Prompt cost optimization often involves reducing token count without reducing information density

### Tokenization Example

```
Input:  "Generative AI is transforming industries"
Tokens: ["Gener", "ative", " AI", " is", " transform", "ing", " industries"]
IDs:    [    45231,   1981,  9552,   374,     5276,     287,        19647]
```

The model processes these IDs, not the raw text. The embedding layer converts each ID to a dense vector before processing.

## Word Embeddings

Tokens are mapped to dense real-valued vectors in a high-dimensional space via a learned embedding matrix. The embedding matrix has shape [vocab_size × d_model], mapping each token ID to a d-dimensional vector. Training adjusts these vectors so that semantically similar tokens cluster together.

### Static Embeddings: Word2Vec and GloVe

**Word2Vec** (Mikolov et al., 2013) demonstrated that simple neural models trained on large corpora learn embeddings with remarkable algebraic properties:
- `vector("king") - vector("man") + vector("woman") ≈ vector("queen")`
- `vector("Paris") - vector("France") + vector("Germany") ≈ vector("Berlin")`

These properties emerge from the distributional hypothesis: words appearing in similar contexts have similar meanings. Word2Vec has two variants: CBOW (predict center word from context) and Skip-gram (predict context words from center word).

**GloVe** (Pennington et al., 2014) learns embeddings from global word co-occurrence statistics via matrix factorization on a word-word co-occurrence matrix built from the corpus. Achieves similar embedding quality with different theoretical grounding.

**Limitation**: Both produce static embeddings — every occurrence of "bank" gets the same vector regardless of whether it means a financial institution or a river bank. Context-dependence requires contextual embeddings.

### Contextual Embeddings

Modern Transformer models produce **contextual embeddings**: the representation of each token depends on all other tokens in the context. The same token gets a different vector depending on its surrounding words:
- "bank" in "deposited money at the bank" → financial institution embedding
- "bank" in "sat on the river bank" → geographical feature embedding

This context-dependence is the source of LLMs' ability to disambiguate meaning, track coreference, and reason about complex relationships.

## Language Modeling

**Language modeling** is the task of assigning a probability to a text sequence. The autoregressive (causal) formulation — the basis of GPT, Claude, LLaMA, and essentially all modern text-generating LLMs — factors this probability as:

```
P(w₁, w₂, ..., wₙ) = ∏ᵢ P(wᵢ | w₁, ..., wᵢ₋₁)
```

The probability of a sequence is the product of conditional probabilities of each word given all preceding words. Training maximizes this probability (equivalently, minimizes cross-entropy loss) over the training corpus. The model is never explicitly told what language, facts, or reasoning are — it learns everything by learning to predict well.

The emergent capabilities of large language models (reasoning, translation, code generation, instruction following) arise from this deceptively simple objective applied at massive scale.

**Masked Language Modeling** (BERT variant): Instead of predicting the next token, predict randomly masked tokens from bidirectional context. Produces richer representations for understanding tasks but cannot generate text autoregressively.

**Perplexity** — The primary intrinsic metric for language model quality:
```
PPL = exp(-1/N · Σ log P(wᵢ | w₁,...,wᵢ₋₁))
```
Lower perplexity means the model assigns higher probability to the correct tokens — it is "less surprised" by the text. GPT-3 achieved perplexity ~20 on Penn Treebank; modern models score much lower on standard benchmarks.

## Decoding Strategies

Given a trained language model that produces a probability distribution over the next token at each step, a **decoding strategy** determines which token to actually select. This choice profoundly affects the quality, diversity, and coherence of generated text.

### Greedy Decoding
Always select the highest-probability token: `wₜ = argmax P(wₜ | w₁,...,wₜ₋₁)`. Deterministic and fast, but produces repetitive, low-diversity text and can get stuck in loops. Rarely used for open-ended generation.

### Beam Search
Maintain k hypotheses (beams) at each step, expanding each and keeping the k highest-scoring complete paths. Common in translation and summarization (where best single output is needed). Not appropriate for creative text generation — tends to produce bland, high-probability text.

### Temperature Sampling
Divide logits by temperature T before applying softmax, then sample:
```
P(wᵢ | T) = exp(logit(wᵢ) / T) / Σⱼ exp(logit(wⱼ) / T)
```
- T → 0: approaches greedy (most probable token always selected)
- T = 1.0: standard sampling from the model's learned distribution
- T > 1.0: flatter distribution, more random/creative but less coherent
- T < 1.0: sharper distribution, more focused/conservative

Typical production values: T=0.7-0.9 for creative tasks, T=0.2-0.4 for factual/code tasks.

### Top-k Sampling
Restrict sampling to the k tokens with highest probability at each step, redistributing probability mass uniformly over this restricted set before sampling. Prevents very unlikely tokens from being selected. k=50 is a common default.

### Top-p (Nucleus) Sampling
More adaptive than top-k: dynamically select the smallest set of tokens whose cumulative probability mass meets or exceeds threshold p, then sample from this set:
```
select the smallest set S where Σᵢ∈S P(wᵢ) ≥ p
```
With p=0.9: if the model is very confident (one token has 0.95 probability), only that token is in the nucleus. If uncertain (many tokens have similar small probabilities), the nucleus includes more options. Adapts to the model's uncertainty at each step. Often combined with temperature sampling.

### Repetition Penalty
Apply a penalty factor to logits of tokens that have already appeared in the current generation, reducing their probability of being selected again. Reduces the repetitive loops that plague unconstrained greedy or low-temperature sampling.

## Classic NLP Tasks

Understanding these tasks provides context for what pre-Transformer NLP looked like and where LLMs provide the most value:

**Named Entity Recognition (NER)**: Identify and classify named entities (persons, organizations, locations, dates) in text. Now solved with fine-tuned transformers (BERT) or directly via LLM prompting.

**Part-of-Speech Tagging**: Label each word with its grammatical role (noun, verb, adjective, etc.). Largely automated by modern models.

**Dependency Parsing**: Identify grammatical relationships between words. Useful for information extraction.

**Sentiment Analysis**: Classify text as positive, negative, or neutral. A canonical text classification task. LLMs handle nuanced sentiment with zero-shot prompting.

**Machine Translation**: Translate text between languages. Sequence-to-sequence Transformers (mBART, NLLB) achieve near-human quality on high-resource language pairs.

**Summarization**: Produce a shorter version preserving key information. Both extractive (select important sentences) and abstractive (generate new summary). LLMs excel at abstractive summarization.

**Question Answering**: Extract or generate answers to questions given a context passage. The foundation of RAG pipelines.

## Implementation: Real-World Scenarios

### 1. Intelligent Text Preprocessing Pipeline

```python
"""
Production-grade text preprocessing pipeline for NLP applications.
Handles tokenization, normalization, quality filtering, and language detection
before feeding text to embedding or fine-tuning pipelines.
"""
import re
import unicodedata
import json
from dataclasses import dataclass
from typing import Optional
import anthropic

client = anthropic.Anthropic()


@dataclass
class ProcessedText:
    original: str
    normalized: str
    token_count_estimate: int
    language: str
    quality_score: float
    issues: list[str]
    passes_filter: bool


def normalize_text(text: str) -> str:
    """
    Apply standard text normalization for NLP pipelines.
    Handles unicode, whitespace, and common encoding artifacts.
    """
    # Normalize unicode (decompose then recompose to NFC)
    text = unicodedata.normalize("NFC", text)

    # Remove null bytes and other control characters (preserve newlines/tabs)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Normalize whitespace (collapse multiple spaces, normalize line endings)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)  # Max two consecutive newlines

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def estimate_token_count(text: str, chars_per_token: float = 4.0) -> int:
    """
    Fast token count estimate without calling the tokenizer API.
    Rule of thumb: ~4 chars per token for English; adjust for code (fewer) or CJK (more).
    """
    return max(1, int(len(text) / chars_per_token))


def detect_language_and_quality(text: str) -> dict:
    """
    Use LLM to detect language and assess text quality.
    Optimized for batch processing using haiku for cost efficiency.
    """
    prompt = f"""Analyze this text snippet quickly.

<text>{text[:500]}</text>

Return JSON only:
{{
  "language": "<ISO 639-1 code, e.g. en, fr, zh, ar>",
  "script": "<latin|cyrillic|arabic|cjk|other>",
  "quality_score": <0.0-1.0: 1.0=clean natural language, 0.0=spam/garbled>,
  "issues": ["<list: spam|boilerplate|encoding_artifact|truncated|low_information>"]
}}"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=128,
        messages=[{"role": "user", "content": prompt}]
    )
    return json.loads(response.content[0].text)


def preprocess_document(
    raw_text: str,
    min_tokens: int = 50,
    max_tokens: int = 8192,
    min_quality: float = 0.6,
    allowed_languages: Optional[list[str]] = None,
) -> ProcessedText:
    """
    Full preprocessing pipeline: normalize, analyze, filter.
    Returns ProcessedText with filtering decision and diagnostic metadata.
    """
    normalized = normalize_text(raw_text)
    token_estimate = estimate_token_count(normalized)
    issues = []

    # Token count checks
    if token_estimate < min_tokens:
        issues.append(f"too_short ({token_estimate} tokens, min {min_tokens})")
    if token_estimate > max_tokens:
        issues.append(f"too_long ({token_estimate} tokens, max {max_tokens})")

    # Quality and language analysis
    analysis = detect_language_and_quality(normalized)
    language = analysis.get("language", "unknown")
    quality_score = analysis.get("quality_score", 0.0)
    issues.extend(analysis.get("issues", []))

    # Language filter
    if allowed_languages and language not in allowed_languages:
        issues.append(f"unsupported_language ({language})")

    # Quality filter
    if quality_score < min_quality:
        issues.append(f"low_quality ({quality_score:.2f} < {min_quality})")

    passes_filter = (
        min_tokens <= token_estimate <= max_tokens
        and quality_score >= min_quality
        and (not allowed_languages or language in allowed_languages)
        and not any(i.startswith(("spam", "encoding_artifact")) for i in issues)
    )

    return ProcessedText(
        original=raw_text,
        normalized=normalized,
        token_count_estimate=token_estimate,
        language=language,
        quality_score=quality_score,
        issues=issues,
        passes_filter=passes_filter,
    )


def process_document_batch(
    documents: list[str],
    **filter_kwargs,
) -> tuple[list[ProcessedText], dict]:
    """Process a batch of documents and return results with pipeline statistics."""
    results = [preprocess_document(doc, **filter_kwargs) for doc in documents]
    stats = {
        "total": len(results),
        "passed": sum(1 for r in results if r.passes_filter),
        "filtered": sum(1 for r in results if not r.passes_filter),
        "pass_rate": f"{sum(1 for r in results if r.passes_filter)/len(results)*100:.1f}%",
        "avg_quality": sum(r.quality_score for r in results) / len(results),
    }
    return results, stats
```

### 2. Multi-Language Entity Extraction for Global Compliance

```python
"""
Multilingual named entity extraction for compliance and due diligence.
Extracts persons, organizations, locations, and financial amounts from
documents in any language, returning normalized structured data.
"""
import anthropic
import json
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class ExtractedEntities:
    persons: list[dict]         # {name, role, nationality}
    organizations: list[dict]   # {name, type, jurisdiction}
    locations: list[dict]       # {name, type, country_code}
    financial_amounts: list[dict] # {amount, currency, context}
    dates: list[dict]           # {date_iso, context}
    document_language: str
    confidence: float


def extract_entities_multilingual(document_text: str) -> ExtractedEntities:
    """
    Extract named entities from documents in any language.
    Normalizes entity names to their canonical English form where possible.
    Designed for compliance workflows processing global documents.
    """
    system = """You are a multilingual information extraction specialist with expertise in
compliance, legal, and financial document analysis.
Extract entities precisely — do not infer entities not explicitly mentioned.
Normalize names to Latin script where possible (e.g., transliterate Arabic/Chinese names).
Return only the JSON structure requested."""

    prompt = f"""Extract all named entities from this document.

<document>
{document_text[:6000]}
</document>

Return JSON:
{{
  "persons": [
    {{"name": "<canonical name>", "role": "<role/title or null>", "nationality": "<ISO country or null>"}}
  ],
  "organizations": [
    {{"name": "<canonical name>", "type": "<bank|company|government|ngo|other>", "jurisdiction": "<country or null>"}}
  ],
  "locations": [
    {{"name": "<place name>", "type": "<city|country|region|address>", "country_code": "<ISO-3166-1 or null>"}}
  ],
  "financial_amounts": [
    {{"amount": <numeric>, "currency": "<ISO 4217>", "context": "<brief description of what this represents>"}}
  ],
  "dates": [
    {{"date_iso": "<YYYY-MM-DD or YYYY-MM or YYYY>", "context": "<what event this date refers to>"}}
  ],
  "document_language": "<ISO 639-1>",
  "confidence": <0.0-1.0>
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": prompt}]
    )

    data = json.loads(response.content[0].text)
    return ExtractedEntities(**data)


def screen_for_sanctions(entities: ExtractedEntities, sanctions_list: set[str]) -> list[dict]:
    """
    Screen extracted entities against a sanctions list.
    Returns matches with confidence scores for human review.
    In production: integrate with OFAC, UN, EU sanctions APIs.
    """
    matches = []
    all_entities = (
        [{"name": p["name"], "type": "person"} for p in entities.persons] +
        [{"name": o["name"], "type": "organization"} for o in entities.organizations]
    )

    for entity in all_entities:
        name_lower = entity["name"].lower()
        for sanctioned_name in sanctions_list:
            # Simple fuzzy match — production systems use dedicated entity resolution
            if name_lower in sanctioned_name.lower() or sanctioned_name.lower() in name_lower:
                matches.append({
                    "extracted_entity": entity["name"],
                    "matched_sanctioned_entity": sanctioned_name,
                    "entity_type": entity["type"],
                    "requires_review": True,
                })

    return matches
```

### 3. Semantic Chunking for RAG Document Ingestion

```python
"""
Semantic chunking strategy for RAG document ingestion.
Unlike fixed-size chunking, semantic chunking splits at natural language
boundaries, preserving coherent units of meaning for better retrieval.
"""
import anthropic
import json
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class SemanticChunk:
    chunk_id: str
    text: str
    summary: str            # Concise description for hybrid search
    token_estimate: int
    semantic_type: str      # "definition", "procedure", "example", "analysis", etc.
    key_concepts: list[str] # For metadata filtering in vector DB


def chunk_document_semantically(
    document_text: str,
    max_chunk_tokens: int = 512,
    min_chunk_tokens: int = 100,
) -> list[SemanticChunk]:
    """
    Split document into semantically coherent chunks with metadata.
    Uses LLM to identify natural content boundaries and annotate each chunk.
    Better for RAG than fixed-size splitting because:
    - Preserves complete thoughts and procedures
    - Each chunk is independently meaningful
    - Metadata enables precise filtering
    """
    # Step 1: Identify semantic boundaries
    split_prompt = f"""You are preparing a document for a retrieval-augmented generation system.

Split this document into semantically coherent sections. Each section should:
- Cover one complete idea, procedure, or concept
- Be self-contained enough to answer a question independently
- Be between {min_chunk_tokens} and {max_chunk_tokens} tokens

<document>
{document_text[:10000]}
</document>

Return JSON — an array of chunks:
[
  {{
    "text": "<the actual chunk text, verbatim from document>",
    "summary": "<1-sentence description of what this chunk covers>",
    "semantic_type": "<definition|procedure|example|analysis|background|faq>",
    "key_concepts": ["<3-5 key terms or concepts in this chunk>"]
  }}
]"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=4000,
        messages=[{"role": "user", "content": split_prompt}]
    )

    raw_chunks = json.loads(response.content[0].text)

    # Convert to typed dataclass with IDs
    chunks = []
    for i, chunk_data in enumerate(raw_chunks):
        chunk_text = chunk_data["text"]
        chunks.append(SemanticChunk(
            chunk_id=f"chunk_{i:04d}",
            text=chunk_text,
            summary=chunk_data["summary"],
            token_estimate=len(chunk_text.split()) * 4 // 3,  # Rough estimate
            semantic_type=chunk_data["semantic_type"],
            key_concepts=chunk_data["key_concepts"],
        ))

    return chunks
```

## Notes and Gaps

- **Subword tokenization edge cases**: The source explains tokenization conceptually but omits critical practical details: how tokenizers handle whitespace at token boundaries (the " token" vs "token" distinction matters for model behavior), how to count tokens accurately using `tiktoken` or the HF tokenizer before submitting API calls, and how tokenization choices affect non-English language efficiency.
- **Attention patterns and linguistic structure**: Research shows that specific attention heads in BERT-class models specialize in syntactic functions (subject-verb agreement, coreference) — mechanistically interesting but not covered.
- **Semantic parsing**: The task of mapping natural language to formal representations (SQL, knowledge graphs, executable code) underlies many enterprise applications (text-to-SQL, NLU systems) and is not mentioned.
- **Evaluation metrics for generation**: BLEU, ROUGE, BERTScore, and METEOR for evaluating translation and summarization quality are important for practitioners comparing models but absent from the source.
- **Context window management**: How to handle documents longer than the model's context window (chunking, sliding windows, hierarchical summarization, MapReduce patterns) deserves dedicated treatment as a critical engineering concern.
- **Hybrid search (dense + sparse)**: BM25 sparse retrieval combined with dense semantic search is the state-of-the-art for production RAG but only briefly mentioned. See [[12_rag_and_grounding]].

## See Also

- [[03_neural_networks_deep_learning]]
- [[05_transformer_architecture]]
- [[06_large_language_models]]
- [[09_prompt_engineering]]
- [[12_rag_and_grounding]]
- [[15_embeddings_and_vector_databases]]
