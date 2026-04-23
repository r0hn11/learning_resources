# The Transformer Architecture

> *Cross-references: [[03_neural_networks_deep_learning]], [[04_nlp_fundamentals]], [[06_large_language_models]], [[07_diffusion_models]], [[13_multimodal_ai]]*

## Overview

Introduced in the 2017 paper "Attention Is All You Need" by Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, and Polosukhin at Google, the Transformer replaced recurrent architectures (RNNs, LSTMs) as the dominant paradigm for sequence processing. The key innovation was replacing sequential computation with self-attention: a mechanism that allows every position in a sequence to directly attend to every other position, regardless of distance, in a single parallel operation. This eliminated the recurrence bottleneck, enabled massively parallel training on GPUs, and proved to scale far better with data and compute than its predecessors.

Every major generative AI model of the 2020s — GPT, Claude, LLaMA, Gemini, PaLM, Falcon, Mistral, DALL-E, Stable Diffusion (in its text encoder and denoising network), Whisper, and hundreds of others — is built on Transformer foundations. Understanding the Transformer architecture at a mechanistic level is arguably the single highest-leverage piece of technical knowledge for a generative AI practitioner.

The architecture has two primary modes: the full encoder-decoder Transformer (original, used for translation and seq2seq tasks), the encoder-only variant (BERT, RoBERTa — used for understanding and classification), and the decoder-only variant (GPT, Claude, LLaMA — used for generation). Modern generative AI overwhelmingly uses decoder-only Transformers.

## Self-Attention Mechanism

Self-attention is the core computational primitive. For each token position in a sequence, the mechanism computes a weighted combination of all other positions' value vectors, where the weights are determined by the similarity between that position's query vector and all positions' key vectors.

### Queries, Keys, and Values

Every input token embedding x is linearly projected into three different vectors using learned weight matrices:
- **Query Q = xWᵠ**: "What information am I looking for?"
- **Key K = xWᴷ**: "What information do I contain?"
- **Value V = xWᵛ**: "What information will I contribute if attended to?"

### Scaled Dot-Product Attention

```
Attention(Q, K, V) = softmax(QKᵀ / √dₖ) · V
```

The attention score between query position i and key position j is: `score(i,j) = qᵢ · kⱼᵀ / √dₖ`. The division by √dₖ (the square root of the key dimension) prevents dot products from growing large in magnitude as dimensionality increases, which would push softmax into regions with vanishingly small gradients.

Applying softmax across all key positions for each query produces attention weights αᵢⱼ that sum to 1 — a probability distribution over which positions to attend to. The output for position i is then `oᵢ = Σⱼ αᵢⱼ · vⱼ`: a weighted combination of all value vectors.

**Computational complexity**: O(n²·d) in time and O(n²) in memory for sequence length n and dimension d. This quadratic scaling in sequence length is the fundamental bottleneck limiting context window size.

### Multi-Head Attention

Instead of computing a single attention function, the model runs h parallel "attention heads," each with its own learned projection matrices Wᵠ, Wᴷ, Wᵛ of reduced dimension dₖ = d_model/h:

```
MultiHead(Q,K,V) = Concat(head₁, ..., headₕ) · Wᴼ
where headᵢ = Attention(QWᵠᵢ, KWᴷᵢ, VWᵛᵢ)
```

Multiple heads allow the model to simultaneously attend to information from different representation subspaces. In practice, different heads specialize: some track syntactic dependencies, others track semantic relationships, others track positional patterns. The outputs are concatenated and linearly projected back to d_model via Wᴼ.

A GPT-3 class model uses 96 attention heads with d_model=12288, dₖ=128 per head.

## Positional Encoding

Self-attention is permutation-equivariant: it treats a sequence of tokens the same regardless of their order. The word order "dog bites man" vs "man bites dog" would produce identical attention patterns without positional information.

Positional encodings inject order information into token representations.

### Sinusoidal Encodings (Original Transformer)

Add a deterministic sinusoidal signal to each token embedding before processing:
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

The sinusoidal pattern at different frequencies allows the model to infer both absolute and relative position from the embedding. Does not generalize beyond the maximum sequence length used in training.

### Learned Absolute Positional Embeddings

A simple alternative: learn a separate embedding vector for each position. Used in GPT-2 and many early models. Limitation: cannot generalize beyond the training context length.

### Rotary Positional Embeddings (RoPE)

The dominant approach in modern LLMs (LLaMA, Mistral, Claude, Gemini). RoPE encodes relative positions by rotating the query and key vectors in 2D subspaces before computing attention:

```
q̃ᵢ = R(θ·pos_i) · qᵢ
```

Where R is a rotation matrix parameterized by angular frequency θ and position. The dot product of two rotated vectors depends only on their relative position: `q̃ᵢ · k̃ⱼ = f(qᵢ, kⱼ, pos_i - pos_j)`. RoPE enables better generalization to longer sequences than seen in training (via RoPE scaling / YaRN / LongRoPE techniques).

### ALiBi (Attention with Linear Biases)

Alternative used in some models: add a position-dependent linear bias to attention scores rather than modifying embeddings. Simpler, demonstrates good length generalization.

## The Transformer Block

The fundamental computational unit, repeated N times (typically 32-128 layers in large models):

```
Input x
  ↓
Layer Norm (Pre-LN)
  ↓
Multi-Head Self-Attention
  ↓
Residual: x = x + Attention_output
  ↓
Layer Norm (Pre-LN)
  ↓
Feed-Forward Network (MLP)
  ↓
Residual: x = x + FFN_output
  ↓
Output x
```

**Residual connections** (x + Sublayer(x)) are critical for training very deep networks: they provide direct gradient paths from output to early layers, preventing vanishing gradients. The residual stream interpretation (mechanistic interpretability) views the Transformer as all components reading from and writing to a shared residual stream — a powerful framing for understanding information flow.

**Pre-LN vs Post-LN**: The original paper applies LayerNorm after each sublayer (Post-LN). Modern LLMs use Pre-LN (normalize before each sublayer), which is more stable for very deep networks and is standard in LLaMA, PaLM, and others.

## Feed-Forward Network Sublayer

Each transformer block contains a position-wise FFN applied identically to each token's representation:

**Standard (original)**: `FFN(x) = max(0, xW₁ + b₁)W₂ + b₂` — two linear layers with ReLU

**Modern (SwiGLU)**: `FFN(x) = (Swish(xW_gate) ⊙ xW₁) · W₂` — gated variant with Swish activation, three weight matrices, outperforms standard FFN empirically.

The FFN dimension is typically 4x the hidden dimension in the original Transformer (d_ff = 4·d_model) but varies: LLaMA uses an expansion of ~2.67x with SwiGLU.

The FFN is now understood (from mechanistic interpretability research) to function as a key-value memory: keys W₁ detect patterns in the residual stream, values W₂ specify what information to add, and the nonlinearity provides the matching function.

## Transformer Variants

| Type | Attention | Models | Primary Use |
|------|-----------|--------|-------------|
| **Encoder-only** | Bidirectional (all positions see all) | BERT, RoBERTa, DeBERTa | Understanding: classification, NER, embedding |
| **Decoder-only** | Causal (only left context visible) | GPT, Claude, LLaMA, Mistral | Generation: text, code, conversation |
| **Encoder-Decoder** | Bidirectional encoder + causal decoder | T5, BART, mBART, FLAN-T5 | Translation, summarization, seq2seq |

**Causal masking** in decoder-only models: The attention weight matrix is masked so position i can only attend to positions ≤ i. This ensures autoregressive generation remains consistent with training (where the model predicts each token from only previous tokens).

## Modern Architectural Innovations

### FlashAttention (Dao et al., 2022)

The standard attention implementation requires materializing the N×N attention weight matrix in GPU HBM (high-bandwidth memory), which is both memory-intensive and slow due to memory bandwidth limits. FlashAttention reformulates attention to process tiles of Q, K, V in SRAM (on-chip, fast memory), recomputing attention scores rather than storing them:

- 2-4x faster than standard attention implementations
- Memory footprint linear in sequence length rather than quadratic
- Exact attention (not an approximation)
- FlashAttention-2 and -3 provide further optimizations

FlashAttention is now the standard implementation in vLLM, HuggingFace Transformers, and all production serving frameworks. It directly enables longer context windows by making the memory cost tractable.

### Grouped Query Attention (GQA)

In standard multi-head attention, each of the h attention heads has its own K and V projections — expensive in memory (KV cache scales with h×n at inference). GQA reduces this by sharing K and V projections across groups of query heads:

- Multi-head attention (MHA): h query heads, h key heads, h value heads
- Grouped Query Attention (GQA): h query heads, g key heads (g < h), g value heads
- Multi-Query Attention (MQA): h query heads, 1 key head, 1 value head (extreme reduction)

LLaMA 2 (34B, 70B), LLaMA 3, and Mistral use GQA, significantly reducing KV cache memory at long context lengths with minimal quality degradation.

### KV Cache

During autoregressive inference (token-by-token generation), each new token requires computing attention over all previous tokens. Without caching, this requires recomputing K and V for every previous token at every step — O(n²) total computation for a sequence of length n.

The KV cache stores the computed key and value tensors for all previous positions. At each new token, only the new token's K and V need to be computed, then appended to the cache. This reduces inference time from O(n²) to O(n) at the cost of O(n·d) memory per sequence.

At long context lengths (100K+ tokens), KV cache memory becomes a dominant factor in GPU memory budget. GQA, quantized KV caches, and PagedAttention (vLLM) address this.

### Mixture of Experts (MoE)

MoE layers replace the dense FFN with multiple "expert" FFN networks and a learned router:

```
MoE(x) = Σᵢ gᵢ(x) · Expert_i(x)
```

The router selects the top-k experts (typically k=2) for each token, routing to different experts for different inputs. Only the selected experts are computed — typically 8-64 out of 8-256 total experts. This enables:
- Massive parameter counts (Mixtral 8x7B = 47B total parameters but only 13B active per token)
- Comparable quality to a dense model of the active parameter count
- Higher throughput than a dense model of the same total size

Used in Mixtral 8x7B, Mixtral 8x22B, GPT-4 (rumored), DeepSeek-V2, and increasingly prevalent in production systems.

### RMSNorm

A simplified alternative to LayerNorm:
```
RMSNorm(x) = x / RMS(x) · γ,   where RMS(x) = √(mean(x²))
```

Omits the mean subtraction step of LayerNorm (centering). Computationally cheaper and empirically equivalent. Standard in LLaMA, Mistral, and most modern open models.

## Scaling Laws and Architecture Design

Architecture decisions (depth, width, number of heads, FFN dimension, vocabulary size) interact with training compute and data in quantifiable ways:

The Chinchilla scaling laws suggest optimal model size for a given compute budget. For architecture design:
- Depth and width scale roughly proportionally in practice (d_model ~ N^0.5, layers ~ N^0.5)
- Increasing depth is generally more efficient than increasing width alone
- The number of attention heads typically scales with d_model (keeping head dimension constant ~64-128)
- Vocabulary size (32K-128K) has relatively modest impact on model quality

## Implementation: Real-World Scenarios

### 1. Custom Attention for Long-Document Analysis

```python
"""
Sliding window attention implementation for processing documents longer than
the model's context window. Uses overlapping windows to maintain context
at chunk boundaries. Applicable to contract analysis, academic paper review,
and long-form content generation.
"""
import anthropic
import json
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class DocumentChunk:
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    is_continuation: bool


def create_sliding_window_chunks(
    document: str,
    max_chunk_chars: int = 15000,   # ~3750 tokens at 4 chars/token
    overlap_chars: int = 2000,       # Overlap to maintain context at boundaries
) -> list[DocumentChunk]:
    """
    Split a long document into overlapping chunks for sequential processing.
    Overlap ensures context at chunk boundaries is not lost.
    Splits at paragraph boundaries where possible.
    """
    chunks = []
    start = 0
    chunk_index = 0

    while start < len(document):
        end = start + max_chunk_chars

        # Try to split at paragraph boundary
        if end < len(document):
            # Look for paragraph break near the end of the chunk
            para_break = document.rfind("\n\n", start + max_chunk_chars // 2, end)
            if para_break != -1:
                end = para_break + 2
            else:
                # Fall back to sentence boundary
                sentence_break = document.rfind(". ", start + max_chunk_chars // 2, end)
                if sentence_break != -1:
                    end = sentence_break + 2

        chunks.append(DocumentChunk(
            chunk_index=chunk_index,
            text=document[start:min(end, len(document))],
            start_char=start,
            end_char=min(end, len(document)),
            is_continuation=(chunk_index > 0),
        ))

        chunk_index += 1
        start = max(start + 1, end - overlap_chars)  # Step forward with overlap

        if start >= len(document):
            break

    return chunks


def analyze_long_document(
    document: str,
    analysis_goal: str,
    document_type: str = "contract",
) -> dict:
    """
    Analyze a document longer than the model's context window using
    hierarchical chunk analysis + synthesis.

    Phase 1: Extract information from each chunk independently
    Phase 2: Synthesize findings across all chunks into a coherent analysis
    """
    chunks = create_sliding_window_chunks(document)
    chunk_analyses = []

    # Phase 1: Per-chunk analysis
    system = f"""You are an expert {document_type} analyst.
You are analyzing one section of a longer document.
Extract all relevant information for the stated goal.
Note if information appears to be continued from a prior section.
Be thorough — information not captured here may be lost."""

    for chunk in chunks:
        context_note = "(This is a continuation of the document.)" if chunk.is_continuation else ""

        prompt = f"""Analysis goal: {analysis_goal}

{context_note}
<document_section chunk="{chunk.chunk_index + 1}">
{chunk.text}
</document_section>

Extract all relevant information for the analysis goal. Return JSON:
{{
  "relevant_findings": ["<finding 1>", "<finding 2>"],
  "key_entities": ["<entity 1>", "<entity 2>"],
  "flags": ["<anything unusual or requiring attention>"],
  "continued_items": ["<items that appear to continue into/from adjacent sections>"]
}}"""

        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": prompt}]
        )
        chunk_analysis = json.loads(response.content[0].text)
        chunk_analysis["chunk_index"] = chunk.chunk_index
        chunk_analyses.append(chunk_analysis)

    # Phase 2: Synthesis across all chunks
    synthesis_prompt = f"""You analyzed a {document_type} in {len(chunks)} sections.
Here are the findings from each section:

{json.dumps(chunk_analyses, indent=2)}

Analysis goal: {analysis_goal}

Synthesize all findings into a comprehensive analysis. Return JSON:
{{
  "executive_summary": "<3-5 sentence overview>",
  "key_findings": ["<consolidated finding 1>", "<consolidated finding 2>"],
  "risks": ["<risk 1>", "<risk 2>"],
  "action_items": ["<action 1>", "<action 2>"],
  "overall_assessment": "<brief verdict>"
}}"""

    synthesis_response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2048,
        messages=[{"role": "user", "content": synthesis_prompt}]
    )

    synthesis = json.loads(synthesis_response.content[0].text)
    synthesis["chunk_count"] = len(chunks)
    synthesis["document_length_chars"] = len(document)

    return synthesis
```

### 2. Structured Transformer Output via Function Calling

```python
"""
Production pattern for reliable structured output using LLM function calling.
Demonstrates how to use the Transformer's next-token prediction to produce
validated, typed outputs — overcoming the fundamental open-vocabulary generation challenge.
"""
import anthropic
import json
from typing import Any

client = anthropic.Anthropic()


def extract_financial_metrics(earnings_report_text: str) -> dict[str, Any]:
    """
    Extract structured financial metrics from an earnings report.
    Uses tool_use (function calling) to guarantee structured output
    rather than hoping the model produces parseable JSON.
    """
    tools = [
        {
            "name": "record_financial_metrics",
            "description": "Record the extracted financial metrics from the earnings report",
            "input_schema": {
                "type": "object",
                "properties": {
                    "company_name": {"type": "string"},
                    "fiscal_period": {"type": "string", "description": "e.g., Q3 2024"},
                    "revenue_usd_millions": {"type": "number"},
                    "revenue_growth_yoy_pct": {"type": "number"},
                    "gross_margin_pct": {"type": "number"},
                    "operating_income_usd_millions": {"type": "number"},
                    "net_income_usd_millions": {"type": "number"},
                    "eps_basic": {"type": "number"},
                    "guidance_revenue_next_quarter": {"type": "number", "description": "null if not provided"},
                    "key_quotes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "2-3 most significant management statements"
                    },
                    "risks_mentioned": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "required": ["company_name", "fiscal_period", "revenue_usd_millions"]
            }
        }
    ]

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        tools=tools,
        tool_choice={"type": "auto"},
        messages=[{
            "role": "user",
            "content": f"""Extract all financial metrics from this earnings report.
Use the record_financial_metrics tool to return structured data.

<earnings_report>
{earnings_report_text[:6000]}
</earnings_report>"""
        }]
    )

    # Extract tool call result
    for block in response.content:
        if block.type == "tool_use" and block.name == "record_financial_metrics":
            return block.input

    raise ValueError("Model did not return structured financial metrics via tool call")


def batch_earnings_analysis(reports: list[dict]) -> list[dict]:
    """Process multiple earnings reports and return structured dataset."""
    results = []
    for report in reports:
        try:
            metrics = extract_financial_metrics(report["text"])
            metrics["source_id"] = report.get("id")
            metrics["extraction_status"] = "success"
        except Exception as e:
            metrics = {
                "source_id": report.get("id"),
                "extraction_status": "failed",
                "error": str(e)
            }
        results.append(metrics)
    return results
```

### 3. Attention Pattern Analysis for Model Debugging

```python
"""
Debug and interpret model attention patterns by analyzing which parts
of a prompt the model focuses on. Useful for diagnosing unexpected outputs
and understanding how models process structured data.
"""
import anthropic
import json

client = anthropic.Anthropic()


def analyze_model_reasoning(
    prompt: str,
    response: str,
    failure_description: str = None,
) -> dict:
    """
    Use a powerful model to analyze why another model produced a specific response.
    Useful for: debugging hallucinations, explaining unexpected outputs,
    identifying which prompt elements influenced the response.

    This is a meta-analysis pattern: using LLM reasoning about LLM reasoning.
    """
    analysis_prompt = f"""You are an expert in large language model behavior and failure modes.

Analyze why an AI model produced the given response to the given prompt.

<original_prompt>
{prompt}
</original_prompt>

<model_response>
{response}
</model_response>

{f'<failure_description>{failure_description}</failure_description>' if failure_description else ''}

Provide a systematic analysis:

Return JSON:
{{
  "likely_reasoning_path": "<step-by-step reconstruction of how the model likely processed this>",
  "dominant_prompt_elements": [
    {{"element": "<specific text>", "influence": "<how it shaped the response>"}}
  ],
  "failure_mode": "<classification: hallucination|instruction_following|context_confusion|sycophancy|other|none>",
  "failure_cause": "<root cause analysis if failure>",
  "prompt_improvements": [
    "<specific change to prompt to prevent this failure>"
  ],
  "confidence": <0.0-1.0>
}}"""

    response_obj = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1500,
        messages=[{"role": "user", "content": analysis_prompt}]
    )

    return json.loads(response_obj.content[0].text)
```

## Notes and Gaps

The source provides a solid conceptual overview. The following topics warrant deeper treatment for practitioners:

- **FlashAttention implementation details**: The tiling algorithm, SRAM/HBM memory hierarchy, and why recomputation in the backward pass is cheaper than storing activations are important for understanding the engineering behind context length scaling.
- **KV cache memory math**: Concrete calculation of KV cache memory for given sequence lengths, head counts, and precision — essential for capacity planning in production deployment.
- **Speculative decoding**: The draft-then-verify paradigm using small + large model pairs for 2-3x inference speedup. Not covered in the architecture chapter despite being architecturally significant.
- **State Space Models (Mamba)**: Linear-time sequence models that challenge Transformer dominance for certain use cases. Not mentioned in source.
- **RWKV**: A hybrid RNN-Transformer that achieves Transformer-like quality with linear inference complexity. Practically relevant for edge deployment.
- **Mechanistic interpretability**: The superposition hypothesis, polysemanticity, circuit analysis (induction heads, indirect object identification circuit) provide deep insight into how Transformers actually implement algorithms internally.
- **Quantization impact on architecture**: How INT8/INT4 quantization interacts with specific architectural choices (QKV projection dimensions, normalization placement) is important for deployment.

## See Also

- [[03_neural_networks_deep_learning]]
- [[04_nlp_fundamentals]]
- [[06_large_language_models]]
- [[07_diffusion_models]]
- [[13_multimodal_ai]]
- [[15_embeddings_and_vector_databases]]
- [[17_mlops_and_deployment]]

---

## FlashAttention & Memory-Efficient Attention

The quadratic memory cost of standard attention — materializing the full N×N attention matrix in GPU high-bandwidth memory (HBM) — is the primary barrier to long context windows. A sequence of 128K tokens requires storing a matrix with 128K² ≈ 16.4 billion entries; at float16 that is ~33 GB of HBM just for the attention weights, before counting activations or KV tensors. FlashAttention eliminates this bottleneck through IO-aware algorithm design.

### IO-Aware Attention Tiling

GPU memory has a two-level hierarchy: HBM (high-bandwidth, large, ~80 GB on A100) and SRAM (on-chip, fast, ~20 MB). Standard attention is HBM-bound: each attention step reads Q, K, V from HBM, materializes the full attention matrix back to HBM, then reads it again to multiply with V — four full HBM round-trips per layer. The computational intensity is low relative to the memory traffic.

FlashAttention (Dao et al., 2022) restructures attention into tiles small enough to fit in SRAM. For each tile of query rows and key/value columns:
1. Load Q tile, K tile, V tile into SRAM
2. Compute attention scores for that tile: `S = Q_tile @ K_tile^T / sqrt(d_k)`
3. Apply online softmax (using the log-sum-exp trick to accumulate normalizing statistics across tiles)
4. Accumulate the weighted value sum into the output

The attention matrix is never materialized in HBM; only the final output and the softmax normalization statistics are written back. This reduces HBM reads/writes from O(N²) to O(N), making attention HBM-traffic linear in sequence length rather than quadratic.

**FlashAttention-1 vs FlashAttention-2 vs FlashAttention-3**:

| Version | Key Improvements | Throughput Gain |
|---------|-----------------|-----------------|
| FA-1 (2022) | Tiling, online softmax, backward recomputation | 2-4x vs standard |
| FA-2 (2023) | Reduced non-matmul FLOPs, better parallelization across Q blocks, improved thread block scheduling | 2x over FA-1 |
| FA-3 (2024) | Asynchronous execution for H100/H800, warp specialization, FP8 support, 2-tile pipelining | 1.5-2x over FA-2 |

FlashAttention-2 reorganizes which dimension is parallelized: FA-1 parallelizes across K/V sequence positions, which leads to idle warps when the sequence is long but the batch is small; FA-2 parallelizes across Q positions and batch dimensions, fully utilizing the GPU's parallel compute units and eliminating the warp-idle problem. FA-3 further targets H100's asynchronous DMA engine, overlapping data loading with compute using software pipelining — a technique borrowed from classical HPC. At FP8 precision on H100, FA-3 achieves >75% of theoretical peak hardware FLOPS for attention.

### PagedAttention and KV Cache Management in Serving

A different memory problem arises during multi-user LLM serving: KV cache fragmentation. Each active request allocates a contiguous block of HBM for its KV cache, sized for the maximum sequence length. Because request lengths are unpredictable, these pre-allocated blocks are often partially empty — fragmentation wastes 60-80% of KV cache memory in naive implementations, drastically reducing the number of concurrent users a server can support.

PagedAttention (Kwon et al., 2023 — the vLLM paper) borrows the virtual memory paging abstraction from operating systems:
- The KV cache is divided into fixed-size *pages* (blocks of K/V tensors for a fixed number of tokens, typically 16)
- Each request is assigned a *page table* mapping logical sequence positions to physical pages in the KV buffer
- Pages are allocated on demand as tokens are generated; no upfront maximum-length reservation is required
- Pages from different requests can share the same physical memory when they have identical prefixes (e.g., all requests sharing the same system prompt share those KV pages)

The result is near-zero fragmentation, 2-4x more concurrent requests than naive KV cache management, and prefix caching essentially for free.

```python
# Pseudocode: Flash Attention vs naive attention — memory comparison
def naive_attention_memory(seq_len: int, d_model: int, num_heads: int, batch: int = 1):
    """Memory in bytes for naive attention (float16)."""
    d_k = d_model // num_heads
    qkv_bytes = 3 * batch * num_heads * seq_len * d_k * 2        # Q, K, V tensors
    attn_matrix_bytes = batch * num_heads * seq_len * seq_len * 2  # N×N attention scores
    total = qkv_bytes + attn_matrix_bytes
    return {"total_gb": total / 1e9, "attn_matrix_gb": attn_matrix_bytes / 1e9}

def flash_attention_memory(seq_len: int, d_model: int, num_heads: int, batch: int = 1):
    """Memory in bytes for FlashAttention (no N×N matrix materialized)."""
    d_k = d_model // num_heads
    qkv_bytes   = 3 * batch * num_heads * seq_len * d_k * 2  # same Q, K, V
    output_bytes = batch * num_heads * seq_len * d_k * 2      # output tensor
    lse_bytes    = batch * num_heads * seq_len * 4            # log-sum-exp stats (float32)
    total = qkv_bytes + output_bytes + lse_bytes
    return {"total_gb": total / 1e9}

# LLaMA-3 70B, single attention layer, 32K context, batch=1
seq = 32768; d_model = 8192; heads = 64
naive = naive_attention_memory(seq, d_model, heads)
flash = flash_attention_memory(seq, d_model, heads)
print(f"Naive: {naive['total_gb']:.2f} GB | Flash: {flash['total_gb']:.2f} GB")
# Naive: ~17 GB  |  Flash: ~1.1 GB  (per-layer, single request)

# Using PyTorch 2.0 SDPA — dispatches to FlashAttention automatically
import torch
import torch.nn.functional as F

def attention_with_flash(q, k, v, is_causal=True):
    """PyTorch 2.0+ auto-dispatches to FlashAttention when:
    - CUDA tensors, dtype=float16 or bfloat16, head_dim <= 128."""
    with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False,
                                        enable_mem_efficient=False):
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
```

---

## KV Cache Internals

The KV cache is the mechanism that makes autoregressive decoding computationally feasible. Without it, generating token N requires recomputing attention over all N-1 previous tokens — O(N²) total operations for a full sequence. With caching, each decode step costs O(1) attention computation for the new token.

### What Gets Cached

During the prefill phase (processing the input prompt in parallel), the model computes K and V projections for every input token at every transformer layer. These are stored in a pre-allocated memory buffer indexed by `[layer, kv_head, position, head_dim]`.

For each layer `l` and KV head `h`:
- `K[l][h][t]` = `W_K[l][h] @ hidden_state[t]`  (shape: `[head_dim]`)
- `V[l][h][t]` = `W_V[l][h] @ hidden_state[t]`  (shape: `[head_dim]`)

Query vectors are **not** cached — they are needed only at the step when the corresponding token is being generated (the attending token), not at subsequent steps. At each decode step, only the new token's Q is computed, while K and V are appended to the cache.

### Memory Formula

```
KV cache bytes = 2 × num_layers × num_kv_heads × head_dim × max_seq_len × bytes_per_element × batch_size
```

```python
def estimate_kv_cache_size(num_layers, num_kv_heads, head_dim,
                            max_seq_len, dtype_bytes=2, batch_size=1):
    """
    Estimate KV cache memory for a given model configuration.
    dtype_bytes: 2=float16/bfloat16, 1=int8, 0.5=int4
    """
    bytes_total = (2 * num_layers * num_kv_heads * head_dim
                   * max_seq_len * dtype_bytes * batch_size)
    return {
        "bytes_per_token": 2 * num_layers * num_kv_heads * head_dim * dtype_bytes,
        "total_gb": bytes_total / 1e9,
    }

# LLaMA-3 70B: 80 layers, 8 KV heads (GQA), head_dim=128
llama70b = estimate_kv_cache_size(80, 8, 128, max_seq_len=128_000)
print(f"LLaMA-3 70B @ 128K ctx: {llama70b['total_gb']:.1f} GB")  # ~20.5 GB

# GPT-3 175B: 96 layers, 96 KV heads (MHA), head_dim=128
gpt3 = estimate_kv_cache_size(96, 96, 128, max_seq_len=4096)
print(f"GPT-3 @ 4K ctx: {gpt3['total_gb']:.2f} GB")  # ~1.2 GB

# Impact of quantization
llama70b_int8 = estimate_kv_cache_size(80, 8, 128, 128_000, dtype_bytes=1)
print(f"LLaMA-3 70B @ 128K, INT8 KV: {llama70b_int8['total_gb']:.1f} GB")  # ~10.2 GB
```

### Prefix Caching and Prompt Caching

When many requests share a common prefix (system prompt, few-shot examples, a long document), the KV tensors for that prefix can be computed once and reused:

- **Anthropic prompt caching**: Explicit `cache_control` markers in the API. Cached prefix tokens cost ~10% of normal input token price; up to 90% cost reduction on repeated long system prompts. Cache TTL: 5 minutes (default) to 1 hour.
- **OpenAI automatic prefix caching**: Automatically caches prefixes >1024 tokens at a 50% discount, no API changes required.
- **vLLM prefix caching**: Hash-indexed KV pages; pages with matching hashes are reused without recomputation across concurrent requests.

### KV Cache Quantization

| KV Precision | Memory (vs FP16) | Quality Impact |
|-------------|-----------------|----------------|
| FP16 baseline | 1.0× | None |
| INT8 | 0.5× | Negligible on most tasks |
| FP8 (E4M3) | 0.5× | Marginally better than INT8 |
| INT4 | 0.25× | Noticeable on long-range retrieval |

---

## Rotary Positional Embeddings (RoPE)

### Why Absolute Sinusoidal PE Fails at Long Contexts

The original sinusoidal positional embeddings (and learned absolute PE used in GPT-2) have two fundamental limitations:

1. **Training-length ceiling**: The model only sees positions up to `max_position` during training. Positions beyond this ceiling are out-of-distribution, causing catastrophic quality degradation.
2. **Absolute vs. relative information**: Attention should model *relative* distance (is this adjective 2 or 200 tokens from the noun?), not absolute position. Sinusoidal PE encodes absolute position; the model must learn relative relationships indirectly through attention weights, which is fragile.

### RoPE: Rotating Q and K by Position-Dependent Angle

RoPE (Su et al., 2021) encodes position by rotating Q and K vectors in 2D subspaces before computing their dot product. The key property: a rotation applied consistently to both the query at position m and the key at position n means their dot product depends only on the relative offset `m - n`:

```
q̃_m = R(m·Θ) · q_m
k̃_n = R(n·Θ) · k_n
⟨q̃_m, k̃_n⟩ = f(q_m, k_n, m − n)   ← only relative position
```

The rotation matrix `R(α)` operates block-diagonally on pairs of dimensions `[x_{2i}, x_{2i+1}]`:
```
[x_{2i}  ]  →  [cos(α_i)·x_{2i}  − sin(α_i)·x_{2i+1}]
[x_{2i+1}]     [sin(α_i)·x_{2i}  + cos(α_i)·x_{2i+1}]
```

Angular frequencies: `θ_i = base^(-2i/d)`, `base = 10000` (original), scaled in modern models.

```python
import torch

def precompute_rope_freqs(dim: int, max_seq_len: int, base: float = 10000.0):
    """Precompute cos/sin rotation tables for RoPE."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, inv_freq)          # [seq_len, dim/2]
    return freqs.cos(), freqs.sin()           # each: [seq_len, dim/2]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Apply RoPE to query or key tensor.
    x:   [batch, heads, seq_len, head_dim]
    cos, sin: [seq_len, head_dim/2]
    """
    seq_len = x.shape[-2]
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)  # [1, 1, seq, dim/2]
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    x_even, x_odd = x[..., 0::2], x[..., 1::2]   # split along head_dim
    rotated = torch.stack([
        x_even * cos - x_odd * sin,               # new even dims
        x_even * sin + x_odd * cos,               # new odd dims
    ], dim=-1)
    return rotated.flatten(-2)                     # [batch, heads, seq, head_dim]


# In a transformer layer:
# cos_tab, sin_tab = precompute_rope_freqs(head_dim=128, max_seq_len=131072, base=500000.0)
# q = apply_rope(q, cos_tab, sin_tab)
# k = apply_rope(k, cos_tab, sin_tab)
```

### Context Extension: YaRN, LongRoPE, NTK-Aware Scaling

RoPE's base frequency determines the wavelengths of the rotations. When generating beyond the training context length, high-frequency dimensions cycle through their full period many times, causing aliasing — the model cannot distinguish position 4097 from position 1 in those dimensions.

**NTK-aware scaling**: Increase the RoPE base from 10000 to a larger value (e.g., 500000 in LLaMA-3, 1,000,000 in Mistral's longest variants). This proportionally stretches all rotation wavelengths, enabling generalization to longer contexts without fine-tuning in some cases, but with some resolution loss at short context.

**YaRN** (Peng et al., 2023): Non-uniform scaling — low-frequency (long-wavelength) dimensions are scaled by the extension ratio; high-frequency dimensions are left unchanged. A temperature correction is applied to the attention softmax to compensate for the resulting distribution shift. Achieves lower perplexity at extended context than linear interpolation or uniform base scaling.

**LongRoPE** (Microsoft, 2024): Uses evolutionary search to find per-dimension interpolation coefficients rather than applying a formula. Enables Phi-3 models to achieve 2M-token context with minimal quality loss.
