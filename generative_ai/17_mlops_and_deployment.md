# MLOps & Deployment

> **Category:** Industry & Practice
> **Prerequisites:** [[06_large_language_models]], [[10_fine_tuning_transfer_learning]], [[12_rag_and_grounding]]

Taking a generative AI model from prototype to a reliable production system involves a discipline that borrows from classical DevOps, software engineering, and data engineering — but must be adapted for the non-deterministic, resource-intensive, and rapidly evolving nature of large language models. This chapter covers the full production stack: inference infrastructure, CI/CD pipelines for ML, monitoring, drift detection, A/B testing, and orchestration with containers and feature stores.

---

## The GenAI Production Stack

A production generative AI system is not merely an LLM behind an HTTP endpoint. It is a layered architecture:

```
Foundation Model → Inference Engine → API Gateway → Application Layer → Observability & Guardrails
```

Each layer has distinct operational concerns. The foundation model may be a proprietary API (Anthropic Claude, OpenAI GPT-4o), a managed cloud offering (AWS Bedrock, Azure AI Foundry, Google Vertex AI), or a self-hosted open-weight model (LLaMA 3, Mistral, Qwen). The inference engine handles batching, caching, and hardware acceleration. The API gateway enforces rate limits, authentication, and routing. The application layer implements business logic, prompt construction, and RAG pipelines. Observability closes the loop with monitoring, alerting, and evaluation.

---

## Inference Infrastructure

### Serving Frameworks

For self-hosted open-weight models, the choice of serving framework dominates cost and latency outcomes:

- **vLLM** — the de facto standard for high-throughput LLM serving. Uses *PagedAttention* to manage KV cache as virtual memory pages, enabling continuous batching and near-zero memory waste. Can achieve 10-20x higher throughput than naive implementations.
- **TGI (Text Generation Inference)** — HuggingFace's production-ready server. Supports quantization (GPTQ, AWQ), speculative decoding, and tensor parallelism out of the box.
- **TensorRT-LLM** — NVIDIA's framework for maximum GPU efficiency; compiles models into optimized TensorRT engines. Best-in-class throughput on A100/H100 hardware.
- **Ollama** — development and edge deployment made simple; packages models with their runtime into a single binary.

### Quantization and Cost Reduction

Running a 70B-parameter model at FP16 requires approximately 140 GB of GPU VRAM — roughly two A100-80GB GPUs. Quantization reduces this significantly:

| Precision | Memory (70B model) | Throughput impact |
|-----------|-------------------|-------------------|
| FP16 | ~140 GB | Baseline |
| INT8 | ~70 GB | Slight (~5%) quality loss |
| INT4 (GPTQ/AWQ) | ~35 GB | Moderate quality loss, viable for many tasks |
| GGUF (Q4_K_M) | ~40 GB | CPU-deployable, reasonable quality |

### FastAPI Model Serving

A production-grade FastAPI wrapper around a vLLM backend with health checks, request validation, and async streaming:

```python
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from openai import AsyncOpenAI  # vLLM exposes an OpenAI-compatible API
import asyncio, logging, time, uuid

logger = logging.getLogger(__name__)

app = FastAPI(title="LLM Serving Gateway", version="1.0.0")

# vLLM server exposes OpenAI-compatible API on localhost:8000
client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="token-abc123")

class CompletionRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32_000)
    model: str = Field(default="meta-llama/Meta-Llama-3-70B-Instruct")
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = False

class CompletionResponse(BaseModel):
    request_id: str
    text: str
    model: str
    latency_ms: float
    input_tokens: int
    output_tokens: int

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": time.time()}

@app.post("/v1/complete", response_model=CompletionResponse)
async def complete(req: CompletionRequest):
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    try:
        response = await client.chat.completions.create(
            model=req.model,
            messages=[{"role": "user", "content": req.prompt}],
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
    except Exception as e:
        logger.error(f"[{request_id}] Inference error: {e}")
        raise HTTPException(status_code=502, detail="Upstream model error")

    latency_ms = (time.perf_counter() - t0) * 1000
    choice = response.choices[0]

    logger.info(
        f"[{request_id}] model={req.model} "
        f"in={response.usage.prompt_tokens} out={response.usage.completion_tokens} "
        f"latency={latency_ms:.1f}ms"
    )

    return CompletionResponse(
        request_id=request_id,
        text=choice.message.content,
        model=req.model,
        latency_ms=latency_ms,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )
```

---

## CI/CD for Machine Learning

Classical CI/CD (build → test → deploy) must be extended for ML pipelines to incorporate data validation, model evaluation, and staged rollouts.

### Pipeline Stages

1. **Data validation** — assert schema correctness, detect distribution shift in new training data, check for label leakage.
2. **Model training** — reproducible training runs with pinned dependencies and logged hyperparameters.
3. **Model evaluation** — automated evaluation against a held-out benchmark. Gate deployment on minimum quality thresholds.
4. **Model registration** — push the validated model artifact to a model registry with metadata (metrics, training data lineage, Git SHA).
5. **Staged rollout** — canary deploy to 5% of traffic, evaluate live metrics, promote or rollback.

### MLflow Experiment Tracking

```python
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

EXPERIMENT_NAME = "llm-classifier-v2"
mlflow.set_experiment(EXPERIMENT_NAME)

def train_and_log(model, X_train, y_train, X_val, y_val, params: dict):
    with mlflow.start_run() as run:
        mlflow.log_params(params)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "f1_macro": f1_score(y_val, y_pred, average="macro"),
        }
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_train, y_pred)
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=signature,
            registered_model_name="intent-classifier",
        )

        mlflow.set_tag("training_data_version", "v2024-11")
        mlflow.set_tag("git_commit", "a3f9b2c")

        print(f"Run ID: {run.info.run_id}")
        print(f"Metrics: {metrics}")
        return run.info.run_id
```

---

## Monitoring and Drift Detection

Deployed models degrade silently. The data distribution that users present in production may diverge from the training distribution over time — a phenomenon called *data drift* or *covariate shift*. For generative models, output quality can also degrade due to prompt changes, upstream API updates, or user behavior shifts.

### Types of Drift

- **Data drift** — input feature distributions shift (e.g., users start asking about topics not well-represented in training data).
- **Concept drift** — the relationship between inputs and correct outputs changes (e.g., regulatory changes make previously correct answers wrong).
- **Label drift** — the distribution of output categories shifts (e.g., sentiment distribution of customer messages changes seasonally).
- **Quality drift** — LLM output quality drops without a clear input signal; common after upstream provider model updates.

### Drift Detection with Evidently

```python
import pandas as pd
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TextOverviewPreset
from evidently.metrics import (
    ColumnDriftMetric,
    DatasetDriftMetric,
    TextDescriptorsDriftMetric,
)

def run_drift_report(
    reference_df: pd.DataFrame,
    production_df: pd.DataFrame,
    text_columns: list[str],
    output_path: str = "drift_report.html",
) -> dict:
    """
    Compare production data against reference (training) data.
    Returns a dict of drift metrics; saves HTML report for review.
    """
    column_mapping = ColumnMapping(text_features=text_columns)

    report = Report(metrics=[
        DatasetDriftMetric(),
        DataDriftPreset(),
        TextDescriptorsDriftMetric(column_name=text_columns[0]),
    ])

    report.run(
        reference_data=reference_df,
        current_data=production_df,
        column_mapping=column_mapping,
    )
    report.save_html(output_path)

    results = report.as_dict()
    drift_detected = results["metrics"][0]["result"]["dataset_drift"]
    drift_share = results["metrics"][0]["result"]["share_of_drifted_columns"]

    summary = {
        "dataset_drift_detected": drift_detected,
        "drifted_column_share": drift_share,
        "report_path": output_path,
    }

    if drift_detected and drift_share > 0.3:
        # Trigger alerting pipeline
        send_drift_alert(summary)

    return summary


def send_drift_alert(summary: dict):
    """Placeholder: integrate with PagerDuty, Slack, or your incident system."""
    print(f"[ALERT] Significant data drift detected: {summary}")
```

---

## A/B Testing Models

Model A/B testing differs from traditional web A/B testing: evaluation must account for response quality (not just click rates), and tests require careful bias controls since LLM outputs are high-variance.

### Design Principles

- **Randomize at the user level**, not request level, to avoid within-session inconsistency.
- **Define clear metrics upfront** — task completion rate, user rating, downstream conversion, latency, cost.
- **Set minimum sample sizes** — use power analysis to determine required traffic volume for statistical significance.
- **Separate concerns** — test one variable at a time: prompt template, model version, temperature, system prompt.

```python
import hashlib
from enum import Enum
from dataclasses import dataclass
from typing import Callable

class ModelVariant(str, Enum):
    CONTROL = "gpt-4o-mini"
    TREATMENT = "gpt-4o"

@dataclass
class ABTestConfig:
    experiment_name: str
    control_variant: ModelVariant
    treatment_variant: ModelVariant
    treatment_fraction: float = 0.1  # 10% traffic to treatment

def assign_variant(user_id: str, config: ABTestConfig) -> ModelVariant:
    """
    Stable, deterministic assignment: same user always sees same variant.
    Uses hashing for uniformity without requiring a database lookup.
    """
    key = f"{config.experiment_name}:{user_id}"
    hash_int = int(hashlib.sha256(key.encode()).hexdigest(), 16)
    bucket = (hash_int % 1000) / 1000.0  # [0.0, 1.0)

    if bucket < config.treatment_fraction:
        return config.treatment_variant
    return config.control_variant

def get_model_for_user(user_id: str, config: ABTestConfig) -> str:
    variant = assign_variant(user_id, config)
    # Log the assignment for analysis
    log_ab_assignment(user_id, config.experiment_name, variant.value)
    return variant.value

def log_ab_assignment(user_id: str, experiment: str, variant: str):
    # In production: write to your analytics store (BigQuery, Snowflake, etc.)
    print(f"AB_ASSIGN user={user_id} experiment={experiment} variant={variant}")
```

---

## Kubernetes and Docker for ML

### Containerizing an LLM Service

```dockerfile
# Dockerfile for a FastAPI LLM serving container
FROM python:3.11-slim

WORKDIR /app

# Install dependencies in a separate layer for cache efficiency
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# Non-root user for security
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8080

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080", \
     "--workers", "4", "--log-level", "info"]
```

For GPU-intensive self-hosted inference, the base image changes to `nvidia/cuda:12.3.0-runtime-ubuntu22.04` and the Kubernetes pod spec must request GPU resources:

```yaml
# k8s/llm-serving-deployment.yaml (excerpt)
resources:
  requests:
    memory: "32Gi"
    cpu: "8"
    nvidia.com/gpu: "2"
  limits:
    memory: "64Gi"
    nvidia.com/gpu: "2"
```

---

## Feature Stores and Model Registries

**Feature stores** (Feast, Tecton, Hopsworks) provide a centralized repository of precomputed features with consistent definitions across training and serving — eliminating *training-serving skew*, one of the most common sources of production degradation.

**Model registries** (MLflow Model Registry, W&B Registry, SageMaker Model Registry) manage the lifecycle of model artifacts:

- **Staging** — model has passed automated evaluation but not yet in production.
- **Production** — active serving model.
- **Archived** — retired models retained for rollback and audit.

Governance requirements in regulated industries (finance, healthcare) require that every production model be traceable to its training data lineage, hyperparameters, and evaluation results — a model registry satisfies this requirement.

---

## Notes & Gaps

- **Speculative decoding** — using a small draft model to propose tokens confirmed by the large model; can achieve 2-3x throughput gains. Not covered in depth here; see the vLLM documentation.
- **LoRA adapter hot-swapping** — serving a single base model with multiple LoRA adapters loaded dynamically (S-LoRA, Punica); reduces multi-tenant inference costs dramatically.
- **Cost modeling** — detailed TCO analysis of API vs self-hosted vs cloud-managed at various request volumes is beyond this chapter's scope.
- **Prompt caching** — Anthropic Claude and OpenAI now offer prompt caching that can reduce costs by 50-90% for repeated long system prompts; covered briefly in [[09_prompt_engineering]].

---

*Cross-references: [[16_model_evaluation_and_benchmarks]] — evaluation before deployment; [[10_fine_tuning_transfer_learning]] — what gets deployed after fine-tuning; [[18_ethics_safety_governance]] — guardrails and compliance in production.*

---

## Quantization Deep Dive

The existing section provides a high-level overview of quantization formats. This section covers the mechanics of each approach, quality tradeoffs, and practical loading patterns.

### Post-Training Quantization Methods

**GPTQ (Frantar et al., 2022)** — Layer-wise quantization using the Optimal Brain Compression framework. For each linear layer, GPTQ:
1. Collects calibration data (a small sample of typical inputs to the model)
2. Greedily quantizes individual weights to low bit-width (typically INT4)
3. After each quantization step, compensates for the introduced error by updating the remaining unquantized weights in that layer using second-order information (the inverse Hessian)

GPTQ is slow to run (hours for a 70B model) but produces a quantized model that can be reused. Quality is excellent at 4-bit, especially with groupsize=128 (separate quantization scales per 128-weight group).

**AWQ (Lin et al., 2023)** — Activation-Aware Weight Quantization. The insight: not all weights are equally important. Weights corresponding to high-magnitude input activations (salient channels) cause disproportionate quantization error. AWQ:
1. Identifies salient channels by analyzing activation statistics over calibration data
2. Scales salient weights to a higher range before quantization, then inverts the scaling in the subsequent linear layer
3. This mathematically equivalent transformation makes the most important weights more robust to quantization

AWQ achieves similar quality to GPTQ at 4-bit but is often faster to apply and better suited for hardware without FP16 matrix multiply support.

**GGUF (successor to GGML)** — A file format and quantization scheme designed for CPU inference via llama.cpp. Supports multiple bit widths: Q4_K_M (4-bit with mixed 4/6-bit for critical layers), Q5_K_M, Q8_0. The K-quants use k-means quantization with super-blocks, achieving better quality than naive rounding at the same bit width. GGUF models are the standard for local/edge LLM deployment on consumer hardware.

**QLoRA (Dettmers et al., 2023)** — Quantized base model + trainable LoRA adapters. The base model weights are quantized to NF4 (Normal Float 4-bit) — a data type designed for normally distributed weights, achieving lower quantization error than INT4 for typical LLM weight distributions. LoRA adapters are trained in BF16 on top of the frozen quantized base. This enables fine-tuning 70B models on a single 48 GB GPU.

### Quality vs Speed vs Memory Tradeoffs

| Method | Bits | Memory (70B) | Speed vs FP16 | Quality (avg MMLU delta) | Use Case |
|--------|------|-------------|---------------|--------------------------|----------|
| FP16 baseline | 16 | ~140 GB | 1.0× | 0.0 | Serving with 2× A100 |
| BF16 | 16 | ~140 GB | 1.0× | ~0.0 | Training |
| INT8 (bitsandbytes) | 8 | ~70 GB | 0.8× | -0.5% | Dev/moderate serving |
| GPTQ INT4 (g128) | 4 | ~35 GB | 1.1× | -1.5% | Production serving |
| AWQ INT4 | 4 | ~35 GB | 1.2× | -1.3% | Efficient serving |
| GGUF Q4_K_M | ~4.5 | ~38 GB | 0.3× (CPU) | -2.0% | Local/edge CPU |
| NF4 + QLoRA | 4 | ~35 GB | Training | -1.5% | Fine-tuning |

```python
# Loading quantized models with bitsandbytes (INT4 and INT8)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

def load_int4_model(model_name: str, device: str = "cuda"):
    """
    Load a model in 4-bit NF4 quantization using bitsandbytes.
    ~4x memory reduction vs FP16. Suitable for inference and QLoRA fine-tuning.
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",       # Normal Float 4 — best for LLM weights
        bnb_4bit_compute_dtype=torch.bfloat16,  # Compute in BF16 despite 4-bit storage
        bnb_4bit_use_double_quant=True,  # Quantize the quantization constants too (~0.4 bits/param saved)
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",               # Automatically shard across available GPUs
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer


def load_int8_model(model_name: str):
    """INT8 quantization — better quality, 2x memory reduction."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=True,              # LLM.int8() — mixed-precision decomposition
        device_map="auto",
    )
    return model, AutoTokenizer.from_pretrained(model_name)


# Loading GGUF models with llama-cpp-python (CPU or GPU offload)
def load_gguf_model(gguf_path: str, n_gpu_layers: int = 0):
    """
    Load a GGUF quantized model via llama-cpp-python.
    n_gpu_layers=0: full CPU; n_gpu_layers=-1: all layers on GPU.
    Ideal for local deployment without requiring CUDA.
    """
    from llama_cpp import Llama

    llm = Llama(
        model_path=gguf_path,
        n_ctx=8192,                  # Context window
        n_gpu_layers=n_gpu_layers,   # How many transformer layers to offload to GPU
        n_batch=512,                 # Prompt processing batch size
        verbose=False,
    )
    return llm


# Example inference with GGUF
def gguf_generate(llm, prompt: str, max_tokens: int = 256) -> str:
    output = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=0.7,
        stop=["</s>", "[INST]"],
    )
    return output["choices"][0]["text"]
```

---

## LLM Observability & Tracing

Production LLM systems require observability that goes beyond standard web service monitoring. The nondeterministic, generative nature of LLM outputs means quality can degrade silently — response latency and error rates may be nominal while output quality has deteriorated significantly due to prompt drift, model updates, or distribution shift in user queries.

### What to Trace

A complete LLM observability system captures:

- **Latency**: Time-to-first-token (TTFT, user-perceived responsiveness), total generation time, tokens-per-second, retrieval latency (for RAG)
- **Token counts**: Input tokens, output tokens, cached tokens. Critical for cost attribution and budgeting
- **Cost**: Per-request and aggregate cost in USD, broken down by model and token type
- **Retrieval quality** (RAG systems): Number of retrieved chunks, chunk relevance scores, retrieval latency
- **Hallucination rate**: Proxy metrics — faithfulness scores (RAGAS), citation accuracy, fact-checking pass rates
- **User feedback signals**: Thumbs up/down, copy actions, regenerate actions, downstream conversion events
- **Error rates**: API errors, validation failures, tool execution failures, timeout rates

### Tools: LangSmith, Phoenix (Arize), OpenTelemetry

**LangSmith** (LangChain): Tight integration with LangChain/LangGraph. Automatic tracing of chains and agents, trace visualization in a web UI, human annotation for quality review, dataset creation from production traces.

**Phoenix (Arize AI)**: Open-source observability for LLM applications. LlamaIndex and LangChain integrations, OTEL compatibility, embedding drift detection, RAGAS metric computation. Can run locally or as a cloud service.

**OpenTelemetry (OTEL)**: The CNCF standard for distributed tracing. LLM applications can use OTEL spans to trace LLM calls as custom spans, enabling integration with existing observability stacks (Jaeger, Tempo, Honeycomb, Datadog).

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
import anthropic
import time
import json
from typing import Optional

# Setup OpenTelemetry tracer
def setup_otel_tracer(service_name: str = "llm-service",
                      otlp_endpoint: str = "http://localhost:4317"):
    provider = TracerProvider()
    # Export to OTLP collector (Jaeger, Tempo, Honeycomb, etc.)
    otlp_exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True)
    provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
    # Also export to console for local development
    provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    return trace.get_tracer(service_name)

tracer = setup_otel_tracer()
anthropic_client = anthropic.Anthropic()


def traced_llm_call(
    messages: list[dict],
    system: str = "",
    model: str = "claude-opus-4-5",
    max_tokens: int = 1024,
    operation_name: str = "llm_completion",
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> dict:
    """
    LLM call with full OpenTelemetry instrumentation.
    Captures latency, tokens, cost, and model metadata as span attributes.
    """
    with tracer.start_as_current_span(operation_name) as span:
        # Set span attributes (semantic conventions for LLMs — OpenTelemetry GenAI spec)
        span.set_attribute("gen_ai.system", "anthropic")
        span.set_attribute("gen_ai.request.model", model)
        span.set_attribute("gen_ai.request.max_tokens", max_tokens)
        if user_id:
            span.set_attribute("user.id", user_id)
        if session_id:
            span.set_attribute("session.id", session_id)

        start_time = time.perf_counter()
        try:
            kwargs = {"model": model, "max_tokens": max_tokens, "messages": messages}
            if system:
                kwargs["system"] = system

            response = anthropic_client.messages.create(**kwargs)
            latency_ms = (time.perf_counter() - start_time) * 1000

            # Record usage metrics as span attributes
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
            span.set_attribute("gen_ai.response.finish_reason", response.stop_reason)
            span.set_attribute("llm.latency_ms", latency_ms)

            # Cost attribution (Anthropic Claude Opus 4.5 pricing)
            pricing = {"claude-opus-4-5": {"input": 15.0, "output": 75.0}}
            if model in pricing:
                cost = (input_tokens * pricing[model]["input"] +
                        output_tokens * pricing[model]["output"]) / 1_000_000
                span.set_attribute("llm.cost_usd", round(cost, 6))

            response_text = response.content[0].text
            return {
                "response": response_text,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
                "model": model,
            }

        except Exception as e:
            span.record_exception(e)
            span.set_status(trace.StatusCode.ERROR, str(e))
            raise


def traced_rag_pipeline(
    query: str,
    retrieve_fn,         # callable: str -> list[dict]
    generate_fn,         # callable: (query, docs) -> str
    user_id: Optional[str] = None,
) -> dict:
    """
    Traced RAG pipeline: separate spans for retrieval and generation.
    Enables attribution of latency and quality metrics to each pipeline stage.
    """
    with tracer.start_as_current_span("rag_pipeline") as pipeline_span:
        pipeline_span.set_attribute("rag.query", query[:200])
        if user_id:
            pipeline_span.set_attribute("user.id", user_id)

        # Retrieval span
        with tracer.start_as_current_span("rag.retrieval") as retrieval_span:
            t0 = time.perf_counter()
            docs = retrieve_fn(query)
            retrieval_latency = (time.perf_counter() - t0) * 1000

            retrieval_span.set_attribute("rag.retrieved_docs", len(docs))
            retrieval_span.set_attribute("rag.retrieval_latency_ms", retrieval_latency)
            if docs and "score" in docs[0]:
                retrieval_span.set_attribute("rag.top_score", docs[0]["score"])

        # Generation span
        with tracer.start_as_current_span("rag.generation") as gen_span:
            gen_result = generate_fn(query, docs)
            gen_span.set_attribute("rag.context_docs_used", len(docs))

        pipeline_span.set_attribute("rag.total_docs", len(docs))
        return {"answer": gen_result, "docs_retrieved": len(docs),
                "retrieval_latency_ms": retrieval_latency}
```

---

## Cost Optimization

LLM inference costs are dominated by token volume and model tier. Systematic cost optimization can reduce API spend 60-90% without quality degradation.

### Input/Output Token Cost Asymmetry

Output tokens are substantially more expensive than input tokens because each output token requires a full model forward pass (decode phase), while input tokens are processed in parallel (prefill phase). Typical ratio:

| Provider/Model | Input $/M | Output $/M | Ratio |
|----------------|----------|-----------|-------|
| Claude Opus 4.5 | $15 | $75 | 5× |
| Claude Sonnet 4.5 | $3 | $15 | 5× |
| GPT-4o | $2.50 | $10 | 4× |
| GPT-4o mini | $0.15 | $0.60 | 4× |

**Implication**: Verbose prompting that increases output length is far more expensive than verbose system prompts that increase input length. Constraining output format ("respond in 3 bullet points") reduces cost more than shortening the system prompt.

### Prompt Caching

Anthropic's prompt caching charges ~10% of the normal input token price for cached prefix tokens. The cache stores the KV tensors server-side for 5 minutes (default) or up to 1 hour (extended).

**Maximum benefit**: A 100K-token system prompt + document processed for 1000 user queries per hour. Without caching: 100K tokens × 1000 queries × $15/M = $1,500/hour. With caching: 100K × $1.50/M + 1000 × (small user query cost) ≈ $0.15 + small = ~$0.15/hour. 99%+ cost reduction.

**Break-even**: Prompt caching is beneficial whenever a prefix is reused more than ~3 times within the TTL window.

### Model Routing

Routing queries to the cheapest model capable of answering them correctly reduces cost without reducing quality for the overall system. The routing decision is itself an LLM call (using the cheapest available model), which costs a small fraction of the query cost.

```python
import anthropic
import json
from enum import Enum
from dataclasses import dataclass
from typing import Optional

client = anthropic.Anthropic()

class ModelTier(str, Enum):
    MICRO = "micro"      # Extremely simple: classification, routing, extraction
    FAST  = "fast"       # Simple tasks: Q&A, summarization, short generation
    STANDARD = "standard"  # Moderate: analysis, coding, multi-step reasoning
    PREMIUM = "premium"  # Complex: expert domains, long-form, critical decisions

MODEL_MAP = {
    ModelTier.MICRO:    "claude-haiku-4-5",
    ModelTier.FAST:     "claude-haiku-4-5",
    ModelTier.STANDARD: "claude-sonnet-4-5",
    ModelTier.PREMIUM:  "claude-opus-4-5",
}

COST_PER_M_OUTPUT = {
    "claude-haiku-4-5":  1.25,
    "claude-sonnet-4-5": 15.0,
    "claude-opus-4-5":   75.0,
}

@dataclass
class RoutingDecision:
    tier: ModelTier
    model: str
    reasoning: str
    expected_output_tokens: int


def classify_query_complexity(query: str, context_tokens: int = 0) -> RoutingDecision:
    """
    Use the cheapest model to classify query complexity and select routing tier.
    This routing call costs ~$0.001; savings on complex query routing = ~$0.10+.
    """
    classification_prompt = f"""Classify this query to select the appropriate AI model tier.

<query>{query[:400]}</query>
<context_size_tokens>{context_tokens}</context_size_tokens>

Model tiers:
- micro: Regex-like tasks, yes/no classification, single-field extraction
- fast: Simple Q&A, basic summarization (<200 words output), sentiment analysis
- standard: Analysis, technical explanation, code generation, 200-800 word responses
- premium: Expert domains (medical/legal/financial nuance), complex reasoning,
           long-form generation (>800 words), critical business decisions

Return JSON:
{{"tier": "micro|fast|standard|premium",
  "reasoning": "<one sentence>",
  "expected_output_tokens": <integer estimate>}}"""

    response = client.messages.create(
        model="claude-haiku-4-5",  # Always use cheapest for routing
        max_tokens=128,
        messages=[{"role": "user", "content": classification_prompt}]
    )

    data = json.loads(response.content[0].text)
    tier = ModelTier(data["tier"])
    return RoutingDecision(
        tier=tier,
        model=MODEL_MAP[tier],
        reasoning=data["reasoning"],
        expected_output_tokens=data.get("expected_output_tokens", 200),
    )


def routed_completion(
    query: str,
    system: str = "",
    context_tokens: int = 0,
    force_tier: Optional[ModelTier] = None,
    track_cost: bool = True,
) -> dict:
    """
    Complete a query using the automatically selected optimal model tier.
    Estimated to save 40-70% of API costs in mixed-complexity workloads.
    """
    if force_tier:
        routing = RoutingDecision(tier=force_tier, model=MODEL_MAP[force_tier],
                                  reasoning="forced", expected_output_tokens=200)
    else:
        routing = classify_query_complexity(query, context_tokens)

    kwargs = {
        "model": routing.model,
        "max_tokens": min(routing.expected_output_tokens * 2, 4096),
        "messages": [{"role": "user", "content": query}]
    }
    if system:
        kwargs["system"] = system

    response = client.messages.create(**kwargs)
    output_text = response.content[0].text

    result = {
        "response": output_text,
        "routing": {"tier": routing.tier.value, "model": routing.model,
                    "reasoning": routing.reasoning},
    }

    if track_cost:
        model = routing.model
        cost_per_m = COST_PER_M_OUTPUT.get(model, 15.0)
        output_tokens = response.usage.output_tokens
        input_tokens = response.usage.input_tokens
        # Simplified cost (output-dominant approximation)
        approx_cost = (output_tokens * cost_per_m +
                      input_tokens * cost_per_m * 0.2) / 1_000_000
        result["cost"] = {"approx_usd": round(approx_cost, 6),
                         "input_tokens": input_tokens,
                         "output_tokens": output_tokens}

    return result


# Batching strategy: collect requests and send in a single API call
# (where the API supports batch mode — OpenAI Batch API, Anthropic message batches)
def batch_process_requests(requests: list[dict], model: str = "claude-haiku-4-5") -> list[dict]:
    """
    Process multiple independent requests using Anthropic's message batches API.
    Batch requests are processed asynchronously at 50% cost reduction.
    """
    import anthropic as ant
    batch_client = ant.Anthropic()

    # Create batch
    batch_requests = [
        ant.types.message_create_params.Request(
            custom_id=req.get("id", str(i)),
            params=ant.types.MessageCreateParamsNonStreaming(
                model=model,
                max_tokens=req.get("max_tokens", 512),
                messages=[{"role": "user", "content": req["query"]}],
            )
        )
        for i, req in enumerate(requests)
    ]

    batch = batch_client.beta.messages.batches.create(requests=batch_requests)
    return {"batch_id": batch.id, "status": batch.processing_status,
            "request_count": len(requests)}

