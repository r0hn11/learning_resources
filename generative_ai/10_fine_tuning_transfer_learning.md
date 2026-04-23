# Fine-Tuning and Transfer Learning

> *Cross-references: [[02_machine_learning_foundations]], [[06_large_language_models]], [[11_rlhf_and_alignment]], [[17_mlops_and_deployment]]*

## Overview

Transfer learning is the most important paradigm in modern machine learning: instead of training models from scratch for every task, we take large pretrained models and adapt them for specific applications. The pretrained model's general knowledge — of language, reasoning, world facts, coding patterns — transfers to the new domain, requiring far less data and compute than training from scratch. For a 70B parameter LLM that required thousands of GPU-days to pretrain, fine-tuning requires only hours on a single GPU.

The economic logic of transfer learning is compelling. Pretraining a frontier LLM costs tens to hundreds of millions of dollars in compute alone. Fine-tuning adapts a pretrained model to a specific domain or task for a small fraction of that cost. The fine-tuned model benefits from all the general capabilities of the base model (language understanding, reasoning, broad knowledge) while gaining specialized competence in the target domain (medical terminology, legal clause analysis, proprietary product knowledge, specific output formats).

In production, fine-tuning exists on a spectrum with prompting and RAG. Many organizations follow this progression: (1) prototype with prompting to validate the use case, (2) add RAG to inject domain knowledge, (3) fine-tune for consistent style, format, or domain-specific language patterns once the use case is validated. The decision between these approaches depends on the nature of the gap between the base model's capabilities and the target requirements.

## Transfer Learning Paradigm

The modern transfer learning pipeline for LLMs:

1. **Foundation model**: A large pretrained model trained on broad internet data. General capabilities; not task-specific.
2. **Intermediate fine-tuning** (optional): Fine-tune on domain data (e.g., all medical literature) before task-specific fine-tuning. Creates a domain-adapted base.
3. **Task-specific fine-tuning**: Fine-tune on task-specific instruction-response pairs to teach specific behaviors, formats, or domain knowledge.
4. **Alignment** (optional): RLHF or DPO to align behavior with desired properties.

## Fine-Tuning Methods Compared

| Method | What Changes | Parameters Trained | GPU Requirements | Best For |
|--------|-------------|-------------------|-----------------|---------|
| **Full Fine-Tuning** | All model weights | 100% | Multi-GPU cluster | Significant domain shift, unlimited budget |
| **LoRA** | Low-rank adapter matrices | ~0.1-1% | Single A100 or similar | Most use cases; task/style adaptation |
| **QLoRA** | LoRA on 4-bit quantized model | ~0.1-1% | Consumer GPU (24GB+) | Budget-constrained; personal/small team |
| **Prefix Tuning** | Learned soft tokens prepended to each layer | <0.1% | Low | Lightweight task adaptation |
| **Prompt Tuning** | Learned tokens in input only | Minimal | Very low | Simple task adaptation at minimal cost |
| **Adapter Layers** | Small bottleneck layers inserted in blocks | 1-5% | Moderate | Modular multi-task adaptation |
| **Instruction Tuning** | Full or LoRA, on instruction pairs | Varies | Varies | Base → instruction following |

## LoRA: Low-Rank Adaptation

LoRA (Hu et al., 2021) is the dominant fine-tuning method for LLMs. The key insight: weight updates during fine-tuning have low intrinsic dimensionality — they can be well-approximated by low-rank matrices even though the original weight matrices are enormous.

### Mechanism

For a pre-trained weight matrix W ∈ ℝ^(d×k), instead of updating W directly, LoRA freezes W and adds a low-rank decomposition:

```
W' = W + ΔW = W + BA
```

Where:
- B ∈ ℝ^(d×r) (initialized to zeros)
- A ∈ ℝ^(r×k) (initialized with Gaussian noise)
- r is the rank (typically 4, 8, 16, or 32) — much smaller than d and k

The number of trainable parameters: `r(d+k)` instead of `dk`. For a weight matrix of size 4096×4096 with rank r=16: 16×(4096+4096) = 131,072 parameters vs. 16,777,216 for full fine-tuning — 128x reduction.

During inference: W' = W + BA (can be merged at deployment for zero latency overhead)
Multiple LoRA adapters: same base model, different B and A matrices for different tasks, swapped at inference time.

### LoRA Hyperparameters

**Rank r**: Controls the expressivity of the adapter. r=4 works for simple style adaptation; r=64 for significant domain shifts. Most use cases: r=8 or r=16.

**Alpha (α)**: Scaling factor for the LoRA output: `output = W·x + (α/r)·BA·x`. Often set to α=2r (e.g., r=16, α=32). The α/r ratio controls the effective learning rate of the adapter.

**Target modules**: Which weight matrices to apply LoRA to. Options: q_proj, k_proj, v_proj, o_proj (attention projections), gate_proj, up_proj, down_proj (FFN projections), embedding. Applying to all attention projections is common; including FFN projections captures more capacity.

**LoRA dropout**: Dropout rate applied to LoRA activations during training. Typically 0.05-0.1.

### QLoRA: Quantized LoRA

QLoRA (Dettmers et al., 2023) enables fine-tuning of large models on consumer hardware by:
1. Quantizing the base model weights to 4-bit (NF4 — Normal Float 4, a new quantization scheme)
2. Storing LoRA adapter weights in 16-bit precision
3. Computing adapters in 16-bit while the base model runs in 4-bit

Result: A 70B parameter model requires ~35GB VRAM (in FP16 it would require 140GB). Fine-tuning a 70B model becomes feasible on two consumer GPUs (2×24GB). The quality tradeoff from NF4 quantization is minimal for the base model since it's frozen.

QLoRA uses three additional optimizations: 4-bit NF4 quantization (better than INT4 for normally distributed weights), double quantization (quantize the quantization constants themselves, saving ~0.37 bits per parameter), and paged optimizers (manages optimizer state memory via CPU RAM offloading to prevent GPU OOM errors).

## Instruction Tuning

Instruction tuning (also called supervised fine-tuning or SFT) trains a base model on (instruction, response) pairs to produce a model that follows instructions rather than just completing text. It is the first alignment step that transforms a raw pretraining model into an assistant.

### Data Format

Standard instruction tuning data format:
```
{"instruction": "Summarize the following legal contract in plain English...",
 "input": "[contract text]",
 "response": "This contract is an employment agreement between..."}
```

Or conversational format:
```json
{
  "messages": [
    {"role": "system", "content": "You are a contract analyst..."},
    {"role": "user", "content": "What are the termination clauses?"},
    {"role": "assistant", "content": "The contract contains two termination clauses..."}
  ]
}
```

### Data Requirements

**Quality over quantity**: 1,000 high-quality examples often outperform 100,000 low-quality examples. The LIMA paper (Zhou et al., 2023) demonstrated that 1,000 carefully curated examples produced a strong instruction-following model.

**Diversity**: Cover the full range of tasks the model should handle. Unbalanced datasets produce models that overfit to frequent task types and degrade on rare ones.

**Response quality**: Responses must be exemplary — the model learns to mimic the style and quality of the training responses. Low-quality responses in the training set directly degrade model outputs.

**Format consistency**: Consistent formatting (how code blocks are presented, how lists are structured, how length is calibrated) is learned during instruction tuning and becomes the model's default.

### When to Use Instruction Tuning vs. Prompting

**Use instruction tuning when**:
- You need a consistent response style that's hard to reliably produce via prompting (specific JSON format, domain-specific terminology consistently applied)
- Your task requires specialized knowledge that cannot be efficiently injected via context (proprietary terminology, internal product knowledge)
- You're calling the model at massive scale where per-call system prompt tokens are expensive
- Base model performance on your specific task is substantially below what instruction-tuned models achieve

**Use prompting/RAG when**:
- You're still exploring the use case and need to iterate rapidly
- Your knowledge changes frequently (fine-tuned models have static knowledge)
- You need traceable, auditable source citations
- The gap between base model and target performance is addressable via prompting

## Domain-Specific Fine-Tuning in Practice

### Data Curation Pipeline

Quality data creation is the hardest part of fine-tuning. Typical pipeline:
1. **Identify target behaviors**: What should the model do that it currently doesn't do well?
2. **Collect seed data**: Real examples of the task if available (customer conversations, expert annotations, existing documents)
3. **Augment with AI generation**: Use a stronger model (GPT-4, Claude Opus) to generate additional examples; human review to validate quality
4. **Quality filtering**: Automated scoring (coherence, instruction following, format compliance) + human review of flagged examples
5. **Format standardization**: Convert all examples to a consistent training format
6. **Deduplication**: Remove near-duplicate examples that would cause overfitting to specific phrasings
7. **Train/validation split**: 90/10 or 95/5 split; validate on a held-out set not seen during training

### Training Considerations

**Learning rate**: LoRA typically uses learning rates 10-100x higher than full fine-tuning (1e-4 to 5e-4 vs. 1e-6 to 2e-5). The adapters have no pretraining momentum to lose.

**Number of epochs**: 1-5 epochs is typical. Overfitting is the primary concern — more epochs don't always help and often hurt via catastrophic forgetting of general capabilities.

**Evaluation during training**: Monitor both task-specific metrics (format compliance, domain accuracy) AND general capabilities (perplexity on a general text benchmark) to detect capability regression.

**Catastrophic forgetting**: Fine-tuning can degrade the model's general capabilities. Mitigate by: including general instruction examples in training data (5-10% of dataset), using LoRA (frozen base weights prevent forgetting), monitoring general benchmark scores.

## Evaluation of Fine-Tuned Models

Fine-tuned models require evaluation across multiple dimensions:

**Task-specific metrics**: Does the model perform the target task correctly? Measure with held-out test set, task-specific metrics (F1, accuracy, ROUGE for summarization, pass@k for code).

**Format compliance**: Does the model consistently produce the required output format? What percentage of outputs parse correctly?

**General capability preservation**: Has the model's general reasoning, language, and knowledge been degraded? Measure with MMLU, HellaSwag, or similar general benchmarks.

**Safety evaluation**: Has fine-tuning introduced harmful behaviors or reduced safety guardrails? Red-team testing.

**LLM-as-judge**: Use a strong model to rate fine-tuned model outputs on criteria relevant to the use case. Scalable, correlates well with human evaluation.

## Implementation: Real-World Scenarios

### 1. Fine-Tuning Data Generation Pipeline

```python
"""
Automated fine-tuning dataset generation using a stronger model (teacher)
to generate high-quality instruction-response pairs for training a smaller model (student).
Implements quality filtering and format validation before dataset creation.
"""
import anthropic
import json
import hashlib
from dataclasses import dataclass
from pathlib import Path

client = anthropic.Anthropic()


@dataclass
class TrainingExample:
    instruction: str
    input_text: str
    response: str
    quality_score: float
    domain: str
    task_type: str


def generate_training_example(
    domain: str,
    task_type: str,
    seed_example: dict = None,
    target_model_capability_level: str = "expert",
) -> TrainingExample:
    """
    Generate a high-quality instruction-response pair for fine-tuning.
    Uses claude-opus (teacher) to generate data for training smaller models (students).
    Applies rigorous quality criteria to ensure training data quality.
    """
    seed_context = f"\nBase your example loosely on this seed: {json.dumps(seed_example)}" if seed_example else ""

    generation_prompt = f"""Generate a high-quality instruction-response training example for fine-tuning an LLM.

Domain: {domain}
Task type: {task_type}
Target capability level: {target_model_capability_level}
{seed_context}

Requirements for the training example:
1. Instruction: Clear, specific, naturally worded as a real user would phrase it
2. Input: Realistic domain-specific input (can be empty string if not needed)
3. Response: Exemplary response showing exactly what the fine-tuned model should produce
   - Expert-level quality — not a mediocre AI response
   - Appropriate length (not padded, not truncated)
   - Correct format for this domain
   - Factually accurate

Return JSON:
{{
  "instruction": "<clear user instruction>",
  "input_text": "<domain-specific input or empty string>",
  "response": "<exemplary assistant response>",
  "quality_indicators": {{
    "instruction_clarity": <1-5>,
    "response_quality": <1-5>,
    "domain_accuracy": <1-5>,
    "format_appropriateness": <1-5>
  }},
  "rationale": "<why this example is good for training>"
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",  # Teacher model
        max_tokens=2048,
        messages=[{"role": "user", "content": generation_prompt}]
    )

    data = json.loads(response.content[0].text)
    indicators = data.get("quality_indicators", {})
    quality_score = sum(indicators.values()) / (len(indicators) * 5) if indicators else 0.5

    return TrainingExample(
        instruction=data["instruction"],
        input_text=data.get("input_text", ""),
        response=data["response"],
        quality_score=quality_score,
        domain=domain,
        task_type=task_type,
    )


def generate_dataset(
    domain: str,
    task_types: list[str],
    examples_per_task: int = 50,
    quality_threshold: float = 0.75,
    output_file: str = "training_data.jsonl",
) -> dict:
    """
    Generate a complete fine-tuning dataset for a domain.
    Filters by quality threshold before including examples.
    """
    accepted = []
    rejected_count = 0

    for task_type in task_types:
        for i in range(examples_per_task):
            example = generate_training_example(domain, task_type)

            if example.quality_score >= quality_threshold:
                # Format for standard instruction tuning
                training_record = {
                    "messages": [
                        {"role": "user", "content": f"{example.instruction}\n\n{example.input_text}".strip()},
                        {"role": "assistant", "content": example.response}
                    ],
                    "metadata": {
                        "domain": example.domain,
                        "task_type": example.task_type,
                        "quality_score": example.quality_score,
                        "id": hashlib.md5(f"{example.instruction}{i}".encode()).hexdigest()[:8]
                    }
                }
                accepted.append(training_record)
            else:
                rejected_count += 1

    # Write JSONL format (standard for fine-tuning APIs)
    with open(output_file, "w") as f:
        for record in accepted:
            f.write(json.dumps(record) + "\n")

    return {
        "total_generated": len(task_types) * examples_per_task,
        "accepted": len(accepted),
        "rejected": rejected_count,
        "acceptance_rate": f"{len(accepted) / max(len(task_types) * examples_per_task, 1) * 100:.1f}%",
        "output_file": output_file,
    }
```

### 2. LoRA Fine-Tuning Configuration Generator

```python
"""
Generate optimized LoRA fine-tuning configurations based on model size,
dataset characteristics, and hardware constraints.
Provides concrete hyperparameter recommendations with rationale.
"""
import anthropic
import json
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class HardwareSpec:
    gpu_count: int
    gpu_vram_gb: int
    gpu_model: str


@dataclass
class DatasetSpec:
    num_examples: int
    avg_tokens_per_example: int
    task_type: str
    domain_shift_severity: str  # "minimal" | "moderate" | "significant"


def generate_lora_config(
    base_model: str,
    dataset: DatasetSpec,
    hardware: HardwareSpec,
    training_objective: str,
) -> dict:
    """
    Generate optimized LoRA hyperparameter configuration.
    Uses LLM reasoning over fine-tuning best practices.
    """
    prompt = f"""You are an ML training expert. Generate an optimized LoRA fine-tuning configuration.

Model: {base_model}
Training objective: {training_objective}

Dataset:
- Examples: {dataset.num_examples}
- Avg tokens/example: {dataset.avg_tokens_per_example}
- Task type: {dataset.task_type}
- Domain shift: {dataset.domain_shift_severity}

Hardware:
- GPUs: {hardware.gpu_count}x {hardware.gpu_model} ({hardware.gpu_vram_gb}GB each)
- Total VRAM: {hardware.gpu_count * hardware.gpu_vram_gb}GB

Return a complete, optimized training configuration as JSON:
{{
  "lora_config": {{
    "r": <integer: LoRA rank>,
    "lora_alpha": <integer: scaling factor>,
    "lora_dropout": <float: 0.0-0.2>,
    "target_modules": ["<list of modules to apply LoRA>"],
    "bias": "<none|all|lora_only>"
  }},
  "training_args": {{
    "num_epochs": <integer>,
    "learning_rate": <float>,
    "lr_scheduler": "<cosine|linear|constant>",
    "warmup_ratio": <float: 0.0-0.1>,
    "per_device_train_batch_size": <integer>,
    "gradient_accumulation_steps": <integer>,
    "max_grad_norm": <float>,
    "weight_decay": <float>,
    "fp16": <boolean>,
    "bf16": <boolean>,
    "gradient_checkpointing": <boolean>
  }},
  "effective_batch_size": <integer: batch_size * grad_accum * gpu_count>,
  "estimated_training_time_hours": <float>,
  "estimated_peak_vram_gb": <float>,
  "rationale": {{
    "rank_choice": "<why this rank>",
    "lr_choice": "<why this lr>",
    "batch_size_choice": "<why this batch size>",
    "key_tradeoffs": "<main tradeoffs in this config>"
  }},
  "evaluation_strategy": {{
    "eval_steps": <integer>,
    "metrics_to_track": ["<metric 1>", "<metric 2>"],
    "early_stopping_patience": <integer>
  }}
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )

    return json.loads(response.content[0].text)


# Example: Configure for a legal contract analysis model
if __name__ == "__main__":
    config = generate_lora_config(
        base_model="meta-llama/Llama-3-8B-Instruct",
        dataset=DatasetSpec(
            num_examples=5000,
            avg_tokens_per_example=800,
            task_type="contract_clause_extraction",
            domain_shift_severity="significant"
        ),
        hardware=HardwareSpec(gpu_count=1, gpu_vram_gb=80, gpu_model="A100"),
        training_objective="Extract and classify contract clauses into standardized categories with confidence scores"
    )

    print(json.dumps(config, indent=2))
```

### 3. Model Capability Regression Testing Suite

```python
"""
Automated regression testing for fine-tuned models.
Verifies that fine-tuning improved target capabilities without
degrading general capabilities. Essential for production deployment gates.
"""
import anthropic
import json
from dataclasses import dataclass
from typing import Callable

client = anthropic.Anthropic()


@dataclass
class TestCase:
    test_id: str
    category: str        # "target_capability" or "general_capability"
    prompt: str
    evaluation_criteria: list[str]
    expected_format: str  # e.g., "json", "markdown", "plain"
    critical: bool        # Critical failures block deployment


@dataclass
class TestResult:
    test_id: str
    category: str
    passed: bool
    score: float          # 0.0-1.0
    failure_reason: str
    model_response: str


def evaluate_response(
    test: TestCase,
    model_response: str,
    evaluator_model: str = "claude-opus-4-5",
) -> TestResult:
    """
    Use LLM-as-judge to evaluate test case responses against criteria.
    """
    judge_prompt = f"""Evaluate this model response against the specified criteria.

Test Category: {test.category}
Evaluation Criteria:
{chr(10).join(f'- {c}' for c in test.evaluation_criteria)}

Expected Format: {test.expected_format}

Original Prompt:
{test.prompt}

Model Response:
{model_response}

Return JSON:
{{
  "passed": <true|false>,
  "score": <0.0-1.0>,
  "criteria_results": [
    {{"criterion": "<criterion>", "met": <true|false>, "explanation": "<brief>"}}
  ],
  "failure_reason": "<specific failure reason or empty string if passed>"
}}"""

    judge_response = client.messages.create(
        model=evaluator_model,
        max_tokens=512,
        messages=[{"role": "user", "content": judge_prompt}]
    )

    eval_data = json.loads(judge_response.content[0].text)

    return TestResult(
        test_id=test.test_id,
        category=test.category,
        passed=eval_data["passed"],
        score=eval_data["score"],
        failure_reason=eval_data.get("failure_reason", ""),
        model_response=model_response,
    )


def run_regression_suite(
    model_client: anthropic.Anthropic,
    model_id: str,
    test_suite: list[TestCase],
    deployment_threshold: float = 0.85,
) -> dict:
    """
    Run full regression test suite and generate deployment decision.
    Returns structured report with pass/fail decision.
    """
    results = []
    critical_failures = []

    for test in test_suite:
        response = model_client.messages.create(
            model=model_id,
            max_tokens=1024,
            messages=[{"role": "user", "content": test.prompt}]
        )

        result = evaluate_response(test, response.content[0].text)
        results.append(result)

        if test.critical and not result.passed:
            critical_failures.append(test.test_id)

    # Compute metrics
    target_results = [r for r in results if "target" in r.category]
    general_results = [r for r in results if "general" in r.category]

    target_score = sum(r.score for r in target_results) / max(len(target_results), 1)
    general_score = sum(r.score for r in general_results) / max(len(general_results), 1)
    overall_score = sum(r.score for r in results) / max(len(results), 1)

    deployment_approved = (
        overall_score >= deployment_threshold
        and len(critical_failures) == 0
        and general_score >= 0.8  # Ensure no significant capability regression
    )

    return {
        "deployment_approved": deployment_approved,
        "overall_score": round(overall_score, 3),
        "target_capability_score": round(target_score, 3),
        "general_capability_score": round(general_score, 3),
        "critical_failures": critical_failures,
        "total_tests": len(results),
        "passed": sum(1 for r in results if r.passed),
        "failed": sum(1 for r in results if not r.passed),
        "failure_details": [
            {"test_id": r.test_id, "reason": r.failure_reason}
            for r in results if not r.passed
        ],
        "recommendation": "APPROVE" if deployment_approved else "BLOCK",
    }
```

## Notes and Gaps

- **Catastrophic forgetting in depth**: The mechanics of catastrophic forgetting — why it occurs (gradient updates to shared weights overwrite prior knowledge), how severe it is for different task types, and quantitative measurement techniques.
- **Continual learning**: Methods for fine-tuning a model on new tasks without forgetting old ones (elastic weight consolidation, progressive neural networks, task vectors). Critical for production models that need ongoing updates.
- **Model merging**: SLERP, TIES, DARE, and other techniques for merging multiple fine-tuned LoRA adapters or full models into a single model that inherits capabilities from multiple sources.
- **Data flywheel**: The production pattern of using a deployed model's outputs (filtered by quality) to generate additional fine-tuning data, creating a feedback loop that continuously improves the model.
- **Domain adaptation vs. task adaptation**: The distinction between adapting to domain-specific language (medical, legal, technical) vs. adapting to specific task formats (extraction, summarization, classification) requires different data strategies.
- **LoRA rank vs. quality tradeoff quantification**: Empirical guidance on how much quality is lost at different rank levels for different types of adaptation.

## See Also

- [[02_machine_learning_foundations]]
- [[06_large_language_models]]
- [[09_prompt_engineering]]
- [[11_rlhf_and_alignment]]
- [[12_rag_and_grounding]]
- [[16_model_evaluation_and_benchmarks]]
- [[17_mlops_and_deployment]]
