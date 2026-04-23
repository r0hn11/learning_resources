# Machine Learning Foundations

> *Cross-references: [[01_what_is_generative_ai]], [[03_neural_networks_deep_learning]], [[10_fine_tuning_transfer_learning]], [[11_rlhf_and_alignment]]*

## Overview

Generative AI is built atop decades of machine learning research. Understanding these foundations is not academic prerequisite material — it is operational knowledge. A practitioner who cannot reason about loss surfaces, optimization dynamics, or the bias-variance tradeoff will be unable to diagnose training failures, understand model limitations, or make principled decisions about architecture and data strategy.

Machine learning is the discipline of building systems that improve their performance on tasks through experience, without being explicitly programmed for each scenario. The key word is "learn": parameters are adjusted through exposure to data, guided by a mathematical signal (the loss function) that measures the gap between current performance and desired behavior. This learning loop — forward pass, loss computation, backpropagation, weight update — runs billions of times during the training of a large model.

The foundations covered in this chapter — the taxonomy of learning paradigms, core optimization theory, regularization, and data science — apply uniformly across discriminative classifiers, language models, diffusion models, and reinforcement learning systems. They are the bedrock on which all of generative AI is constructed.

## Types of Machine Learning

The field is traditionally divided by the nature of the training signal available:

**Supervised Learning** — The model learns from labeled input-output pairs (X, Y). Given feature vector X, predict target Y. This covers classification (discrete Y: spam/not-spam, sentiment) and regression (continuous Y: price, temperature). The model learns a function f: X → Y by minimizing a loss function over the training set. Foundation for most discriminative models and for fine-tuning generative models on downstream tasks.

**Unsupervised Learning** — The model finds patterns in unlabeled data — X only, no Y. Tasks include clustering (K-means, DBSCAN), dimensionality reduction (PCA, t-SNE, UMAP), and density estimation. Variational Autoencoders and classical autoencoders fall here. The model learns structure inherent in the data distribution without any external signal.

**Reinforcement Learning (RL)** — An agent learns by interacting with an environment, taking actions, and receiving scalar reward signals. The agent learns a policy (action selection strategy) that maximizes cumulative reward over time. Critical for training game-playing agents (AlphaGo, OpenAI Five) and, importantly, for RLHF — aligning language models with human preferences through reward signals derived from human comparisons.

**Self-Supervised Learning** — The model creates its own supervision signal from the structure of the data. Next-token prediction in GPT ("predict the next word given all previous words") and masked token prediction in BERT ("predict the masked word from surrounding context") are self-supervised objectives. This paradigm is why LLMs can be trained on raw, unlabeled internet text at scale — no human annotation required. Self-supervised learning has arguably been the most important methodological advance in modern deep learning.

| Paradigm | Training Signal | Requires Labels | Gen AI Role |
|----------|----------------|-----------------|-------------|
| Supervised | Labeled pairs (X, Y) | Yes | Fine-tuning, instruction tuning |
| Unsupervised | Data structure alone | No | Clustering, VAE pretraining |
| Reinforcement | Environment rewards | No (but reward design) | RLHF alignment |
| Self-supervised | Derived from data | No | LLM/diffusion pretraining |

## Loss Functions and Optimization

The loss function is the objective: it measures how far the model's current predictions deviate from the desired outputs. Training is the iterative minimization of this loss.

### Cross-Entropy Loss

The workhorse of language models. For a classification over V vocabulary tokens, cross-entropy measures the difference between the predicted probability distribution and the true distribution (a one-hot vector for the correct token):

```
L = -Σᵢ yᵢ · log(ŷᵢ)
```

Where y is the true distribution (1 for correct token, 0 for all others) and ŷ is the predicted distribution (softmax output). For language models trained via next-token prediction, this simplifies to: loss = -log(p(correct_token)). Minimizing this loss means maximizing the probability assigned to the correct next token.

### Gradient Descent and Its Variants

Optimization proceeds by computing the gradient of the loss with respect to all model parameters, then nudging parameters in the direction that reduces the loss:

```
θ ← θ - η · ∇θL
```

Where θ are the parameters, η is the learning rate, and ∇θL is the gradient. In practice, several improvements over vanilla gradient descent are standard:

**Stochastic Gradient Descent (SGD)** — Computes gradients on a small random minibatch rather than the full dataset. Noisy but computationally tractable and often generalize better due to the noise.

**Adam (Adaptive Moment Estimation)** — Combines momentum (exponential moving average of gradients) with RMSprop (exponential moving average of squared gradients) to maintain per-parameter adaptive learning rates. The dominant optimizer for training large models.

**AdamW** — Adam with decoupled weight decay. Weight decay is applied to parameters directly rather than through the gradient, which is theoretically cleaner and empirically superior. Standard for LLM pretraining.

### Learning Rate Scheduling

The learning rate η is not held constant during training. Standard practice for large model training:

1. **Linear warmup**: Start with a very small learning rate and linearly increase to the peak rate over the first 1-2% of training steps. Prevents instability from large gradient updates on randomly initialized weights.
2. **Cosine decay**: After warmup, decrease the learning rate following a cosine schedule back toward zero. Allows the model to settle into a good minimum.

The combination of warmup + cosine decay is used in GPT-3, LLaMA, and virtually all large-scale training runs.

### Backpropagation

The algorithm that makes training deep networks computationally feasible. Backpropagation applies the chain rule of calculus to compute the gradient of the loss with respect to every parameter in the network in a single backward pass:

```
∂L/∂wᵢ = ∂L/∂aᵢ · ∂aᵢ/∂wᵢ
```

Where the gradient flows backward from the output layer through each layer to the input. This requires storing intermediate activations during the forward pass, which is why GPU memory is a binding constraint during training (larger batch size = more stored activations = more memory).

## Overfitting, Underfitting, and Regularization

The bias-variance tradeoff is the central tension in machine learning model selection:

**High bias (underfitting)** — The model is too simple to capture the patterns in the data. Poor performance on both training and test data. Occurs when model capacity (parameters) is insufficient relative to data complexity.

**High variance (overfitting)** — The model memorizes training data but fails to generalize to unseen examples. High training accuracy, low test accuracy. The model has learned noise rather than signal. More common as model size increases relative to training data size.

### Regularization Techniques

Regularization introduces constraints or penalties that reduce overfitting without reducing model capacity:

**Dropout** — During training, randomly zero out a fraction p of neuron activations at each forward pass. This prevents co-adaptation and forces the network to learn redundant representations. At inference time, all neurons are active but outputs are scaled by (1-p). Widely used in fine-tuning; less common in LLM pretraining.

**Weight Decay (L2 Regularization)** — Adds a penalty term λ||θ||² to the loss, penalizing large weights. Encourages the model to distribute weight magnitude across many parameters rather than concentrating it. AdamW implements this directly on parameter values rather than through gradients.

**Batch Normalization / Layer Normalization** — Normalizes activations within a layer to have zero mean and unit variance, stabilizing training and enabling higher learning rates. LLMs use Layer Normalization (applied to each position's feature vector) rather than Batch Normalization.

**Early Stopping** — Monitor validation loss during training and stop when it begins to increase, before the model overfits. Simple and effective, especially for fine-tuning.

**Data Augmentation** — Artificially expand the training set by applying transformations (image flips, crops, noise addition; text paraphrasing, back-translation). The regularization effect comes from exposing the model to more distribution variants.

## Data: The Fuel of Generative AI

"Data quality is the single biggest factor in model performance" is not a platitude — it is an empirically verified law, amplified at scale.

### Data Quality and Preprocessing

**Deduplication** — Exact and near-duplicate documents dramatically harm model quality and can cause memorization of specific content. Aggressive deduplication of web corpora (MinHash fuzzy deduplication, exact n-gram matching) is now standard practice.

**Quality filtering** — Raw web crawls (Common Crawl) contain enormous amounts of spam, boilerplate, and low-quality content. Quality filtering uses classifier models (trained on curated text vs. random web) to score and filter documents.

**Tokenization** — Text must be converted to integer token IDs from a fixed vocabulary. The tokenizer is trained separately (BPE or SentencePiece) and is fixed before model training begins. Vocabulary size is a design choice: larger vocabularies (100K+) are more efficient for common words but require more embedding parameters.

**Decontamination** — Remove from the training set any content that appears in evaluation benchmarks, to prevent data contamination (inflated benchmark performance from memorization).

### Scaling Laws and Data Ratios

The Chinchilla paper (Hoffmann et al., DeepMind, 2022) established a key finding: for a given compute budget, there is an optimal balance between model size (parameters) and training tokens. Prior to Chinchilla, models were trained with too few tokens relative to their size (GPT-3's 175B parameters were undertrained). The Chinchilla optimal ratio is approximately 20 tokens per parameter — a 70B parameter model should be trained on approximately 1.4 trillion tokens for compute-optimal performance.

This shifted the field: subsequent models (LLaMA, Mistral, Falcon) trained smaller models on more data and achieved better performance per parameter than GPT-3 class models.

### Synthetic Data

AI-generated training data is increasingly important, particularly for:
- Instruction following datasets (generated by GPT-4 then used to train smaller models)
- Code generation training data
- Mathematical reasoning data
- Domain-specific fine-tuning when real data is scarce

The risk is "model collapse" — if synthetic data from one model generation becomes the dominant training signal for the next generation, the distribution degrades as errors compound. Maintaining diversity and grounding in real-world data is essential.

## Key Formulas Reference

**Cross-Entropy Loss**: `L = -Σ y·log(ŷ)` — where y is the true distribution and ŷ is the predicted distribution over the vocabulary.

**Softmax**: `σ(zᵢ) = eˢⁱ / Σⱼ eˢʲ` — converts raw logits (unbounded scores) into a valid probability distribution summing to 1.

**Adam Update Rule**:
```
mₜ = β₁mₜ₋₁ + (1-β₁)gₜ           # First moment (momentum)
vₜ = β₂vₜ₋₁ + (1-β₂)gₜ²          # Second moment (RMS)
θₜ = θₜ₋₁ - η · m̂ₜ/(√v̂ₜ + ε)    # Bias-corrected update
```
Typical hyperparameters: β₁=0.9, β₂=0.999, ε=1e-8.

**Perplexity**: `PPL = exp(L)` — the exponentiated cross-entropy loss. A language model's primary intrinsic evaluation metric. A perplexity of 10 means the model is as uncertain as if it were choosing uniformly from 10 equally likely options at each token. Lower is better.

## Implementation: Real-World Scenarios

### 1. Training Loss Monitoring and Early Stopping for Fine-Tuning

```python
"""
Production fine-tuning monitoring: track training dynamics, detect instability,
and implement principled early stopping based on validation loss.
Used for fine-tuning LLMs with LoRA on domain-specific datasets.
"""
import math
from dataclasses import dataclass, field
from typing import Optional
import json
from pathlib import Path


@dataclass
class TrainingMonitor:
    """
    Monitors training loss, detects instability, and implements early stopping.
    Designed for integration with Hugging Face Trainer callbacks or custom loops.
    """
    patience: int = 5                    # Steps without improvement before stopping
    min_delta: float = 0.001             # Minimum improvement to count as progress
    loss_spike_threshold: float = 2.0    # Ratio threshold for detecting loss spikes
    window_size: int = 100               # Smoothing window for loss monitoring

    _train_losses: list[float] = field(default_factory=list, init=False)
    _val_losses: list[float] = field(default_factory=list, init=False)
    _best_val_loss: float = field(default=float("inf"), init=False)
    _steps_without_improvement: int = field(default=0, init=False)
    _best_checkpoint_step: int = field(default=0, init=False)

    def log_train_step(self, step: int, loss: float) -> dict:
        """Log a training step and detect instability."""
        self._train_losses.append(loss)
        result = {"step": step, "train_loss": loss, "status": "ok"}

        # Check for NaN/Inf (catastrophic failure)
        if not math.isfinite(loss):
            result["status"] = "CRITICAL: non-finite loss — check gradient clipping and LR"
            return result

        # Check for loss spikes (sudden jump relative to recent average)
        if len(self._train_losses) > self.window_size:
            recent_avg = sum(self._train_losses[-self.window_size:-1]) / (self.window_size - 1)
            if loss > recent_avg * self.loss_spike_threshold:
                result["status"] = f"WARNING: loss spike detected ({loss:.4f} vs avg {recent_avg:.4f})"

        # Compute smoothed loss
        window = self._train_losses[-self.window_size:]
        result["smoothed_loss"] = sum(window) / len(window)
        result["perplexity"] = math.exp(min(loss, 20))  # Cap to avoid overflow

        return result

    def log_validation(self, step: int, val_loss: float) -> dict:
        """Log validation loss and determine whether to continue training."""
        self._val_losses.append(val_loss)
        result = {
            "step": step,
            "val_loss": val_loss,
            "val_perplexity": math.exp(min(val_loss, 20)),
            "best_val_loss": self._best_val_loss,
        }

        if val_loss < self._best_val_loss - self.min_delta:
            self._best_val_loss = val_loss
            self._best_checkpoint_step = step
            self._steps_without_improvement = 0
            result["action"] = "SAVE_CHECKPOINT"
        else:
            self._steps_without_improvement += 1
            result["steps_without_improvement"] = self._steps_without_improvement

            if self._steps_without_improvement >= self.patience:
                result["action"] = "STOP"
                result["best_checkpoint_step"] = self._best_checkpoint_step
            else:
                result["action"] = "CONTINUE"

        return result

    def save_log(self, output_path: str) -> None:
        """Persist training logs for post-hoc analysis."""
        log_data = {
            "train_losses": self._train_losses,
            "val_losses": self._val_losses,
            "best_val_loss": self._best_val_loss,
            "best_checkpoint_step": self._best_checkpoint_step,
        }
        Path(output_path).write_text(json.dumps(log_data, indent=2))


# --- Simulated training loop integration ---
if __name__ == "__main__":
    monitor = TrainingMonitor(patience=3, loss_spike_threshold=1.8)

    # Simulate training steps
    import random
    random.seed(42)
    for step in range(1, 201):
        # Simulate decreasing loss with noise
        train_loss = 3.0 * (0.995 ** step) + random.gauss(0, 0.05)
        result = monitor.log_train_step(step, train_loss)

        if step % 20 == 0:
            val_loss = 3.0 * (0.994 ** step) + random.gauss(0, 0.02)
            val_result = monitor.log_validation(step, val_loss)
            print(f"Step {step:4d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                  f"Action: {val_result['action']}")
            if val_result["action"] == "STOP":
                print(f"Early stopping. Best checkpoint at step {val_result['best_checkpoint_step']}")
                break
```

### 2. Data Quality Scoring Pipeline for Fine-Tuning Datasets

```python
"""
Automated quality scoring and filtering for LLM fine-tuning datasets.
Applies multiple heuristics to identify and remove low-quality training examples
before feeding data to expensive fine-tuning jobs.
"""
import anthropic
import json
import hashlib
import re
from dataclasses import dataclass
from typing import Optional


client = anthropic.Anthropic()


@dataclass
class QualityScore:
    text_id: str
    length_score: float       # 0-1: penalize too short or excessively long
    coherence_score: float    # 0-1: LLM-judged coherence
    informativeness: float    # 0-1: information density
    format_issues: list[str]  # specific detected problems
    overall: float            # weighted composite
    keep: bool                # final filtering decision


def score_training_example(
    instruction: str,
    response: str,
    min_response_words: int = 20,
    max_response_words: int = 2000,
    quality_threshold: float = 0.65,
) -> QualityScore:
    """
    Score a single instruction-response pair for fine-tuning quality.
    Uses rule-based heuristics plus LLM-based coherence assessment.
    """
    text_id = hashlib.md5(f"{instruction}{response}".encode()).hexdigest()[:8]
    format_issues = []

    # --- Length scoring ---
    word_count = len(response.split())
    if word_count < min_response_words:
        format_issues.append(f"Response too short ({word_count} words)")
        length_score = word_count / min_response_words
    elif word_count > max_response_words:
        format_issues.append(f"Response excessively long ({word_count} words)")
        length_score = max_response_words / word_count
    else:
        length_score = 1.0

    # --- Format issue detection ---
    if re.search(r"as an ai|i cannot|i'm unable to", response.lower()):
        format_issues.append("Contains refusal-style language in positive example")
    if response.count("\n") > 50:
        format_issues.append("Excessive line breaks — possible formatting artifact")
    if len(set(response.split())) / max(len(response.split()), 1) < 0.3:
        format_issues.append("Low vocabulary diversity — possible repetition artifact")

    # --- LLM-based coherence and informativeness scoring ---
    judge_prompt = f"""Rate this instruction-response pair for fine-tuning quality.

<instruction>{instruction}</instruction>
<response>{response[:1500]}</response>

Respond with JSON only:
{{
  "coherence_score": <0.0-1.0: does response directly address the instruction?>,
  "informativeness": <0.0-1.0: is the response substantive and informative?>,
  "reasoning": "<one sentence>"
}}"""

    judge_response = client.messages.create(
        model="claude-haiku-4-5",  # Use fast/cheap model for bulk scoring
        max_tokens=256,
        messages=[{"role": "user", "content": judge_prompt}]
    )
    scores = json.loads(judge_response.content[0].text)

    coherence_score = float(scores["coherence_score"])
    informativeness = float(scores["informativeness"])

    # Weighted composite score
    overall = (
        length_score * 0.2 +
        coherence_score * 0.5 +
        informativeness * 0.3
    )

    # Format issues are hard penalties
    overall -= len(format_issues) * 0.1
    overall = max(0.0, min(1.0, overall))

    return QualityScore(
        text_id=text_id,
        length_score=length_score,
        coherence_score=coherence_score,
        informativeness=informativeness,
        format_issues=format_issues,
        overall=overall,
        keep=overall >= quality_threshold and len(format_issues) == 0
    )


def filter_dataset(examples: list[dict], threshold: float = 0.65) -> tuple[list, list]:
    """Filter a dataset, returning (kept, rejected) lists with quality scores."""
    kept, rejected = [], []
    for ex in examples:
        score = score_training_example(
            instruction=ex["instruction"],
            response=ex["response"],
            quality_threshold=threshold
        )
        target = kept if score.keep else rejected
        target.append({**ex, "quality_score": score.overall, "issues": score.format_issues})
    return kept, rejected
```

### 3. Hyperparameter Search for LoRA Fine-Tuning

```python
"""
Systematic hyperparameter exploration for LoRA fine-tuning jobs.
Tracks experiments, computes efficiency metrics, and selects optimal configuration.
Integrates with Weights & Biases or local logging.
"""
import itertools
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime


@dataclass
class LoRAConfig:
    """Configuration for a LoRA fine-tuning experiment."""
    base_model: str
    lora_rank: int           # r: typically 4, 8, 16, 32, 64
    lora_alpha: int          # scaling factor; often = 2*rank or rank
    lora_dropout: float      # 0.0-0.2
    learning_rate: float     # typically 1e-5 to 5e-4 for LoRA
    batch_size: int
    gradient_accumulation: int
    num_epochs: int
    target_modules: list[str]  # which attention matrices to adapt: ["q_proj", "v_proj", ...]

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation

    @property
    def trainable_params_estimate(self) -> str:
        """Rough estimate of trainable parameter count relative to base model."""
        rank_factor = self.lora_rank * 2 * len(self.target_modules)
        return f"~{rank_factor}K per layer"


@dataclass
class ExperimentResult:
    config: LoRAConfig
    final_train_loss: float
    final_val_loss: float
    training_time_minutes: float
    gpu_memory_peak_gb: float
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.utcnow().isoformat()

    @property
    def efficiency_score(self) -> float:
        """Loss per GPU-hour — measures parameter efficiency."""
        gpu_hours = self.training_time_minutes / 60
        return self.final_val_loss / max(gpu_hours, 0.01)


def generate_search_grid(
    base_model: str = "meta-llama/Llama-3-8B",
    ranks: list[int] = None,
    learning_rates: list[float] = None,
) -> list[LoRAConfig]:
    """Generate a LoRA hyperparameter search grid."""
    ranks = ranks or [8, 16, 32]
    learning_rates = learning_rates or [5e-5, 1e-4, 3e-4]

    configs = []
    for rank, lr in itertools.product(ranks, learning_rates):
        configs.append(LoRAConfig(
            base_model=base_model,
            lora_rank=rank,
            lora_alpha=rank * 2,    # Common heuristic: alpha = 2 * rank
            lora_dropout=0.05,
            learning_rate=lr,
            batch_size=4,
            gradient_accumulation=8,  # Effective batch = 32
            num_epochs=3,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]
        ))
    return configs


def select_best_config(results: list[ExperimentResult]) -> ExperimentResult:
    """Select the best configuration, balancing validation loss and efficiency."""
    # Primary: lowest val loss; secondary: efficiency if val losses are close
    sorted_by_loss = sorted(results, key=lambda r: r.final_val_loss)
    best_loss = sorted_by_loss[0].final_val_loss

    # Among configs within 2% of best val loss, prefer most efficient
    competitive = [r for r in sorted_by_loss if r.final_val_loss <= best_loss * 1.02]
    return min(competitive, key=lambda r: r.efficiency_score)


def save_experiment_log(results: list[ExperimentResult], output_dir: str = "./experiments") -> str:
    """Persist experiment results for reproducibility and audit."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    log_path = f"{output_dir}/search_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    serialized = [
        {**asdict(r.config), "final_val_loss": r.final_val_loss,
         "efficiency_score": r.efficiency_score, "timestamp": r.timestamp}
        for r in results
    ]
    Path(log_path).write_text(json.dumps(serialized, indent=2))
    return log_path
```

## Notes and Gaps

- **Optimization theory depth**: The source covers optimization at a survey level. Gradient clipping (critical for LLM stability), gradient accumulation mechanics, mixed precision training (BF16 vs FP16 vs FP32), and the subtleties of AdamW vs. Adam are not covered.
- **Data deduplication at scale**: Exact and fuzzy deduplication using MinHash/LSH across trillion-token corpora is a significant engineering challenge omitted from the source.
- **Distributed training**: Data parallelism, tensor parallelism, pipeline parallelism, and ZeRO optimizer stages (DeepSpeed) are prerequisites for training or fine-tuning large models and deserve dedicated treatment.
- **Loss landscape visualization**: The geometry of loss surfaces and why flat minima generalize better than sharp minima is relevant context for understanding why large batch training can underperform.
- **Chinchilla implications for practitioners**: The practical implications — how to choose model size given your token budget, why training a 7B model on 200B tokens may beat a 70B model on 20B tokens — need quantitative worked examples.
- **Speculative decoding**: This inference optimization technique from the LLM chapter is directly related to the sampling foundations covered here.

## See Also

- [[01_what_is_generative_ai]]
- [[03_neural_networks_deep_learning]]
- [[05_transformer_architecture]]
- [[10_fine_tuning_transfer_learning]]
- [[11_rlhf_and_alignment]]
- [[16_model_evaluation_and_benchmarks]]
