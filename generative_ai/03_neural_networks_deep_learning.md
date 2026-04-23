# Neural Networks and Deep Learning

> *Cross-references: [[02_machine_learning_foundations]], [[04_nlp_fundamentals]], [[05_transformer_architecture]], [[07_diffusion_models]], [[08_gans_and_vaes]]*

## Overview

A neural network is a computational graph of interconnected parametric functions (neurons) organized in layers, designed to learn hierarchical representations of data. Each neuron computes a weighted sum of its inputs, adds a bias term, and applies a nonlinear activation function: `f(x) = activation(Wᵀx + b)`. Learning occurs by adjusting the weights W and biases b to minimize a loss function over training data, propagating error gradients backward through the graph via the chain rule of calculus.

The critical insight that separates deep learning from shallow models is representational hierarchy. A single hidden layer can, in theory, approximate any continuous function (universal approximation theorem), but requires exponentially many neurons. Depth — stacking many layers — enables learning hierarchical features at increasing levels of abstraction: pixels → edges → textures → object parts → objects in a vision network; characters → morphemes → words → phrases → semantic concepts → discourse in a language model. Each layer transforms the representation into a space where the next layer's task becomes simpler.

Deep learning's modern dominance rests on three convergent developments: (1) GPU computing enabling parallel matrix operations at scale, (2) large labeled datasets (ImageNet) and, later, massive unlabeled internet corpora for self-supervised training, and (3) architectural innovations — residual connections, normalization layers, attention mechanisms — that made training very deep networks stable and effective.

## How Neural Networks Learn

The forward pass computes predictions: input data flows through each layer, with each neuron computing its activation, until the final layer produces the output. The loss function then measures the discrepancy between the output and the target.

The backward pass computes gradients: starting from the loss, the chain rule propagates gradient signals back through each layer, computing how much each weight contributed to the loss. The optimizer then uses these gradients to update weights.

```
Forward: x → Layer₁ → Layer₂ → ... → Layerₙ → ŷ → L(ŷ, y)
Backward: ∂L/∂W_n → ∂L/∂W_{n-1} → ... → ∂L/∂W_1
Update: W_i ← W_i - η · ∂L/∂W_i
```

This cycle repeats for every minibatch of training data, for potentially billions of steps during LLM pretraining.

## Key Architectures in Generative AI

### Feedforward Networks (MLPs)

Multilayer Perceptrons are the simplest architecture: fully connected layers with nonlinear activations. Each neuron connects to every neuron in the adjacent layer (dense connectivity). In modern generative AI, MLPs appear as the Feed-Forward Network (FFN) sublayer inside every Transformer block — a position-wise two-layer MLP applied identically to each token's representation:

```
FFN(x) = activation(xW₁ + b₁)W₂ + b₂
```

The FFN in modern LLMs uses the SwiGLU activation and an expansion ratio of ~2.67x (e.g., hidden dim 4096 → FFN intermediate dim ~11008). The FFN is believed to function as a key-value memory: storing factual associations learned during pretraining.

### Convolutional Neural Networks (CNNs)

CNNs exploit the spatial locality and translation invariance of image data. Instead of fully connected layers, convolutional layers apply learned filters that slide across the spatial dimensions, detecting local patterns (edges, textures, shapes). Key properties:

- **Parameter sharing**: The same filter is applied at every spatial location, dramatically reducing parameters vs. MLPs.
- **Hierarchical features**: Early layers detect low-level features (edges, colors); deeper layers detect high-level concepts (faces, objects).
- **Pooling layers**: Downsample spatial dimensions, building translation invariance.

In generative AI, CNNs appear in: U-Net architectures for diffusion models (the spatial denoising backbone), image encoders for vision-language models (before ViT became dominant), and GAN discriminators.

### Recurrent Neural Networks (RNNs) and LSTMs

RNNs process sequences by maintaining a hidden state h that is updated at each timestep: `hₜ = f(hₜ₋₁, xₜ)`. This enables processing of variable-length sequences with shared parameters. The problem: vanilla RNNs suffer from vanishing gradients over long sequences — the gradient signal degrades exponentially as it propagates backward through time.

Long Short-Term Memory (LSTM) networks address this with a gated cell architecture: an input gate, forget gate, output gate, and cell state that can carry information across hundreds of timesteps. LSTMs were the dominant architecture for language modeling, machine translation, and speech recognition from ~2014-2017.

Transformers have largely supplanted RNNs/LSTMs for language tasks due to: (1) full parallelism during training (RNNs are sequential), (2) direct attention to any position (vs. recurrence bottleneck), and (3) better scaling properties.

### The Transformer

The defining architecture of modern generative AI. See [[05_transformer_architecture]] for full coverage. The key architectural contributions:
- **Self-attention**: Each position attends to all other positions with learned attention weights
- **Positional encoding**: Injects sequence order information since attention is permutation-equivariant
- **Residual connections**: Skip connections x + Sublayer(x) enable stable training of very deep networks
- **Layer normalization**: Normalizes activations before each sublayer for training stability

### Autoencoders and VAEs

Autoencoders compress input X through a bottleneck latent representation z, then reconstruct X from z. The bottleneck forces the model to learn compact, informative representations. Variational Autoencoders (VAEs) extend this to a probabilistic framework: the encoder outputs distribution parameters (μ, σ) rather than a point, and z is sampled via the reparameterization trick `z = μ + σ·ε` where ε ~ N(0, I).

In diffusion models, the VAE is used as a compression stage: images are encoded to a latent space ~8x smaller before the diffusion process operates there (latent diffusion). This is what makes Stable Diffusion feasible on consumer GPUs.

### Generative Adversarial Networks (GANs)

See [[08_gans_and_vaes]] for full coverage. The adversarial training framework — generator G and discriminator D in minimax competition — produces sharp, realistic outputs but suffers from training instability and mode collapse. Largely superseded by diffusion models for image quality tasks, though remain relevant for real-time synthesis applications due to single-pass generation.

## Activation Functions

Activation functions introduce the nonlinearity that enables networks to learn complex mappings. Without nonlinear activations, any depth of linear layers collapses to a single linear transformation.

**ReLU** (Rectified Linear Unit): `f(x) = max(0, x)`. Simple, computationally cheap, alleviates vanishing gradients for positive inputs. Problem: "dying ReLU" — neurons with negative weights can become permanently inactive (output 0 for all inputs), halting their learning. Largely replaced in modern LLMs.

**GELU** (Gaussian Error Linear Unit): `f(x) = x · Φ(x)` where Φ is the standard normal CDF. A smooth, probabilistic version of ReLU that allows small negative outputs. Used in GPT-2, GPT-3, BERT, and their descendants. Empirically outperforms ReLU on language tasks.

**SiLU / Swish**: `f(x) = x · σ(x)` where σ is the sigmoid function. Non-monotonic, smooth, unbounded above. Used in LLaMA, PaLM, and many recent high-performance models.

**SwiGLU**: A gated variant combining Swish and GLU (Gated Linear Unit): `f(x, gate) = Swish(gate) ⊙ x`. Used in the FFN sublayer of LLaMA and subsequent models. Requires a modified FFN with three weight matrices instead of two but empirically outperforms standard activations.

**Softmax**: `σ(zᵢ) = ezᵢ / Σⱼ ezⱼ`. Converts a vector of arbitrary real values (logits) into a valid probability distribution. Used in: (1) the final layer of language models to produce token probabilities, and (2) inside attention to convert attention scores into attention weights summing to 1.

## Depth, Width, and Scaling

**Depth** (number of layers) determines the level of abstraction achievable and the length of the longest computation path. Each transformer block can be thought of as a reasoning step; stacking 96 blocks (as in large GPT-4 class models) enables complex multi-step reasoning.

**Width** (hidden dimension size) determines the capacity of each layer's representation. Modern LLMs use hidden dimensions of 4096 (7B models) to 8192+ (70B+ models). The FFN intermediate dimension is typically 2.67-4x the hidden dimension.

**Residual connections** (He et al., ResNet 2015) are the architectural innovation that made very deep networks trainable. By adding the input x to the output of each sublayer (x + Sublayer(x)), gradients have a direct path to early layers, preventing vanishing gradients. Every modern deep architecture uses residual connections.

**Layer Normalization** (Ba et al., 2016) normalizes the activations at each layer to stabilize training. Pre-norm (normalize before each sublayer, as in LLaMA) is more stable than post-norm (original Transformer) for very deep networks.

**Scaling laws** (Kaplan et al., 2020; Chinchilla, 2022) establish quantitative relationships between model size, data, compute, and performance. Performance (measured by loss) follows a smooth power law as each of these is scaled, enabling prediction of large-model performance from small-scale experiments.

## Normalization Techniques

**Batch Normalization** (Ioffe and Szegedy, 2015): Normalizes activations across the batch dimension for each feature. Effective for CNNs but problematic for language models where batch statistics vary and inference often runs on single examples.

**Layer Normalization**: Normalizes across the feature dimension for each example independently. Preferred for sequential models. Applied before (Pre-LN) or after (Post-LN) each transformer sublayer.

**RMSNorm**: Simpler variant that omits the mean subtraction step, computing only the RMS (root mean square) normalization: `RMSNorm(x) = x / RMS(x) · γ`. Computationally cheaper than LayerNorm with comparable performance. Used in LLaMA, Mistral, and most recent open models.

## Implementation: Real-World Scenarios

### 1. Custom Encoder for Domain-Specific Semantic Search

```python
"""
Fine-tune a sentence transformer for domain-specific semantic similarity.
Business context: legal document retrieval — off-the-shelf embeddings
underperform on specialized terminology and clause structures.
"""
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader
import json
from pathlib import Path


def prepare_legal_similarity_dataset(
    annotations_file: str
) -> tuple[list[InputExample], list[InputExample]]:
    """
    Load human-annotated legal clause similarity pairs.
    Format: {"clause1": str, "clause2": str, "similarity": float (0-1)}
    Split 80/20 train/eval.
    """
    data = json.loads(Path(annotations_file).read_text())

    examples = [
        InputExample(
            texts=[item["clause1"], item["clause2"]],
            label=float(item["similarity"])
        )
        for item in data
    ]

    split = int(len(examples) * 0.8)
    return examples[:split], examples[split:]


def fine_tune_legal_encoder(
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    annotations_file: str = "legal_similarity_pairs.json",
    output_dir: str = "./legal-encoder",
    num_epochs: int = 3,
    batch_size: int = 16,
) -> SentenceTransformer:
    """
    Fine-tune a sentence transformer on legal clause similarity.
    Uses CosineSimilarityLoss to align embeddings with human similarity judgments.
    """
    model = SentenceTransformer(base_model)

    train_examples, eval_examples = prepare_legal_similarity_dataset(annotations_file)

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    train_loss = losses.CosineSimilarityLoss(model)

    evaluator = EmbeddingSimilarityEvaluator.from_input_examples(
        eval_examples, name="legal-eval"
    )

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=evaluator,
        epochs=num_epochs,
        evaluation_steps=100,
        warmup_steps=int(len(train_dataloader) * 0.1),
        output_path=output_dir,
        save_best_model=True,
        show_progress_bar=True,
    )

    return SentenceTransformer(output_dir)  # Return best checkpoint


def benchmark_retrieval_improvement(
    queries: list[str],
    documents: list[str],
    ground_truth: list[int],  # Index of correct document per query
    base_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    fine_tuned_model_path: str = "./legal-encoder",
) -> dict:
    """Compare retrieval accuracy before and after fine-tuning."""
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    results = {}
    for label, model_id in [("base", base_model_name), ("fine_tuned", fine_tuned_model_path)]:
        model = SentenceTransformer(model_id)
        query_embeddings = model.encode(queries, convert_to_numpy=True)
        doc_embeddings = model.encode(documents, convert_to_numpy=True)

        similarities = cosine_similarity(query_embeddings, doc_embeddings)
        top1_correct = sum(
            1 for i, gt in enumerate(ground_truth)
            if np.argmax(similarities[i]) == gt
        )
        results[label] = {"top1_accuracy": top1_correct / len(queries)}

    results["improvement"] = (
        results["fine_tuned"]["top1_accuracy"] - results["base"]["top1_accuracy"]
    )
    return results
```

### 2. Vision Feature Extraction for Product Catalog Intelligence

```python
"""
Extract visual features from product images for similarity search,
duplicate detection, and attribute classification in e-commerce contexts.
Demonstrates practical use of CNN-based feature extraction.
"""
import anthropic
import base64
from pathlib import Path
import json


client = anthropic.Anthropic()


def encode_image_base64(image_path: str) -> tuple[str, str]:
    """Encode image to base64 for API submission."""
    path = Path(image_path)
    suffix_to_media = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp"
    }
    media_type = suffix_to_media.get(path.suffix.lower(), "image/jpeg")
    image_data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
    return image_data, media_type


def extract_product_attributes(image_path: str) -> dict:
    """
    Extract structured product attributes from a product image.
    Used for: catalog enrichment, search indexing, duplicate detection,
    and recommendation system feature engineering.
    """
    image_data, media_type = encode_image_base64(image_path)

    prompt = """Analyze this product image and extract structured attributes.

Return JSON only:
{
  "product_type": "<specific product category>",
  "primary_color": "<dominant color>",
  "secondary_colors": ["<list of other prominent colors>"],
  "material_indicators": ["<visible material clues — metal, fabric, wood, plastic>"],
  "style_descriptors": ["<style attributes — modern, vintage, minimalist, ornate>"],
  "condition": "<new|like_new|used|damaged — from visible wear>",
  "background_type": "<white_studio|lifestyle|outdoor|mixed>",
  "image_quality_score": <0.0-1.0: sharpness, lighting, composition>,
  "catalog_ready": <true|false: meets professional listing standards>,
  "issues": ["<list any quality problems — blur, poor lighting, missing angles>"]
}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_data
                    }
                },
                {"type": "text", "text": prompt}
            ]
        }]
    )

    return json.loads(response.content[0].text)


def batch_catalog_audit(image_dir: str, output_file: str = "catalog_audit.json") -> dict:
    """
    Audit an entire product image directory for catalog quality.
    Identifies images needing reshoots, missing attributes, or duplicates.
    """
    image_dir_path = Path(image_dir)
    results = {}

    for image_path in image_dir_path.glob("*.{jpg,jpeg,png,webp}"):
        try:
            attrs = extract_product_attributes(str(image_path))
            results[image_path.name] = attrs
        except Exception as e:
            results[image_path.name] = {"error": str(e)}

    # Summary statistics
    total = len(results)
    catalog_ready = sum(1 for r in results.values() if r.get("catalog_ready"))
    summary = {
        "total_images": total,
        "catalog_ready": catalog_ready,
        "needs_review": total - catalog_ready,
        "readiness_rate": f"{catalog_ready/max(total,1)*100:.1f}%",
        "per_image": results
    }

    Path(output_file).write_text(json.dumps(summary, indent=2))
    return summary
```

### 3. Neural Architecture Selection Framework

```python
"""
Systematic framework for selecting the appropriate neural architecture
for a given business problem. Maps problem characteristics to architecture choices.
"""
from dataclasses import dataclass
from typing import Optional
import anthropic
import json

client = anthropic.Anthropic()


@dataclass
class ProblemSpec:
    task_type: str           # "text_generation", "image_classification", "time_series", etc.
    data_modality: str       # "text", "image", "tabular", "audio", "multimodal"
    data_size: str           # "small (<10K)", "medium (10K-1M)", "large (>1M)"
    latency_requirement: str # "real_time (<100ms)", "interactive (<2s)", "batch (>2s ok)"
    compute_budget: str      # "cpu_only", "single_gpu", "multi_gpu", "cloud_unlimited"
    interpretability_need: str  # "none", "moderate", "high (regulated industry)"
    existing_pretrained: bool   # Is a relevant pretrained model available?


def recommend_architecture(spec: ProblemSpec) -> dict:
    """
    Use LLM reasoning to recommend the most appropriate architecture
    given problem constraints. Provides tradeoffs and implementation path.
    """
    prompt = f"""You are a senior ML architect. Recommend the optimal neural network architecture
for this business problem.

Problem specification:
{json.dumps({
    "task_type": spec.task_type,
    "data_modality": spec.data_modality,
    "data_size": spec.data_size,
    "latency_requirement": spec.latency_requirement,
    "compute_budget": spec.compute_budget,
    "interpretability_need": spec.interpretability_need,
    "pretrained_model_available": spec.existing_pretrained
}, indent=2)}

Respond with JSON:
{{
  "recommended_architecture": "<specific architecture name>",
  "rationale": "<2-3 sentences explaining why>",
  "alternatives_considered": [
    {{"architecture": "<name>", "why_not_primary": "<reason>"}}
  ],
  "implementation_path": [
    "<step 1: e.g., start with pretrained X>",
    "<step 2: fine-tune on domain data>",
    "<step 3: optimize for latency>"
  ],
  "key_risks": ["<risk 1>", "<risk 2>"],
  "estimated_timeline_weeks": <integer>,
  "recommended_libraries": ["<lib1>", "<lib2>"]
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )

    return json.loads(response.content[0].text)


# Example: Customer churn prediction from behavioral sequence data
if __name__ == "__main__":
    problem = ProblemSpec(
        task_type="binary_classification",
        data_modality="tabular",
        data_size="medium (10K-1M)",
        latency_requirement="batch (>2s ok)",
        compute_budget="single_gpu",
        interpretability_need="high (regulated industry)",
        existing_pretrained=False
    )

    recommendation = recommend_architecture(problem)
    print(f"Recommended: {recommendation['recommended_architecture']}")
    print(f"Rationale: {recommendation['rationale']}")
    print(f"Timeline: {recommendation['estimated_timeline_weeks']} weeks")
```

## Notes and Gaps

- **Attention mechanism complexity**: The O(n²) complexity of self-attention and its memory implications are critical for understanding context window limitations. Linear attention variants and efficient attention approximations (Longformer, BigBird, FlashAttention) deserve coverage beyond the brief mention in the Transformer chapter.
- **Residual stream interpretation**: The mechanistic interpretability view of Transformer residual streams — as a shared communication medium that all components read from and write to — is a powerful mental model not present in the source.
- **Weight initialization**: Proper initialization (Xavier/Glorot for tanh, He/Kaiming for ReLU) is essential for preventing vanishing/exploding gradients at the start of training, especially in deep networks.
- **Mixture of Experts (MoE)**: MoE layers replace dense FFN layers with multiple expert networks and a learned router. This is a critical architectural feature of Mixtral, GPT-4 (rumored), and DeepSeek-V2 that enables scaling to very large parameter counts without proportional compute cost. See [[05_transformer_architecture]].
- **FlashAttention**: The IO-aware attention implementation that achieves 2-4x speedup by fusing operations and minimizing HBM reads/writes is architecturally important enough to warrant dedicated coverage.
- **State Space Models (SSMs)**: Mamba and similar architectures represent a genuine alternative to Transformers for sequence modeling with linear complexity. Not covered in source.

## See Also

- [[02_machine_learning_foundations]]
- [[04_nlp_fundamentals]]
- [[05_transformer_architecture]]
- [[07_diffusion_models]]
- [[08_gans_and_vaes]]
- [[15_embeddings_and_vector_databases]]
