# GANs and VAEs

> *Cross-references: [[03_neural_networks_deep_learning]], [[07_diffusion_models]], [[15_embeddings_and_vector_databases]]*

## Overview

Generative Adversarial Networks (GANs) and Variational Autoencoders (VAEs) are the foundational generative architectures that preceded diffusion models and shaped the field's conceptual vocabulary. GANs, introduced by Ian Goodfellow in 2014, framed generation as an adversarial game between a generator and discriminator — an insight that produced photorealistic images before diffusion models existed. VAEs, introduced by Kingma and Welling in 2013, provided a principled Bayesian framework for learning structured latent representations with well-defined probability distributions.

While diffusion models now dominate image generation in terms of quality and training stability, GANs and VAEs remain practically important and are embedded in the generative AI ecosystem in non-obvious ways. The VAE's compression capability is the foundation of latent diffusion models (the VAE in Stable Diffusion is a critical component). GANs remain competitive for real-time synthesis applications where single-pass generation speed (no iterative denoising) is essential — super-resolution, real-time face animation, video game asset generation, and face swap applications. Understanding both architectures provides historical and conceptual context for the entire field.

The adversarial and variational frameworks also represent two fundamentally different philosophical approaches to the problem of generative modeling: the adversarial approach relies on implicit density estimation through competition, while the variational approach explicitly models the data distribution through Bayesian inference. Both have influenced architectures beyond their original form.

## Generative Adversarial Networks (GANs)

### The Adversarial Framework

A GAN consists of two neural networks trained simultaneously in a minimax game:

**Generator G**: Takes a random noise vector z ~ N(0,I) (or another prior) and maps it to a data sample G(z) designed to look like real data.

**Discriminator D**: A classifier that takes either a real sample x ~ p_data(x) or a generated sample G(z) and outputs a probability that the input is real.

The minimax objective:

```
min_G max_D V(D,G) = E_{x~p_data}[log D(x)] + E_{z~p_z}[log(1 - D(G(z)))]
```

The discriminator tries to maximize this (correctly classify real as real, fake as fake). The generator tries to minimize it (fool the discriminator into classifying fakes as real). In Nash equilibrium, G generates data from the true distribution and D outputs 0.5 everywhere — unable to distinguish real from fake.

**Training procedure**: Alternating gradient steps:
1. Update D: maximize V by ascending gradient with respect to D's parameters
2. Update G: minimize V (or alternatively, maximize log D(G(z)) to avoid vanishing gradients in early training) by descending gradient with respect to G's parameters

### Architecture Evolution

**DCGAN (Radford et al., 2015)** — First stable GAN architecture using deep convolutional networks. Key innovations: no fully connected layers, batch normalization in both G and D, ReLU in G and LeakyReLU in D. Established the blueprint for subsequent GAN architectures.

**Progressive GAN (Karras et al., 2018)** — Grows the resolution progressively during training: start by generating 4×4 images, then fade in 8×8, 16×16, up to 1024×1024. Dramatically stabilizes training of high-resolution GANs and produced the first convincingly photorealistic human faces.

**StyleGAN / StyleGAN2 / StyleGAN3** (Karras et al., 2019-2021) — The pinnacle of GAN image quality. Key innovations:
- **Mapping network**: Maps input z through a 8-layer MLP to an intermediate latent space W, disentangling semantic attributes
- **Adaptive Instance Normalization (AdaIN)**: Style is injected by modulating normalization statistics at each layer, enabling fine-grained style control
- **Stochastic variation**: Per-pixel random noise is added separately for stochastic details (hair strands, skin pores)
- **Path length regularization**: Encourages the generator to be smooth in W-space, enabling semantic interpolation

StyleGAN3 eliminates aliasing artifacts from sub-pixel translations — important for video and animation applications.

**CycleGAN** (Zhu et al., 2017): Unpaired image-to-image translation using cycle consistency. Two generators and two discriminators: G_AB translates domain A→B, G_BA translates B→A. Cycle consistency loss ensures G_BA(G_AB(x)) ≈ x. Enables translation between unpaired datasets (horses↔zebras, summer↔winter landscapes, photos↔paintings).

**Pix2Pix** (Isola et al., 2017): Paired image-to-image translation using a conditional GAN. Uses a U-Net generator and a PatchGAN discriminator (classifies whether each NxN patch of the image is real or fake, rather than the entire image). Applications: semantic label maps → photos, edges → images, day → night.

**WGAN / WGAN-GP** (Arjovsky et al., 2017): Replaces the JS divergence in the original GAN with the Wasserstein-1 (Earth Mover's) distance. More meaningful gradient signal for the generator throughout training, better training stability. WGAN-GP uses a gradient penalty instead of weight clipping to enforce the Lipschitz constraint.

### GAN Training Challenges

**Mode collapse**: The generator finds a small number of outputs that fool the discriminator and produces only those, ignoring the diversity of the real data distribution. Common failure mode; addressed by minibatch discrimination, unrolled GANs, mode-seeking objectives.

**Training instability**: The balance between G and D is delicate. If D becomes too strong, gradients vanish. If G improves too fast, D cannot keep up. Learning rate scheduling, separate learning rates for G and D, and architectural choices all affect stability.

**Evaluation difficulty**: Unlike generative models with explicit likelihoods (VAEs, diffusion), GANs have no obvious scalar loss metric for generation quality. Common evaluation metrics:
- **FID (Fréchet Inception Distance)**: Compare statistics of real and generated image distributions in InceptionV3 feature space. Lower is better.
- **IS (Inception Score)**: Measures quality (sharpness of conditional label distribution) and diversity (marginal distribution entropy).
- **Precision and Recall**: Separately measure quality (fraction of generated images near real data manifold) and diversity (fraction of real data manifold covered by generated images).

### When GANs Still Win

Despite diffusion models' quality advantages, GANs retain advantages in:
- **Real-time generation**: Single forward pass, no iterative denoising. GANs can generate 1024×1024 images in <50ms; diffusion requires multiple seconds.
- **Video and real-time animation**: Face swap, real-time style transfer, live video generation — all require low latency.
- **Super-resolution**: ESRGAN, Real-ESRGAN are GAN-based SR models that remain competitive and are widely deployed.
- **Medical image synthesis**: Generating augmentation data for rare pathologies where diversity matters less than specific quality.

## Variational Autoencoders (VAEs)

### The Variational Framework

A standard autoencoder encodes input x to a latent representation z (via encoder Enc) then reconstructs it (via decoder Dec). It learns a deterministic mapping x → z → x̂, but the latent space has no structure — you cannot sample from it meaningfully.

VAEs impose a probabilistic structure on the latent space by treating z as a latent random variable and learning the posterior distribution q_φ(z|x) (approximate posterior, parameterized by the encoder network) and prior p(z) (typically N(0,I)):

**Encoder**: Outputs μ_φ(x) and σ_φ(x) — the mean and standard deviation of the approximate posterior q_φ(z|x) = N(z; μ_φ(x), σ_φ²(x)I)

**Reparameterization trick**: Sample z = μ_φ(x) + σ_φ(x) ⊙ ε, where ε ~ N(0,I). This allows gradients to flow through the sampling step during backpropagation.

**Decoder**: p_θ(x|z) — reconstructs x from z

**ELBO objective**: Maximize the Evidence Lower BOund:
```
ELBO = E_{z~q_φ(z|x)}[log p_θ(x|z)] - KL[q_φ(z|x) || p(z)]
```
- Reconstruction term: The decoder must reconstruct x from z (maximize likelihood)
- KL divergence term: The approximate posterior q_φ must stay close to the prior N(0,I) (regularization)

The KL term enforces structure in the latent space: encodings must be regularized toward a standard normal distribution, enabling sampling of new z's from N(0,I) and decoding them to generate new samples.

### VAE Practical Characteristics

**Blurry outputs**: VAEs tend to produce blurrier outputs than GANs or diffusion models because the reconstruction loss (typically pixel-wise MSE or binary cross-entropy) averages over possible outputs, not distinguishing between a perfect reconstruction and a slightly blurry one.

**Structured latent space**: Unlike GANs, the VAE's latent space is organized and continuous. Interpolating between two latent codes z₁ and z₂ produces semantically smooth transitions. Latent arithmetic works: z_smile - z_neutral + z_frown ≈ z_frown_expression.

**Disentanglement**: With appropriate objectives (β-VAE, FactorVAE), VAEs can learn disentangled representations where individual latent dimensions correspond to interpretable factors of variation (pose, lighting, color, shape independently).

### VAEs in Modern Generative AI

The most important practical role of VAEs today is as the compression stage in latent diffusion models:

**Stable Diffusion's VAE**: Encodes 512×512×3 pixel images to 64×64×4 latent representations (8x spatial downsampling, 4 latent channels). The diffusion process then operates in this compressed space, which is ~64x more efficient than pixel-space diffusion. The VAE decoder reconstructs the image from the denoised latent at the end of the generation pipeline.

**Continuous Tokenizers**: VQ-VAE (Vector Quantized VAE) and VQ-GAN discretize the latent space into a codebook of tokens, enabling Transformer-based image generation (treating images as sequences of discrete tokens). Used in DALL-E (original), ImageGPT, and some video generation models.

**Audio VAEs**: Used in audio latent diffusion models (AudioLDM, Stable Audio) to compress audio waveforms or mel spectrograms to compact latent representations.

## Implementation: Real-World Scenarios

### 1. Anomaly Detection Using VAE Reconstruction Error

```python
"""
VAE-based anomaly detection for manufacturing quality control.
Train VAE on normal product images; anomalies produce high reconstruction error.
Widely used in industrial inspection where labeled anomaly data is scarce.
"""
import anthropic
import base64
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class AnomalyResult:
    image_path: str
    anomaly_score: float          # 0.0 = normal, 1.0 = certain anomaly
    anomaly_detected: bool
    anomaly_regions: list[dict]   # [{x, y, width, height, severity}]
    defect_type: str              # Classification if anomaly detected
    requires_human_review: bool


def analyze_product_for_defects(
    image_path: str,
    product_type: str,
    known_defect_types: list[str],
    threshold: float = 0.3,
) -> AnomalyResult:
    """
    Detect product defects using vision LLM as an anomaly detector.
    In a full production system, this would combine with a trained VAE
    that provides pixel-level reconstruction error maps.
    """
    image_data = base64.standard_b64encode(Path(image_path).read_bytes()).decode()

    defect_list = ", ".join(known_defect_types)

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=768,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": image_data}
                },
                {
                    "type": "text",
                    "text": f"""You are a quality control inspector for {product_type} manufacturing.
Analyze this product image for defects.

Known defect types for this product: {defect_list}

Return JSON:
{{
  "anomaly_score": <0.0 (perfect) to 1.0 (severe defect)>,
  "anomaly_detected": <true|false>,
  "defect_type": "<defect category or 'none'>",
  "anomaly_regions": [
    {{"x_pct": <0-100>, "y_pct": <0-100>, "width_pct": <0-100>, "height_pct": <0-100>,
      "severity": "<minor|moderate|severe>", "description": "<what the defect is>"}}
  ],
  "quality_assessment": "<brief assessment>",
  "requires_human_review": <true|false>
}}"""
                }
            ]
        }]
    )

    data = json.loads(response.content[0].text)
    return AnomalyResult(
        image_path=image_path,
        anomaly_score=data["anomaly_score"],
        anomaly_detected=data["anomaly_detected"],
        anomaly_regions=data.get("anomaly_regions", []),
        defect_type=data.get("defect_type", "none"),
        requires_human_review=data["requires_human_review"],
    )


def batch_quality_inspection(
    image_paths: list[str],
    product_type: str,
    defect_types: list[str],
    auto_reject_threshold: float = 0.7,
) -> dict:
    """
    Inspect a batch of product images and route to accept/reject/review queues.
    """
    accepted, rejected, review_queue = [], [], []

    for path in image_paths:
        result = analyze_product_for_defects(path, product_type, defect_types)

        if result.anomaly_score >= auto_reject_threshold:
            rejected.append({"path": path, "score": result.anomaly_score, "defect": result.defect_type})
        elif result.requires_human_review:
            review_queue.append({"path": path, "score": result.anomaly_score, "defect": result.defect_type})
        else:
            accepted.append({"path": path, "score": result.anomaly_score})

    total = len(image_paths)
    return {
        "summary": {
            "total": total,
            "accepted": len(accepted),
            "rejected": len(rejected),
            "pending_review": len(review_queue),
            "defect_rate": f"{(len(rejected) + len(review_queue)) / max(total, 1) * 100:.1f}%"
        },
        "accepted": accepted,
        "rejected": rejected,
        "review_queue": review_queue,
    }
```

### 2. GAN-Generated Synthetic Training Data

```python
"""
Generate synthetic training data using AI image generation to augment
limited real datasets. Common in medical imaging, rare event detection,
and privacy-sensitive domains where real data is scarce or restricted.
"""
import anthropic
import json
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class SyntheticDataSpec:
    domain: str
    class_label: str
    characteristics: list[str]
    quantity_needed: int
    diversity_requirements: list[str]  # What variations to include
    privacy_constraints: list[str]     # What must NOT appear
    quality_criteria: list[str]        # What makes a sample acceptable


def design_synthetic_data_generation_plan(spec: SyntheticDataSpec) -> dict:
    """
    Design a systematic synthetic data generation plan.
    Returns prompts and parameters for a diffusion/GAN-based generation pipeline.
    Addresses key concerns: diversity, quality, privacy, and class balance.
    """
    prompt = f"""You are an expert in synthetic training data generation for machine learning.

Domain: {spec.domain}
Class to generate: {spec.class_label}
Required characteristics: {', '.join(spec.characteristics)}
Quantity needed: {spec.quantity_needed} samples
Required diversity: {', '.join(spec.diversity_requirements)}
Privacy constraints (MUST NOT appear): {', '.join(spec.privacy_constraints)}
Quality acceptance criteria: {', '.join(spec.quality_criteria)}

Design a systematic generation plan. Return JSON:
{{
  "generation_strategy": "<brief description of approach>",
  "prompt_templates": [
    {{
      "template": "<base prompt with {variation_slot} placeholders>",
      "variation_slots": {{
        "<slot_name>": ["<option1>", "<option2>", "<option3>"]
      }},
      "estimated_samples": <integer>,
      "negative_prompt": "<exclusions for privacy/quality>"
    }}
  ],
  "diversity_plan": {{
    "total_templates": <integer>,
    "samples_per_template": <integer>,
    "validation_approach": "<how to verify diversity>"
  }},
  "quality_filter": {{
    "auto_filter_criteria": ["<automated check 1>"],
    "human_review_threshold": "<when human review needed>"
  }},
  "estimated_acceptance_rate": <0.0-1.0>,
  "recommended_model": "<stable-diffusion|midjourney|dalle|flux>",
  "generation_parameters": {{
    "guidance_scale": <float>,
    "steps": <integer>,
    "seed_strategy": "<fixed|random|stratified>"
  }}
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )

    return json.loads(response.content[0].text)


def evaluate_synthetic_data_quality(
    real_samples_description: str,
    synthetic_sample_description: str,
    task_description: str,
) -> dict:
    """
    Evaluate whether synthetic data is suitable for augmenting real training data.
    Analyzes distribution match, potential biases, and estimated impact on model performance.
    """
    prompt = f"""Evaluate synthetic training data quality for ML augmentation.

Task: {task_description}
Real data characteristics: {real_samples_description}
Synthetic data characteristics: {synthetic_sample_description}

Return JSON assessment:
{{
  "distribution_match_score": <0.0-1.0>,
  "potential_biases_introduced": ["<bias 1>", "<bias 2>"],
  "recommended_real_to_synthetic_ratio": "<e.g., 70:30 or 50:50>",
  "expected_performance_impact": "<positive|neutral|negative|uncertain>",
  "validation_experiments": [
    "<experiment to validate impact before full deployment>"
  ],
  "risk_assessment": "<low|medium|high>",
  "approval": "<approved|conditional|rejected>",
  "conditions": ["<condition if conditional>"]
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )

    return json.loads(response.content[0].text)
```

### 3. Latent Space Exploration for Creative Applications

```python
"""
Explore and navigate latent spaces for creative applications.
Uses LLM guidance to interpret and navigate semantic directions
in image or content latent spaces.
"""
import anthropic
import json
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class LatentExploration:
    base_description: str
    exploration_axes: list[dict]  # [{"axis": "age", "from": "young", "to": "old"}]
    num_interpolation_steps: int
    creative_goal: str


def design_latent_interpolation(exploration: LatentExploration) -> dict:
    """
    Design a systematic latent space interpolation for creative content generation.
    Maps semantic concepts to specific prompt modifications for consistent exploration.
    """
    prompt = f"""You are designing a latent space interpolation for AI content generation.

Base concept: {exploration.base_description}
Creative goal: {exploration.creative_goal}
Interpolation axes: {json.dumps(exploration.exploration_axes)}
Steps per axis: {exploration.num_interpolation_steps}

Design specific prompt sequences for smooth interpolation. Return JSON:
{{
  "interpolation_sequences": [
    {{
      "axis_name": "<axis from exploration_axes>",
      "prompts": [
        {{
          "step": <0 to num_steps-1>,
          "positive_prompt": "<full prompt for this interpolation step>",
          "semantic_position": "<brief description of what this step represents>",
          "blending_weight": <0.0-1.0>
        }}
      ]
    }}
  ],
  "consistency_anchors": ["<elements to keep consistent across all steps>"],
  "recommended_seed": "<fixed or vary — reasoning>",
  "expected_outputs": "<description of the creative exploration result>"
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )

    return json.loads(response.content[0].text)
```

## Notes and Gaps

- **GAN theoretical analysis**: The original paper's Nash equilibrium analysis, the problem of JS divergence saturation in early training, and why the non-saturating loss (maximize log D(G(z)) instead of minimize log(1-D(G(z)))) helps are important theoretical foundations not covered.
- **VQ-VAE and discrete representations**: The vector-quantized VAE and its role in enabling Transformer-based image generation (treating image tokens like word tokens) is architecturally significant and not discussed.
- **GAN-based video synthesis**: Temporal GAN variants (VideoGAN, MoCoGAN, StyleVideoGAN) for video generation have distinct architectural requirements.
- **GAN metrics in depth**: FID, KID (Kernel Inception Distance), PPL (Perceptual Path Length for StyleGAN), LPIPS — understanding what each metric measures and its failure modes is important for model development.
- **Training tips and tricks**: Spectral normalization, self-attention in GANs, label smoothing, instance noise — the engineering knowledge accumulated in the GAN training community is extensive and practically important.
- **Hybrid architectures**: GAN-diffusion hybrids like consistency models and DDGAN (which uses a discriminator to enable few-step diffusion) represent an active frontier.

## See Also

- [[03_neural_networks_deep_learning]]
- [[05_transformer_architecture]]
- [[07_diffusion_models]]
- [[13_multimodal_ai]]
- [[15_embeddings_and_vector_databases]]
