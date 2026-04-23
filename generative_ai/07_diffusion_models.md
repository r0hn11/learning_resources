# Diffusion Models

> *Cross-references: [[03_neural_networks_deep_learning]], [[05_transformer_architecture]], [[08_gans_and_vaes]], [[13_multimodal_ai]]*

## Overview

Diffusion models are the dominant architecture for high-quality image, video, and audio generation, having surpassed Generative Adversarial Networks (GANs) in quality, diversity, and training stability by 2022. The core principle is elegantly simple: learn to reverse a gradual noising process. During training, noise is progressively added to real data until it becomes pure Gaussian noise. The model learns to reverse this process — to denoise — enabling generation by starting from random noise and iteratively denoising toward a coherent sample.

The theoretical underpinning connects to thermodynamics and stochastic differential equations. The forward process is a fixed Markov chain that gradually destroys data structure. The reverse process is a learned Markov chain that reconstructs structure from noise. Because both processes are defined on the same data space, the model must learn the score function — the gradient of the log probability density — to navigate toward high-probability regions of the data distribution.

The practical importance of diffusion models extends beyond images: the same principles power audio generation (AudioLDM, Stable Audio, Suno), video generation (Sora, Runway Gen-3, Kling), 3D molecular generation (DiffSBDD, DiffDock for drug discovery), protein structure generation (RFDiffusion), and even text generation (Diffusion-LM). They represent a unifying framework for generative modeling across modalities.

## How Diffusion Works: The Forward and Reverse Processes

### Forward Process (Training Data Corruption)

The forward process defines a fixed (non-learned) Markov chain that progressively adds Gaussian noise to a data sample x₀ over T timesteps:

```
q(x₁:T | x₀) = ∏ᵢ₌₁ᵀ q(xₜ | xₜ₋₁)
q(xₜ | xₜ₋₁) = N(xₜ; √(1-βₜ)·xₜ₋₁, βₜI)
```

Where βₜ is the noise schedule (variance of noise added at step t). By carefully choosing the noise schedule, the forward process has a convenient closed-form:

```
q(xₜ | x₀) = N(xₜ; √ᾱₜ · x₀, (1-ᾱₜ)I)
where ᾱₜ = ∏ᵢ₌₁ᵗ (1-βᵢ)
```

This means we can directly sample any noisy version xₜ from x₀ without iterating through all intermediate steps — critical for efficient training.

### Reverse Process (Learned Denoising)

The model learns the reverse Markov chain:

```
pθ(xₜ₋₁ | xₜ) = N(xₜ₋₁; μθ(xₜ, t), Σθ(xₜ, t))
```

In practice, the neural network parameterizes the reverse process by predicting the noise ε that was added (noise prediction formulation) rather than predicting the mean directly. The training objective becomes:

```
L = Eₜ,x₀,ε [||ε - εθ(√ᾱₜ x₀ + √(1-ᾱₜ)ε, t)||²]
```

Minimize the mean squared error between the predicted noise and the actual noise added at each timestep. This simple objective is what the DDPM (Denoising Diffusion Probabilistic Models) paper of Ho et al. 2020 demonstrated works surprisingly well.

### Noise Schedulers

The noise schedule βₜ controls how quickly noise is added. Different schedules lead to different training dynamics:

**Linear schedule** (original DDPM): βₜ increases linearly from β₁=0.0001 to βT=0.02. Works but not optimal.

**Cosine schedule** (Nichol & Dhariwal, 2021): βₜ follows a cosine curve, adding noise more gradually at the ends. Improves sample quality.

**DDIM (Denoising Diffusion Implicit Models)**: Redefines the forward process to be non-Markovian, enabling deterministic sampling that achieves good quality in 20-50 steps instead of 1000. A major practical improvement.

**DPM-Solver, PNDM, UniPC**: Advanced numerical ODE solvers that achieve high quality in 5-20 steps. Used in most production image generation pipelines.

## Architectural Components

### U-Net: The Denoising Backbone

The standard denoising network for image diffusion is a U-Net — an encoder-decoder convolutional architecture with skip connections between encoder and decoder at each resolution level:

```
Input (noisy image xₜ + timestep t embedding)
  ↓
Encoder: Conv → ResBlock → (Attention) → Downsample (×4 scales)
  ↓
Bottleneck: ResBlock + Attention
  ↓
Decoder: Upsample → ResBlock → (Attention) → Skip connection from encoder
  ↓
Output (predicted noise ε)
```

The timestep t is injected via sinusoidal embeddings added to residual blocks. Text conditioning is injected via cross-attention at multiple resolution levels. The skip connections preserve fine spatial detail through the encoding-decoding process.

### Diffusion Transformers (DiT)

Peebles & Xie (2023) replaced the U-Net with a Vision Transformer (ViT) backbone operating on image patches. DiT scales more predictably with compute (following transformer scaling laws) and achieves superior quality at large scales. Flux.1 (Black Forest Labs) and newer models use DiT or DiT-hybrid architectures.

DiT processes images by:
1. Patchify the noisy image into non-overlapping patches
2. Apply positional embeddings
3. Process through transformer blocks with AdaLN-Zero (adaptive layer norm modulated by timestep and conditioning)
4. Unpatchify to produce noise prediction

### Latent Diffusion Models (Stable Diffusion)

Rombach et al. (2022) introduced the key practical insight: perform diffusion in a compressed latent space rather than pixel space. The pipeline:

1. **VAE Encoder**: Compress the 512×512 pixel image to a 64×64×4 latent representation (~8x spatial compression)
2. **Diffusion in latent space**: The U-Net operates on 64×64 latents — 64x fewer pixels than pixel-space diffusion
3. **VAE Decoder**: Decode the denoised 64×64×4 latent back to the 512×512 pixel image

This reduces compute requirements by 64x while maintaining quality, making high-resolution image generation feasible on consumer GPUs. Stable Diffusion is the canonical open-source latent diffusion model.

## Text-to-Image Pipeline: End-to-End

```
User Text Prompt: "A golden retriever in a meadow at sunset, oil painting style"
  ↓
[Text Encoder] CLIP ViT-L/14 or T5-XXL
  → Text embeddings (sequence of conditioning vectors)
  ↓
[Noise Initialization] Sample z ~ N(0, I) in latent space (64×64×4)
  ↓
[Denoising Loop] For t = T, T-1, ..., 1:
  U-Net/DiT predicts noise ε using:
    - Noisy latent zₜ
    - Timestep embedding t
    - Text conditioning via cross-attention
  Apply noise scheduler to compute zₜ₋₁
  ↓
[VAE Decoder] Decode final z₀ to pixel space: 512×512×3 image
  ↓
[Output Image]
```

### Classifier-Free Guidance (CFG)

The most important practical technique for improving text-to-image quality. During training, the model is conditioned on the text with probability p and unconditionally (empty text) with probability 1-p. At inference, the conditioned and unconditioned noise predictions are combined:

```
ε_guided = ε_uncond + w · (ε_cond - ε_uncond)
```

Where w is the guidance scale. Higher w amplifies the prompt conditioning signal:
- w=1: standard conditional sampling
- w=7.5: high prompt adherence (SD default)
- w>15: over-saturation, loss of diversity

CFG enables users to trade off between prompt adherence (high w) and sample diversity (low w).

## Notable Diffusion Models

**Stable Diffusion 1.x/2.x/3.x** (Stability AI): The first practical open-source latent diffusion model. Runs on consumer GPUs (6GB+ VRAM). Massive ecosystem of fine-tunes (Civitai), ControlNet extensions, and community tools. SD 3 introduced a diffusion transformer architecture.

**DALL-E 3** (OpenAI): Known for exceptional prompt adherence and text rendering in images. Uses a more sophisticated text encoder (GPT-4 class) for prompt understanding. Integrated into ChatGPT.

**Midjourney**: Produces stylistically distinctive, aesthetically polished images. Proprietary; excels at artistic quality. Version 6+ achieves near-photorealistic quality.

**Flux.1** (Black Forest Labs): From the original Stable Diffusion authors. Uses a hybrid DiT-U-Net architecture. Achieves state-of-the-art photorealism and prompt adherence. Open weights available (flux-schnell, flux-dev).

**Imagen / Imagen 3** (Google): Uses Cascaded Diffusion Models (first generate low-res, then progressively upsample). Strong photorealism; leveraged T5-XXL for text understanding.

**Sora** (OpenAI): Extends diffusion to video. Treats video as spacetime patches processed by a DiT transformer. Generates up to 60 seconds of 1080p video. Uses temporal attention to maintain consistency.

## ControlNet: Spatial Conditioning

ControlNet (Zhang et al., 2023) adds spatial conditioning to pre-trained diffusion models without retraining the base model. A separate copy of the U-Net encoder (with trainable copy + zero-initialized convolution) conditions on control signals:

- **Canny edges**: Generate images with matching edge structure
- **Depth maps**: Control 3D spatial layout
- **Pose estimation**: Control human figure poses
- **Segmentation maps**: Control object placement and boundaries
- **Normal maps, Scribbles, Lineart**: Various spatial control modalities

ControlNet enabled production use cases like product photography (control framing/pose), architectural visualization (control building structure), and character animation (control pose from reference).

## Implementation: Real-World Scenarios

### 1. Automated Product Photography Generation

```python
"""
Generate product photography at scale using Stable Diffusion via API.
Business context: e-commerce catalog automation — generate lifestyle shots
from product images without expensive photo shoots.
Uses image-to-image + inpainting workflow.
"""
import anthropic
import base64
import json
from pathlib import Path


client = anthropic.Anthropic()


def generate_product_photography_prompt(
    product_description: str,
    target_style: str = "lifestyle",
    target_audience: str = "young professionals",
) -> str:
    """
    Generate an optimized diffusion model prompt for product photography.
    Uses LLM to craft prompts that follow diffusion model best practices.
    """
    system = """You are an expert in text-to-image diffusion model prompt engineering.
Generate prompts that produce high-quality, commercial product photography.
Follow these conventions:
- Lead with subject, then environment, then lighting, then style
- Include technical photography terms: focal length, f-stop, lighting setup
- Add quality boosters: 8k, professional photography, commercial
- Avoid negatives in positive prompts (put negatives in negative prompt)
- Keep prompts under 77 tokens for CLIP-based models"""

    prompt = f"""Create a product photography prompt for:
Product: {product_description}
Style: {target_style}
Audience: {target_audience}

Return JSON:
{{
  "positive_prompt": "<optimized diffusion prompt>",
  "negative_prompt": "<things to exclude: blurry, watermark, etc.>",
  "recommended_settings": {{
    "guidance_scale": <float 6-12>,
    "steps": <integer 20-50>,
    "aspect_ratio": "<1:1|4:3|16:9|9:16>"
  }},
  "prompt_reasoning": "<why these prompt choices>"
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        system=system,
        messages=[{"role": "user", "content": prompt}]
    )

    return json.loads(response.content[0].text)


def analyze_generated_image_quality(image_path: str, product_name: str) -> dict:
    """
    Use vision LLM to QA generated product images before publishing.
    Checks: product visibility, background appropriateness, commercial suitability.
    """
    image_data = base64.standard_b64encode(Path(image_path).read_bytes()).decode()

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": image_data}
                },
                {
                    "type": "text",
                    "text": f"""Evaluate this generated product image for commercial use.
Product: {product_name}

Rate and return JSON:
{{
  "product_visible": <true|false>,
  "background_appropriate": <true|false>,
  "lighting_quality": <1-5>,
  "commercial_suitability": <1-5>,
  "issues": ["<issue 1>", "<issue 2>"],
  "publish_approved": <true|false>,
  "improvement_suggestions": ["<suggestion 1>"]
}}"""
                }
            ]
        }]
    )

    return json.loads(response.content[0].text)


def batch_product_image_campaign(
    products: list[dict],
    styles: list[str] = None,
) -> list[dict]:
    """
    Generate complete image campaign specs for a product catalog.
    Returns prompt packages ready for diffusion model API submission.
    """
    styles = styles or ["studio_white", "lifestyle_outdoor", "lifestyle_indoor", "artistic"]
    campaign = []

    for product in products:
        product_shots = []
        for style in styles:
            prompt_package = generate_product_photography_prompt(
                product_description=product["description"],
                target_style=style,
                target_audience=product.get("target_audience", "general"),
            )
            prompt_package["product_id"] = product["id"]
            prompt_package["style"] = style
            product_shots.append(prompt_package)

        campaign.append({
            "product_id": product["id"],
            "product_name": product["name"],
            "shots": product_shots,
        })

    return campaign
```

### 2. Brand Asset Generation Pipeline

```python
"""
Automated brand asset generation: create consistent visual assets
(banners, social media graphics, email headers) maintaining brand identity.
Demonstrates systematic prompt templating for brand consistency.
"""
import anthropic
import json
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class BrandIdentity:
    brand_name: str
    primary_colors: list[str]      # Hex codes or color names
    brand_adjectives: list[str]    # e.g., ["modern", "trustworthy", "innovative"]
    visual_style: str              # e.g., "minimalist corporate" or "vibrant startup"
    avoid: list[str]               # Elements to exclude from visuals


@dataclass
class AssetSpec:
    asset_type: str                # "banner", "social_post", "email_header"
    dimensions: str                # "1920x1080", "1080x1080", "600x200"
    content_brief: str             # What the asset should communicate
    platform: str                  # "web", "linkedin", "instagram", "email"


def generate_brand_asset_prompt(
    brand: BrandIdentity,
    asset: AssetSpec,
) -> dict:
    """
    Generate a brand-consistent image generation prompt for a specific asset.
    Maintains visual identity across different asset types and platforms.
    """
    prompt = f"""Create a diffusion model prompt for a brand asset.

Brand: {brand.brand_name}
Visual Style: {brand.visual_style}
Brand Colors: {', '.join(brand.primary_colors)}
Brand Personality: {', '.join(brand.brand_adjectives)}
Avoid: {', '.join(brand.avoid)}

Asset Type: {asset.asset_type}
Dimensions: {asset.dimensions}
Platform: {asset.platform}
Content Brief: {asset.content_brief}

Return JSON:
{{
  "positive_prompt": "<prompt optimized for this asset type and brand>",
  "negative_prompt": "<exclusions including brand avoid list>",
  "color_guidance": "<specific color instructions>",
  "composition_notes": "<layout and composition for this format>",
  "generation_params": {{
    "guidance_scale": <float>,
    "steps": <integer>,
    "scheduler": "<euler|dpm_solver|ddim>"
  }}
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=768,
        messages=[{"role": "user", "content": prompt}]
    )

    result = json.loads(response.content[0].text)
    result["brand_name"] = brand.brand_name
    result["asset_type"] = asset.asset_type
    result["dimensions"] = asset.dimensions
    return result


def generate_campaign_assets(
    brand: BrandIdentity,
    campaign_brief: str,
    assets_needed: list[AssetSpec],
) -> list[dict]:
    """Generate all assets for a marketing campaign with brand consistency."""
    return [generate_brand_asset_prompt(brand, asset) for asset in assets_needed]
```

### 3. AI Image QA and Compliance Checker

```python
"""
Automated image quality assurance and compliance checking for AI-generated content.
Screens for: brand compliance, platform policy violations, copyright risks,
and technical quality issues before publishing.
"""
import anthropic
import base64
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

client = anthropic.Anthropic()


@dataclass
class ImageComplianceResult:
    approved: bool
    compliance_score: float   # 0-1
    technical_quality: dict
    brand_compliance: dict
    policy_flags: list[str]
    required_actions: list[str]
    auto_approvable: bool


def check_image_compliance(
    image_path: str,
    brand_guidelines: dict,
    platform: str = "web",
    content_policy: str = "standard",
) -> ImageComplianceResult:
    """
    Comprehensive compliance check for AI-generated images before publication.
    Combines technical quality, brand guidelines, and platform policy checking.
    """
    image_data = base64.standard_b64encode(Path(image_path).read_bytes()).decode()

    policy_context = {
        "standard": "General audience, no explicit content, no harmful imagery",
        "strict": "All ages appropriate, additional content restrictions",
        "professional": "Business appropriate, no contentious imagery",
    }.get(content_policy, "standard")

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": image_data}
                },
                {
                    "type": "text",
                    "text": f"""Perform a comprehensive compliance check on this AI-generated image.

Platform: {platform}
Content Policy: {policy_context}
Brand Guidelines: {json.dumps(brand_guidelines)}

Return JSON:
{{
  "technical_quality": {{
    "resolution_adequate": <true|false>,
    "no_visible_artifacts": <true|false>,
    "no_distorted_text": <true|false>,
    "no_anatomical_errors": <true|false>,
    "overall_technical_score": <0.0-1.0>
  }},
  "brand_compliance": {{
    "color_palette_aligned": <true|false>,
    "style_matches_guidelines": <true|false>,
    "no_competitor_references": <true|false>,
    "brand_score": <0.0-1.0>
  }},
  "policy_flags": ["<any policy concerns — hate symbols, misleading, explicit, etc.>"],
  "approved": <true|false>,
  "compliance_score": <0.0-1.0>,
  "required_actions": ["<action if not approved>"],
  "auto_approvable": <true|false: false if human review needed>
}}"""
                }
            ]
        }]
    )

    data = json.loads(response.content[0].text)
    return ImageComplianceResult(
        approved=data["approved"],
        compliance_score=data["compliance_score"],
        technical_quality=data["technical_quality"],
        brand_compliance=data["brand_compliance"],
        policy_flags=data["policy_flags"],
        required_actions=data["required_actions"],
        auto_approvable=data["auto_approvable"],
    )
```

## Notes and Gaps

- **Score matching theory**: The connection between diffusion models, score matching (Hyvärinen, 2005), and stochastic differential equations (Song et al., 2021) provides the theoretical unification but is absent from the source.
- **Consistency models**: A newer distillation approach (Song et al., 2023) that achieves single-step or few-step generation by learning the consistency function of the PF-ODE. Dramatically faster inference with minimal quality loss.
- **Flow matching**: An alternative to score matching that uses optimal transport paths between noise and data distributions (Lipman et al., 2022). Used in Flux and SD3; generally smoother training than DDPM.
- **Video diffusion specifics**: Temporal attention, 3D U-Net architectures, and the specific challenges of maintaining temporal consistency (avoiding flickering, object consistency across frames) are not covered.
- **Fine-tuning diffusion models**: DreamBooth (personalization), LoRA for diffusion, Textual Inversion — all important for adapting models to specific subjects or styles — are omitted.
- **Inpainting and outpainting**: Technically distinct from text-to-image generation and require specific training or inference techniques not covered.
- **Drug discovery applications**: Molecular diffusion models (DiffSBDD, DiffDock, RFDiffusion) represent one of the highest-impact scientific applications of diffusion modeling.

## See Also

- [[03_neural_networks_deep_learning]]
- [[05_transformer_architecture]]
- [[08_gans_and_vaes]]
- [[13_multimodal_ai]]
- [[19_industry_applications]]
