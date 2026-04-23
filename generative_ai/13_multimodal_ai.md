# Multimodal AI

> *Cross-references: [[05_transformer_architecture]], [[06_large_language_models]], [[07_diffusion_models]], [[14_ai_agents_and_tool_use]]*

## Overview

Multimodal AI refers to systems that can process and generate content across multiple data modalities — text, images, audio, video, code, and structured data — within a unified model framework. This mirrors how humans naturally process the world: we see, hear, read, and speak simultaneously, integrating information across channels in real time. The move from unimodal to multimodal AI represents both a qualitative expansion of capability and a convergence of previously separate research communities.

The fundamental challenge of multimodal AI is the alignment problem at the modality level: how to create a shared representation space where images, text, and audio can interact meaningfully. An image of a dog and the word "dog" should be proximate in this shared space. A spoken sentence and its written transcript should be equivalent. This cross-modal alignment is learned through contrastive objectives (CLIP, ImageBind), through joint autoregressive training across modalities (Gemini, GPT-4o), or through adapter-based architectures that connect independently trained modality encoders to a central language model (LLaVA, Claude's vision capabilities).

The practical impact of multimodal AI is enormous. Document understanding (extracting information from PDFs containing text, tables, and figures), visual question answering (analyzing charts, diagrams, screenshots), audio transcription and analysis, and video comprehension — all of these require crossing modality boundaries. Entire workflows that previously required multiple specialized tools can now be handled by a single multimodal model with appropriate prompting.

## Multimodal Architectures

### CLIP: Contrastive Language-Image Pre-training

CLIP (Radford et al., OpenAI 2021) is the foundational cross-modal architecture. It jointly trains an image encoder (ViT or ResNet) and a text encoder (Transformer) using a contrastive objective on 400 million image-text pairs collected from the internet:

```
For a batch of N (image, text) pairs:
- Match pairs should have high cosine similarity
- Mismatched pairs should have low cosine similarity
Loss = InfoNCE contrastive loss
```

The resulting shared embedding space enables zero-shot transfer: given a set of text descriptions and an image, compute similarity scores and classify without task-specific training. CLIP achieves competitive ImageNet classification by comparing the image to embeddings of "A photo of a [class]" for each class.

CLIP's shared embedding space has become foundational infrastructure:
- Text encoder is the conditioning signal for Stable Diffusion, DALL-E 2
- Image encoder is the basis for most vision-language adapters
- CLIP features are used for image retrieval, zero-shot classification, and semantic search over images

### Vision-Language Models (VLMs)

VLMs extend LLMs with image understanding capabilities. Several architectural approaches:

**Adapter-based (LLaVA, Claude Vision, GPT-4V)**: A pre-trained vision encoder (typically CLIP's ViT) is connected to a pre-trained LLM via a learned projection layer. The projection maps visual token embeddings to the LLM's embedding space:

```
Image → ViT Encoder → Visual Tokens → Projection Layer → LLM Token Space
                                                        ↓
Text Tokens →————————————————————————————————→ LLM Processing
```

The base LLM is either frozen (efficient but limited) or fine-tuned with visual tokens in the training data. LLaVA-1.5 achieves competitive performance with efficient training; Claude and GPT-4V use more sophisticated integration.

**Early fusion (Gemini, Flamingo)**: Convert all modalities to token sequences early and process through a unified transformer. Images are tokenized into patch sequences alongside text tokens. Enables native multimodal reasoning where the model can interleave image patches and text tokens in any order.

**Any-to-any (GPT-4o, Project Astra)**: Accept any combination of modalities as input and generate any combination of modalities as output. This requires separate decoders for each modality (a text decoder and an image decoder, for example) connected through a shared representation.

### Vision Transformer (ViT)

The core image encoder used in most modern VLMs. ViT applies the standard Transformer architecture to images by:

1. Divide image into fixed-size patches (e.g., 16×16 pixels)
2. Flatten each patch and project to a d-dimensional embedding
3. Add positional embeddings for patch positions
4. Process as a sequence of tokens through standard Transformer layers
5. Use [CLS] token output as the global image representation

ViT-L/14 (336px patches, large variant) is the image encoder used by LLaVA and many other VLMs. CLIP's ViT is trained via contrastive loss rather than supervised image classification, producing representations more aligned with language semantics.

### Audio-Language Models

Audio models extend similar principles to sound. Two dominant approaches:

**Spectral representation**: Convert audio to mel spectrograms (frequency vs. time representation), then treat as a 2D image and apply a CNN or ViT encoder. Used in Whisper (OpenAI's speech recognition model) and AudioCLIP.

**Waveform tokenization**: Encode raw audio waveforms directly using convolutional encoders or discrete codebooks (EnCodec, SoundStream), producing sequences of audio tokens that can be processed alongside text tokens by a Transformer.

Whisper achieves robust multilingual speech recognition by training on 680,000 hours of weakly supervised audio-transcription pairs. Its encoder-decoder architecture produces word-level transcriptions with timestamps.

## Key Multimodal Capabilities

### Vision Understanding

**Image captioning**: Generate text descriptions of images. Evaluated on COCO Captions, NoCaps. Modern VLMs with detailed descriptions far exceed earlier specialized models.

**Visual Question Answering (VQA)**: Answer natural language questions about images. Requires combining visual perception with language understanding and world knowledge. Benchmarks: VQAv2, GQA, MME, MMMU.

**Document Understanding**: Extract and reason about text, tables, figures, and their relationships in complex documents (PDFs, slides, receipts). Requires OCR capability, table parsing, and spatial understanding. Models: Claude (strong document understanding), GPT-4V, DocOwl.

**Chart and diagram interpretation**: Understand data visualizations — extract values, identify trends, explain methodology. Requires understanding visual encodings (colors, positions, scales) and connecting them to semantic meaning.

**Optical Character Recognition (OCR)**: Extract text from images, including handwritten text, stylized fonts, and text in complex backgrounds. Modern VLMs subsume specialized OCR tools for many applications.

### Audio-Language

**Speech recognition (ASR)**: Convert audio to text. Whisper achieves human-level performance on standard benchmarks. Key challenges: accents, background noise, domain-specific vocabulary, code-switching between languages.

**Audio captioning**: Describe non-speech audio events in text. "Sounds of rain on a window, followed by a car driving by."

**Speech-to-speech (GPT-4o native audio)**: Process and generate speech in real time without intermediate transcription. Enables more natural conversational AI with appropriate prosody, emotion, and timing.

### Video Understanding

**Temporal reasoning**: Understanding events unfolding over time, causality, before/after relationships. Much harder than single-frame understanding.

**Video summarization**: Compress long videos to key moments, generate chapter summaries, extract highlights.

**Action recognition**: Identify what activities are occurring in video. Applications: sports analytics, security monitoring, medical procedure analysis.

Technical challenges: processing thousands of frames efficiently, maintaining temporal consistency in understanding, the enormous token count of video (even at 1 FPS, a 10-minute video has 600 frames each requiring hundreds of visual tokens).

## CLIP and Its Impact on Generative AI

CLIP's shared embedding space has become the connective tissue between modalities in generative AI:

**Text-to-image conditioning**: Stable Diffusion uses CLIP's text encoder to encode prompts, producing conditioning vectors that guide the diffusion process via cross-attention. The quality of text understanding in image generation is directly limited by the text encoder.

**Image search and retrieval**: CLIP embeddings enable searching image collections by text query ("sunset over mountains") without text tags. This is the basis for Pinterest's visual search, stock photo semantic search, and content moderation.

**Zero-shot image classification**: Compare image embedding to embeddings of class description templates. No task-specific training required for new categories.

**CLIP guidance for generation**: Guide diffusion models or GAN generation using CLIP similarity as a loss term, steering generation toward matching a target text prompt.

**Multimodal embedding benchmarks**: CLIP performance on COCO retrieval (image-to-text and text-to-image) and zero-shot ImageNet accuracy are standard VLM benchmarks.

## Multimodal RAG

RAG applied to multimodal scenarios involves retrieving relevant images, charts, or video clips alongside or instead of text:

**Image-text retrieval**: Embed both queries and image/document pairs in a shared space. Retrieve relevant diagrams, product photos, or visual documentation for a query.

**Document chunk retrieval with visual context**: For PDFs with figures, store and retrieve the figure images alongside their surrounding text. Include figures in the generation context.

**Video temporal retrieval**: Find the relevant segment within a long video for a query. Encode video frames and transcripts together; retrieve frames matching the query.

## Implementation: Real-World Scenarios

### 1. Automated Document Intelligence for Finance

```python
"""
Extract structured financial data from complex document types:
earnings reports (text + tables + charts), invoices, receipts, regulatory filings.
Demonstrates vision-language model application to document processing at scale.
"""
import anthropic
import base64
import json
from pathlib import Path
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class FinancialDocumentResult:
    document_type: str
    period: str
    tables_extracted: list[dict]
    key_metrics: dict
    management_statements: list[str]
    document_confidence: float
    pages_analyzed: int


def extract_financial_data(
    document_path: str,
    document_type: str = "earnings_report",
) -> FinancialDocumentResult:
    """
    Extract structured financial data from document images.
    Handles complex layouts including tables, charts, footnotes.
    """
    image_data = base64.standard_b64encode(Path(document_path).read_bytes()).decode()
    suffix = Path(document_path).suffix.lower()
    media_type = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/png"

    system = """You are a senior financial analyst specializing in document intelligence.
Extract all financial data with precision. For tables, preserve row/column relationships.
For numbers, include units and time periods. Flag any uncertain extractions."""

    prompt = f"""Analyze this {document_type} and extract all financial information.

Return JSON:
{{
  "document_type": "<earnings_report|10K|invoice|balance_sheet|income_statement|other>",
  "company": "<company name>",
  "period": "<reporting period e.g. Q3 2024>",
  "key_metrics": {{
    "revenue": {{"value": <number or null>, "unit": "USD_millions", "yoy_change_pct": <number or null>}},
    "gross_profit": {{"value": <number or null>, "unit": "USD_millions", "margin_pct": <number or null>}},
    "operating_income": {{"value": <number or null>, "unit": "USD_millions"}},
    "net_income": {{"value": <number or null>, "unit": "USD_millions"}},
    "eps": {{"basic": <number or null>, "diluted": <number or null>}}
  }},
  "tables": [
    {{
      "table_title": "<title>",
      "headers": ["<col 1>", "<col 2>"],
      "rows": [["<val>", "<val>"], ["<val>", "<val>"]]
    }}
  ],
  "management_statements": ["<key management quote or statement 1>"],
  "guidance": "<forward guidance if provided>",
  "confidence": <0.0-1.0>
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=3000,
        system=system,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
                {"type": "text", "text": prompt}
            ]
        }]
    )

    data = json.loads(response.content[0].text)

    return FinancialDocumentResult(
        document_type=data.get("document_type", document_type),
        period=data.get("period", "unknown"),
        tables_extracted=data.get("tables", []),
        key_metrics=data.get("key_metrics", {}),
        management_statements=data.get("management_statements", []),
        document_confidence=data.get("confidence", 0.0),
        pages_analyzed=1,  # Extend for multi-page documents
    )
```

### 2. Visual Brand Monitoring and Compliance

```python
"""
Monitor marketing materials for brand compliance across digital channels.
Analyzes images to verify color palette, typography, logo usage, and messaging
against brand guidelines. Flags violations before publication.
"""
import anthropic
import base64
import json
from pathlib import Path
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class BrandComplianceResult:
    overall_compliant: bool
    compliance_score: float
    color_compliance: dict
    typography_compliance: dict
    logo_compliance: dict
    messaging_compliance: dict
    violations: list[str]
    recommendations: list[str]


def check_brand_compliance(
    image_path: str,
    brand_guidelines: dict,
    asset_type: str = "social_media_post",
) -> BrandComplianceResult:
    """
    Analyze a marketing image for brand compliance.
    brand_guidelines should include: approved_colors, font_guidelines,
    logo_requirements, messaging_rules, prohibited_elements.
    """
    image_data = base64.standard_b64encode(Path(image_path).read_bytes()).decode()

    prompt = f"""Analyze this {asset_type} for brand compliance.

Brand Guidelines:
{json.dumps(brand_guidelines, indent=2)}

Evaluate each area and return JSON:
{{
  "color_compliance": {{
    "approved_colors_used": <true|false>,
    "unapproved_colors_detected": ["<color description>"],
    "score": <0.0-1.0>
  }},
  "typography_compliance": {{
    "approved_fonts_appear_correct": <true|false>,
    "text_hierarchy_appropriate": <true|false>,
    "score": <0.0-1.0>
  }},
  "logo_compliance": {{
    "logo_present": <true|false>,
    "logo_placement_correct": <true|false>,
    "logo_clear_space_respected": <true|false>,
    "score": <0.0-1.0>
  }},
  "messaging_compliance": {{
    "tone_matches_guidelines": <true|false>,
    "prohibited_claims_absent": <true|false>,
    "score": <0.0-1.0>
  }},
  "violations": ["<specific violation 1>", "<violation 2>"],
  "recommendations": ["<actionable fix 1>", "<fix 2>"],
  "overall_compliance_score": <0.0-1.0>,
  "auto_approve": <true|false: true only if score > 0.9 and no violations>
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_data}},
                {"type": "text", "text": prompt}
            ]
        }]
    )

    data = json.loads(response.content[0].text)

    return BrandComplianceResult(
        overall_compliant=data.get("auto_approve", False),
        compliance_score=data.get("overall_compliance_score", 0.0),
        color_compliance=data.get("color_compliance", {}),
        typography_compliance=data.get("typography_compliance", {}),
        logo_compliance=data.get("logo_compliance", {}),
        messaging_compliance=data.get("messaging_compliance", {}),
        violations=data.get("violations", []),
        recommendations=data.get("recommendations", []),
    )
```

### 3. Multimodal Customer Support with Screen Analysis

```python
"""
Multimodal customer support agent: users can share screenshots of error messages,
product issues, or UI confusion. The agent analyzes both the image and the text description
to provide targeted, accurate support.
"""
import anthropic
import base64
import json
from pathlib import Path
from typing import Optional

client = anthropic.Anthropic()


def analyze_customer_screenshot(
    user_message: str,
    screenshot_path: Optional[str] = None,
    product_name: str = "our software",
    support_knowledge_base: str = "",
) -> dict:
    """
    Analyze customer support request with optional screenshot.
    Combines visual analysis of the screenshot with text understanding
    to generate precise, actionable support responses.
    """
    system = f"""You are a senior technical support specialist for {product_name}.
You have deep knowledge of the product's features, common error messages, and troubleshooting procedures.
When analyzing screenshots: identify exact error messages, UI state, configuration visible.
Provide step-by-step solutions based on what you can observe.
{f"Knowledge Base: {support_knowledge_base}" if support_knowledge_base else ""}"""

    content = []

    # Add screenshot if provided
    if screenshot_path and Path(screenshot_path).exists():
        image_data = base64.standard_b64encode(Path(screenshot_path).read_bytes()).decode()
        suffix = Path(screenshot_path).suffix.lower()
        media_type = "image/png" if suffix == ".png" else "image/jpeg"

        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": image_data}
        })
        image_instruction = "\nI've provided a screenshot showing the issue."
    else:
        image_instruction = ""

    content.append({
        "type": "text",
        "text": f"""{user_message}{image_instruction}

Analyze the issue and provide support. Return JSON:
{{
  "issue_identified": "<specific issue, referencing screenshot elements if provided>",
  "severity": "<critical|high|medium|low>",
  "root_cause": "<likely root cause>",
  "solution_steps": [
    "<step 1: specific action>",
    "<step 2>",
    "<step 3>"
  ],
  "alternative_solutions": ["<alternative if primary fails>"],
  "requires_escalation": <true|false>,
  "escalation_reason": "<reason if escalation needed>",
  "follow_up_message": "<empathetic response to show to customer>"
}}"""
    })

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1500,
        system=system,
        messages=[{"role": "user", "content": content}]
    )

    return json.loads(response.content[0].text)
```

## Notes and Gaps

- **Video generation architectures in depth**: The specific technical innovations in Sora (video patch tokens, spacetime patches, scalable transformer for video), Runway, and Kling models — temporal attention, 3D-VAE for video compression — are not covered in the source.
- **Audio generation**: AudioLDM, Stable Audio, MusicGen, Suno, and Udio represent a rich landscape of audio diffusion models with distinct architectural choices. Absent from source.
- **Multimodal evaluation benchmarks**: MMMU (Massive Multidisciplinary Multimodal Understanding), MME, MMBench, and SEED-Bench are the standard evaluation benchmarks for VLMs and deserve systematic coverage.
- **Multimodal grounding and spatial understanding**: How models localize objects (detection, segmentation) within images — the capability underlying Gemini's spatial reasoning and Claude's ability to describe element positions.
- **Cross-modal generation**: The specific challenges and techniques for image generation from text (covered in diffusion chapter), but also image-to-image, audio-to-audio, and image-to-video generation.
- **Tokenization strategies for images**: Visual tokenization (VQGAN codebooks for discrete image tokens, continuous patch embeddings for ViT) fundamentally affects what types of generation are possible.

## See Also

- [[05_transformer_architecture]]
- [[06_large_language_models]]
- [[07_diffusion_models]]
- [[09_prompt_engineering]]
- [[14_ai_agents_and_tool_use]]
- [[19_industry_applications]]
