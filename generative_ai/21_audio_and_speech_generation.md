# Audio & Speech Generation

> *Cross-references: [[07_diffusion_models]], [[13_multimodal_ai]], [[05_transformer_architecture]]*

## Overview

Audio and speech AI encompasses a broad set of technologies for converting between text and sound, synthesizing speech in arbitrary voices, generating music, and analyzing multi-speaker audio. These systems have undergone the same architectural convergence as the rest of deep learning — moving from domain-specific architectures (HMMs, vocoders, rule-based synthesis) toward unified Transformer and diffusion-based models that handle multiple tasks within a single framework.

The practical impact is substantial. Automatic Speech Recognition (ASR) has reached near-human accuracy on clean audio in major languages. Text-to-speech systems now produce output indistinguishable from human speakers by most listeners. Voice cloning from minutes of audio is commercially available. Music generation models can produce minutes of coherent, stylistically specified music from a text prompt. This chapter covers the architecture, capabilities, and production use of each of these subsystems.

---

## Automatic Speech Recognition (ASR)

### The ASR Problem

ASR converts a raw audio waveform (a sequence of amplitude samples) into a text transcript. The challenge is substantial: human speech is variable in rate, accent, pitch, background noise, speaker overlap, domain vocabulary, and prosody. A 1-second audio clip at 16 kHz sampling rate produces 16,000 samples — a long sequence requiring efficient temporal modeling.

### Whisper Architecture (OpenAI)

Whisper (Radford et al., 2022) is the dominant open-source ASR model, trained on 680,000 hours of web audio in 99 languages. Its architecture is a standard encoder-decoder Transformer:

**Audio encoding**:
1. Raw audio → 80-channel log-mel spectrogram (25ms windows, 10ms stride)
2. 2D convolutions (two layers) to process local spectral patterns → 1D feature sequence
3. Sinusoidal positional encodings for temporal position
4. Transformer encoder: each frame attends to all other frames (bidirectional)

**Text decoding**:
1. Decoder receives the encoder's hidden states via cross-attention
2. Autoregressively generates tokens in the target language
3. Special tokens (`<|transcribe|>`, `<|translate|>`, language tokens) control task and language

Whisper's training approach is notable: it uses weakly supervised training on audio-transcript pairs crawled from the web, rather than carefully labeled data. The enormous scale compensates for label noise. Whisper-large-v3 achieves word error rates competitive with commercial ASR APIs on most benchmarks.

**Model sizes** (parameters, VRAM):
- Whisper tiny: 39M, ~1 GB VRAM
- Whisper base: 74M, ~1 GB
- Whisper small: 244M, ~2 GB
- Whisper medium: 769M, ~5 GB
- Whisper large-v3: 1.5B, ~10 GB

### CTC vs Attention-Decoder ASR

ASR systems use one of two decoding paradigms:

**CTC (Connectionist Temporal Classification)**: A special output layer that handles the alignment between the variable-length audio sequence and the shorter text sequence. CTC allows the model to output a special "blank" token when it is between characters, enabling many-to-one alignment without an explicit attention mechanism. CTC models are encoder-only, making them faster and more suitable for streaming (causal) transcription.

**Attention decoder**: The full encoder-decoder Transformer, as in Whisper. The cross-attention mechanism aligns audio features to output tokens implicitly. More accurate but requires the full audio before decoding; not naturally streaming.

**Hybrid CTC-Attention**: Combine both objectives during training. The CTC loss regularizes the encoder to produce good frame-level representations; the attention decoder uses them for accurate sequence generation. Used in ESPnet and many production systems.

### Speaker Diarization

Diarization answers the question "who spoke when" in multi-speaker audio, assigning each speech segment to a speaker label. Key components:

1. **Voice Activity Detection (VAD)**: Segment audio into speech/non-speech regions
2. **Speaker embedding extraction**: Embed each speech segment as a d-vector or x-vector (short fixed-length speaker representation)
3. **Clustering**: Cluster embeddings by speaker identity (agglomerative clustering or spectral clustering)
4. **Re-segmentation**: Refine segment boundaries using a speaker-aware acoustic model

Production frameworks: pyannote.audio (open-source, Transformer-based, SOTA on most benchmarks), WhisperX (integrates Whisper with pyannote for combined transcription + diarization).

```python
import anthropic
import json
import base64
from pathlib import Path

client = anthropic.Anthropic()


def transcribe_audio_whisper(audio_path: str, language: str = None,
                              task: str = "transcribe") -> dict:
    """
    Transcribe audio using OpenAI Whisper API.
    task: "transcribe" (same language) or "translate" (to English)
    """
    from openai import OpenAI
    oai = OpenAI()

    with open(audio_path, "rb") as audio_file:
        kwargs = {"model": "whisper-1", "file": audio_file, "response_format": "verbose_json"}
        if language:
            kwargs["language"] = language
        if task == "translate":
            kwargs["task"] = "translate"

        transcript = oai.audio.transcriptions.create(**kwargs)

    return {
        "text": transcript.text,
        "language": transcript.language,
        "duration": transcript.duration,
        "segments": [
            {"start": s.start, "end": s.end, "text": s.text}
            for s in (transcript.segments or [])
        ],
    }


def transcribe_with_local_whisper(audio_path: str, model_size: str = "large-v3",
                                   device: str = "cuda") -> dict:
    """
    Local Whisper inference using faster-whisper (CTranslate2 backend).
    ~4x faster than openai-whisper at the same model size.
    pip install faster-whisper
    """
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device=device, compute_type="float16")
    segments, info = model.transcribe(
        audio_path,
        beam_size=5,
        language=None,           # auto-detect
        condition_on_previous_text=True,
        vad_filter=True,         # filter non-speech segments
        vad_parameters={"min_silence_duration_ms": 500},
    )

    transcript_segments = [
        {"start": s.start, "end": s.end, "text": s.text, "avg_logprob": s.avg_logprob}
        for s in segments
    ]

    return {
        "text": " ".join(s["text"] for s in transcript_segments),
        "language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
        "segments": transcript_segments,
    }


def transcribe_and_analyze_with_llm(audio_path: str) -> dict:
    """
    Full pipeline: Whisper transcription → Claude analysis.
    Useful for meeting notes, interview analysis, customer call review.
    """
    # Step 1: Transcribe
    transcript_data = transcribe_with_local_whisper(audio_path)
    transcript_text = transcript_data["text"]

    # Step 2: LLM analysis
    analysis_prompt = f"""Analyze this audio transcript and extract structured information.

<transcript>
{transcript_text}
</transcript>

Return JSON with:
{{
  "summary": "<2-3 sentence summary>",
  "key_topics": ["<topic 1>", "<topic 2>"],
  "action_items": ["<action 1>", "<action 2>"],
  "sentiment": "positive|neutral|negative|mixed",
  "speakers_count_estimate": <integer or null>,
  "language": "<detected language>",
  "notable_quotes": ["<important verbatim quote>"]
}}"""

    analysis = json.loads(client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=512,
        messages=[{"role": "user", "content": analysis_prompt}]
    ).content[0].text)

    return {
        "transcript": transcript_data,
        "analysis": analysis,
    }
```

---

## Text-to-Speech (TTS)

### Tacotron 2 and the Neural TTS Pipeline

The classical neural TTS pipeline consists of two models:

1. **Acoustic model**: Text → Mel-spectrogram. Tacotron 2 (Wang et al., 2018) uses an encoder-decoder RNN with attention to map character/phoneme sequences to 80-channel mel-spectrograms. The attention mechanism controls alignment between input characters and output acoustic frames.

2. **Vocoder**: Mel-spectrogram → raw waveform. WaveNet (DeepMind) pioneered neural vocoders; HiFi-GAN (Kong et al., 2020) is the modern standard — a GAN-based vocoder that generates full-bandwidth audio in real time on a CPU.

### VITS: End-to-End TTS

VITS (Variational Inference Text-to-Speech, Kim et al., 2021) trains the entire acoustic model + vocoder end-to-end using a combination of variational autoencoder, normalizing flow, and adversarial training. Key advantages:
- Single model instead of a two-stage pipeline
- Natural prosody: duration and pitch are modeled jointly
- Stochastic: different samples at inference time produce natural variation
- Faster training convergence and better MOS (Mean Opinion Score) than Tacotron + HiFi-GAN

VITS2 (2023) improves naturalness and voice consistency by replacing the transformer-based encoder with a more efficient architecture and adding improved duration modeling.

### Kokoro: Lightweight Production TTS

Kokoro is a compact (82M parameters) TTS model based on StyleTTS2 principles, achieving near-SOTA naturalness scores with a model small enough to run in real time on CPU. Key properties:
- ONNX export for deployment across platforms
- Multiple voices (24 voices in v0.19)
- ~100ms latency for short utterances on modern CPU
- Apache 2.0 license for commercial use

---

## Voice Cloning

Voice cloning synthesizes speech in an arbitrary target speaker's voice from a reference audio sample, enabling personalized TTS without per-speaker training.

### XTTS (Coqui TTS)

XTTS (v2) is an open-source voice cloning system requiring only 3-6 seconds of reference audio to clone a speaker's voice. Architecture:
- **GPT-based acoustic model**: Autoregressive Transformer predicts discrete speech tokens from text + speaker conditioning
- **Decoder**: Maps speech tokens to mel-spectrogram
- **HiFi-GAN vocoder**: Mel-spectrogram to waveform
- **Speaker conditioning**: Reference audio is encoded by a speaker encoder and injected into the generation process via cross-attention

XTTS supports 17 languages and produces high-quality output. It is available via the `TTS` library from Coqui (now maintained by the community after Coqui's closure).

### ElevenLabs

ElevenLabs offers commercial voice cloning APIs with:
- **Instant voice cloning**: 1-minute sample → cloned voice
- **Professional voice cloning**: Longer samples → higher quality
- **Multilingual synthesis**: Cross-lingual voice transfer (clone in English, synthesize in French)
- **Voice design**: Create synthetic voices without a reference speaker

```python
def clone_voice_xtts(reference_audio_path: str, text: str,
                     output_path: str = "output.wav",
                     language: str = "en") -> str:
    """
    Clone a voice using XTTS v2 (local inference).
    pip install TTS
    Requires ~3-6 seconds of clean reference audio.
    """
    from TTS.api import TTS
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    tts.tts_to_file(
        text=text,
        speaker_wav=reference_audio_path,
        language=language,
        file_path=output_path,
    )
    return output_path


def elevenlabs_clone_voice(voice_name: str, sample_audio_path: str,
                           text: str, output_path: str = "output.mp3") -> str:
    """
    ElevenLabs voice cloning via API.
    Requires ELEVENLABS_API_KEY environment variable.
    """
    import os
    from elevenlabs.client import ElevenLabs
    from elevenlabs import save

    el_client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])

    # Add voice sample
    with open(sample_audio_path, "rb") as f:
        voice = el_client.clone(
            name=voice_name,
            description="Custom cloned voice",
            files=[f],
        )

    # Generate speech
    audio = el_client.generate(
        text=text,
        voice=voice,
        model="eleven_multilingual_v2",
    )
    save(audio, output_path)
    return output_path
```

---

## Music Generation

### MusicGen (Meta)

MusicGen (Copet et al., 2023) is an autoregressive Transformer model for text-conditioned music generation. Key design:

**Tokenization**: Audio is encoded into discrete tokens using EnCodec (a neural audio codec). EnCodec uses residual vector quantization (RVQ) to produce 4-8 codebooks of discrete tokens at 50 tokens/second. This reduces waveform generation to a sequence prediction problem.

**Generation**: A Transformer decoder autoregressively predicts EnCodec tokens conditioned on a text embedding (from a frozen T5 encoder). The multi-codebook structure is handled via delayed parallel prediction (each codebook's tokens offset by one step from the previous).

**Output**: Up to 30 seconds of stereo audio at 32 kHz.

### Stable Audio (Stability AI)

Stable Audio uses a latent diffusion model operating on compressed audio latents:
1. **Autoencoder**: Raw audio → compressed latent (factor of 1024 compression)
2. **Diffusion model**: Iteratively denoise the latent conditioned on text + timing embeddings
3. **Decoder**: Latent → waveform

Timing conditioning enables generating audio of specified duration. Stable Audio 2 produces up to 3 minutes of stereo audio at 44.1 kHz.

### Audio Diffusion Models

Applying diffusion to audio can operate in different domains:
- **Waveform domain**: Direct diffusion on raw samples (WaveGrad, DiffWave). High quality but computationally intensive
- **Mel-spectrogram domain**: Diffusion on spectrograms → vocoder for waveform (Grad-TTS). Faster but requires a separate vocoder
- **Latent domain**: Diffusion in a learned compressed latent space (Stable Audio, AudioLDM). Most efficient; enables long generation

```python
def musicgen_generate(
    prompt: str,
    duration_seconds: float = 10.0,
    model_size: str = "small",   # small, medium, large, melody
    output_path: str = "output.wav",
) -> str:
    """
    Generate music from a text prompt using MusicGen.
    pip install audiocraft
    """
    from audiocraft.models import MusicGen
    from audiocraft.data.audio import audio_write
    import torch

    model = MusicGen.get_pretrained(f"facebook/musicgen-{model_size}")
    model.set_generation_params(duration=duration_seconds)

    with torch.no_grad():
        wav = model.generate([prompt])  # [batch, channels, samples]

    audio_write(
        output_path.replace(".wav", ""),
        wav[0].cpu(),
        model.sample_rate,
        strategy="loudness",
        loudness_compressor=True,
    )
    return output_path


def check_audio_consistency(audio_paths: list[str]) -> dict:
    """
    Check temporal consistency of generated video frames via audio analysis.
    Used in video generation pipelines to verify audio-visual alignment.
    """
    import librosa
    import numpy as np

    results = []
    for path in audio_paths:
        y, sr = librosa.load(path, sr=None)
        results.append({
            "path": path,
            "duration": librosa.get_duration(y=y, sr=sr),
            "rms_energy": float(np.sqrt(np.mean(y**2))),
            "spectral_centroid_mean": float(librosa.feature.spectral_centroid(y=y, sr=sr).mean()),
            "zero_crossing_rate": float(librosa.feature.zero_crossing_rate(y).mean()),
        })

    if len(results) > 1:
        # Check energy consistency across clips
        energies = [r["rms_energy"] for r in results]
        results.append({
            "consistency_score": 1.0 - (np.std(energies) / (np.mean(energies) + 1e-10)),
            "energy_variation_pct": float(np.std(energies) / np.mean(energies) * 100),
        })

    return {"tracks": results}
```

---

## Notes & Gaps

- **Streaming ASR**: Production streaming transcription requires additional engineering — chunked audio inference, buffer management, word-level timestamp alignment, and handling partial words at chunk boundaries.
- **Accented speech and dialectal variation**: Despite Whisper's breadth, accuracy drops significantly for heavily accented speech in low-resource language variants. Domain-specific fine-tuning on representative audio is the standard mitigation.
- **Real-time voice cloning ethics**: The availability of high-quality voice cloning raises critical consent and misuse concerns — synthetic voice audio is increasingly difficult to distinguish from authentic recordings. Technical watermarking (e.g., AudioSeal from Meta) and provenance verification are active research areas.
- **Music copyright**: Music generation models are trained on copyrighted music; the legal status of the generated outputs remains unsettled. Commercial music generation services operate in legal uncertainty similar to visual generative AI.
- **AudioPaLM / SeamlessM4T**: Multimodal speech+text models from Google and Meta enable cross-lingual speech translation without intermediate text. These represent the frontier of unified audio modeling.

## See Also

- [[07_diffusion_models]]
- [[13_multimodal_ai]]
- [[05_transformer_architecture]]
- [[22_code_generation]]
