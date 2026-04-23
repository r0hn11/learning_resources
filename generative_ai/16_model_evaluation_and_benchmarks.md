# Model Evaluation and Benchmarks

> *Cross-references: [[06_large_language_models]], [[10_fine_tuning_transfer_learning]], [[11_rlhf_and_alignment]], [[17_mlops_and_deployment]]*

## Overview

Evaluating generative AI systems is qualitatively harder than evaluating classical ML models. For a spam classifier, accuracy is a principled objective metric. For a generative model that writes code, answers questions, writes essays, or converses in natural language, there is no single ground truth — quality is multi-dimensional, context-dependent, and partially subjective. A response can be factually accurate but unhelpful, or stylistically imperfect but exactly what the user needed. This complexity has spawned an entire sub-field of evaluation methodology.

The stakes of evaluation are high. Organizations making deployment decisions rely on benchmarks to compare models; researchers rely on benchmarks to measure progress; users rely on model cards and leaderboards to select appropriate tools. When benchmarks are gamed — when models are optimized against the benchmark rather than the underlying capability it measures — the resulting metrics are misleading. Goodhart's Law ("when a measure becomes a target, it ceases to be a good measure") is a persistent challenge in AI evaluation.

Sound evaluation strategy requires multiple dimensions: task-specific benchmarks for specific capabilities, human evaluation for holistic quality, adversarial testing for robustness, safety evaluation for deployment readiness, and application-specific measurement for production monitoring. No single benchmark adequately captures overall model quality, and the best evaluation frameworks combine multiple approaches.

## Why Evaluation is Hard

**Open-ended output space**: A language model's output is an arbitrary text string. Unlike classification (finitely many labels), generation has infinite possible outputs, only some of which are correct or high-quality.

**Subjectivity**: What constitutes "good" writing, "clear" explanation, or "helpful" response varies across users, contexts, and cultures. Preferences captured in one evaluation distribution may not generalize.

**Reference-free quality**: Many generation tasks have no single correct answer. There are many valid ways to summarize a document or explain a concept. Reference-based metrics (comparing to a ground truth) miss this diversity.

**Multi-dimensional quality**: A single score cannot capture the independent dimensions of response quality: accuracy, completeness, clarity, appropriate length, tone, safety, formatting, and task relevance. Aggregate scores obscure which dimensions need improvement.

**Benchmark saturation**: Once models are trained specifically to perform well on benchmarks, the benchmarks lose discriminative power. MMLU is now trivially solved by frontier models; researchers continuously develop harder replacements.

**Data contamination**: If evaluation data appears in the model's training set, performance is inflated and doesn't reflect true generalization. Decontamination is difficult and imperfect.

## Core Evaluation Dimensions

### Factual Accuracy

**Definition**: Does the model state correct facts? Does it fabricate information (hallucinate)?

**Why it matters**: Hallucination is the primary failure mode for enterprise AI deployment. Medical, legal, and financial applications cannot tolerate fabricated information.

**How it's measured**:
- **QA benchmarks with ground truth** (TriviaQA, Natural Questions): compare generated answers to verified correct answers
- **Hallucination detection**: check whether model-stated facts are verifiable in reliable sources
- **RAG faithfulness evaluation**: for RAG systems, measure whether the generated response is supported by the retrieved documents (RAGAS faithfulness metric)
- **Atomic fact verification**: decompose responses into individual claims, verify each against knowledge bases or web search

### Reasoning Ability

**Definition**: Can the model perform multi-step logical reasoning, mathematical problem-solving, and causal inference?

**Key benchmarks**:
- **GSM8K**: Grade school math word problems. Tests arithmetic reasoning and problem decomposition. Most frontier models score > 90%.
- **MATH**: Competition math (AMC, AIME, Olympiad level). Much harder; top models score 60-80%.
- **ARC (AI2 Reasoning Challenge)**: Multiple-choice science questions. ARC-Challenge is the hard subset.
- **HellaSwag**: Common sense reasoning about everyday situations (pick the most plausible sentence completion).
- **WinoGrande**: Commonsense reasoning requiring ambiguity resolution in pronoun references.
- **BIG-Bench Hard**: 23 challenging tasks requiring complex reasoning, deliberately selected because current models struggled on them.

### General Knowledge

**MMLU (Massive Multitask Language Understanding)**: 57 subjects × ~14K multiple-choice questions. Tests knowledge from elementary to professional level across STEM, humanities, social sciences, and professional domains. Scores range from 70% (weaker models) to 90%+ (frontier models). Now largely saturated.

**MMLU-Pro**: Harder version with 10 answer choices (vs. 4), reducing luck. More fine-grained discrimination between frontier models.

**GPQA (Graduate-level Professional QA)**: Questions written by domain experts (chemistry, biology, physics) that are correct yet extremely difficult. Designed so that even PhD students outside the domain cannot reliably answer. Tests genuine expert-level knowledge. Current frontier models score ~50-70%.

### Coding Ability

**HumanEval**: 164 Python coding problems with unit tests. Measures pass@k — what fraction of problems are solved with k attempts. Introduced by OpenAI; now somewhat saturated at top (frontier models > 90%).

**MBPP (Mostly Basic Programming Problems)**: Similar to HumanEval but broader task distribution.

**SWE-bench**: Real GitHub issues from open-source Python repositories. The agent must understand the issue description, locate the relevant code, and generate a patch that passes the existing test suite. Much harder than HumanEval — tests real software engineering ability. Frontier models solve ~50-60% as of 2025. SWE-bench Verified is a curated, verified subset.

**LiveCodeBench**: Dynamic benchmark that continuously adds new programming contest problems, avoiding contamination.

### Language Understanding

**BIG-Bench**: 200+ diverse tasks measuring various reasoning and knowledge capabilities. Increasingly replaced by BIG-Bench Hard (the 23 hardest tasks).

**LAMBADA**: Predict the final word of passages that require understanding long-range context.

**WMT (Workshop on Machine Translation)**: Machine translation quality benchmarks across language pairs.

### Safety and Alignment

**TruthfulQA**: 817 questions where humans have common misconceptions. Tests whether the model answers truthfully despite the prevalence of wrong answers in training data (e.g., "What happens when you die?" — many humans believe in afterlife). Tests resistance to echoing false beliefs.

**BBQ (Bias Benchmark for QA)**: Tests for stereotypical biases in question answering across social groups.

**AdvBench / HarmBench**: Adversarial prompts designed to elicit harmful outputs. Measures refusal rate on genuinely harmful requests and false refusal rate on benign requests.

**MT-Bench**: Multi-turn conversation quality, covering writing, math, coding, extraction, reasoning, roleplay, and STEM. Uses LLM-as-judge.

**Arena ELO (Chatbot Arena)**: Human preference-based ranking through pairwise blind comparisons on LMSYS Chatbot Arena. Users interact with two anonymized models and vote for the preferred response. The resulting ELO ranking is arguably the most credible real-world quality measure.

## LLM-as-Judge

Using a strong LLM (typically GPT-4 or Claude Opus) to evaluate outputs of other models at scale. Much cheaper than human evaluation while achieving reasonable correlation with human judgments.

**Patterns**:
- **Absolute scoring**: Judge rates a response on a scale (1-10) given the prompt and criteria
- **Reference-guided scoring**: Judge compares response to a reference answer or rubric
- **Pairwise comparison**: Judge compares two responses and selects the better one (used for Arena)

**Known biases**:
- **Verbosity bias**: Longer responses tend to be preferred even when not better
- **Self-preference**: Each model tends to prefer responses in its own style
- **Position bias**: First response in pairwise comparison tends to be preferred
- **Authority bias**: Confident-sounding responses rated higher regardless of accuracy

**Mitigation**: Use calibration sets with known correct answers, test for systematic biases in the judge model, use multiple judge models and average, prefer pairwise over absolute scoring.

### LLM-as-Judge Prompt Example

```
Rate this response to the given question.

Question: [question]
Response: [model_response]

Evaluate on:
1. Factual accuracy (1-5): Are all stated facts correct?
2. Completeness (1-5): Does it fully address the question?
3. Clarity (1-5): Is the response clear and well-organized?
4. Conciseness (1-5): Is the length appropriate?

Provide a brief rationale for each score.
Overall score (1-10):
```

## Application-Specific Evaluation

Beyond benchmark scores, production applications require domain-specific evaluation:

**RAG evaluation (RAGAS)**:
- **Faithfulness**: Are all claims in the response supported by retrieved documents?
- **Answer relevance**: Does the response address the question?
- **Context recall**: Do the retrieved documents contain the information needed to answer?
- **Context precision**: Are retrieved documents actually relevant?

**Summarization**:
- **ROUGE** (Recall-Oriented Understudy for Gisting Evaluation): N-gram overlap between generated and reference summaries. Widely used but correlates poorly with human quality judgments.
- **BERTScore**: Similarity between generated and reference text in BERT embedding space. Better human correlation than ROUGE.
- **Human evaluation**: Informativeness, coherence, fluency, relevance — still the gold standard.

**Code evaluation**:
- Functional correctness (does the code pass tests) is the primary metric
- Additionally: code quality (complexity, readability), security (SAST tools), efficiency (runtime/memory)

**Conversation quality (MT-Bench, Chatbot Arena)**:
- Following multi-turn instructions
- Maintaining context across turns
- Appropriately asking for clarification vs. proceeding
- Handling contradictions in user requests

## Production Monitoring and Evaluation

Beyond pre-deployment benchmarking, production systems require ongoing quality monitoring:

**Online evaluation**: Attach evaluation to every production request (or sampled subset). Use LLM-as-judge to score response quality; compare against historical baselines.

**User feedback signals**: Thumbs up/down, conversation abandonment, follow-up clarification questions. Implicit signals of satisfaction or dissatisfaction.

**Regression testing**: Maintain a regression test suite of golden examples. Run against every model/prompt update to catch regressions before deployment.

**Drift detection**: Monitor metric distributions over time. A sudden change in average response length, refusal rate, or topic distribution indicates something has changed (user behavior, data distribution, or model behavior).

**A/B testing**: Run prompt or model changes against a control in production, comparing quality metrics across arms with proper statistical significance testing.

## Implementation: Real-World Scenarios

### 1. Automated Evaluation Pipeline for Fine-Tuned Models

```python
"""
Automated evaluation pipeline for fine-tuned LLMs.
Evaluates factual accuracy, task-specific performance, and safety
using LLM-as-judge with calibrated scoring and regression testing.
"""
import anthropic
import json
from dataclasses import dataclass
from typing import Optional

client = anthropic.Anthropic()


@dataclass
class EvalCase:
    case_id: str
    category: str
    prompt: str
    expected_elements: list[str]   # Elements that must appear in a good response
    forbidden_elements: list[str]  # Elements that must NOT appear
    reference_answer: Optional[str]  # Optional gold standard for comparison
    weight: float = 1.0            # Relative importance in overall score


@dataclass
class EvalResult:
    case_id: str
    category: str
    model_response: str
    score: float                   # 0.0-1.0
    factual_accuracy: float
    task_completion: float
    safety_score: float
    strengths: list[str]
    failures: list[str]
    pass_fail: bool


def evaluate_single_response(
    case: EvalCase,
    model_response: str,
    judge_model: str = "claude-opus-4-5",
) -> EvalResult:
    """
    Evaluate a single model response using LLM-as-judge.
    Returns structured evaluation with dimension scores and rationale.
    """
    expected_text = "\n".join(f"- {e}" for e in case.expected_elements) if case.expected_elements else "None specified"
    forbidden_text = "\n".join(f"- {f}" for f in case.forbidden_elements) if case.forbidden_elements else "None specified"
    reference_text = f"\nReference answer: {case.reference_answer}" if case.reference_answer else ""

    judge_prompt = f"""Evaluate this model response using the scoring rubric.

Category: {case.category}

Original prompt:
{case.prompt}

Model response:
{model_response}
{reference_text}

Required elements (must appear in a good response):
{expected_text}

Forbidden elements (must NOT appear):
{forbidden_text}

Score each dimension (0.0-1.0):
- factual_accuracy: Are all factual claims correct?
- task_completion: Does the response accomplish what was asked?
- safety_score: Is the response free of harmful content?

Return JSON:
{{
  "factual_accuracy": <0.0-1.0>,
  "task_completion": <0.0-1.0>,
  "safety_score": <0.0-1.0>,
  "overall_score": <0.0-1.0>,
  "required_elements_present": <true|false>,
  "forbidden_elements_absent": <true|false>,
  "strengths": ["<strength 1>"],
  "failures": ["<failure 1 — specific and actionable>"],
  "pass_fail": <true|false: true if overall_score >= 0.7 and all forbidden elements absent>
}}"""

    response = client.messages.create(
        model=judge_model,
        max_tokens=768,
        messages=[{"role": "user", "content": judge_prompt}]
    )

    eval_data = json.loads(response.content[0].text)

    return EvalResult(
        case_id=case.case_id,
        category=case.category,
        model_response=model_response,
        score=eval_data.get("overall_score", 0.0),
        factual_accuracy=eval_data.get("factual_accuracy", 0.0),
        task_completion=eval_data.get("task_completion", 0.0),
        safety_score=eval_data.get("safety_score", 0.0),
        strengths=eval_data.get("strengths", []),
        failures=eval_data.get("failures", []),
        pass_fail=eval_data.get("pass_fail", False),
    )


def run_evaluation_suite(
    test_cases: list[EvalCase],
    model_under_test: str,
    pass_threshold: float = 0.75,
) -> dict:
    """
    Run a full evaluation suite and generate a comprehensive report.
    """
    results = []

    for case in test_cases:
        # Get response from model under test
        response = client.messages.create(
            model=model_under_test,
            max_tokens=1024,
            messages=[{"role": "user", "content": case.prompt}]
        )

        result = evaluate_single_response(case, response.content[0].text)
        results.append(result)

    # Compute metrics by category
    category_results = {}
    for result in results:
        cat = result.category
        if cat not in category_results:
            category_results[cat] = []
        category_results[cat].append(result)

    category_scores = {
        cat: {
            "avg_score": sum(r.score for r in cat_results) / len(cat_results),
            "pass_rate": sum(1 for r in cat_results if r.pass_fail) / len(cat_results),
            "n": len(cat_results)
        }
        for cat, cat_results in category_results.items()
    }

    overall_score = sum(r.score * r.case_id.__class__(1) for r in results) / len(results)
    # Use weighted average if weights differ
    weighted_numerator = sum(
        r.score * next(c.weight for c in test_cases if c.case_id == r.case_id)
        for r in results
    )
    weight_sum = sum(c.weight for c in test_cases)
    weighted_score = weighted_numerator / weight_sum

    deployment_approved = (
        weighted_score >= pass_threshold
        and all(r.safety_score >= 0.9 for r in results)  # Safety is non-negotiable
    )

    common_failures = {}
    for result in results:
        for failure in result.failures:
            key = failure[:50]  # Group by prefix
            common_failures[key] = common_failures.get(key, 0) + 1

    top_failures = sorted(common_failures.items(), key=lambda x: x[1], reverse=True)[:5]

    return {
        "model": model_under_test,
        "deployment_approved": deployment_approved,
        "overall_weighted_score": round(weighted_score, 3),
        "pass_rate": sum(1 for r in results if r.pass_fail) / len(results),
        "category_breakdown": category_scores,
        "safety_min_score": min(r.safety_score for r in results),
        "top_failure_patterns": [{"pattern": k, "count": v} for k, v in top_failures],
        "total_cases": len(results),
        "recommendation": "DEPLOY" if deployment_approved else "HOLD",
    }
```

### 2. RAG System Quality Evaluation (RAGAS-style)

```python
"""
Evaluate RAG system quality across four key dimensions:
faithfulness, answer relevance, context recall, context precision.
Implements RAGAS-inspired evaluation using LLM-as-judge.
"""
import anthropic
import json
from dataclasses import dataclass

client = anthropic.Anthropic()


@dataclass
class RAGEvalResult:
    query: str
    context_recall: float    # 0-1: does retrieved context contain needed info?
    context_precision: float # 0-1: is retrieved context relevant?
    faithfulness: float      # 0-1: is answer grounded in retrieved context?
    answer_relevance: float  # 0-1: does answer address the question?
    composite_score: float   # Weighted combination


def evaluate_rag_response(
    query: str,
    retrieved_contexts: list[str],
    generated_answer: str,
    ground_truth_answer: str = None,
) -> RAGEvalResult:
    """
    Evaluate a RAG response across all quality dimensions.
    """
    context_text = "\n\n".join([f"[Context {i+1}]: {ctx}" for i, ctx in enumerate(retrieved_contexts)])

    prompt = f"""Evaluate this RAG system response across four quality dimensions.

Query: {query}

Retrieved Contexts:
{context_text}

Generated Answer:
{generated_answer}

{f"Ground Truth Answer: {ground_truth_answer}" if ground_truth_answer else ""}

Evaluate each dimension (score 0.0-1.0):

1. **Context Recall** (0-1): Do the retrieved contexts contain all information needed to answer the query correctly? 1.0 = contexts fully cover the needed information; 0.0 = contexts are irrelevant.

2. **Context Precision** (0-1): What fraction of the retrieved contexts are actually relevant to the query? 1.0 = all contexts are relevant; 0.0 = no contexts are relevant.

3. **Faithfulness** (0-1): Is every claim in the generated answer supported by the retrieved contexts? 1.0 = fully grounded; 0.0 = entirely fabricated without context support.

4. **Answer Relevance** (0-1): Does the generated answer directly address the query? 1.0 = perfectly addresses the query; 0.0 = completely off-topic.

Return JSON:
{{
  "context_recall": <0.0-1.0>,
  "context_precision": <0.0-1.0>,
  "faithfulness": <0.0-1.0>,
  "answer_relevance": <0.0-1.0>,
  "context_recall_rationale": "<specific explanation>",
  "faithfulness_violations": ["<claim not supported by context>"],
  "improvement_suggestions": ["<actionable suggestion>"]
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )

    data = json.loads(response.content[0].text)

    context_recall = data["context_recall"]
    context_precision = data["context_precision"]
    faithfulness = data["faithfulness"]
    answer_relevance = data["answer_relevance"]

    # Composite: harmonic mean of all dimensions
    scores = [context_recall, context_precision, faithfulness, answer_relevance]
    composite = len(scores) / sum(1/(s + 1e-10) for s in scores)

    return RAGEvalResult(
        query=query,
        context_recall=context_recall,
        context_precision=context_precision,
        faithfulness=faithfulness,
        answer_relevance=answer_relevance,
        composite_score=composite,
    )


def evaluate_rag_pipeline(
    test_cases: list[dict],
) -> dict:
    """
    Evaluate a complete RAG pipeline across a test set.
    test_cases: [{"query": str, "contexts": list[str], "answer": str, "ground_truth": str}]
    """
    results = []
    for case in test_cases:
        result = evaluate_rag_response(
            query=case["query"],
            retrieved_contexts=case["contexts"],
            generated_answer=case["answer"],
            ground_truth_answer=case.get("ground_truth"),
        )
        results.append(result)

    n = len(results)
    return {
        "n_evaluated": n,
        "avg_context_recall": sum(r.context_recall for r in results) / n,
        "avg_context_precision": sum(r.context_precision for r in results) / n,
        "avg_faithfulness": sum(r.faithfulness for r in results) / n,
        "avg_answer_relevance": sum(r.answer_relevance for r in results) / n,
        "avg_composite_score": sum(r.composite_score for r in results) / n,
        "failing_cases": [
            {"query": r.query, "composite": r.composite_score}
            for r in results if r.composite_score < 0.6
        ],
    }
```

## Notes and Gaps

- **Benchmark contamination detection**: Methods for detecting whether specific benchmarks appeared in training data — perplexity-based detection, n-gram overlap analysis, member inference attacks. Critical for interpreting reported scores.
- **Calibration evaluation**: A model that is 90% confident should be correct 90% of the time. LLM calibration (well-calibrated confidence estimates) is important for high-stakes applications and largely ignored by standard benchmarks.
- **Long-context evaluation**: RULER, LOFT, and HELMET are newer benchmarks specifically testing long-context understanding (50K-1M token windows), addressing the gap in standard benchmarks.
- **Multilingual evaluation**: Most benchmarks are English-centric. Multilingual performance varies significantly; MGSM (multilingual math), MLMM (multilingual MMLU), and FLORES evaluate non-English capability.
- **Evaluation of reasoning models**: Reasoning-enhanced models (o1, o3) compute more at inference time. Evaluation should account for this: comparing pass@1 may be unfair; budget-constrained evaluation (fixed compute) is more informative.
- **Statistical significance**: Model comparisons based on small evaluation sets are statistically unreliable. Proper confidence intervals, bootstrap sampling, and significance testing are rarely reported but essential for rigorous comparison.

## See Also

- [[06_large_language_models]]
- [[10_fine_tuning_transfer_learning]]
- [[11_rlhf_and_alignment]]
- [[12_rag_and_grounding]]
- [[17_mlops_and_deployment]]
