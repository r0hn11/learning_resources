# Code Generation

> *Cross-references: [[14_ai_agents_and_tool_use]], [[09_prompt_engineering]], [[06_large_language_models]], [[17_mlops_and_deployment]]*

## Overview

Code generation has become one of the highest-value applications of large language models, transforming software development from writing every line of code to specifying intent and reviewing AI-generated implementations. Code LLMs can produce entire functions, translate between programming languages, generate unit tests, explain existing code, find bugs, and — in agentic configurations — autonomously resolve GitHub issues across complex multi-file codebases.

The success of code generation stems from several properties that make code an ideal domain for LLMs: code has formal, unambiguous syntax; it can be mechanically evaluated (does it execute? do tests pass?); there are billions of lines of high-quality public code (GitHub) available for training; and the feedback loop between generation and verification is tight. These properties allow code LLMs to be trained with execution-based feedback, producing models that are not just syntactically plausible but functionally correct.

---

## Code LLMs: Architecture and Training

### Major Code LLMs (2024-2025)

| Model | Creator | Parameters | Training Context | Strengths |
|-------|---------|------------|-----------------|-----------|
| Codex (GPT-3 based) | OpenAI | 12B | 8K tokens | Historical baseline; deprecated |
| Code Llama | Meta | 7B, 13B, 34B, 70B | 100K tokens | Open-weight, strong multilingual code |
| DeepSeek Coder V2 | DeepSeek | 16B, 236B (MoE) | 128K tokens | SOTA on HumanEval, competitive with GPT-4 |
| Qwen2.5-Coder | Alibaba | 1.5B–72B | 128K tokens | Strong multilingual, instruction-following |
| StarCoder2 | BigCode | 3B, 7B, 15B | 16K tokens | Fully open (data + weights), multi-language |
| claude-3.5-sonnet | Anthropic | Unknown | 200K tokens | Best on SWE-bench, agentic coding |
| GPT-4o | OpenAI | Unknown | 128K tokens | Strong reasoning + code combination |

General-purpose frontier models (Claude, GPT-4o, Gemini) often outperform dedicated code models on complex tasks that require understanding the broader problem context, but smaller specialized models (DeepSeek Coder, Qwen-Coder) are more efficient for routine coding tasks.

### Fill-in-the-Middle (FIM) Training

Standard causal language modeling trains models to predict tokens left-to-right. This is suboptimal for code completion in a cursor context — a developer has code before and after the cursor position, and the model should complete the gap.

**Fill-in-the-Middle training** (Bavarian et al., 2022; used in Code Llama, StarCoder, Qwen-Coder) trains on examples formatted as:
```
<fim_prefix> [code before cursor] <fim_suffix> [code after cursor] <fim_middle> [code to fill in]
```

During training, 50% of code examples are presented in FIM format (randomly choosing the middle span). At inference, FIM allows the model to complete code given both prefix and suffix context — essential for in-file code completion (IDE autocomplete) and infilling docstrings.

### Code-Specific Tokenization

Code tokenization has distinct requirements compared to natural language:
- **Indentation matters**: Python's significant whitespace must be tokenized consistently; tab vs space representation is critical
- **Identifiers**: Variable names, function names, and class names appear in training data but new names appear at inference; good tokenizers handle novel identifiers through subword tokenization
- **Number representation**: `1234567` should ideally be tokenized as a unit or in short subwords to preserve exact numeric values
- **Punctuation density**: Code has far higher density of punctuation characters (`{`, `}`, `(`, `)`, `[`, `]`, `;`, `:`) than natural language; vocabularies are tuned accordingly

Most code LLMs use Byte Pair Encoding (BPE) with a large vocabulary (32K-100K tokens) that includes common code patterns as single tokens (`def `, `return `, `import `, `class `, `if __name__ == "__main__":` in Python; `const `, `function `, `return;` in JavaScript).

---

## Evaluation: HumanEval, MBPP, SWE-bench

### HumanEval

HumanEval (Chen et al., 2021 — OpenAI) consists of 164 hand-crafted Python programming problems with unit tests. Each problem presents a function signature with docstring; the model must generate a correct implementation.

**Pass@k metric**: Generate k samples per problem; a problem is "solved" if any of the k samples passes all unit tests. `pass@1` is the standard single-attempt accuracy.

**Current SOTA**: DeepSeek Coder V2, Qwen2.5-Coder-72B, and GPT-4 class models achieve 85-95% `pass@1` on the original HumanEval. The benchmark is now considered saturated; harder variants (HumanEval+, BigCodeBench) are the active frontier.

### MBPP

MBPP (Mostly Basic Python Problems — Austin et al., 2021) contains ~500 crowd-sourced programming problems with unit tests and a natural language problem statement. Problems are somewhat easier than HumanEval. Same pass@k evaluation.

### SWE-bench

SWE-bench (Jimenez et al., 2024) is the most realistic coding benchmark: 2,294 real GitHub issues from 12 popular open-source Python repositories, each paired with a test suite that verifies the fix. The task is to produce a code patch that resolves the issue and passes the tests.

SWE-bench is significantly harder than HumanEval:
- Requires understanding multi-file, real-world codebases (thousands of lines)
- Requires locating the relevant code (fault localization)
- Requires understanding issue descriptions in natural language
- Must produce a diff that passes existing tests without breaking others

**SWE-bench Verified** (a curated subset of 500 high-quality issues) is the standard benchmark:
- Best models (Claude 3.5 Sonnet with scaffolding): ~50-60% resolved
- Solo closed-source models without scaffolding: ~20-35%
- Best open-source agents: ~30-40%

---

## IDE Integration Patterns

### Copilot-Style Completion

GitHub Copilot pioneered the inline code suggestion pattern:
1. User types code in their editor
2. After a configurable delay, the IDE sends the file content with cursor position to the model
3. The model generates a completion using FIM (for mid-file completion) or suffix generation (for end-of-file)
4. Completion is shown as a greyed-out ghost text; Tab accepts, Escape rejects

Production considerations:
- **Latency**: Ghost text must appear in <200ms to feel natural; requires small fast models (Codex-cushman, CodeQwen-1.5B) or aggressive caching
- **Prefix cache**: Large system prompts (language-specific instructions, style guidelines) should use prompt caching
- **Context selection**: Long files are truncated; the context window includes the current file + optionally open files + workspace symbol index

```python
import anthropic
import json
from pathlib import Path

client = anthropic.Anthropic()


def copilot_completion(
    file_content: str,
    cursor_line: int,
    cursor_col: int,
    file_language: str = "python",
    max_tokens: int = 256,
) -> str:
    """
    GitHub Copilot-style inline completion using Claude.
    Splits file at cursor position to create FIM-style context.
    """
    lines = file_content.split("\n")
    prefix_lines = lines[:cursor_line]
    prefix = "\n".join(prefix_lines) + "\n" + lines[cursor_line][:cursor_col]
    suffix = lines[cursor_line][cursor_col:] + "\n" + "\n".join(lines[cursor_line + 1:])

    # FIM-style prompt
    prompt = f"""Complete the {file_language} code at the cursor position.
Output only the code to insert at the cursor. No explanation.

<prefix>
{prefix[-3000:]}
</prefix>

<suffix>
{suffix[:1000]}
</suffix>

Completion:"""

    response = client.messages.create(
        model="claude-haiku-4-5",     # Use fast model for inline completion
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        stop_sequences=["\n\n\n"],    # Stop at large gaps
    )
    return response.content[0].text.strip()


def automated_test_generation(
    source_code: str,
    function_name: str,
    language: str = "python",
    test_framework: str = "pytest",
) -> str:
    """
    Generate unit tests for a given function.
    Covers: happy path, edge cases, error cases, boundary conditions.
    """
    system = f"""You are an expert {language} developer specializing in test-driven development.
Generate comprehensive, runnable {test_framework} tests.
Cover: normal cases, edge cases, boundary values, error/exception cases.
Do not repeat the implementation code — only generate tests."""

    prompt = f"""Generate {test_framework} tests for this {language} function:

```{language}
{source_code}
```

Target function: {function_name}

Generate a complete test file with at minimum:
- 3-5 normal/happy path test cases
- 2-3 edge cases (empty inputs, boundary values)
- 1-2 error/exception test cases
- Appropriate fixtures or setup if needed"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text


def code_review_agent(code: str, language: str = "python",
                      context: str = "") -> dict:
    """
    Automated code review agent that identifies issues and proposes fixes.
    Returns structured review with severity levels.
    """
    tools = [{
        "name": "submit_code_review",
        "description": "Submit the complete code review findings",
        "input_schema": {
            "type": "object",
            "properties": {
                "overall_score": {"type": "integer", "minimum": 1, "maximum": 10},
                "issues": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "severity": {"type": "string", "enum": ["critical", "high", "medium", "low", "info"]},
                            "category": {"type": "string"},
                            "line_reference": {"type": "string"},
                            "description": {"type": "string"},
                            "suggested_fix": {"type": "string"},
                        },
                        "required": ["severity", "category", "description"]
                    }
                },
                "security_vulnerabilities": {"type": "array", "items": {"type": "string"}},
                "positive_aspects": {"type": "array", "items": {"type": "string"}},
                "summary": {"type": "string"},
            },
            "required": ["overall_score", "issues", "summary"]
        }
    }]

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=3000,
        tools=tools,
        tool_choice={"type": "any"},
        system=f"You are a senior {language} engineer performing a thorough code review.",
        messages=[{"role": "user", "content":
            f"Review this {language} code:\n\n```{language}\n{code}\n```\n\nContext: {context}"}]
    )

    for block in response.content:
        if block.type == "tool_use" and block.name == "submit_code_review":
            return block.input
    return {"summary": "Review failed", "issues": [], "overall_score": 0}
```

---

## Agentic Coding: SWE-Agent, Devin-Style Systems

Agentic coding systems extend beyond single-turn code generation to autonomous, multi-step software engineering tasks. They combine an LLM with tools for reading/writing files, executing code, running tests, and searching documentation.

### SWE-agent Architecture

SWE-agent (Yang et al., 2024 — Princeton/Chicago) introduces the **Agent-Computer Interface (ACI)** — a set of tools designed specifically for LLMs operating on code repositories:

- **File viewer with scrolling**: Browse files in pages; the model navigates rather than reading the entire file
- **Code search**: Search for symbols, definitions, and usages across the repository
- **Editor**: Open files and make targeted edits at specified line ranges
- **Bash executor**: Run commands (tests, linters, build systems)
- **Git operations**: Commit changes, view diffs

The ACI design principle: tools should be readable and interpretable in the LLM's context window. Huge file dumps are replaced by paginated navigation; large stdout is truncated with explicit indicators.

### Devin-Style Systems

Devin (Cognition AI) and similar systems add:
- **Long-horizon planning**: The agent maintains a plan across many steps
- **Browser tool**: Navigate documentation websites, Stack Overflow, GitHub issues
- **Terminal persistence**: Maintain state in a running shell session rather than stateless command execution
- **Memory**: External storage for facts learned during the task

**Current capabilities and limitations**: SOTA agents solve ~50-60% of SWE-bench Verified (curated subset). Full autonomous software development remains a research goal — current systems require human oversight for complex, ambiguous, or security-critical tasks.

---

## Security Risks in Code Generation

### CWE Generation

Code LLMs generate code containing Common Weakness Enumeration (CWE) vulnerabilities when trained on vulnerable code in their training data. Research (Pearce et al., 2022) found GitHub Copilot generated insecure code in ~40% of security-relevant scenarios when tested on security-sensitive programming tasks.

**High-risk CWEs from code generation**:
- **CWE-89**: SQL Injection — models construct SQL queries via string concatenation
- **CWE-79**: Cross-site Scripting — models produce HTML that includes unsanitized user input
- **CWE-22**: Path Traversal — models use user-provided paths without sanitization
- **CWE-502**: Deserialization of Untrusted Data
- **CWE-327**: Use of broken cryptographic algorithms (MD5, SHA1 for security purposes)
- **CWE-798**: Hard-coded credentials — models sometimes insert example API keys that persist

**Mitigations**:
- Static analysis integration (run Semgrep, Bandit, ESLint security rules on generated code before acceptance)
- Security-focused code review prompting ("Review this code specifically for security vulnerabilities")
- SAST/DAST testing as part of CI/CD before merging generated code

### Supply Chain Risks

LLM-generated code may include non-existent package names (hallucinated dependencies). A malicious actor can register a package with the hallucinated name on PyPI/npm and have it automatically installed when developers run `pip install`/`npm install` based on generated requirements. This is called **dependency confusion** or **package hallucination attack**.

**Mitigation**: Always verify generated dependency names exist and review them independently before installation.

```python
def security_focused_code_review(code: str, language: str = "python") -> dict:
    """
    Security-specific code review targeting OWASP Top 10 and common CWEs.
    """
    security_prompt = f"""Perform a security-focused review of this {language} code.
Look specifically for:
- Injection vulnerabilities (SQL, command, LDAP injection)
- Broken authentication or session management
- Sensitive data exposure (PII, credentials, API keys)
- XML/JSON injection, path traversal
- Insecure deserialization
- Use of vulnerable cryptographic functions
- Hard-coded secrets or credentials
- Insecure direct object references

```{language}
{code}
```

Return JSON:
{{
  "has_critical_vulnerabilities": <true|false>,
  "vulnerabilities": [
    {{
      "cwe_id": "<CWE-XXX>",
      "title": "<vulnerability name>",
      "description": "<specific description in this code>",
      "line_reference": "<line number or code snippet>",
      "severity": "critical|high|medium|low",
      "remediation": "<specific fix>"
    }}
  ],
  "safe_for_production": <true|false>,
  "overall_security_score": <1-10>
}}"""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": security_prompt}]
    )

    try:
        return json.loads(response.content[0].text)
    except json.JSONDecodeError:
        return {"error": "Failed to parse security review", "raw": response.content[0].text}
```

---

## Notes & Gaps

- **Execution-based fine-tuning**: Models like AlphaCode and CodeRL use execution feedback (whether generated code passes test cases) as training signal, going beyond static next-token prediction. This significantly improves correctness on algorithmic problems.
- **Repository-level context**: Real-world coding requires understanding across dozens of files. Retrieval-augmented code generation (fetching relevant files, symbols, and documentation) is essential for large-codebase tasks but not standardized.
- **Type systems and formal verification**: LLMs generate code that is syntactically and semantically plausible but may violate type constraints or invariants that formal methods could catch. Integration with type checkers and property-based testing frameworks is an active research area.
- **License compliance**: Code generated by LLMs trained on GPL or LGPL code may carry licensing obligations. Several open-source code LLMs (StarCoder, CodeGemma) are specifically trained on permissively licensed code to address this.

## See Also

- [[14_ai_agents_and_tool_use]]
- [[09_prompt_engineering]]
- [[06_large_language_models]]
- [[17_mlops_and_deployment]]
- [[18_ethics_safety_governance]]
