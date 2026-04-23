# AI Agents and Tool Use

> *Cross-references: [[06_large_language_models]], [[09_prompt_engineering]], [[12_rag_and_grounding]], [[13_multimodal_ai]], [[17_mlops_and_deployment]]*

## Overview

AI agents represent the shift from language models as response generators to language models as autonomous workers. An agent uses an LLM as its reasoning engine — the system that interprets goals, plans action sequences, selects tools, evaluates results, and decides what to do next — coupled with the ability to take actions in the world: executing code, calling APIs, browsing the web, manipulating files, querying databases, and interacting with external services.

The agent paradigm breaks the fundamental limitation of chat-based AI: the inability to act. A chat model can tell you how to write a Python script; an agent can write, test, debug, and deploy it. A chat model can describe the steps to analyze a dataset; an agent can execute the analysis, generate visualizations, and produce a report. This transition from "advice" to "action" has profound economic implications — it enables AI systems to complete tasks rather than just assist with them.

Modern agent systems are built on three components: a capable LLM (the reasoning engine), tools (the action space), and a control loop (the orchestration that cycles between reasoning and acting until the goal is achieved). The quality of agents depends on the LLM's ability to plan multi-step tasks, use tools correctly, recover from errors, and know when to ask for clarification rather than proceeding with incorrect assumptions.

## Agent Architecture: The Control Loop

The canonical agent loop is reason → act → observe → repeat:

```
Goal received
  ↓
[LLM Reasoning] Plan next action:
  - What information do I have?
  - What is the next needed step?
  - Which tool should I use?
  - What arguments?
  ↓
[Tool Selection] Choose appropriate tool from available set
  ↓
[Tool Execution] Call tool with generated arguments
  ↓
[Observation] Receive tool results (success/failure, output)
  ↓
[LLM Re-reasoning] Update plan based on observation:
  - Did the action succeed?
  - What changed?
  - Is the goal achieved?
  - What should I do next?
  ↓
Repeat until goal achieved or failure threshold reached
  ↓
[Final Response] Report results to user
```

Each cycle through this loop may involve multiple tool calls. The LLM is stateless between calls — the entire history of actions and observations must be maintained in the context window and passed at each reasoning step.

## Tool Use / Function Calling

Tool use is the foundational capability that enables agents to act. Modern LLM APIs support structured tool definitions that the model can call:

```python
tools = [
    {
        "name": "search_web",
        "description": "Search the web for current information",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "num_results": {"type": "integer", "default": 5}
            },
            "required": ["query"]
        }
    },
    {
        "name": "execute_python",
        "description": "Execute Python code and return stdout/stderr",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute"},
                "timeout_seconds": {"type": "integer", "default": 30}
            },
            "required": ["code"]
        }
    }
]
```

The model doesn't literally "call" the tool — it generates a structured tool_use message with the function name and arguments. The calling application is responsible for executing the tool and returning results. This keeps the model stateless and safe — the developer controls what tools are actually implemented and how they execute.

### Tool Design Principles

**Atomic operations**: Each tool should do one thing. Compound tools ("search and summarize") reduce the model's ability to reason about individual steps.

**Clear descriptions**: The model selects tools based on their descriptions. Write descriptions as if explaining to a smart junior developer unfamiliar with the codebase.

**Typed inputs with validation**: Define strict input schemas. The model generates arguments that must conform; validate them in your execution layer before calling the actual tool.

**Idempotent where possible**: Tools that can be safely called multiple times without side effects are safer in agentic contexts where retry logic may call them repeatedly.

**Return structured output**: Return JSON or typed structures rather than unstructured text. Makes it easier for the model to reason about results.

**Include error handling**: Return structured errors that the model can reason about and recover from. "File not found: /path/to/file.py" is more actionable than an HTTP 500 error.

## Agent Patterns

### ReAct (Reason + Act)

The most common agent pattern. The model interleaves reasoning thoughts ("I need to find the current stock price of AAPL. I'll use the web search tool.") with tool invocations, producing a trace that alternates between reasoning and action:

```
Thought: I need to check the current revenue for AAPL from the latest earnings.
Action: search_web({"query": "Apple AAPL quarterly revenue Q3 2024"})
Observation: Apple reported $85.8B in revenue for Q3 2024...
Thought: Now I need to compare this to Q3 2023. Let me search for that.
Action: search_web({"query": "Apple AAPL quarterly revenue Q3 2023"})
Observation: Apple reported $81.8B in Q3 2023...
Thought: I have both numbers now. Revenue grew ~4.9% YoY.
Final Answer: Apple's Q3 2024 revenue was $85.8B, up 4.9% from $81.8B in Q3 2023.
```

The explicit reasoning trace (1) helps the model stay on task, (2) provides transparency for debugging, and (3) enables error detection (the model can notice if an observation is unexpected and adjust its plan).

### Plan-and-Execute

Decouple planning from execution:
1. **Planning phase**: Generate a complete plan as a structured list of steps given the goal
2. **Execution phase**: Execute each step in sequence, with a separate agent or simple executor

Advantages: More structured, easier to validate the plan before execution, better for long-horizon tasks where upfront planning is more reliable than reactive step-by-step reasoning.

### Reflection and Self-Critique

After completing a task or generating output, a separate reflection step evaluates the result:
1. Generate initial answer/action
2. Reflect: "Is this correct? Did I follow all instructions? Are there errors?"
3. Revise if needed
4. Output refined result

Self-reflection agents produce higher quality outputs at the cost of additional LLM calls. Used in code generation agents (verify code before submitting), writing agents (critique draft before finalizing).

### Multi-Agent Systems

Multiple specialized agents collaborate on complex tasks:

**Hierarchical (orchestrator-worker)**: An orchestrator agent breaks down goals and delegates to specialized worker agents:
- Research Agent: Web search, document retrieval
- Coder Agent: Code generation, execution, debugging
- Writer Agent: Document drafting, editing
- Reviewer Agent: Quality checking, fact verification

**Peer collaboration**: Agents with different personas debate and refine solutions. A "critic" agent challenges the "author" agent's outputs. Produces more robust results than a single agent.

**Parallel execution**: Multiple agents work on independent subtasks simultaneously. The orchestrator collects and synthesizes results.

**Agent swarms**: Many agents with identical capabilities work on related tasks in parallel (e.g., 20 agents each researching one industry sector).

## Model Context Protocol (MCP)

MCP (Anthropic, 2024) is an open protocol that standardizes the interface between AI models and external tools, analogous to how USB standardized hardware connections.

**The problem MCP solves**: Without a standard, every AI application must build custom integrations for every tool (file system, database, calendar, email, etc.). N applications × M tools = N×M integrations. With MCP, each tool exposes a standard MCP server, and any MCP-compatible client (AI model, agent framework) can use any tool.

**MCP architecture**:
- **MCP Server**: Any tool, data source, or service that exposes capabilities via the MCP protocol. Can expose Tools (callable functions), Resources (readable data like files, DB records), and Prompts (templates).
- **MCP Client**: The AI application that connects to one or more MCP servers and makes tool calls through the protocol.
- **Transport**: Local (stdio) for same-machine servers; HTTP/SSE for remote servers.

**MCP in practice**: An enterprise builds an MCP server for their internal knowledge base, CRM, ERP, and code repository. Any AI application (Claude, custom LangGraph agent, etc.) can connect to all four through the standard protocol, without custom integration code for each combination.

## Agent Memory

Agents must maintain context across interactions and across the steps of a long task:

**In-context memory**: Information in the current context window. Includes conversation history, tool call history, observations, and documents. Fast but limited by context window size and cost per token.

**External memory (episodic)**: Store and retrieve past experiences using a vector database. The agent embeds summaries of past conversations and tool interactions; retrieves relevant memories at the start of new sessions.

**External memory (semantic)**: Store structured knowledge (facts, entities, relationships) extracted from past interactions. Query with exact lookup or embedding search.

**Working memory (scratch pad)**: A structured note the agent maintains and updates during a task: current plan, completed steps, open questions, retrieved facts. More organized than relying on context window alone.

**Long-term memory management**: For agents running over extended periods, memory management strategies are critical — what to store, what to compress, when to evict, and how to retrieve efficiently.

## Agent Safety and Control

Agents with real-world tool access present unique safety challenges:

**Minimal footprint principle**: Agents should request only necessary permissions, avoid storing sensitive information beyond what the current task requires, and prefer reversible actions over irreversible ones.

**Confirmation for irreversible actions**: Before taking actions that cannot be undone (deleting files, sending emails, making purchases), agents should confirm with the user, even if the system prompt grants general permission.

**Scope limitation**: Define clear action boundaries at the system prompt level. An agent for customer support should not be able to modify database records; an agent for code review should not be able to execute code on production systems.

**Prompt injection defense**: Agents that read external data (emails, web pages, documents) are vulnerable to prompt injection — malicious instructions embedded in data sources. Mitigations: separate the "action" and "data" spaces, validate tool outputs before using them as reasoning inputs, use input sanitization.

**Human-in-the-loop escalation**: Define conditions where the agent pauses and asks a human before proceeding: high-stakes decisions, ambiguous goals, unexpected situations, actions above a cost or risk threshold.

**Audit logging**: Log every tool call with arguments, results, timestamps, and the reasoning trace that led to each call. Essential for debugging, compliance, and post-incident analysis.

## Agent Evaluation

Agent evaluation is harder than LLM evaluation because:
- Tasks are multi-step and take time
- Success is often binary (task completed / not completed)
- Failures can occur at any step and for different reasons
- The same final outcome can be achieved via better or worse paths

**Task completion rate**: Percentage of tasks fully and correctly completed.

**Step efficiency**: Average number of steps (tool calls) to complete a task. Fewer steps = more capable reasoning.

**Error recovery rate**: How often the agent successfully recovers from tool errors vs. failing or spiraling into confusion.

**Safety violation rate**: How often the agent takes actions outside defined boundaries.

**SWE-bench**: For coding agents — percentage of real GitHub issues successfully resolved. The hardest, most realistic coding agent benchmark. State-of-the-art agents solve ~50-60% as of 2025.

**GAIA**: A challenging benchmark of real-world multi-step tasks requiring web search, code execution, and multi-modal understanding. Good measure of general agent capability.

## Implementation: Real-World Scenarios

### 1. Business Intelligence Research Agent

```python
"""
Autonomous research agent for competitive intelligence.
Given a research question, the agent plans an investigation, searches for information
across multiple sources, synthesizes findings, and produces a structured report.
"""
import anthropic
import json
from dataclasses import dataclass, field
from datetime import datetime

client = anthropic.Anthropic()


@dataclass
class AgentState:
    goal: str
    plan: list[str] = field(default_factory=list)
    completed_steps: list[dict] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    tool_calls_made: int = 0
    max_tool_calls: int = 20


# Tool implementations (stubs — replace with real implementations)
def web_search(query: str, num_results: int = 5) -> dict:
    """Placeholder: implement with SerpAPI, Brave Search, or similar."""
    return {
        "results": [
            {"title": f"Result for: {query}", "snippet": f"Information about {query}...", "url": f"https://example.com/{query}"}
        ],
        "total_results": 1
    }


def extract_webpage_content(url: str, max_chars: int = 5000) -> dict:
    """Placeholder: implement with requests + BeautifulSoup or Jina Reader."""
    return {"url": url, "content": f"Content from {url}...", "success": True}


def save_finding(category: str, finding: str, source: str) -> dict:
    """Record a research finding."""
    return {"saved": True, "category": category, "timestamp": datetime.utcnow().isoformat()}


RESEARCH_TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web for current information on a topic",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "num_results": {"type": "integer", "default": 5}
            },
            "required": ["query"]
        }
    },
    {
        "name": "extract_webpage_content",
        "description": "Extract the full text content from a specific webpage URL",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "max_chars": {"type": "integer", "default": 5000}
            },
            "required": ["url"]
        }
    },
    {
        "name": "save_finding",
        "description": "Save an important research finding for inclusion in the final report",
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "description": "Category: market_size|competitor|technology|risk|opportunity"},
                "finding": {"type": "string"},
                "source": {"type": "string"}
            },
            "required": ["category", "finding", "source"]
        }
    },
    {
        "name": "compile_report",
        "description": "Compile all saved findings into a final structured research report",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "executive_summary": {"type": "string"},
                "key_conclusions": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["title", "executive_summary", "key_conclusions"]
        }
    }
]

TOOL_REGISTRY = {
    "web_search": web_search,
    "extract_webpage_content": extract_webpage_content,
    "save_finding": save_finding,
}


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a tool and return the result as a string."""
    if tool_name not in TOOL_REGISTRY:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})
    try:
        result = TOOL_REGISTRY[tool_name](**tool_input)
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": str(e)})


def run_research_agent(
    research_question: str,
    max_iterations: int = 15,
) -> dict:
    """
    Run an autonomous research agent to investigate a question.
    Returns structured research report.
    """
    state = AgentState(goal=research_question, max_tool_calls=max_iterations)

    system = f"""You are a professional research analyst with access to web search tools.

Research goal: {research_question}

Systematically investigate this topic:
1. Start by planning your research approach
2. Search for information from multiple angles
3. Extract and verify important findings
4. Save key findings using the save_finding tool
5. When you have sufficient information (at least 5-7 key findings), compile the report

Be thorough but efficient. Prioritize credible, current sources.
When you have completed sufficient research, use the compile_report tool to finish."""

    messages = [{"role": "user", "content": research_question}]
    final_report = None

    for iteration in range(max_iterations):
        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=4096,
            system=system,
            tools=RESEARCH_TOOLS,
            messages=messages,
        )

        # Add assistant response to messages
        messages.append({"role": "assistant", "content": response.content})

        # Check for end condition
        if response.stop_reason == "end_turn":
            break

        # Process tool calls
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                state.tool_calls_made += 1

                if block.name == "compile_report":
                    final_report = block.input
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps({"status": "report_compiled", "report": block.input})
                    })
                else:
                    result = execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result
                    })

        if tool_results:
            messages.append({"role": "user", "content": tool_results})

        if final_report:
            break

    return {
        "report": final_report,
        "tool_calls_made": state.tool_calls_made,
        "iterations": iteration + 1,
        "messages": len(messages),
    }
```

### 2. Autonomous Code Review and Improvement Agent

```python
"""
Code review agent that analyzes code quality, identifies issues,
proposes fixes, and applies approved changes. Demonstrates the
human-in-the-loop pattern for high-stakes agentic tasks.
"""
import anthropic
import json
from dataclasses import dataclass
from typing import Optional

client = anthropic.Anthropic()


@dataclass
class CodeReviewResult:
    overall_score: int          # 1-10
    critical_issues: list[dict]
    improvements: list[dict]
    security_findings: list[dict]
    proposed_changes: list[dict]  # {description, original, replacement}
    requires_human_approval: bool
    summary: str


def review_code(
    code: str,
    language: str,
    context: str = "",
    auto_fix_threshold: str = "minor",
) -> CodeReviewResult:
    """
    Perform comprehensive code review and propose targeted fixes.
    Critical issues and security findings always require human approval.
    """
    tools = [
        {
            "name": "submit_review",
            "description": "Submit the complete code review with all findings",
            "input_schema": {
                "type": "object",
                "properties": {
                    "overall_score": {"type": "integer", "minimum": 1, "maximum": 10},
                    "critical_issues": {
                        "type": "array",
                        "items": {"type": "object", "properties": {
                            "line": {"type": "integer"}, "issue": {"type": "string"},
                            "severity": {"type": "string"}, "fix": {"type": "string"}
                        }}
                    },
                    "improvements": {
                        "type": "array",
                        "items": {"type": "object", "properties": {
                            "description": {"type": "string"}, "impact": {"type": "string"}
                        }}
                    },
                    "security_findings": {
                        "type": "array",
                        "items": {"type": "object", "properties": {
                            "vulnerability": {"type": "string"}, "cwe_id": {"type": "string"},
                            "fix": {"type": "string"}
                        }}
                    },
                    "proposed_changes": {
                        "type": "array",
                        "items": {"type": "object", "properties": {
                            "description": {"type": "string"},
                            "original_code": {"type": "string"},
                            "replacement_code": {"type": "string"},
                            "auto_approvable": {"type": "boolean"}
                        }}
                    },
                    "summary": {"type": "string"}
                },
                "required": ["overall_score", "summary"]
            }
        }
    ]

    system = f"""You are a senior software engineer performing a code review.
Language: {language}
Context: {context if context else "General code review"}

Review criteria:
1. Correctness: Does the code do what it's supposed to?
2. Security: SQL injection, XSS, path traversal, secrets in code, etc.
3. Performance: Obvious inefficiencies, N+1 queries, missing indices
4. Maintainability: Clarity, naming, complexity, duplication
5. Error handling: Missing error cases, silent failures
6. Testing: Testability, edge cases

For proposed_changes: set auto_approvable=true only for safe, mechanical fixes
(renaming, adding type hints, whitespace). Never auto-approve logic changes."""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=4096,
        system=system,
        tools=tools,
        tool_choice={"type": "auto"},
        messages=[{
            "role": "user",
            "content": f"Review this {language} code:\n\n```{language}\n{code}\n```"
        }]
    )

    review_data = {}
    for block in response.content:
        if block.type == "tool_use" and block.name == "submit_review":
            review_data = block.input
            break

    proposed_changes = review_data.get("proposed_changes", [])
    has_security = bool(review_data.get("security_findings"))
    has_critical = bool(review_data.get("critical_issues"))

    return CodeReviewResult(
        overall_score=review_data.get("overall_score", 5),
        critical_issues=review_data.get("critical_issues", []),
        improvements=review_data.get("improvements", []),
        security_findings=review_data.get("security_findings", []),
        proposed_changes=proposed_changes,
        requires_human_approval=has_security or has_critical,
        summary=review_data.get("summary", ""),
    )
```

## Notes and Gaps

- **Agent evaluation frameworks**: The source mentions individual tools but lacks coverage of systematic agent evaluation: GAIA, SWE-bench, WebArena, and custom evaluation harnesses for domain-specific agents.
- **Long-horizon task failure modes**: How agents fail on tasks requiring 50+ steps: context window exhaustion, accumulated errors, loss of goal state, hallucinated intermediate results. Mitigation strategies (external state storage, periodic summarization, plan grounding) need coverage.
- **Cost management for agents**: Agents make many LLM calls. Per-session cost management, early termination when budget is exceeded, and token-efficient reasoning strategies are practical engineering concerns.
- **Computer use agents**: The emerging paradigm of agents that directly interact with GUIs (Claude's computer use, OpenAI's operator) — taking screenshots, clicking, typing — represents a qualitatively different capability level.
- **Agent observability**: LangSmith, Phoenix Arize, and custom tracing for agent execution — how to capture and analyze the full reasoning trace for debugging and improvement.
- **Security threat model for agents**: Prompt injection in agentic contexts is a critical security concern. Indirect prompt injection (malicious instructions in web pages, documents, emails that the agent processes) is particularly dangerous for agents with broad tool access.

## See Also

- [[06_large_language_models]]
- [[09_prompt_engineering]]
- [[12_rag_and_grounding]]
- [[13_multimodal_ai]]
- [[17_mlops_and_deployment]]
- [[18_ethics_safety_governance]]

---

## Function Calling Internals

Function calling (also called tool use) is the mechanism by which LLMs produce structured, executable outputs rather than free text. Understanding how this works — at the training, API, and application layers — is essential for building reliable agentic systems.

### How Models Are Trained to Emit Structured Tool Calls

During fine-tuning, models are trained on examples where tool calls appear as special structured tokens in the assistant's output. The exact format varies by provider, but conceptually:

```
# Training data format (simplified)
<|assistant|>
<tool_call>
{"name": "search_web", "parameters": {"query": "current Bitcoin price"}}
</tool_call>
<|tool_result|>
{"result": "Bitcoin is trading at $67,432 as of 2024-11-15"}
<|assistant|>
Based on the search results, Bitcoin is currently trading at $67,432.
```

The model learns to:
1. Recognize when a user request requires external information or action
2. Select the appropriate tool from the available set based on tool descriptions
3. Generate valid JSON arguments conforming to the tool's input schema
4. Interpret tool results and incorporate them into subsequent reasoning

The quality of tool selection depends critically on **tool description quality**. Descriptions are the sole mechanism by which the model understands what a tool does and when to use it. Vague or inaccurate descriptions cause systematic misrouting.

### Parallel Tool Calls

Modern APIs (OpenAI GPT-4, Anthropic Claude) support emitting multiple tool calls in a single model response. This enables parallel execution of independent operations, dramatically reducing latency for multi-step workflows:

```python
# Single model turn emits multiple parallel tool calls
# → execute all in parallel → return all results → model synthesizes

# Claude API: parallel tool calls appear as multiple tool_use blocks
# in the same assistant message
```

When the model identifies that multiple operations can be performed independently (e.g., searching for information about three different companies simultaneously), it emits all three tool calls at once rather than sequentially. The calling application executes them in parallel and returns all results in a single `tool_result` block per call.

### Tool Result Injection Back into Context

Tool results are injected back into the conversation context as structured messages. The model then reasons over the results to determine next steps. Context management is critical: in a long agentic session with many tool calls, the accumulating context of (call, result) pairs can exhaust the context window.

Strategies for managing long tool histories:
- **Summarize completed tool interactions**: Replace detailed tool call/result pairs with a compact summary once the results have been incorporated
- **External state storage**: Move completed task state to an external store; reference it in context via a compact summary
- **Tool result compression**: For large tool outputs (web pages, long database results), truncate or summarize before injection

### OpenAI vs Anthropic Tool Use Format Differences

| Aspect | OpenAI | Anthropic |
|--------|--------|-----------|
| Tool definition key | `tools` | `tools` |
| Function definition | `{"type": "function", "function": {"name": ..., "parameters": ...}}` | `{"name": ..., "description": ..., "input_schema": ...}` |
| Schema format | JSON Schema under `parameters` | JSON Schema under `input_schema` |
| Tool call in response | `tool_calls` list in choice.message | `tool_use` content blocks in message.content |
| Tool call ID field | `id` in tool_calls | `id` in tool_use block |
| Result injection | `role: "tool"` message with `tool_call_id` | `role: "user"` with `tool_result` content block |
| Parallel calls | Single response can have multiple tool_calls | Single response can have multiple tool_use blocks |
| Force tool use | `tool_choice: {"type": "function", "function": {"name": ...}}` | `tool_choice: {"type": "tool", "name": ...}` |

```python
import anthropic
import asyncio
import json
from dataclasses import dataclass
from typing import Any, Callable

client = anthropic.Anthropic()


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Callable


# Tool implementations
async def web_search_async(query: str, num_results: int = 5) -> dict:
    """Async web search placeholder."""
    await asyncio.sleep(0.1)  # simulate network call
    return {"results": [{"title": f"Result for {query}", "url": f"https://example.com/{query}"}]}


async def get_stock_price_async(ticker: str) -> dict:
    """Async stock price lookup placeholder."""
    await asyncio.sleep(0.1)
    import random; random.seed(hash(ticker))
    return {"ticker": ticker, "price": round(random.uniform(50, 500), 2), "currency": "USD"}


async def get_company_info_async(company_name: str) -> dict:
    """Async company information lookup placeholder."""
    await asyncio.sleep(0.1)
    return {"name": company_name, "sector": "Technology", "employees": 10000}


TOOLS = [
    Tool("web_search", "Search the web for current information",
         {"type": "object", "properties": {"query": {"type": "string"},
          "num_results": {"type": "integer", "default": 5}}, "required": ["query"]},
         web_search_async),
    Tool("get_stock_price", "Get current stock price for a ticker symbol",
         {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]},
         get_stock_price_async),
    Tool("get_company_info", "Get company information and profile",
         {"type": "object", "properties": {"company_name": {"type": "string"}},
          "required": ["company_name"]},
         get_company_info_async),
]

TOOL_REGISTRY = {t.name: t for t in TOOLS}
TOOL_DEFS = [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
             for t in TOOLS]


async def execute_tool_async(tool_name: str, tool_input: dict) -> Any:
    """Execute a named tool asynchronously."""
    tool = TOOL_REGISTRY.get(tool_name)
    if not tool:
        return {"error": f"Unknown tool: {tool_name}"}
    try:
        return await tool.handler(**tool_input)
    except Exception as e:
        return {"error": str(e)}


async def run_multi_tool_agent(user_query: str, max_iterations: int = 10) -> str:
    """
    Agentic loop with parallel tool execution using asyncio.
    Multiple tool calls emitted in one model response are executed concurrently.
    """
    messages = [{"role": "user", "content": user_query}]

    for iteration in range(max_iterations):
        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=2048,
            tools=TOOL_DEFS,
            messages=messages,
        )

        # Add assistant response to history
        messages.append({"role": "assistant", "content": response.content})

        # Check stop condition
        if response.stop_reason == "end_turn":
            # Extract final text response
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            return "Task completed."

        # Collect all tool use blocks
        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        if not tool_use_blocks:
            break

        # Execute all tool calls in parallel using asyncio.gather
        async def execute_one(block):
            result = await execute_tool_async(block.name, block.input)
            return {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result),
            }

        tool_results = await asyncio.gather(*[execute_one(b) for b in tool_use_blocks])

        # Inject all results back into context in a single user turn
        messages.append({"role": "user", "content": list(tool_results)})

    return "Max iterations reached."


# Run the agent
if __name__ == "__main__":
    result = asyncio.run(run_multi_tool_agent(
        "Compare Apple and Microsoft: get their stock prices, company info, "
        "and search for their latest quarterly earnings."
    ))
    print(result)
```
