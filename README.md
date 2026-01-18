# ReActRAG: ReAct + Retrieval Study on HotpotQA

## Abstract

This project studies how **ReAct-style reasoning interacts with retrieval orchestration** under realistic constraints:  
small models (≤8B), limited tool calls, and deterministic retrieval scope.

Using HotpotQA as a controlled environment, we compare two designs:

1. A **pure ReAct agent** where reasoning, acting, and observation live entirely inside the language model.
2. A **middleware-heavy agent** where reasoning is partially externalized via LangGraph-style control, dynamic prompts, and evidence classification.

**Key finding:**  
> For multi-hop factual QA, *pure ReAct consistently outperforms more “engineered” agent pipelines*.  
Adding external reasoning middleware degrades performance by fragmenting the model’s internal control loop.

---

## 1. Motivation

ReAct is a widely used pattern for building tool-augmented language model agents.  
At the same time, frameworks such as LangChain and LangGraph provide a rich set of abstractions—agents, middleware, state, and control graphs—that invite experimentation beyond a minimal ReAct loop.

The motivation of this project is **exploratory**.
Specifically, this work began as a hands-on effort to practice and understand:

- ReAct-style reasoning
- Tool calling and retrieval (RAG)
- LangChain agents and middleware
- LangGraph-style control flow and state management

This project therefore asks a grounded, experience-driven question:

> **How do different agent abstractions affect ReAct-style reasoning in practice?**

---

## 2. Experimental Setup

### 2.1 Dataset: HotpotQA (FullWiki)

- Dataset: `hotpotqa/hotpot_qa`

- Each question requires **multi-hop reasoning** across ≥2 documents.
- Supporting facts are known (used only for analysis, not retrieval).

---

### 2.2 Retrieval Construction

Each HotpotQA sample is treated as an **isolated retrieval universe**.

For each sample:

- All context documents are embedded using: `sentence-transformers/all-MiniLM-L6-v2`
- A FAISS index is built globally
- At query time, retrieval is **scoped by row_id**, guaranteeing:
    - No leakage across questions
    - Gold documents are always retrievable

This removes recall as a confound and isolates **reasoning quality**.

---

### 2.3 Tool Interface

The agent is given exactly one tool:

```python
lookup_title(topic: str) -> str
```
Properties:

- One topic per call

- Returns the full document text

- No metadata, no ranking explanation

The model must:

- Decide what to retrieve

- Decide whether the document is useful

- Decide when to stop

## 3. Agent Designs

This project compares two agent designs that share the same retrieval tool, dataset, and evaluation protocol, but differ in how **reasoning and control flow** are handled.

---

### 3.1 Pure ReAct Agent

The pure ReAct agent follows a single guiding principle:

**The language model is the sole reasoning authority.**

All reasoning, decision-making, and termination logic live entirely inside the model’s latent space.

Key characteristics:

- One static system prompt defining the reasoning contract
- A single tool (`lookup_title`) for document retrieval
- The model decides:
  - Which entity or concept to retrieve
  - Whether a retrieved document is useful
  - Whether sufficient evidence has been gathered
  - When to stop and answer
- Minimal external constraints:
  - A hard limit on tool calls
  - In-memory checkpointing for reproducibility


The ReAct loop emerges naturally as:

> Reason → Act (tool call) → Observe (document) → Reason

This loop remains continuous and internally consistent throughout the episode.

---

### 3.2 Middleware-Heavy Agent

The second agent introduces additional structure inspired by common agent-framework practices.

Additions include:

- Explicit state tracking (retrieved documents, evidence list)
- Dynamic prompt rewriting based on intermediate state
- External evidence classification using a secondary model
- Todo-list style task decomposition middleware
- Tool-call interception and post-processing

Intended benefits:

- More explicit reasoning steps
- Stronger guarantees about evidence usage
- Improved controllability and safety

However, these additions fundamentally change the system’s behavior.

Instead of a single ReAct loop, reasoning is now fragmented across:

- The primary model
- Dynamic prompts injected mid-trajectory
- External model calls judging evidence
- Framework-level task logic

This ablation consistently underperforms the pure ReAct agent.

---

## 4. Evaluation Protocol

### 4.1 Task

- Dataset: HotpotQA (FullWiki)
- Each question requires reasoning over at least two documents
- Retrieval is scoped to the question’s document set, ensuring gold documents are always accessible

The agent must return a concise factual answer.

---

### 4.2 Output Contract

The agent’s final response must strictly follow:

Answer: <entity | name | number | year | None>

No explanations, reasoning traces, or additional text are allowed.

This isolates reasoning correctness from verbosity or formatting artifacts.

---

### 4.3 LLM-as-a-Judge Evaluation

Instead of string matching, correctness is evaluated using a separate LLM acting as a factual judge.

Given:
- The question
- The gold answer
- The predicted answer

The judge responds with YES or NO.

This avoids brittleness due to minor formatting differences and focuses on factual accuracy.

---

## 5. Results and Observations

Across evaluation samples, the following patterns consistently appear:

1. The pure ReAct agent achieves higher accuracy
2. The pure agent exhibits more stable behavior
3. The middleware-heavy agent:
   - Stops prematurely
   - Misses obvious second-hop retrievals
   - Fails to recover from early suboptimal queries

---

## 6. Why the Pure ReAct Agent Works Better

The core reason is structural. ReAct relies on a **single, continuous latent control loop** inside the language model. This loop allows the model to:

- Maintain hypotheses across steps
- Interpret failures as information
- Revise earlier assumptions
- Decide when evidence is sufficient

When reasoning is externalized:

- The model loses access to its own intermediate beliefs
- Credit assignment between actions and outcomes is broken
- Mistakes become invisible to the original decision-maker

As a result, added structure reduces effective intelligence.

Final Words:

>This project shows that ReAct is most effective when treated as a **policy**, not a **pipeline**. 
For small models in particular:
**Less agent logic often results in more intelligence.**





