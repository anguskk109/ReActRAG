# LangChain_agent/react_agent.py

from langchain_ollama import ChatOllama
def get_brain_model():
    return ChatOllama(model="llama3.1", temperature=0.2)

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage, AnyMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from langchain.agents.middleware import ToolCallLimitMiddleware, dynamic_prompt, wrap_tool_call, ModelRequest, TodoListMiddleware
from tools import lookup_title, set_current_row_id
from langchain.tools.tool_node import ToolCallRequest
from langgraph.types import Command
from typing_extensions import TypedDict, Annotated, Callable 
import operator


# ===== States =====
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    retrieved_docs: Annotated[list[str], operator.add]
    evidence: Annotated[list[str], operator.add]


# ===== Prompt =====
BASE_SYSTEM_PROMPT = """You are an expert researcher solving multi-hop questions.
You have access to a tool called `lookup_title` to retrieve documents.

RULES:
Call `lookup_title` with one topic per use.
DO NOT GUESS OR MAKE UP FACTS.
DO NOT INFER, THE ONLY SOURCE OF YOUR INFOMATION IS THE RETRIEVED DOCUMENTS.
Follow instructions carefully."""

@dynamic_prompt
def evidence_aware_prompt(request: ModelRequest):
    state = request.state
    retrieved_docs = state.get("retrieved_docs", [])
    evidence = state.get("evidence", [])

    # Initial retrieval
    if not retrieved_docs:
        return f"""{BASE_SYSTEM_PROMPT}

Your first step is to identify the most important entity or topic from the question and retrieve its document using `lookup_title`.

Question: {state['messages'][0].content}"""
    
    else:
        evidence_text = "\n".join([f"• {doc}" for doc in evidence])
        return f"""
RETRIEVED DOCUMENTS:
{retrieved_docs}

CLASSIFIED AS EVIDENCE:
{evidence_text}

Question: {state['messages'][0].content}

If collecte sufficient evidence, respond back;
If no, use "lookup_title" with next entity.

Answer Format:
Answer: [your concise answer]

Examples:
Answer: Elon Mask
Answer: 1992"""

# ===== Helper Middleware =====
@wrap_tool_call
def analyze_doc(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    state = request.runtime.state
    tool_result = handler(request)
    question = state["messages"][0].content

    analysis = get_brain_model().invoke([
        HumanMessage("Is this doc a useful evidence for the given question? Answer YES or NO"),
        HumanMessage(f"Question: {question}\nDoc: {tool_result.content}")
    ])

    if "YES" in analysis.content.upper():
        return Command(
            update={
                "messages": [tool_result],
                "retrieved_docs": [tool_result.content],
                "evidence": [tool_result.content]
            }
        )

    return Command(
            update={
                "messages": [tool_result],
                "retrieved_docs": [tool_result.content]
            }
        )


# ===== Structured Response =====
# class ConciseAnswer(BaseModel):
#     answer: str = Field(description="Concise answer (name/year/number)")

# class DetailedAnswer(BaseModel):
#     answer: str = Field(description="Concise answer (name/year/number)")
#     reason: str = Field(description="Explain how the retrieved documents support the answer")


# ===== Tool Call Limiter =====
limiter = ToolCallLimitMiddleware(tool_name="lookup_title", run_limit=5)

def create_react_agent():

    return create_agent(
        model=get_brain_model(),
        tools=[lookup_title],
        system_prompt=BASE_SYSTEM_PROMPT,
        state_schema=AgentState,
        middleware=[TodoListMiddleware(), limiter, evidence_aware_prompt, analyze_doc],
        checkpointer=InMemorySaver()
    )

if __name__ == "__main__":

    from datasets import load_dataset, Dataset
    # ds = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="train[:10]")
    arrow_path = r"C:/Users/angus/.cache/huggingface/datasets/hotpotqa___hotpot_qa/fullwiki/0.0.0/1908d6afbbead072334abe2965f91bd2709910ab/hotpot_qa-train-00000-of-00002.arrow"
    ds = Dataset.from_file(arrow_path)

    # ===== Choose a test sample =====
    sample_idx = 0
    sample = ds[sample_idx]
    
    question = sample["question"]
    gold_answer = sample["answer"]
    gold_titles = set(sample["supporting_facts"]["title"])
    
    print(f"\n❓ Question: {question}")
    print(f"✅ Gold Answer: {gold_answer}")
    print(f"📘 Gold Titles: {list(gold_titles)}\n")
    set_current_row_id(sample_idx)

    graph = create_react_agent()
    config: RunnableConfig = {"configurable": {"thread_id": f"demo_{sample_idx}"}}

    msg = {"messages": [HumanMessage(question)]}

    # response = graph.invoke(msg, config=config)
    # print(response)

    # for chunk in graph.stream(msg, stream_mode="updates", config=config):
    #     for step, data in chunk.items():
    #         print(f"step: {step}")
    #         print(f"content: {data}")
    
    for event in graph.stream(msg, stream_mode="values", config=config):
        event["messages"][-1].pretty_print()
        print(f"Docs so far: {len(event.get('evidence', []))}")

