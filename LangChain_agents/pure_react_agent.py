# LangChain_agent/pure_react_agent.py

from langchain_ollama import ChatOllama
def get_brain_model():
    return ChatOllama(model="llama3.1", temperature=0.2)

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from langchain.agents.middleware import ToolCallLimitMiddleware
from tools import lookup_title, set_current_row_id

limiter = ToolCallLimitMiddleware(tool_name="lookup_title", run_limit=5)

prompt="""
You are an expert researcher answering multi-hop factual questions.

You have access to a tool called `lookup_title`, which retrieves a document for a given topic.
The retrieved document is your ONLY source of information.

General rules:
- Never guess, assume, or use prior knowledge.
- Only state facts that are explicitly supported by retrieved documents.
- Use `lookup_title` with ONE clear topic per call.
- If a document does not help answer the question, ignore it and retrieve another.

Your task:
Determine the correct answer by retrieving and reasoning over documents until sufficient evidence is found.

Reasoning guidelines (internal):
- Identify which entities, events, or concepts must be looked up.
- Retrieve documents one at a time.
- After each retrieval, decide whether the document provides useful evidence.
- Continue retrieving until you are confident the answer is supported by the documents.

Stopping condition:
- Answer ONLY when the documents directly support a single, clear answer.
- If no supported answer can be found, answer None.

Final response format (STRICT):
Answer: <concise answer>

Formatting rules:
- The answer must be a name, title, number, or year.
- Do NOT include explanations, reasoning, citations, or extra text.
- Do NOT include punctuation other than what is required inside the answer.

Examples:
Answer: Arthur's Magazine
Answer: Richard Nixon
Answer: 1844
Answer: None
"""


def create_react_agent():

    return create_agent(
        model=get_brain_model(),
        tools=[lookup_title],
        system_prompt=prompt,
        middleware=[limiter],
        checkpointer=InMemorySaver()

    )

if __name__ == "__main__":

    from datasets import load_dataset, Dataset
    # ds = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="train[:10]")
    arrow_path = r"C:/Users/angus/.cache/huggingface/datasets/hotpotqa___hotpot_qa/fullwiki/0.0.0/1908d6afbbead072334abe2965f91bd2709910ab/hotpot_qa-train-00000-of-00002.arrow"
    ds = Dataset.from_file(arrow_path)

    # Choose a sample
    sample_idx = 1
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
    # pred_answer = response["messages"][-1].content.strip()
    # print(pred_answer)


    # for chunk in graph.stream(msg, stream_mode="updates", config=config):
    #     for step, data in chunk.items():
    #         print(f"step: {step}")
    #         print(f"content: {data['messages'][-1].content_blocks}")
    
    for event in graph.stream(msg, stream_mode="values", config=config):
        event["messages"][-1].pretty_print()











