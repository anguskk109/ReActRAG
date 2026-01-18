# evaluation.py
import json
import time
from datasets import load_dataset
from pure_react_agent import create_react_agent
from tools import set_current_row_id

from langchain_ollama import ChatOllama
JUDGE_MODEL = ChatOllama(model="llama3.2", temperature=0.0)

def llm_as_judge(question: str, gold_answer: str, pred_answer: str) -> bool:
    """
    Judge if pred_answer is factually correct given the question and gold.
    Returns True if correct, False otherwise.
    """
    prompt = f"""You are an expert fact-checker.
Evaluate whether the predicted answer is FACTUALLY CORRECT based on the question and gold answer.

Question: {question}
Gold Answer: {gold_answer}
Predicted Answer: {pred_answer}

Respond with ONLY "YES" or "NO".
"""

    response = JUDGE_MODEL.invoke(prompt)
    return "YES" in response.content.upper()

def run_evaluation(num_samples: int = 50):

    ds = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="train[:100]")
    agent = create_react_agent()
    
    results = []
    correct = 0
    total = 0

    for i in range(num_samples):
        if i >= len(ds):
            break
            
        sample = ds[i]
        question = sample["question"]
        gold_answer = sample["answer"]
        
        print(f"[{i+1}/{num_samples}] Q: {question[:60]}...")
        
        set_current_row_id(i)
        config = {"configurable": {"thread_id": f"eval_{i}"}}
        msg = {"messages": [{"role": "user", "content": question}]}
        
        start_time = time.time()
        response = agent.invoke(msg, config=config)
        elapsed = time.time() - start_time
        
        pred_answer = response["messages"][-1].content.strip()
        
        # Judge correctness
        is_correct = llm_as_judge(question, gold_answer, pred_answer)
        if is_correct:
            correct += 1
        total += 1
        
        result = {
            "sample_id": i,
            "question": question,
            "gold_answer": gold_answer,
            "pred_answer": pred_answer,
            "is_correct": is_correct,
            "time_sec": round(elapsed, 2)
        }
        results.append(result)
        
        status = "✅" if is_correct else "❌"
        print(f"Golden: {gold_answer}")
        print(f"Predicted: {pred_answer}")
        print(f"  → {status} ({elapsed:.1f}s)\n")
            

    # Final score
    accuracy = correct / total if total > 0 else 0
    print("="*60)
    print(f"LLM-as-a-Judge Accuracy: {accuracy:.2%} ({correct}/{total})")
    print("="*60)

    with open("laaj_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Results saved.")

if __name__ == "__main__":
    run_evaluation(num_samples=50)