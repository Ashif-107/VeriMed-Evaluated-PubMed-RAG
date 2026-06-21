"""
Phase 2: Evaluate RAG Pipeline using Ragas.
Runs all test questions through the pipeline, then scores with Ragas.
"""

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, "src")

TEST_SET_FILE = "tests/test_set.json"
RESULTS_FILE = "test_results/evaluation_results.json"
RAW_FILE = "test_results/raw_pipeline_outputs.json"


def load_env():
    env_path = ".env"
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, val = line.partition("=")
                    if key.strip() == "GROQ_API_KEY":
                        return val.strip().strip("\"'")
    return os.environ.get("GROQ_API_KEY")


def main():
    api_key = load_env()
    if not api_key:
        print("ERROR: GROQ_API_KEY not found")
        sys.exit(1)

    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"

    # Load test set
    with open(TEST_SET_FILE, encoding="utf-8") as f:
        test_set = json.load(f)
    print(f"Loaded {len(test_set)} test questions")

    # Init RAG pipeline
    from rag_pipeline import RAGPipeline
    rag = RAGPipeline()

    # Run all questions
    questions, answers, contexts, ground_truths = [], [], [], []

    for i, item in enumerate(test_set):
        q = item["question"]
        gt = item["ground_truth"]

        print(f"\n[{i+1}/{len(test_set)}] {q[:60]}...")
        result = rag.query(q, top_k=3)

        questions.append(q)
        answers.append(result["answer"])
        contexts.append([c["text"] for c in result["chunks_used"]])
        ground_truths.append(gt)

        print(f"  Answer: {result['answer'][:80]}...")

    # Save raw pipeline outputs (before Ragas scoring)
    raw = []
    for i in range(len(questions)):
        raw.append({
            "question": questions[i],
            "answer": answers[i],
            "contexts": contexts[i],
            "ground_truth": ground_truths[i],
        })
    with open(RAW_FILE, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2, ensure_ascii=False)
    print(f"\nSaved raw pipeline outputs to {RAW_FILE}")

    # Run Ragas evaluation
    print("\n--- Running Ragas Evaluation ---")
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    )

    from langchain_groq import ChatGroq
    from ragas.llms.base import LangchainLLMWrapper

    judge_llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=api_key,
        max_tokens=1024,
    )
    ragas_llm = LangchainLLMWrapper(langchain_llm=judge_llm)

    # Assign judge to each metric
    faithfulness.llm = ragas_llm
    context_precision.llm = ragas_llm
    context_recall.llm = ragas_llm
    answer_relevancy.llm = ragas_llm

    # Build dataset (Ragas 0.4.x column names)
    data = {
        "user_input": questions,
        "response": answers,
        "retrieved_contexts": contexts,
        "ground_truth": ground_truths,
    }
    dataset = Dataset.from_dict(data)

    print("Computing metrics (calling Groq as judge)...")
    result = evaluate(dataset=dataset, metrics=[
        faithfulness, answer_relevancy, context_precision, context_recall,
    ])

    # Collect scores
    overall = {}
    for metric_name in result._repr_dict:
        val = result._repr_dict[metric_name]
        if val is not None and not (isinstance(val, float) and (val != val)):
            overall[metric_name] = round(float(val), 4)
        else:
            overall[metric_name] = None

    per_question = []
    if result.scores:
        for i, score_dict in enumerate(result.scores):
            cleaned = {}
            for k, v in score_dict.items():
                if v is not None and not (isinstance(v, float) and (v != v)):
                    cleaned[k] = round(float(v), 4)
                else:
                    cleaned[k] = None
            per_question.append({
                "question": questions[i],
                **cleaned,
            })

    output = {
        "overall": overall,
        "per_question": per_question,
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Print results
    print(f"\n{'='*50}")
    print("EVALUATION RESULTS")
    print(f"{'='*50}")
    for name, score in overall.items():
        if score is None:
            print(f"  {name:20s} {'?'*20}  FAILED")
        else:
            bar = "#" * int(score * 20) + "-" * (20 - int(score * 20))
            print(f"  {name:20s} [{bar}] {score:.4f}")
    print(f"\nSaved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
