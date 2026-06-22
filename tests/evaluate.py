"""
Phase 2: Evaluate RAG Pipeline using Ragas.
Modes:
  python tests/evaluate.py            (pipeline + Ragas scoring)
  python tests/evaluate.py --score-only  (Ragas scoring only, uses saved raw outputs)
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


def run_ragas_scoring(questions, answers, contexts, ground_truths, api_key):
    """Run Ragas scoring on pipeline outputs."""
    print("\n--- Running Ragas Evaluation ---")
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        context_precision,
        context_recall,
    )
    from ragas.llms import llm_factory
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    ragas_llm = llm_factory("llama-3.3-70b-versatile", client=client, max_tokens=2048)

    faithfulness.llm = ragas_llm
    context_precision.llm = ragas_llm
    context_recall.llm = ragas_llm

    data = {
        "user_input": questions,
        "response": answers,
        "retrieved_contexts": contexts,
        "ground_truth": ground_truths,
    }
    dataset = Dataset.from_dict(data)

    print("Computing metrics (calling Groq as judge)...")
    result = evaluate(dataset=dataset, metrics=[
        faithfulness, context_precision, context_recall,
    ])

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

    output = {"overall": overall, "per_question": per_question}
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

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
    print("\nNote: answer_relevancy was excluded (incompatible with Groq API)")


def main():
    api_key = load_env()
    if not api_key:
        print("ERROR: GROQ_API_KEY not found")
        sys.exit(1)

    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"

    score_only = "--score-only" in sys.argv

    if score_only:
        if not os.path.exists(RAW_FILE):
            print(f"ERROR: {RAW_FILE} not found. Run the full evaluation first.")
            sys.exit(1)
        print(f"Loading raw pipeline outputs from {RAW_FILE}")
        with open(RAW_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        questions = [r["question"] for r in raw]
        answers = [r["answer"] for r in raw]
        contexts = [r["contexts"] for r in raw]
        ground_truths = [r["ground_truth"] for r in raw]
        print(f"Loaded {len(questions)} questions")
        run_ragas_scoring(questions, answers, contexts, ground_truths, api_key)
        return

    # Full mode: run pipeline then score
    with open(TEST_SET_FILE, encoding="utf-8") as f:
        test_set = json.load(f)
    print(f"Loaded {len(test_set)} test questions")

    from rag_pipeline import RAGPipeline
    rag = RAGPipeline()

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

    run_ragas_scoring(questions, answers, contexts, ground_truths, api_key)


if __name__ == "__main__":
    main()
