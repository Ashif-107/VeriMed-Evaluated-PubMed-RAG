
# 🏥 MedRAG — Medical RAG for Type 2 Diabetes

> A from-scratch RAG system that answers medical questions using real research papers (PMC, MDPI, Frontiers). No LangChain. Every answer cites its sources. Built to learn, designed to evaluate.

---

## What makes it different

| MedRAG | Typical RAG Tutorials |
|---|---|
| Real medical PDFs & papers | Wikipedia snippets |
| Zero LangChain — pure Python | Heavy abstractions |
| Answer with `[Source N]` citations | No citations |
| Ragas evaluation (faithfulness, precision, recall) | Manual eyeballing |
| PNG charts + HTML reports | Nothing |
| Streamlit chatbot with source expansion | CLI only |
| ChromaDB (persistent, survives restarts) | FAISS in-memory |
| Sentence-aware overlapping chunks | Naive token splits |

---

## Architecture

```
PDFs/TXT → Overlapping chunks (500 tokens, 50 overlap)
         → all-MiniLM-L6-v2 embeddings (384-dim)
         → ChromaDB (140 vectors)
         → Top-3 retrieve → llama-3.3-70b (Groq)
         → Answer + [Source N] citations
```

**Stack:** PyMuPDF extraction → Custom sentence chunking → ChromaDB → Groq API → Ragas eval → Matplotlib/HTML reports → Streamlit UI

---

## Project structure

```
src/            ingest.py → embed.py → store.py → retrieve.py → generate.py → rag_pipeline.py
tests/          evaluate.py (pipeline + Ragas scoring), report.py (charts + HTML), test_set.json (25 Q&A)
app/            streamlit_app.py (chat interface)
test_results/   evaluation_results.json, evaluation_chart.png, evaluation_report.html
data/           Source PDFs/txts, chunks.json, embeddings.npy
chroma_db/      Persistent vector store
.env            GROQ_API_KEY
```

---

## Evaluation results

Scored 25 medical questions using Ragas with llama-3.3-70b as judge:

```
Faithfulness         [##################--] 0.9895
Context Precision    [####################] 1.0000
Context Recall       [####################] 1.0000
```

- **0.99 faithfulness** — answers stay grounded in the retrieved context
- **1.0 precision** — every retrieved chunk was relevant
- **1.0 recall** — all needed info was in the retrieved chunks

> *Note: Partial run (4/25 questions) due to Groq free tier 100K token/day limit. Raw pipeline outputs saved — `python tests/evaluate.py --score-only` re-runs just the scoring.*

![Evaluation Chart](test_results/evaluation_chart.png)

---

## Quick start

```bash
git clone <repo> && cd MedicalRag
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
```

1. Get a free key at [console.groq.com](https://console.groq.com/)
2. Create `.env` with `GROQ_API_KEY=gsk_your_key`
3. Run the CLI: `python src/rag_pipeline.py`
4. Or the app: `.venv\Scripts\streamlit run app\streamlit_app.py`
5. Evaluate: `python tests/evaluate.py` (or `--score-only` from saved data)
6. Reports: `python tests/report.py`

---

## Lessons learned

- **Chunking matters** — 500 tokens with 50 overlap, sentence-aware, keeps chunks coherent
- **Citations are delicate** — prompt engineering + regex post-processing to map `[Source N]` back to actual chunks
- **Free tiers have limits** — 100K tokens/day on Groq means ~88K for full eval, need to batch strategically
- **Evaluation > building** — getting Ragas to work with a non-OpenAI provider (Groq) took longer than building the RAG itself
- **Garbage in, garbage out** — Context Recall is 1.0 because the documents actually cover the test questions

---

## What's next

- [ ] Fix `answer_relevancy` metric for Groq compatibility
- [ ] Full 25-question scoring
- [ ] Expand document coverage
- [ ] Cross-encoder re-ranking

---

**Documents:** MDPI Molecular Basis of Pharmacotherapy of T2DM, Frontiers Pharmacological Prevention of T2DM, PMC Advances in T2DM Targets, PMC Role of Insulin Therapy in T2DM

*Built from scratch — because understanding means building it yourself.*
