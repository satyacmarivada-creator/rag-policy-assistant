# RAG Policy Assistant

Ask questions about a fictional company's HR, travel, IT and other policies, and get short answers that cite the
exact passages they came from. Everything runs on a laptop: retrieval models, the language model and the web page.
Quillmark Robotics and its policies are invented for this project.

![Demo](docs/demo.gif)

**[Watch the demo (MP4)](docs/demo.mp4)**. Waits for the local model are fast-forwarded and marked on screen.

## What this shows

- **Hybrid retrieval**: keyword search (BM25) and embedding search, merged with reciprocal rank fusion, then
  reranked by a cross-encoder that reads the question and each passage together.
- **Measured choices**: three chunking strategies and four retrieval modes compared on 44 questions
  ([results](eval/results.md)), rather than picked by habit.
- **Answers with checked citations**: the model must cite passages by number; code removes citations to passages
  that do not exist, warns when an answer has none, and does not show a reply that is only a citation.
- **Refusing in code**: when no passage scores high enough, the assistant says the policies do not cover the
  question, without asking the model. The threshold was calibrated on the evaluation set.
- **Swappable model**: a local model through Ollama by default; Amazon Bedrock or the Claude API with one setting.
- **Tests without models**: 24 tests use small stand-ins for the embedding, reranking and language models, so they
  run in about a second, also in CI.

## How it works

```mermaid
flowchart LR
    Q[Question] --> B[BM25<br/>keyword search]
    Q --> D[Embedding search<br/>bge-small-en-v1.5]
    B --> F[Reciprocal rank fusion]
    D --> F
    F --> R[Cross-encoder reranker<br/>ms-marco-MiniLM-L-6]
    R --> T{Best score<br/>above threshold?}
    T -- no --> N[Not covered<br/>model not asked]
    T -- yes --> L[LLM writes a cited answer<br/>qwen2.5:3b via Ollama]
    L --> C[Code checks citations]
```

1. **Chunking** (`rag/chunking.py`): each `## ` section of a policy becomes one passage, with the document title and
   section heading in front ("Leave Policy > Parental leave"), so a passage carries its own context.
2. **Retrieval** (`rag/retrieval.py`): BM25 and embedding search each return 10 candidates; reciprocal rank fusion
   merges them; the cross-encoder rescores them and the top 4 go to the model.
3. **Answer** (`rag/answer.py`): if the best reranker score is below `MIN_RERANK_SCORE`, the answer is "not covered".
   Otherwise the model gets the numbered passages and must cite them; code checks the citations.

The embedding and reranking models are small ONNX models run with [fastembed](https://github.com/qdrant/fastembed)
on the CPU: no GPU, no vector database server. With 50 passages an in-memory index is enough; the retrieval code
works the same with a vector database behind it.

## Results

Measured on 2026-12-26 on a laptop CPU (no GPU), with 44 questions in `eval/questions.yaml`: 38 answerable, half
of them paraphrased (a situation in everyday words instead of the policy's terms), and 6 that the policies do not
cover. Full tables: [eval/results.md](eval/results.md).

**Retrieval** (section chunks; a hit is the passage that answers the question):

| Mode | Right passage first | In the top 4 (what the model sees) | Paraphrased questions, first | Time per question |
|---|---|---|---|---|
| Keyword (BM25) | 68% | 87% | 40% | <1 ms |
| Embeddings | 82% | 97% | 70% | ~20 ms |
| Hybrid (RRF) | 76% | 97% | 55% | ~20 ms |
| **Hybrid + reranker** | **87%** | **97%** | **75%** | ~0.5 s |

- Keyword search fails on paraphrased questions ("I left my laptop on the train" shares no words with
  "lost or stolen devices"). Embeddings fix most of these.
- Plain fusion ranks worse than embeddings alone here, because BM25's misses pull good passages down. The reranker
  recovers this and gives the best first-place rate.
- Chunking: one passage per section with the title and heading in front ranked best (87% first). The same chunks
  without the header got 82%; fixed 80-word windows got 82% first but 100% in the top 4, because their overlap
  repeats facts in several passages.
- Reranking 10 candidates instead of 20 halved the time with the same results.

**Refusing questions the policies do not cover**: the reranker's best score for answerable questions was at least
-7.2; for unanswerable ones at most -5.87, and usually around -11. A threshold of -8.0 refuses 5 of the 6 in code,
before the model is asked, and no answerable question. The sixth (stock buybacks) reached the model, which said it
is not covered. The threshold is calibrated on this small set, so it is a starting point, not a proven value.

**Answers** with `qwen2.5:3b`, median 4 seconds each when Ollama is otherwise idle:

| Measure | Result |
|---|---|
| Answer contains the expected facts (string check) | 76% (82% checked by hand: two right answers used other words) |
| Cites the passage that holds the answer | 89% |
| Answerable questions refused | 11% (4 of 38) |
| Unanswerable questions refused | 100% (6 of 6) |

What went wrong, and what it means:
- **Over-cautious refusals** (4): the model had the right passage but said "not covered" when answering took a small
  step of reasoning, for example "Can I merge AI-written code straight away?" when the policy says AI code must be
  reviewed first.
- **Reasoning errors** (2): for working from Portugal it used the 30-day in-country rule instead of the 20-day
  abroad rule; for purchase orders it said $5,000 instead of $1,000.
- **Wrong citation** (1): it used facts from passage 2 but cited passage 1.
- **One retrieval miss** (payday), where the model answered with something unrelated instead of refusing.
- **A prompt change did not help.** Telling the model to apply rules to the employee's situation fixed two answers,
  broke two others (it replied with only "[1]") and left the refusals as they were
  ([v1](eval/results-prompt-v1.md), [v2](eval/results-prompt-v2.md)). The first prompt was kept, and code now
  catches replies that are only a citation. The remaining errors are reasoning limits of a 3B model; the next step
  is a larger model through the same `LLM_PROVIDER` setting.
- Results vary slightly between runs (76% to 79% across three runs of the same setup).

## Run it

Needs Python 3.10+ and [Ollama](https://ollama.com) with `ollama pull qwen2.5:3b`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q tests            # no models needed
uvicorn app:app --port 8000          # open http://localhost:8000 (first start downloads ~200 MB of models)
python -m eval.run_eval              # retrieval evaluation, about a minute
python -m eval.run_eval --answers    # plus answers from the language model, 5 to 12 minutes on a laptop CPU
```

API: `POST /api/ask` with `{"question": "...", "mode": "hybrid+rerank"}` (modes: `bm25`, `dense`, `hybrid`,
`hybrid+rerank`) returns the answer, citations, the passages with their scores, and timings.

Settings (environment variables):

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama`, `bedrock` (needs `boto3` and AWS credentials) or `anthropic` (needs `anthropic` and a Claude Console sign-in or `ANTHROPIC_API_KEY`) |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Any model pulled into Ollama |
| `BEDROCK_MODEL_ID` | Claude Sonnet 4.5 (US) | Used with `LLM_PROVIDER=bedrock` |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Used with `LLM_PROVIDER=anthropic` |
| `EMBED_MODEL` / `RERANK_MODEL` | `BAAI/bge-small-en-v1.5` / `Xenova/ms-marco-MiniLM-L-6-v2` | fastembed models |
| `CHUNKING` | `section` | `section`, `section-plain` or `fixed` |
| `TOP_K` / `CANDIDATES` | `4` / `10` | Passages given to the model / candidates from each retriever |
| `MIN_RERANK_SCORE` | `-8.0` | Below this best score, the question is treated as not covered |

Only the Ollama path has been run; the Bedrock and Claude API paths are written but untested here.

## Files

- `docs/policies/`: the eight fictional policy documents
- `rag/`: chunking, retrieval, answers, model providers, settings
- `app.py`, `static/index.html`: the web app
- `eval/questions.yaml`: 38 answerable questions (half paraphrased) and 6 the policies do not cover
- `eval/run_eval.py`, `eval/results.md`: the evaluation and its latest results; `results-prompt-v1.md` and
  `results-prompt-v2.md` are the two prompt experiments
- `tests/`: 24 tests with model stand-ins
- `scripts/record-demo.mjs`: records the demo with Playwright

## Related projects

Part of a set of exploratory AI projects:

- [RAG Policy Assistant](https://github.com/satyacmarivada-creator/rag-policy-assistant) (this one)
- [OpenSpec + Spring Boot: Equipment Rentals](https://github.com/satyacmarivada-creator/openspec-springboot-rentals)
- [Semantic Layer with dbt](https://github.com/satyacmarivada-creator/semantic-layer-dbt)
- [LLM Evaluation Harness](https://github.com/satyacmarivada-creator/llm-eval-harness)
- [MCP Metrics Server](https://github.com/satyacmarivada-creator/mcp-metrics-server)
- [Multi-Agent Incident Triage](https://github.com/satyacmarivada-creator/multi-agent-incident-triage)
- [Document Extraction](https://github.com/satyacmarivada-creator/document-extraction)
- [Prompt Injection Red Team](https://github.com/satyacmarivada-creator/prompt-injection-redteam)
- [LLM Observability](https://github.com/satyacmarivada-creator/llm-observability)
- [Local LLM Benchmarks](https://github.com/satyacmarivada-creator/local-llm-benchmarks)
- [Parks & Recreation reservations agent](https://github.com/satyacmarivada-creator/agentcore) (Amazon Bedrock AgentCore)
