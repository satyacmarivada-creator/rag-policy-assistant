# RAG Policy Assistant

**Status: planned.** This repository is a placeholder; the plan below is what will be built.

Ask questions about a fictional company's HR, travel and IT policies and get answers that cite the exact passages they came from.

## Planned

- Document loading and chunking (by heading, with overlap), with the chunking choices measured, not guessed
- Hybrid retrieval: keyword (BM25) plus embeddings, merged, then reranked
- Answers with inline citations; refuses when the documents do not cover the question
- Evaluation set of questions with known source passages: hit rate, MRR, answer faithfulness
- Chat UI showing the retrieved passages and scores for each answer

## Approach

- **Local-first.** Runs on a laptop with a local model through [Ollama](https://ollama.com): no cloud account,
  no cost, no data leaving the machine.
- **Provider can be switched.** The model provider is a setting, so the same code can use Amazon Bedrock or the
  Claude API when a stronger model is needed.
- **Measured.** Tests that run without a model, and findings backed by numbers, traces or recordings.

**Stack:** Python, Ollama (chat and embedding models), a local vector index, pytest

## Related projects

Part of a set of exploratory AI projects:

- [RAG Policy Assistant](https://github.com/satyacmarivada-creator/rag-policy-assistant): RAG assistant over a fictional company's policies
- [OpenSpec + Spring Boot: Equipment Rentals](https://github.com/satyacmarivada-creator/openspec-springboot-rentals): Spec-driven development with OpenSpec on a Spring Boot equipment-rental service, iterated through spec changes with Claude Code hooks
- [Semantic Layer with dbt](https://github.com/satyacmarivada-creator/semantic-layer-dbt): Semantic layer on a local data warehouse
- [LLM Evaluation Harness](https://github.com/satyacmarivada-creator/llm-eval-harness): A harness for evaluating LLM apps
- [MCP Metrics Server](https://github.com/satyacmarivada-creator/mcp-metrics-server): A Model Context Protocol (MCP) server exposing business metrics and data tools to Claude Code, Claude Desktop and other MCP clients
- [Multi-Agent Incident Triage](https://github.com/satyacmarivada-creator/multi-agent-incident-triage): Multi-agent workflow for IT incident triage
- [Document Extraction](https://github.com/satyacmarivada-creator/document-extraction): Extract structured data from invoices and forms with a vision model
- [Prompt Injection Red Team](https://github.com/satyacmarivada-creator/prompt-injection-redteam): Red-team suite for prompt injection against an LLM agent, plus layered defenses with before/after attack success rates
- [LLM Observability](https://github.com/satyacmarivada-creator/llm-observability): Observability for LLM apps
- [Local LLM Benchmarks](https://github.com/satyacmarivada-creator/local-llm-benchmarks): Benchmarks of small open models and quantizations on a laptop CPU
- [Parks & Recreation reservations agent](https://github.com/satyacmarivada-creator/agentcore) (Amazon Bedrock AgentCore, built)
