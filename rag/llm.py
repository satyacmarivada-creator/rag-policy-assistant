"""The model that writes answers. LLM_PROVIDER chooses it: ollama (local, default), bedrock or anthropic.

Only the Ollama path is tested in this repository; the Bedrock and Claude API paths need credentials
(AWS credentials with Bedrock model access, or a Claude Console sign-in / ANTHROPIC_API_KEY).
"""
from typing import Protocol

from . import config


class LLM(Protocol):
    name: str

    def generate(self, system: str, prompt: str) -> str: ...


class OllamaLLM:
    def __init__(self, model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST):
        import ollama
        self.client, self.model, self.name = ollama.Client(host=host), model, f"ollama:{model}"

    def generate(self, system: str, prompt: str) -> str:
        reply = self.client.chat(model=self.model, options={"temperature": 0.1, "num_ctx": 8192},
                                 messages=[{"role": "system", "content": system},
                                           {"role": "user", "content": prompt}])
        return reply.message.content or ""


class BedrockLLM:
    def __init__(self, model_id: str = config.BEDROCK_MODEL_ID):
        import boto3
        self.client, self.model_id, self.name = boto3.client("bedrock-runtime"), model_id, f"bedrock:{model_id}"

    def generate(self, system: str, prompt: str) -> str:
        r = self.client.converse(modelId=self.model_id, system=[{"text": system}],
                                 messages=[{"role": "user", "content": [{"text": prompt}]}],
                                 inferenceConfig={"maxTokens": 1024})
        return "".join(c.get("text", "") for c in r["output"]["message"]["content"])


class AnthropicLLM:
    def __init__(self, model: str = config.ANTHROPIC_MODEL):
        import anthropic
        self.client, self.model, self.name = anthropic.Anthropic(), model, f"anthropic:{model}"

    def generate(self, system: str, prompt: str) -> str:
        r = self.client.messages.create(model=self.model, max_tokens=1024, system=system,
                                        messages=[{"role": "user", "content": prompt}])
        if r.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in r.content if b.type == "text")


def build_llm() -> LLM:
    provider = config.LLM_PROVIDER
    if provider == "ollama":
        return OllamaLLM()
    if provider == "bedrock":
        return BedrockLLM()
    if provider == "anthropic":
        return AnthropicLLM()
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
