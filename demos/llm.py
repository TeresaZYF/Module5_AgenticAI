"""
llm.py - one place to choose the model for every demo.

Set AML_MODEL to any provider:model string that LangChain's init_chat_model
understands, for example:
    openai:gpt-4o-mini          (needs OPENAI_API_KEY)
    anthropic:claude-haiku-4-5  (needs ANTHROPIC_API_KEY, pip install langchain-anthropic)
    ollama:llama3.1             (free, local, pip install langchain-ollama)
"""
from __future__ import annotations

import os

DEFAULT_MODEL = "openai:gpt-4o-mini"


def has_llm() -> bool:
    model = os.getenv("AML_MODEL", DEFAULT_MODEL)
    if model.startswith("openai:"):
        return bool(os.getenv("OPENAI_API_KEY"))
    if model.startswith("anthropic:"):
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    return True  # local models need no key


def get_llm():
    from langchain.chat_models import init_chat_model
    return init_chat_model(os.getenv("AML_MODEL", DEFAULT_MODEL), temperature=0)
