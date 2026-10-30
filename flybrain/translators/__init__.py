"""Message translators: free text -> StimulusPlan, from Claude, Ollama, an OpenAI-compatible API
or keyword lists. Every LLM reply passes the same validation as Claude's (translator._valid,
translator.normalize), so no backend can invent a sense."""
from .select import make_translator

__all__ = ["make_translator"]
