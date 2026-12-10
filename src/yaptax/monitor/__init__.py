"""yaptax monitor: the language tax on your real AI traffic, measured on your own machine.

Two ways in:
    yaptax.watch(client)            one line in Python (OpenAI or Anthropic SDK client, sync or async)
    yaptax monitor                  a local proxy: point OPENAI_BASE_URL (or any OpenAI-compatible base URL, or
                                    Anthropic's) at it, from any language

Every call is reduced to counts before it is stored: language, model, token counts, what the same meaning would
have needed in English, and a short fingerprint of the system prompt. No prompt or answer text is kept, and nothing
leaves the machine.
"""

from .watch import watch

__all__ = ["watch"]
