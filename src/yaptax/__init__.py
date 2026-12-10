"""yaptax: measure how many more tokens your non-English users cost. By NeuroTitan Labs."""

__version__ = "0.7.0"


def watch(client, app: str = "", language: str | None = None, ledger=None, provider: str | None = None):
    """Measure the language tax on every call an OpenAI or Anthropic client makes. See yaptax.monitor.watch."""
    from .monitor.watch import watch as _watch

    return _watch(client, app=app, language=language, ledger=ledger, provider=provider)


__all__ = ["__version__", "watch"]
