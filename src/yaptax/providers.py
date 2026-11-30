"""Ready-made router entries for common providers, so `yaptax providers --config openai,claude,gemini` writes a
router.toml you only need to add prices to. Model ids are examples: use the ones your account has.

yaptax ships no prices on purpose (they change); the router refuses to start while a price is 0.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    model: str
    base_url: str
    api_key_env: str | None
    tokenizer: str
    provider: str = "openai"
    note: str = ""


PRESETS = {p.key: p for p in [
    Preset("openai", "OpenAI (ChatGPT models)", "gpt-4o", "https://api.openai.com/v1", "OPENAI_API_KEY", "o200k"),
    Preset("claude", "Anthropic Claude", "claude-opus-5-5", "https://api.anthropic.com", "ANTHROPIC_API_KEY",
           "claude", provider="anthropic",
           note="needs pip install 'yaptax[claude]'; measure token_ratios with --tokenizers o200k,claude"),
    Preset("gemini", "Google Gemini", "gemini-2.5-flash", "https://generativelanguage.googleapis.com/v1beta/openai",
           "GEMINI_API_KEY", "gemini", note="Google's OpenAI-compatible endpoint; measure token_ratios with "
                                            "--tokenizers o200k,gemini"),
    Preset("deepseek", "DeepSeek", "deepseek-chat", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-v3"),
    Preset("mistral", "Mistral", "open-mistral-nemo", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", "mistral-nemo"),
    Preset("openrouter", "OpenRouter (many models, one key)", "qwen/qwen3-8b", "https://openrouter.ai/api/v1",
           "OPENROUTER_API_KEY", "qwen3", note="set tokenizer to match the model you pick"),
    Preset("ollama", "Ollama (local, free)", "qwen3", "http://localhost:11434/v1", None, "qwen3",
           note="price = your own cost per 1M tokens"),
]}
ALIASES = {"anthropic": "claude", "chatgpt": "openai", "gpt": "openai", "google": "gemini"}


def resolve(name: str) -> Preset:
    key = ALIASES.get(name.strip().lower(), name.strip().lower())
    if key not in PRESETS:
        raise KeyError(f"unknown provider '{name}'. Choose from: {', '.join(PRESETS)}")
    return PRESETS[key]


def table() -> str:
    rows = [["Name", "Provider", "Example model", "Key variable", "Tokenizer"]]
    rows += [[p.key, p.label, p.model, p.api_key_env or "-", p.tokenizer] for p in PRESETS.values()]
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    lines.append("")
    lines.append("Write a starter router config:  yaptax providers --config openai,claude,gemini --out router.toml")
    return "\n".join(lines)


def router_toml(names: list[str]) -> str:
    chosen = [resolve(n) for n in names]
    if not chosen:
        raise KeyError("--config needs at least one provider")
    out = [
        "# yaptax router config, written by `yaptax providers`. Run:  yaptax router --config router.toml",
        "# Then point any OpenAI client at http://127.0.0.1:8787/v1 with model=\"yaptax-auto\".",
        "#",
        "# 1. Set each price from the provider's pricing page (USD per 1M tokens). The router won't start at 0.",
        "# 2. Put each key in the environment variable named by api_key_env. Never put a key in this file.",
        "# 3. Check the model ids: these are examples.",
        "",
        f'baseline = "{chosen[0].key}"      # what you use today; savings are measured against it',
        "expected_output_tokens = 300   # typical answer length in English tokens; only used to rank models",
        "slim = true                    # cut wasted tokens (escaped JSON, invisible characters, extra spaces)",
        'database = "yaptax-router.db"  # request log (no prompt or answer text is stored)',
    ]
    for p in chosen:
        out += ["", "[[models]]", f'name = "{p.key}"', f'upstream_model = "{p.model}"', f'base_url = "{p.base_url}"']
        if p.provider != "openai":
            out.append(f'provider = "{p.provider}"')
        if p.api_key_env:
            out.append(f'api_key_env = "{p.api_key_env}"')
        out += [f'tokenizer = "{p.tokenizer}"', "input_per_million = 0.0    # set from the pricing page",
                "output_per_million = 0.0   # set from the pricing page"]
        if p.provider == "anthropic":
            out.append("prompt_cache = true        # Claude bills a repeated request start at its cached rate")
        if p.tokenizer in ("claude", "gemini"):
            out.append(f"# token_ratios = {{ hin_Deva = 1.0 }}  # from: yaptax measure prompts.jsonl --tokenizers "
                       f"o200k,{p.tokenizer} --router-ratios")
        if p.note:
            out.append(f"# {p.note}")
    out += ["", "# Per-language rules, ideally from `yaptax quality`. Without rules, every model is allowed.",
            "# [languages.hin_Deva]", f'# allow = ["{chosen[0].key}"]', ""]
    return "\n".join(out)
