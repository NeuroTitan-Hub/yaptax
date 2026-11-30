"""Token counters. OpenAI's tokenizers come from tiktoken. Open-model tokenizers are optional:
they need `pip install yaptax[hf]` and are fetched from Hugging Face at the exact revisions
the Index was measured with, so your counts and the Index use the same files.

Claude and Gemini do not publish their tokenizers, so `claude` and `gemini` count through the providers'
own free token-counting endpoints, with your key. That sends the text being counted to that provider (the
same provider you would send it to anyway); everything else in yaptax stays on your machine.

    claude                 Claude (default model claude-opus-5-5); claude:<model id> for another model
                           needs `pip install yaptax[claude]` and ANTHROPIC_API_KEY (or an `ant auth login` profile)
    gemini                 Gemini (default model gemini-2.5-flash); gemini:<model id> for another model
                           needs GEMINI_API_KEY (or GOOGLE_API_KEY)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from functools import lru_cache
from typing import Callable

TIKTOKEN = {"o200k": "o200k_base", "cl100k": "cl100k_base", "gpt2": "gpt2"}

# Same repositories and revisions as the Index (post 1, m1/run_info.json).
HF = {
    "qwen3": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "deepseek-v3": ("deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb"),
    "mistral-nemo": ("mistralai/Mistral-Nemo-Instruct-2407", "04d8a90549d23fc6bd7f642064003592df51e9b3"),
    "bloom": ("bigscience/bloom", "7f10a99ce7c08f03c7719a586cb2cbda1433ac05"),
}

API = {"claude": "claude-opus-5-5", "gemini": "gemini-2.5-flash"}  # family -> default model

AVAILABLE = [*TIKTOKEN, *HF, *API, "utf8-bytes"]
DEFAULT = ["o200k", "cl100k"]


class TokenizerUnavailable(RuntimeError):
    pass


def split_api(tok_id: str) -> tuple[str, str] | None:
    """('claude', 'claude-opus-5-5') for 'claude' or 'claude:claude-opus-5-5'; None for local tokenizers."""
    family, _, model = tok_id.partition(":")
    if family in API:
        return family, model or API[family]
    return None


def is_api(tok_id: str) -> bool:
    return split_api(tok_id) is not None


def _with_overhead_removed(count_raw: Callable[[str], int]) -> Callable[[str], int]:
    """Provider counts include a few framing tokens per message; measure them once and subtract."""
    overhead = max(0, count_raw("a") - 1)

    def count(s: str) -> int:
        if not s.strip():
            return 0
        return max(0, count_raw(s) - overhead)

    return count


def _retry(fn: Callable[[], int], is_rate_limit: Callable[[Exception], bool], tries: int = 5) -> int:
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - re-raised below unless it is a rate limit
            if i + 1 == tries or not is_rate_limit(e):
                raise
            time.sleep(min(2 ** i, 20))
    raise AssertionError("unreachable")


def _claude(model: str) -> Callable[[str], int]:
    try:
        import anthropic
    except ImportError as e:
        raise TokenizerUnavailable("claude needs: pip install 'yaptax[claude]'") from e
    try:
        client = anthropic.Anthropic()
    except Exception as e:  # noqa: BLE001 - no credentials, bad profile, ...
        raise TokenizerUnavailable(f"claude: could not set up the Anthropic client ({e}). "
                                   "Set ANTHROPIC_API_KEY or run `ant auth login`.") from e

    def raw(s: str) -> int:
        return _retry(
            lambda: client.messages.count_tokens(model=model, messages=[{"role": "user", "content": s}]).input_tokens,
            lambda e: isinstance(e, anthropic.RateLimitError),
        )

    try:
        return _with_overhead_removed(raw)
    except anthropic.AuthenticationError as e:
        raise TokenizerUnavailable("claude: the Anthropic key was refused. Check ANTHROPIC_API_KEY.") from e
    except anthropic.NotFoundError as e:
        raise TokenizerUnavailable(f"claude: unknown model {model!r}. Use claude:<model id>.") from e
    except anthropic.APIError as e:
        raise TokenizerUnavailable(f"claude: token counting failed: {e}") from e
    except Exception as e:  # noqa: BLE001 - missing credentials surface on the first call
        raise TokenizerUnavailable(f"claude: token counting failed ({e}). "
                                   "Set ANTHROPIC_API_KEY or run `ant auth login`.") from e


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:countTokens"


def _gemini(model: str) -> Callable[[str], int]:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise TokenizerUnavailable("gemini needs a key in GEMINI_API_KEY (or GOOGLE_API_KEY)")
    url = GEMINI_URL.format(model=model)

    def once(s: str) -> int:
        body = json.dumps({"contents": [{"role": "user", "parts": [{"text": s}]}]}).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(json.loads(r.read())["totalTokens"])

    def raw(s: str) -> int:
        return _retry(lambda: once(s), lambda e: isinstance(e, urllib.error.HTTPError) and e.code in (429, 503))

    try:
        return _with_overhead_removed(raw)
    except urllib.error.HTTPError as e:
        if e.code in (400, 401, 403):
            raise TokenizerUnavailable(f"gemini: request refused ({e.code}). Check the key and the model "
                                       f"name {model!r} (use gemini:<model id>).") from e
        if e.code == 404:
            raise TokenizerUnavailable(f"gemini: unknown model {model!r}. Use gemini:<model id>.") from e
        raise TokenizerUnavailable(f"gemini: token counting failed ({e.code})") from e
    except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
        raise TokenizerUnavailable(f"gemini: token counting failed: {e}") from e


@lru_cache(maxsize=None)
def counter(tok_id: str) -> Callable[[str], int]:
    if tok_id == "utf8-bytes":
        return lambda s: len(s.encode("utf-8"))
    if tok_id in TIKTOKEN:
        import tiktoken

        enc = tiktoken.get_encoding(TIKTOKEN[tok_id])
        return lambda s: len(enc.encode_ordinary(s))
    if tok_id in HF:
        try:
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
        except ImportError as e:
            raise TokenizerUnavailable(f"{tok_id} needs: pip install 'yaptax[hf]'") from e
        repo, rev = HF[tok_id]
        try:
            path = hf_hub_download(repo, "tokenizer.json", revision=rev)
        except Exception as e:  # gated repo, no network, ...
            raise TokenizerUnavailable(f"could not fetch {repo}@{rev[:8]}: {e}") from e
        tk = Tokenizer.from_file(path)
        return lambda s: len(tk.encode(s, add_special_tokens=False).ids)
    api = split_api(tok_id)
    if api:
        family, model = api
        return _claude(model) if family == "claude" else _gemini(model)
    raise TokenizerUnavailable(f"unknown tokenizer '{tok_id}'. Choose from: {', '.join(AVAILABLE)} "
                               "(claude and gemini also take :<model id>)")
