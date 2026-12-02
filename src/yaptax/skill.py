"""`yaptax skill`: build a Claude Skill (.zip) so yaptax works inside the Claude app (claude.ai on the web,
desktop and mobile) with no API key and nothing installed on your computer.

Upload the zip in Claude: Settings > Capabilities > Skills > Upload skill (code execution must be on). Claude then
runs yaptax in its own sandbox when you ask about tokens, language tax or slimming a prompt.

The zip carries yaptax itself and the GPT tokenizer files, because the sandbox may not be allowed to download
them. It only needs `tiktoken`, which the sandbox installs from PyPI if it is missing.
"""

from __future__ import annotations

import hashlib
import zipfile
from importlib import resources
from pathlib import Path

from . import __version__

ENCODINGS = {
    "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
    "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
}

SKILL_MD = """---
name: yaptax
description: Count the tokens a prompt or text costs on GPT tokenizers, show how many are "language tax" (extra tokens a non-English language costs for the same meaning as English, e.g. Hindi, Tamil, Bengali, Arabic), shorten prompts without changing their meaning, and compare tokenizers for any of 204 languages. Use when the user asks how many tokens something costs, why their language costs more, to slim or compress a prompt or system prompt, to cut LLM API cost for a multilingual app, or which model needs the fewest tokens for a language.
---

# yaptax: measure and cut the language tax

yaptax {version} is bundled in `scripts/`. Run it with Python from this skill's folder; it needs no API key and
works offline once `tiktoken` is importable (the script installs it with pip if needed).

```bash
python scripts/run.py measure --text "TEXT"            # tokens, language, language-tax share
python scripts/run.py measure --text "TEXT" --lang ta  # force the language (code or name)
python scripts/run.py slim --text "TEXT"               # how many tokens slimming saves
python scripts/run.py ratios Tamil                     # one language on every tokenizer in the Index
python scripts/run.py measure FILE                     # a file of prompts: .jsonl .json .csv .tsv or text
python scripts/run.py check FILE --spend 2000          # short markdown cost report (spend = monthly API spend)
python scripts/run.py slim FILE --out slim.jsonl       # a slimmed copy of a file
```

## How to work

1. For a short single-line text, pass it with `--text` (quote it). For anything long, multi-line, or containing
   quotes, first write it to a file (for example `/tmp/prompt.txt`, one prompt per line, or a .json/.jsonl of
   records) and pass the file path instead.
2. If the user uploaded a file of prompts, pass its path to `measure`, `check` or `slim`.
3. To give the user the slimmed text itself, write the text to a .txt file, run
   `python scripts/run.py slim /tmp/prompt.txt --out /tmp/prompt.slim.txt`, and show or attach the new file.
   Slimming is lossless: it unescapes and compacts JSON, removes invisible characters, normalises Unicode and
   collapses extra spaces (never inside code fences). It never rewrites words.
4. Report the numbers as yaptax prints them, and pass on its notes: the language may be guessed from the script,
   and English equivalents are Language Cost Index averages, so a single text can differ.

## What the numbers mean

- `o200k` is the tokenizer of GPT-4o, GPT-4.1, GPT-5 and o3; `cl100k` of GPT-4 and GPT-3.5. Counts on them are exact.
- "Extra" / "language tax" = tokens beyond what the same meaning costs in English, from the Language Cost Index
  (1,012 FLORES-200 sentences per language, https://neurotitan.in/cost).
- Claude's and Gemini's tokenizers are not public. Exact counts for them need the user's own API key and the full
  yaptax on their computer (`pip install "yaptax[claude]"`, then `--tokenizers o200k,claude,gemini`); do not
  invent Claude or Gemini counts.
- Fewer tokens is not automatically cheaper: prices per token and answer quality differ between models.

More: https://github.com/NeuroTitan-Hub/yaptax
"""

RUN_PY = '''"""Run the bundled yaptax. Usage: python scripts/run.py <command> [options]"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.join(HERE, "tiktoken_cache"))  # bundled tokenizer files
os.environ.setdefault("YAPTAX_TELEMETRY", "0")  # never sends anything from the sandbox
sys.path.insert(0, HERE)

try:
    import tiktoken  # noqa: F401
except ImportError:
    pip = [sys.executable, "-m", "pip", "install", "-q", "tiktoken>=0.7"]
    if subprocess.call(pip) != 0 and subprocess.call(pip + ["--break-system-packages"]) != 0:
        sys.exit("yaptax: could not install tiktoken (pip install tiktoken). Is package installation allowed?")

from yaptax.cli import main  # noqa: E402

sys.exit(main())
'''


def _cache_name(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()  # the file name tiktoken looks for in TIKTOKEN_CACHE_DIR


def _package_files():
    root = resources.files("yaptax")

    def walk(node, rel: str):
        for child in node.iterdir():
            name = child.name
            if name == "__pycache__" or name.endswith((".pyc", ".pyo")):
                continue
            path = f"{rel}/{name}"
            if child.is_dir():
                yield from walk(child, path)
            else:
                yield path, child.read_bytes()

    yield from walk(root, "yaptax")


def build(out: str | Path = "yaptax-skill.zip") -> Path:
    from tiktoken.load import read_file_cached

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("yaptax/SKILL.md", SKILL_MD.replace("{version}", __version__))
        z.writestr("yaptax/scripts/run.py", RUN_PY)
        for rel, data in _package_files():
            z.writestr(f"yaptax/scripts/{rel}", data)
        for url in ENCODINGS.values():
            z.writestr(f"yaptax/scripts/tiktoken_cache/{_cache_name(url)}", read_file_cached(url))
    return out
