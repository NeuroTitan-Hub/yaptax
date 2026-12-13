# Contributing to yaptax

Thank you for helping. yaptax measures the language tax in AI prompts: the extra tokens a language needs for the same meaning. Small fixes, wrong-number reports and language requests are all welcome.

## Set up

```
git clone https://github.com/NeuroTitan-Hub/yaptax
cd yaptax
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[test]"
pytest
```

Python 3.10 or newer. Some tests and commands need the Hugging Face or tiktoken hosts; if you are offline, say so in your pull request.

## Before you open a pull request

- Open an issue first for anything larger than a small fix, so we agree on it before you spend time.
- Keep a pull request to one change.
- Add or update a test for any change in behaviour. Run `pytest`.
- Never put real customer prompts, names, emails, keys or passwords in a test, an example or an issue. Use made-up text.
- Do not change numbers in `src/yaptax/data/index-v0.json` by hand. The Index comes from the FLORES-200 measurements in [Sentence-cost-in-Electron](https://github.com/NeuroTitan-Hub/Sentence-cost-in-Electron). If a number looks wrong, use the "Wrong number" issue form.
- If you change a command or an option, update the README in the same pull request.

## Reporting problems

Use the issue forms: bug, wrong number, or language request. Do not paste private prompts into an issue. Issues are public.

## Writing style

Plain words, short sentences. Say what you did not run or did not check.

## Licence

By contributing you agree your work is released under the MIT licence of this repository.
