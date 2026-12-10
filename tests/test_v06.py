"""0.6: yaptax inside the Claude app, without an API key (MCP server and Claude Skill)."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from yaptax import __version__, mcp_server, skill
from yaptax.cli import main

HINDI = "मेरा ऑर्डर कहाँ है? मुझे अपने पैसे वापस चाहिए।"
ROOT = Path(__file__).resolve().parents[1]


def test_measure_text_scores_hindi():
    out = mcp_server.measure_text(HINDI)
    assert out["languages"][0]["code"] == "hin_Deva"
    assert out["tokenizers"]["o200k"]["tokens"] > 0
    assert out["tokenizers"]["o200k"]["extra_tokens"] > 0
    assert "language tax" in out["headline"]
    assert out["notes"]


def test_measure_text_rejects_empty_and_takes_a_language():
    with pytest.raises(ValueError):
        mcp_server.measure_text("   ")
    out = mcp_server.measure_text("Hola, ¿dónde está mi pedido?", language="es")
    assert out["languages"][0]["code"] == "spa_Latn"
    assert out["languages"][0]["detected_by"] == "given"


def test_slim_prompt_is_lossless_and_saves_tokens():
    text = 'Reply using this data: {"name": "\\u0930\\u093e\\u092e", "city":   "\\u0926\\u093f\\u0932\\u094d\\u0932\\u0940"}'
    out = mcp_server.slim_prompt(text)
    assert out["changed"] and out["tokens_saved"] > 0
    assert "राम" in out["slimmed"] and "दिल्ली" in out["slimmed"]
    assert out["tokens_after"] < out["tokens_before"]


def test_language_ratios_sorted_and_never_recommends_legacy_tokenizers():
    out = mcp_server.language_ratios("Tamil")
    ratios = [r["ratio_vs_english"] for r in out["tokenizers"]]
    assert out["code"] == "tam_Taml" and ratios == sorted(ratios)
    best = out["fewest_tokens_in_use_today"]
    assert best not in mcp_server.LEGACY
    assert best == next(r["tokenizer"] for r in out["tokenizers"] if r["in_use_today"])


def test_slim_keeps_the_space_before_embedded_json():
    from yaptax.slim import slim_text

    assert slim_text('Use: {"a": 1}') == 'Use: {"a":1}'
    assert slim_text('Use:     {"a": 1}   then   go') == 'Use: {"a":1} then go'
    assert slim_text('trailing   \n{"a": 1}') == 'trailing\n{"a":1}'


def test_measure_file(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text("\n".join(json.dumps({"text": t}) for t in [HINDI, "Where is my order?", HINDI]) + "\n",
                 encoding="utf-8")
    out = mcp_server.measure_file(str(f))
    codes = {r["code"]: r["records"] for r in out["languages"]}
    assert codes["hin_Deva"] == 2 and codes["eng_Latn"] == 1
    with pytest.raises(FileNotFoundError):
        mcp_server.measure_file(str(tmp_path / "missing.jsonl"))


def test_install_into_new_and_existing_claude_desktop_config(tmp_path):
    cfg = tmp_path / "Claude" / "claude_desktop_config.json"
    path, backed_up = mcp_server.install_claude_desktop(cfg)
    assert not backed_up
    entry = json.loads(cfg.read_text(encoding="utf-8"))["mcpServers"]["yaptax"]
    assert entry["args"] == ["-m", "yaptax", "mcp"] and Path(entry["command"]).exists()

    cfg.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}, "theme": "dark"}), encoding="utf-8")
    _, backed_up = mcp_server.install_claude_desktop(cfg)
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert backed_up and cfg.with_name(cfg.name + ".bak").exists()
    assert set(data["mcpServers"]) == {"other", "yaptax"} and data["theme"] == "dark"


def test_finds_moved_windows_config(tmp_path, monkeypatch):
    """The Store build of Claude Desktop keeps its data in Local/Claude-Data/<folder>, marked from the old place."""
    monkeypatch.setattr(sys, "platform", "win32")
    roaming, local = tmp_path / "Roaming", tmp_path / "Local"
    monkeypatch.setenv("APPDATA", str(roaming))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    assert mcp_server.claude_desktop_config_path() == roaming / "Claude" / "claude_desktop_config.json"
    (roaming / "Claude").mkdir(parents=True)
    (roaming / "Claude" / ".user-data-left.claude_abc").write_text("")
    (local / "Claude-Data" / "claude_abc").mkdir(parents=True)
    assert mcp_server.claude_desktop_config_path() == local / "Claude-Data" / "claude_abc" / "claude_desktop_config.json"


def test_install_refuses_broken_config(tmp_path):
    cfg = tmp_path / "claude_desktop_config.json"
    cfg.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        mcp_server.install_claude_desktop(cfg)
    assert cfg.read_text(encoding="utf-8") == "{not json"  # untouched


def test_cli_mcp_config_and_install(tmp_path, capsys):
    assert main(["mcp", "config"]) == 0
    assert json.loads(capsys.readouterr().out)["mcpServers"]["yaptax"]["args"][-1] == "mcp"
    cfg = tmp_path / "c.json"
    assert main(["mcp", "install", "--config-path", str(cfg)]) == 0
    assert "yaptax" in json.loads(cfg.read_text(encoding="utf-8"))["mcpServers"]


def test_server_lists_four_tools():
    pytest.importorskip("mcp")
    server = mcp_server.build_server()
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"measure_text", "measure_file", "slim_prompt", "language_ratios", "language_tax_report"}


def test_real_mcp_client_over_stdio(tmp_path):
    """Start `python -m yaptax mcp` the way Claude Desktop does and call a tool through the MCP protocol."""
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {**os.environ, "YAPTAX_TELEMETRY": "0", "PYTHONPATH": str(ROOT / "src")}
    params = StdioServerParameters(command=sys.executable, args=["-m", "yaptax", "mcp"], env=env)

    async def run():
        with open(tmp_path / "server.log", "w", encoding="utf-8") as errlog:
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    return await session.call_tool("measure_text", {"text": HINDI})

    res = asyncio.run(asyncio.wait_for(run(), 60))
    assert not getattr(res, "is_error", getattr(res, "isError", False))
    body = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)         or json.loads(res.content[0].text)
    body = body.get("result", body)
    assert body["languages"][0]["code"] == "hin_Deva"


def test_skill_zip_runs_on_its_own(tmp_path):
    out = skill.build(tmp_path / "yaptax-skill.zip")
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        assert {"yaptax/SKILL.md", "yaptax/scripts/run.py", "yaptax/scripts/yaptax/cli.py",
                "yaptax/scripts/yaptax/data/index-v0.json"} <= names
        md = z.read("yaptax/SKILL.md").decode("utf-8")
        assert md.startswith("---\nname: yaptax\ndescription: ") and __version__ in md
        o200k = z.read("yaptax/scripts/tiktoken_cache/" + hashlib.sha1(skill.ENCODINGS["o200k_base"].encode()).hexdigest())
        assert hashlib.sha256(o200k).hexdigest() == "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
        assert not any("__pycache__" in n for n in names)
        z.extractall(tmp_path / "x")
    # Run the bundled copy, not the installed one, from an unrelated folder.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TIKTOKEN_CACHE_DIR")}
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([sys.executable, str(tmp_path / "x/yaptax/scripts/run.py"), "measure", "--text", HINDI],
                       capture_output=True, text=True, encoding="utf-8", env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "Hindi" in r.stdout
