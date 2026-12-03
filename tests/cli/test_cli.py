import json
import re
import sys

import pytest
from typer.testing import CliRunner

from archlens.cli import app
from archlens.config import Settings, global_config_path, load_settings, write_config

pytestmark = pytest.mark.notorch
runner = CliRunner()


def test_init_non_interactive_tier1_writes_valid_config():
    res = runner.invoke(app, ["init", "--non-interactive", "--tier", "1"])
    assert res.exit_code == 0, res.output
    path = global_config_path()
    assert path.is_file()
    s = load_settings()
    assert s.environment.mode == "static_only" and s.environment.python_path == ""
    assert "# ArchLens global configuration" in path.read_text(encoding="utf-8")  # template comments kept


def test_config_precedence_cli_over_repo_over_global(tmp_path):
    write_config(global_config_path(), {"defaults": {"paper_theme": "grayscale", "device": "cpu"}})
    (tmp_path / ".archlens.toml").write_text('[defaults]\npaper_theme = "okabe_ito"\n')
    s = load_settings(tmp_path)
    assert s.defaults.paper_theme == "okabe_ito" and s.defaults.device == "cpu"
    s = load_settings(tmp_path, {"defaults": {"paper_theme": "neurips_pastel"}})
    assert s.defaults.paper_theme == "neurips_pastel"
    assert s.sources[-1] == "cli"


def test_write_config_preserves_user_comments():
    p = global_config_path()
    p.parent.mkdir(parents=True)
    p.write_text('# my note\n[environment]\nmode = "auto"  # keep me\n')
    write_config(p, {"environment": {"python_path": "/x/python"}})
    text = p.read_text(encoding="utf-8")
    assert "# my note" in text and "# keep me" in text and "/x/python" in text


def test_config_venv_links_interpreter_and_requires_torch():
    # The test interpreter has no torch -> linking it must be refused with a clear message.
    res = runner.invoke(app, ["config", "--venv", sys.executable])
    assert res.exit_code != 0
    # The error is drawn in a box wrapped to the terminal width (a long Windows path splits the
    # phrase across lines), so compare the words with colour codes, borders and wrapping removed.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert "no torch" in " ".join(re.sub(r"[│╭╮╰╯─┌┐└┘]", " ", plain).split())


def test_inspect_json_stdout(examples):
    res = runner.invoke(app, ["inspect", str(examples / "buggy_cnn"), "--json", "-", "--tier", "1"])
    assert res.exit_code == 0, res.output
    ir = json.loads(res.stdout)
    assert ir["model_meta"]["class_name"] == "BuggyCNN"
    assert any(d["code"] == "UNUSED_LAYER" for d in ir["diagnostics"])


def test_inspect_summary_and_tier_fallback_banner(examples):
    res = runner.invoke(app, ["inspect", str(examples / "mini_dit"), "--tier", "2", "--non-interactive", "--no-serve"])
    assert res.exit_code == 0, res.output
    assert "MiniDiT" in res.output and "TIER_UNAVAILABLE" in res.output


def test_inspect_bad_entry_exits_2(examples):
    res = runner.invoke(app, ["inspect", str(examples / "mini_dit"), "--entry", "model.py:Nope", "--non-interactive"])
    assert res.exit_code == 2


def test_schema_dump(tmp_path):
    res = runner.invoke(app, ["schema", "dump", "--out", str(tmp_path)])
    assert res.exit_code == 0
    sch = json.loads((tmp_path / "arch_ir.schema.json").read_text(encoding="utf-8"))
    assert sch["title"] == "ArchIR"


def test_settings_defaults():
    s = Settings()
    assert s.security.allow_unsafe_pickle is False and s.defaults.cache_dir == ".archlens/cache"
