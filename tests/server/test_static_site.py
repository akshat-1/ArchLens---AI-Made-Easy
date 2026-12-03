"""`archlens view report.archlens --static site/`: a report as a static website."""

import json
from pathlib import Path

import pytest

from archlens.server import WEB_DIST, AppState, add_bundle
from archlens.static_site import StaticExportError, export_static, safe_name

pytestmark = pytest.mark.notorch
BUNDLE = Path(__file__).resolve().parents[2] / "examples" / "mini_dit.archlens"


@pytest.mark.skipif(not (WEB_DIST / "index.html").is_file(), reason="dashboard bundle not built")
def test_static_export_answers_every_read_only_view(tmp_path):
    state = AppState({}, read_only=True)
    p = add_bundle(state, BUNDLE, tmp_path / "src")
    out = tmp_path / "site"
    export_static(state, out)

    index = (out / "index.html").read_text(encoding="utf-8")
    assert "__ARCHLENS_STATIC__" in index and 'src="/assets/' not in index  # works under any sub-path
    meta = json.loads((out / "api" / "meta.json").read_text(encoding="utf-8"))
    assert meta["static"] and all(pr["root"] is None for pr in meta["projects"])  # no local paths leak
    d = out / "api" / "projects" / p.id
    ir = json.loads((d / "ir.json").read_text(encoding="utf-8"))
    assert ir["active_tiers"] == [1, 2, 3, 4] and ir["nodes"]
    src = json.loads((d / "files" / f"{safe_name('model.py')}.json").read_text(encoding="utf-8"))
    assert src["lines"] and src["spans"]
    roof = json.loads((d / "roofline" / "default.json").read_text(encoding="utf-8"))
    assert all((d / "roofline" / f"{safe_name(hw)}.json").is_file() for hw in roof["hardware_options"])
    assert (d / "export" / "macro-neurips_pastel-sans-TB-0-0.svg").read_bytes().lstrip().startswith(b"<")
    assert json.loads((d / "results" / "weights.json").read_text(encoding="utf-8"))["summary"]

    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "keep.txt").write_text("x")
    with pytest.raises(StaticExportError):  # never overwrite a folder that isn't an earlier export
        export_static(state, tmp_path / "other")
    export_static(state, out)  # re-exporting over an earlier export is fine
