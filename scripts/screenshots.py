"""Regenerate the README screenshots from `archlens demo` (no torch or GPU needed).

    uv run --with playwright python scripts/screenshots.py [--chrome /usr/bin/google-chrome-stable]

Without --chrome, run `uv run --with playwright playwright install chromium` once first.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
PORT = 8791
URL = f"http://127.0.0.1:{PORT}/"


def wait_up(timeout: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(URL + "api/meta", timeout=2)
            return
        except OSError:
            time.sleep(0.3)
    raise SystemExit("archlens demo did not start")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", help="use an installed Chrome/Chromium instead of Playwright's")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen([sys.executable, "-m", "archlens", "demo", "--no-browser", "--port", str(PORT)],
                              cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_up()
        with sync_playwright() as pw:
            b = pw.chromium.launch(executable_path=args.chrome, headless=True) if args.chrome else pw.chromium.launch()
            page = b.new_page(viewport={"width": 1440, "height": 880}, device_scale_factor=1.5)

            def shot(name: str) -> None:
                time.sleep(0.8)
                page.screenshot(path=str(OUT / f"{name}.png"))
                print("wrote", OUT / f"{name}.png")

            page.goto(URL + "#tab=inspect")
            page.wait_for_selector(".react-flow__node")
            ids = page.locator("header select.select option").evaluate_all("os => os.map(o => o.value)")
            report_id = next(i for i in ids if "archlens" in i)
            # 1. live repo: static graph + diagnostics
            page.select_option("header select.select", "buggy-cnn")
            page.wait_for_selector(".react-flow__node")
            page.click(".side-tabs button:has-text('Issues')")
            shot("inspect")
            # 2. the 4-tier report: measured latency heatmap
            page.select_option("header select.select", report_id)
            page.wait_for_selector("header .badge:has-text('report')")
            page.select_option(".toolbar select", "latency")
            page.click(".react-flow__node:has-text('MultiheadAttention') >> nth=0")
            page.click(".side-tabs button:has-text('Details')")
            shot("latency-heatmap")
            # 3. Lab: Remap Workbench and profiling
            page.click(".tabs button:has-text('Lab')")
            page.wait_for_selector(".lab-card")
            shot("lab-weights")
            page.click(".lab-tabs button:has-text('Profile')")
            page.wait_for_selector(".lab-card h3:has-text('Latency')")
            shot("lab-profile")
            # 4. Paper Studio
            page.click(".tabs button:has-text('Paper Studio')")
            page.wait_for_selector("svg")
            shot("paper-studio")
            # 5. Edit page on the live example
            page.select_option("header select.select", "mini-dit")
            page.click(".tabs button:has-text('Edit')")
            page.wait_for_selector(".palette .pal-item")
            shot("edit")
            # 6. training recipe with the analytical LR curve
            page.click(".tabs button:has-text('Inspect')")
            page.wait_for_selector(".react-flow__node")
            page.click(".side-tabs button:has-text('Recipe')")
            shot("recipe")
            # 7. roofline on the report (needs Tier 2 data)
            page.select_option("header select.select", report_id)
            page.wait_for_selector("header .badge:has-text('report')")
            page.click(".side-tabs button:has-text('Roofline')")
            shot("roofline")
            # 8. start from scratch: dialog, builder, generated code
            page.evaluate("localStorage.removeItem('archlens.builder.draft')")
            page.click("header button:has-text('New model')")
            page.wait_for_selector(".new-model .nm-card")
            page.fill(".new-model input[aria-label='Model name']", "TinyGPT")
            page.click(".nm-card:has-text('GPT-style decoder')")
            shot("new-model")
            page.click("button:has-text('Start building')")
            page.wait_for_selector(".bld-bar .badge.ok")
            page.click(".bld-card:has-text('Transformer block')")
            shot("builder")
            page.click(".bld-side .side-tabs button:has-text('Code')")
            page.wait_for_selector(".bld-code pre")
            shot("builder-code")
            # 9. dark theme
            page.evaluate("localStorage.setItem('archlens.theme', 'dark')")
            page.goto(URL + "#tab=inspect")
            page.reload()
            page.wait_for_selector(".react-flow__node")
            page.select_option("header select.select", report_id)
            page.wait_for_selector("header .badge:has-text('report')")
            page.select_option(".toolbar select", "latency")
            shot("dark")
            page.evaluate("localStorage.removeItem('archlens.theme')")
            b.close()
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    main()
