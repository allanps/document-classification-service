"""Capture demo UI screenshots for presentation docs. Requires demo server on :8000."""

from __future__ import annotations

import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://localhost:8000"
REPO = Path(__file__).resolve().parents[1]
WALK = REPO.parent / "presentation" / "walk-assets"
FRONTEND_DOCS = REPO / "frontend" / "docs"

SHOTS = [
    "walk-01-console-landing.png",
    "walk-02-login.png",
    "walk-03-classify-space.png",
    "walk-04-classify-ood.png",
    "walk-05-explain-ood.png",
    "walk-06-swagger.png",
]


def main() -> None:
    WALK.mkdir(parents=True, exist_ok=True)
    FRONTEND_DOCS.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(BASE, wait_until="networkidle")

        page.screenshot(path=WALK / SHOTS[0], full_page=True)

        page.get_by_role("button", name="Classify").click()
        page.wait_for_timeout(400)
        page.screenshot(path=WALK / SHOTS[1], full_page=True)

        page.get_by_label("Username").fill("demo")
        page.get_by_label("Password").fill("demo")
        page.get_by_role("button", name="Get token").click()
        page.wait_for_timeout(500)

        page.get_by_role("button", name="Space").click()
        page.get_by_role("button", name="Classify").click()
        page.wait_for_timeout(600)
        page.screenshot(path=WALK / SHOTS[2], full_page=True)

        page.get_by_role("button", name="Out of distribution").click()
        page.get_by_role("button", name="Classify").click()
        page.wait_for_timeout(600)
        page.screenshot(path=WALK / SHOTS[3], full_page=True)

        page.get_by_role("button", name="Explain").click()
        page.wait_for_timeout(600)
        page.screenshot(path=WALK / SHOTS[4], full_page=True)

        page.goto(f"{BASE}/docs", wait_until="networkidle")
        page.wait_for_timeout(800)
        page.screenshot(path=WALK / SHOTS[5], full_page=True)

        browser.close()

    copies = {
        "walk-03-classify-space.png": "demo-classify-space.png",
        "walk-04-classify-ood.png": "demo-classify-ood.png",
        "walk-05-explain-ood.png": "demo-explain-ood.png",
    }
    for src, dest in copies.items():
        shutil.copy2(WALK / src, FRONTEND_DOCS / dest)

    print(f"Saved {len(SHOTS)} screenshots to {WALK}")


if __name__ == "__main__":
    main()
