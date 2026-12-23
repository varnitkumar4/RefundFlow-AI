"""Playwright Chromium browser fixture without requiring external pytest-playwright plugins."""

from collections.abc import Iterator

from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright
import pytest


@pytest.fixture(scope="module")
def _playwright_browser() -> Iterator[Browser]:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture
def page(_playwright_browser: Browser) -> Iterator[Page]:
    context: BrowserContext = _playwright_browser.new_context(
        viewport={"width": 1440, "height": 960}
    )
    pg = context.new_page()
    try:
        yield pg
    finally:
        pg.close()
        context.close()
