"""Shared Playwright + Streamlit + FastAPI helpers for real browser E2E tests."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any

import httpx
from playwright.sync_api import Locator, Page, expect


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_http(url: str, *, timeout_s: float = 45.0) -> None:
    deadline = time.time() + timeout_s
    last_err: str | None = None
    while time.time() < deadline:
        try:
            resp = httpx.get(url, timeout=3.0)
            if resp.status_code < 500:
                return
            last_err = f"status={resp.status_code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.4)
    raise RuntimeError(f"Timed out waiting for {url}: {last_err}")


def start_uvicorn_server(
    *,
    port: int,
    extra_env: dict[str, str],
) -> subprocess.Popen[str]:
    env = os.environ.copy()
    env.update(extra_env)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.api.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        env=env,
    )
    wait_for_http(f"http://127.0.0.1:{port}/health/live", timeout_s=45.0)
    return proc


def start_streamlit_server(
    *,
    port: int,
    api_base_url: str,
    wait_api_health: bool = True,
) -> subprocess.Popen[str]:
    env = os.environ.copy()
    env["VIRA_API_BASE_URL"] = api_base_url
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.address",
            "127.0.0.1",
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        env=env,
    )
    wait_for_http(f"http://127.0.0.1:{port}/_stcore/health", timeout_s=45.0)
    if wait_api_health:
        wait_for_http(f"{api_base_url.rstrip('/')}/health/live", timeout_s=20.0)
    return proc


def stop_process(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def wait_streamlit_idle(page: Page, *, timeout_ms: int = 20000) -> None:
    """Wait until Streamlit finishes initial load and any active script rerun."""
    expect(page.locator('[data-testid="stAppViewContainer"]')).to_be_visible(timeout=timeout_ms)
    running = page.locator('[data-testid="stStatusWidget"]')
    if running.count() > 0:
        expect(running).to_be_hidden(timeout=timeout_ms)


def capture_screenshot(page: Page, default_dir: Path, name: str) -> Path:
    target_dir = Path(os.getenv("VIRA_E2E_SCREENSHOT_DIR") or default_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out = target_dir / f"{name}.png"
    page.screenshot(path=str(out), full_page=True)
    return out


def ui_login(page: Page, token: str) -> None:
    wait_streamlit_idle(page)
    tok_input = page.get_by_label("Development Bearer Token")
    expect(tok_input).to_be_visible(timeout=15000)
    tok_input.fill(token)
    page.get_by_role("button", name="Sign In").click()
    wait_streamlit_idle(page)


def ui_logout(page: Page) -> None:
    sign_out = page.get_by_role("button", name="Sign Out")
    if sign_out.count() > 0 and sign_out.first.is_visible():
        sign_out.first.click()
        wait_streamlit_idle(page)
        expect(page.get_by_label("Development Bearer Token")).to_be_visible(timeout=15000)


def select_streamlit_option(page: Page, label_substring: str, option_text: str) -> None:
    """Select an option inside a Streamlit `st.selectbox` reliably via ARIA combobox."""
    combo = page.get_by_role("combobox", name=label_substring).first
    expect(combo).to_be_visible(timeout=20000)
    combo.scroll_into_view_if_needed()
    combo.click()
    option = page.get_by_role("option", name=option_text, exact=True).first
    if not option.is_visible():
        wait_streamlit_idle(page)
        combo.scroll_into_view_if_needed()
        combo.click()
    expect(option).to_be_visible(timeout=10000)
    option.click()
    wait_streamlit_idle(page)


def fill_number_input(page: Page, label: str, value: Any) -> Locator:
    loc = page.get_by_label(label, exact=True).first
    expect(loc).to_be_visible(timeout=15000)
    loc.focus()
    loc.fill(str(value))
    loc.press("Tab")
    return loc
