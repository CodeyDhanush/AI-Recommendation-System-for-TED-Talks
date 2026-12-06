"""Live end-to-end pytest suite against the deployed Streamlit Community Cloud app."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
import requests
import websockets

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from conftest import get_live_app_url

pytestmark = pytest.mark.live

LIVE_URL = get_live_app_url()
SKIP_LIVE = os.environ.get("SKIP_LIVE_TESTS", "").strip().lower() in {"1", "true", "yes"}
CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
    shutil.which("chrome") or "",
]


def _find_chrome() -> str | None:
    for cand in CHROME_CANDIDATES:
        if cand and Path(cand).exists():
            return cand
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _LiveBrowser:
    """Minimal headless Chrome CDP wrapper operating inside Streamlit Cloud's app iframe."""

    def __init__(self, url: str, width: int = 1280, height: int = 800) -> None:
        chrome_bin = _find_chrome()
        if not chrome_bin:
            pytest.skip("Chrome/Chromium binary not found for live UI tests")
        self.url = url
        self.port = _free_port()
        self.prof_dir = tempfile.mkdtemp(prefix="ted_live_chrome_")
        self.proc = subprocess.Popen(
            [
                chrome_bin,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                f"--user-data-dir={self.prof_dir}",
                f"--remote-debugging-port={self.port}",
                f"--window-size={width},{height}",
                url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.ws_url = self._wait_for_page_ws()
        self._loop = asyncio.new_event_loop()
        self._ws = self._loop.run_until_complete(websockets.connect(self.ws_url, max_size=None))
        self._msg_id = 0

    def _wait_for_page_ws(self) -> str:
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                pages = json.loads(
                    urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json", timeout=1).read()
                )
                for p in pages:
                    if p.get("type") == "page" and p.get("webSocketDebuggerUrl"):
                        return p["webSocketDebuggerUrl"]
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("Chrome DevTools page target did not become ready")

    async def _cdp_async(self, method: str, params: dict | None = None):
        self._msg_id += 1
        mid = self._msg_id
        await self._ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(await self._ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error for {method}: {msg['error']}")
                return msg.get("result", {})

    def cdp(self, method: str, params: dict | None = None):
        return self._loop.run_until_complete(self._cdp_async(method, params))

    def eval_top(self, expr: str):
        res = self.cdp("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def eval_app(self, body_js: str):
        """Run JS inside the same-origin Streamlit Cloud app iframe with `d` as document."""
        wrapped = (
            "(() => {"
            "const f = document.querySelector('iframe[src*=\"/~/+/\"]');"
            "const d = f ? f.contentDocument : document;"
            "if (!d || !d.body) return null;"
            f"return (() => {{ {body_js} }})();"
            "})()"
        )
        return self.eval_top(wrapped)

    def wait_until(self, predicate, timeout: float = 25.0, poll: float = 0.4):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            last = predicate()
            if last:
                return last
            time.sleep(poll)
        raise TimeoutError(f"Condition not met within {timeout}s (last={last!r})")

    def wait_for_app_hydrated(self) -> None:
        self.wait_until(
            lambda: self.eval_app(
                "return Boolean(d.querySelector('[data-testid=\"stAppViewContainer\"]')) "
                "&& ((Boolean(d.querySelector('.st-key-login_ident_input input')) && Boolean(d.querySelector('a.google-oauth-btn'))) "
                "|| Boolean(d.querySelector('div.st-key-yt_topbar')));"
            ),
            timeout=40.0,
        )

    def click_app_selector(self, selector: str) -> None:
        ok = self.eval_app(
            f"const list = [...d.querySelectorAll({json.dumps(selector)})];"
            f"const el = list.find(x => !x.closest('[data-testid=\"stTooltipIcon\"]') "
            f"&& d.defaultView.getComputedStyle(x).display !== 'none' "
            f"&& x.getBoundingClientRect().height > 0) || list[0];"
            f"if (!el) return false;"
            f"if (d.defaultView.getComputedStyle(el).position !== 'fixed') {{"
            f"  el.scrollIntoView({{block: 'center', inline: 'nearest'}});"
            f"}}"
            f"el.focus?.();"
            f"el.click();"
            f"return true;"
        )
        assert ok, f"Selector not found for click: {selector}"

    def fill_app_input(self, selector: str, value: str) -> None:
        self.click_app_selector(selector)
        time.sleep(0.1)
        self.eval_app(
            f"const el = d.querySelector({json.dumps(selector)});"
            f"if (el) {{ el.focus(); el.select?.(); }}"
        )
        # Send Ctrl+A then Backspace cleanly, then insertText
        self.cdp("Input.dispatchKeyEvent", {"type": "keyDown", "key": "a", "code": "KeyA", "windowsVirtualKeyCode": 65, "modifiers": 2})
        self.cdp("Input.dispatchKeyEvent", {"type": "keyUp", "key": "a", "code": "KeyA", "windowsVirtualKeyCode": 65, "modifiers": 2})
        self.cdp("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Backspace", "code": "Backspace", "windowsVirtualKeyCode": 8})
        self.cdp("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Backspace", "code": "Backspace", "windowsVirtualKeyCode": 8})
        if value:
            self.cdp("Input.insertText", {"text": value})
        time.sleep(0.15)

    def set_viewport(self, width: int, height: int, mobile: bool = False) -> None:
        self.cdp(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": 3 if mobile else 1,
                "mobile": mobile,
            },
        )
        time.sleep(0.6)

    def close(self) -> None:
        try:
            self._loop.run_until_complete(self._ws.close())
        except Exception:
            pass
        try:
            self._loop.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=4)
        except Exception:
            self.proc.kill()
        shutil.rmtree(self.prof_dir, ignore_errors=True)


@pytest.fixture(scope="module")
def live_browser():
    if SKIP_LIVE:
        pytest.skip("SKIP_LIVE_TESTS is set")
    browser = _LiveBrowser(LIVE_URL, width=1280, height=800)
    try:
        browser.wait_for_app_hydrated()
        yield browser
    finally:
        browser.close()


def _ensure_signed_in_e2e_user(browser: _LiveBrowser) -> None:
    """Sign into the live app using a deterministic pytest account (registering if needed)."""
    already_in = browser.eval_app("return Boolean(d.querySelector('div.st-key-yt_topbar'));")
    if already_in:
        return

    e2e_user = "pytest_e2e_bot"
    e2e_email = "pytest_e2e_bot@example.com"
    e2e_pw = "PytestBot!2026"

    browser.fill_app_input(".st-key-login_ident_input input", e2e_user)
    browser.fill_app_input(".st-key-login_pw_input input", e2e_pw)
    browser.click_app_selector('.st-key-FormSubmitter-login_form-Sign-In button')

    # Wait briefly for successful login transition before falling back to Create Account
    try:
        browser.wait_until(
            lambda: browser.eval_app("return Boolean(d.querySelector('div.st-key-yt_topbar'));"),
            timeout=6.0,
        )
        return
    except TimeoutError:
        pass

    # Account may not exist in ephemeral container yet -> switch to Create Account tab
    browser.click_app_selector('[role="tab"]:nth-of-type(2)')
    browser.wait_until(
        lambda: browser.eval_app(
            "return Boolean(d.querySelector('div.st-key-yt_topbar')) "
            "|| Boolean(d.querySelector('.st-key-reg_user_input input'));"
        ),
        timeout=12.0,
    )
    if browser.eval_app("return Boolean(d.querySelector('div.st-key-yt_topbar'));"):
        return
    browser.fill_app_input(".st-key-reg_user_input input", e2e_user)
    browser.fill_app_input(".st-key-reg_email_input input", e2e_email)
    browser.fill_app_input(".st-key-reg_pw_input input", e2e_pw)
    browser.fill_app_input(".st-key-reg_pwc_input input", e2e_pw)
    browser.click_app_selector('.st-key-FormSubmitter-signup_form-Create-Account button')
    browser.wait_until(
        lambda: browser.eval_app("return Boolean(d.querySelector('div.st-key-yt_topbar'));"),
        timeout=25.0,
    )


def test_live_http_endpoints_healthy() -> None:
    """Verify the deployed Streamlit Cloud URL and runtime health endpoints return 200."""
    if SKIP_LIVE:
        pytest.skip("SKIP_LIVE_TESTS is set")
    for suffix in ("", "_stcore/health", "_stcore/host-config"):
        resp = requests.get(f"{LIVE_URL}{suffix}", timeout=20)
        assert resp.status_code == 200, f"{LIVE_URL}{suffix} returned {resp.status_code}"


def test_live_auth_screen_and_google_oauth_button(live_browser: _LiveBrowser) -> None:
    """Verify live Auth screen, Sign In/Create Account tabs, and Google OAuth2 link."""
    info = live_browser.eval_app(
        "const link = d.querySelector('a.google-oauth-btn');"
        "const tabs = [...d.querySelectorAll('[role=\"tab\"]')].map(t => t.innerText.trim());"
        "const exc = d.querySelectorAll('[data-testid=\"stException\"]').length;"
        "return {title: document.title, tabs, href: link ? link.href : null, target: link ? link.target : null, rel: link ? link.rel : null, exc};"
    )
    assert info is not None
    assert info["exc"] == 0
    assert "TEDTalks" in info["title"]
    assert len(info["tabs"]) == 2
    assert any("Sign In" in t for t in info["tabs"])
    assert any("Create Account" in t for t in info["tabs"])

    assert info["href"], "Continue with Google OAuth button was not rendered"
    assert info["target"] == "_blank"
    assert "noopener" in (info["rel"] or "")
    parsed = urlparse(info["href"])
    qs = parse_qs(parsed.query)
    assert parsed.netloc == "accounts.google.com"
    assert qs.get("code_challenge_method") == ["S256"]
    assert qs.get("redirect_uri", [""])[0].rstrip("/") == LIVE_URL.rstrip("/")


def test_live_invalid_login_shows_clean_error(live_browser: _LiveBrowser) -> None:
    """Invalid credentials show a user-friendly alert without Python tracebacks."""
    live_browser.fill_app_input(".st-key-login_ident_input input", "no_such_pytest_user_999")
    live_browser.fill_app_input(".st-key-login_pw_input input", "wrongpassword")
    live_browser.click_app_selector('.st-key-FormSubmitter-login_form-Sign-In button')
    msg = live_browser.wait_until(
        lambda: live_browser.eval_app(
            "const al = d.querySelector('[data-testid=\"stAlert\"]'); return al ? al.innerText : null;"
        ),
        timeout=15.0,
    )
    assert msg and len(msg.strip()) > 0
    assert live_browser.eval_app("return d.querySelectorAll('[data-testid=\"stException\"]').length;") == 0


def test_live_authenticated_desktop_topbar_and_no_duplicates(live_browser: _LiveBrowser) -> None:
    """Sign in, verify catalog renders, desktop topbar aligns, and tooltip clones stay hidden."""
    _ensure_signed_in_e2e_user(live_browser)
    live_browser.wait_until(
        lambda: live_browser.eval_app(
            "return Boolean(d.querySelector('div.st-key-yt_category_bar button')) "
            "&& d.querySelectorAll('.yt-card').length > 0 "
            "&& Boolean(d.querySelector('.st-key-top_search_clear_btn button')) "
            "&& Boolean(d.querySelector('.st-key-top_search_btn button'));"
        ),
        timeout=35.0,
    )

    layout = live_browser.eval_app(
        "const sels = ['.st-key-search_query input', '.st-key-top_search_clear_btn button', "
        "'.st-key-top_search_btn button', '.st-key-top_back_btn button', '.st-key-top_fwd_btn button'];"
        "const items = sels.map(s => {"
        "  const list = [...d.querySelectorAll(s)];"
        "  const visList = list.filter(x => !x.closest('[data-testid=\"stTooltipIcon\"]') && d.defaultView.getComputedStyle(x).display !== 'none' && x.getBoundingClientRect().height > 0);"
        "  const vis = visList[0];"
        "  const cl = list.filter(x => x.closest('[data-testid=\"stTooltipIcon\"]'));"
        "  const r = vis ? vis.getBoundingClientRect() : null;"
        "  return {s, visCount: visList.length, "
        "          tooltipVisibleCount: cl.filter(x => d.defaultView.getComputedStyle(x).display !== 'none' && x.getBoundingClientRect().height > 0).length, "
        "          top: r ? r.top : null, h: r ? r.height : null};"
        "});"
        "return {exc: d.querySelectorAll('[data-testid=\"stException\"]').length, cards: d.querySelectorAll('.yt-card').length, items};"
    )
    assert layout["exc"] == 0
    assert layout["cards"] > 0
    tops = []
    for item in layout["items"]:
        assert item["visCount"] == 1, f"Expected single visible control for {item['s']}, got {item}"
        assert item["tooltipVisibleCount"] == 0, f"Hidden tooltip clone leaked for {item['s']}"
        assert 36 <= item["h"] <= 44, f"Unexpected button/input height: {item}"
        tops.append(item["top"])
    assert max(tops) - min(tops) <= 4.0, f"Desktop topbar misaligned: {layout['items']}"


def test_live_search_clear_and_back_forward_non_revival(live_browser: _LiveBrowser) -> None:
    """Live Search -> Clear X returns Home and prevents Back/Forward from reviving cleared search."""
    live_browser.fill_app_input(".st-key-search_query input", "climate")
    live_browser.click_app_selector(".st-key-top_search_btn button")

    live_browser.wait_until(
        lambda: live_browser.eval_app(
            "return Boolean(d.querySelector('.st-key-search_clear_btn')) || /Search results/i.test(d.body.innerText);"
        ),
        timeout=20.0,
    )

    live_browser.click_app_selector(".st-key-top_search_clear_btn button")
    live_browser.wait_until(
        lambda: live_browser.eval_app(
            "const inp = d.querySelector('.st-key-search_query input');"
            "return inp && inp.value === '' && Boolean(d.querySelector('div.st-key-yt_category_bar'));"
        ),
        timeout=20.0,
    )

    # Verify Back/Forward cannot revive cleared search query
    nav_state = live_browser.eval_app(
        "const bk = [...d.querySelectorAll('.st-key-top_back_btn button')].find(x => !x.closest('[data-testid=\"stTooltipIcon\"]'));"
        "const fw = [...d.querySelectorAll('.st-key-top_fwd_btn button')].find(x => !x.closest('[data-testid=\"stTooltipIcon\"]'));"
        "return {bkDisabled: bk ? bk.disabled : null, fwDisabled: fw ? fw.disabled : null, "
        "queryVal: d.querySelector('.st-key-search_query input')?.value};"
    )
    assert nav_state["queryVal"] == ""
    assert nav_state["fwDisabled"] is True


def test_live_mobile_layout_search_and_sidebar_width(live_browser: _LiveBrowser) -> None:
    """Verify 390x844 mobile view: single-row topbar, aligned mobile search, <=50% sidebar drawer."""
    live_browser.set_viewport(390, 844, mobile=True)
    live_browser.wait_until(
        lambda: live_browser.eval_app(
            "const list = [...d.querySelectorAll('.st-key-top_mob_search_btn button')];"
            "return list.some(x => !x.closest('[data-testid=\"stTooltipIcon\"]') "
            "&& d.defaultView.getComputedStyle(x).display !== 'none' && x.getBoundingClientRect().height > 0);"
        ),
        timeout=15.0,
    )

    # Check mobile topbar icon ordering & single row
    top_geom = live_browser.eval_app(
        "const pick = s => [...d.querySelectorAll(s)].find(x => !x.closest('[data-testid=\"stTooltipIcon\"]') && d.defaultView.getComputedStyle(x).display !== 'none' && x.getBoundingClientRect().height > 0).getBoundingClientRect();"
        "const mob = pick('.st-key-top_mob_search_btn button');"
        "const bk = pick('.st-key-top_back_btn button');"
        "const fw = pick('.st-key-top_fwd_btn button');"
        "return {mobLeft: mob.left, bkLeft: bk.left, fwLeft: fw.left, "
        "mobTop: mob.top, bkTop: bk.top, fwTop: fw.top};"
    )
    assert top_geom["mobLeft"] < top_geom["bkLeft"] < top_geom["fwLeft"]
    assert abs(top_geom["mobTop"] - top_geom["bkTop"]) <= 4.0

    # Open mobile search screen & check alignment + zero duplicate tooltip buttons
    live_browser.click_app_selector(".st-key-top_mob_search_btn button")
    live_browser.wait_until(
        lambda: live_browser.eval_app(
            "return Boolean(d.querySelector('.st-key-yt_mob_search_row')) "
            "&& Boolean(d.querySelector('.st-key-mob_search_submit_btn button'));"
        ),
        timeout=15.0,
    )
    mob_row = live_browser.eval_app(
        "const sels = ['.st-key-mob_search_back_btn button', '.st-key-mobile_search_input input', "
        "'.st-key-mob_search_clear_input_btn button', '.st-key-mob_search_submit_btn button'];"
        "return sels.map(s => {"
        "  const list = [...d.querySelectorAll(s)];"
        "  const visList = list.filter(x => !x.closest('[data-testid=\"stTooltipIcon\"]') && d.defaultView.getComputedStyle(x).display !== 'none' && x.getBoundingClientRect().height > 0);"
        "  const vis = visList[0];"
        "  const r = vis ? vis.getBoundingClientRect() : null;"
        "  return {s, visCount: visList.length, "
        "          top: r ? r.top : null, h: r ? r.height : null};"
        "});"
    )
    mob_tops = []
    for item in mob_row:
        assert item["visCount"] == 1, f"Expected 1 visible element for {item['s']}, got {item}"
        mob_tops.append(item["top"])
    assert max(mob_tops) - min(mob_tops) <= 4.0, f"Mobile search row misaligned: {mob_row}"

    # Close mobile search screen
    live_browser.click_app_selector(".st-key-mob_search_back_btn button")
    live_browser.wait_until(
        lambda: live_browser.eval_app("return Boolean(d.querySelector('.st-key-yt_topbar'));"),
        timeout=15.0,
    )

    # Open sidebar drawer and verify width <= 50% of screen & zero horizontal overflow
    live_browser.click_app_selector('[data-testid="stExpandSidebarButton"], [data-testid="stExpandSidebarButton"] button')
    sb = live_browser.wait_until(
        lambda: live_browser.eval_app(
            "const s = d.querySelector('section[data-testid=\"stSidebar\"][data-collapsed=\"false\"]');"
            "if (!s) return null;"
            "const c = s.querySelector('div[data-testid=\"stSidebarContent\"]');"
            "const r = s.getBoundingClientRect();"
            "const iw = (d.defaultView || window).innerWidth;"
            "return r.width > 0 ? {w: r.width, iw, pct: Number((r.width / iw * 100).toFixed(1)), "
            "scClientW: c ? c.clientWidth : null, scScrollW: c ? c.scrollWidth : null} : null;"
        ),
        timeout=15.0,
    )
    assert 40.0 <= sb["pct"] <= 51.0, f"Mobile sidebar width outside 40-50% target: {sb}"
    assert sb["scScrollW"] <= sb["scClientW"] + 1, f"Mobile sidebar overflows horizontally: {sb}"
