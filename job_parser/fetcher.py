from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; RecruitmentPageParser/1.0; +https://example.com/bot)"
)


class TransientHTTPStatus(Exception):
    def __init__(self, status_code: int, url: str) -> None:
        super().__init__(f"Transient HTTP error {status_code} for {url}")
        self.status_code = status_code
        self.url = url


@dataclass
class FetchResult:
    source_url: str
    final_url: str
    html: str
    headers: dict[str, str] = field(default_factory=dict)
    used_js_render: bool = False
    error: Optional[str] = None


class AsyncFetcher:
    def __init__(
        self,
        *,
        timeout_seconds: float = 20.0,
        global_limit: int = 10,
        per_domain_limit: int = 3,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=True,
            headers={"User-Agent": user_agent},
        )
        self._global_sem = asyncio.Semaphore(global_limit)
        self._per_domain_limit = per_domain_limit
        self._domain_sems: dict[str, asyncio.Semaphore] = {}
        self._domain_lock = asyncio.Lock()

    async def __aenter__(self) -> "AsyncFetcher":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def close(self) -> None:
        await self._client.aclose()

    async def _domain_semaphore(self, url: str) -> asyncio.Semaphore:
        domain = urlparse(url).netloc.lower() or "_default"
        async with self._domain_lock:
            sem = self._domain_sems.get(domain)
            if sem is None:
                sem = asyncio.Semaphore(self._per_domain_limit)
                self._domain_sems[domain] = sem
            return sem

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.8, min=1, max=8),
        retry=(
            retry_if_exception_type(httpx.TimeoutException)
            | retry_if_exception_type(httpx.TransportError)
            | retry_if_exception_type(TransientHTTPStatus)
        ),
    )
    async def _request(self, url: str) -> httpx.Response:
        domain_sem = await self._domain_semaphore(url)
        async with self._global_sem:
            async with domain_sem:
                response = await self._client.get(url)

        if response.status_code >= 500:
            raise TransientHTTPStatus(response.status_code, str(response.url))

        # Fail fast on non-transient response codes.
        if response.status_code >= 400:
            response.raise_for_status()

        return response

    @staticmethod
    def _looks_like_js_required(html: str) -> bool:
        lowered = html.lower()
        js_markers = (
            "enable javascript",
            "javascript is required",
            "please turn on javascript",
            "this site requires javascript",
        )
        if any(marker in lowered for marker in js_markers):
            return True

        soup = BeautifulSoup(html, "lxml")
        text = soup.get_text(" ", strip=True)
        word_count = len(text.split())
        script_count = len(soup.find_all("script"))

        return word_count < 35 and script_count > 8

    async def _render_with_playwright(self, url: str) -> tuple[Optional[str], Optional[str]]:
        try:
            from playwright.async_api import async_playwright
        except Exception:
            return None, "Playwright not available; skipping JS rendering"

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                context = await browser.new_context(user_agent=DEFAULT_USER_AGENT)
                page = await context.new_page()
                await page.goto(url, wait_until="networkidle", timeout=30000)
                content = await page.content()
                await context.close()
                await browser.close()
                return content, None
        except Exception as exc:  # pragma: no cover - depends on runtime/browser
            return None, f"Playwright render failed: {exc}"

    async def fetch_html(
        self,
        url: str,
        *,
        allow_js_render: bool = True,
    ) -> FetchResult:
        errors: list[str] = []

        try:
            response = await self._request(url)
        except Exception as exc:
            return FetchResult(
                source_url=url,
                final_url=url,
                html="",
                headers={},
                error=f"Request failed: {exc}",
            )

        html = response.text or ""
        used_js_render = False

        if allow_js_render and self._looks_like_js_required(html):
            rendered_html, js_error = await self._render_with_playwright(str(response.url))
            if rendered_html:
                html = rendered_html
                used_js_render = True
            elif js_error:
                errors.append(js_error)

        error_text = "; ".join(errors) if errors else None

        return FetchResult(
            source_url=url,
            final_url=str(response.url),
            html=html,
            headers=dict(response.headers),
            used_js_render=used_js_render,
            error=error_text,
        )
