from __future__ import annotations

import asyncio
from typing import Sequence

from .extractors import (
    candidate_segments_for_llm,
    dedupe_jobs,
    detect_ats_provider,
    enrich_jobs_with_detail_pages,
    extract_ats_jobs,
    extract_generic_jobs,
    extract_json_ld_jobs,
)
from .fetcher import AsyncFetcher
from .llm_fallback import llm_extract_jobs
from .models import Job, PageResult


def _avg_confidence(jobs: Sequence[Job]) -> float:
    if not jobs:
        return 0.0
    return sum(job.confidence for job in jobs) / len(jobs)


async def parse_url(
    url: str,
    *,
    fetcher: AsyncFetcher | None = None,
    enable_js_render: bool = True,
    enable_llm_fallback: bool = True,
    enable_detail_enrichment: bool = True,
) -> PageResult:
    own_fetcher = False
    if fetcher is None:
        fetcher = AsyncFetcher()
        own_fetcher = True

    errors: list[str] = []

    try:
        fetched = await fetcher.fetch_html(url, allow_js_render=enable_js_render)
        if fetched.error:
            errors.append(fetched.error)

        html_text = fetched.html or ""
        if not html_text.strip():
            errors.append("Empty HTML content")
            return PageResult(source_url=url, jobs=[], errors=errors)

        jobs: list[Job] = []
        segments_payload: list[dict[str, str]] = []
        # Layer A: schema.org JSON-LD JobPosting.
        jobs = extract_json_ld_jobs(html_text, fetched.final_url)

        if not jobs:
            # Layer B: ATS signatures (Lever/Greenhouse/Workday/SmartRecruiters).
            provider = detect_ats_provider(html_text)
            if provider:
                jobs = extract_ats_jobs(html_text, fetched.final_url, provider_hint=provider)

            # Layer C: generic HTML heuristics.
            if not jobs:
                jobs, segments, _ = extract_generic_jobs(
                    html_text,
                    fetched.final_url,
                )
                segments_payload = candidate_segments_for_llm(segments)

        # Layer D: follow internal detail links for enrichment.
        if jobs and enable_detail_enrichment:
            jobs, enrich_errors = await enrich_jobs_with_detail_pages(
                jobs,
                fetched.final_url,
                fetcher.fetch_html,
            )
            errors.extend(enrich_errors)

        avg_conf = _avg_confidence(jobs)

        # Layer E: LLM fallback only when heuristic jobs are empty or low confidence.
        should_use_llm = enable_llm_fallback and (not jobs or avg_conf < 0.60)
        if should_use_llm:
            if not segments_payload:
                _, fallback_segments, _ = extract_generic_jobs(
                    html_text,
                    fetched.final_url,
                )
                segments_payload = candidate_segments_for_llm(fallback_segments)

            total_chars = sum(len(segment.get("text", "")) for segment in segments_payload)
            enough_segments = len(segments_payload) >= 3 or total_chars >= 1200
            llm_jobs: list[Job] = []
            if enough_segments:
                try:
                    llm_job_payloads = await asyncio.to_thread(
                        llm_extract_jobs,
                        fetched.final_url,
                        segments_payload,
                    )
                    llm_jobs = [
                        Job.model_validate(payload)
                        for payload in llm_job_payloads
                    ]
                except Exception as exc:
                    errors.append(f"LLM fallback failed: {exc}")

            if llm_jobs:
                if not jobs:
                    jobs = llm_jobs
                else:
                    jobs = dedupe_jobs([*jobs, *llm_jobs])

        jobs = dedupe_jobs(jobs)
        jobs.sort(key=lambda j: (j.confidence, len(j.description)), reverse=True)

        return PageResult(source_url=url, jobs=jobs, errors=errors)

    except Exception as exc:
        errors.append(f"Unhandled parse error: {exc}")
        return PageResult(source_url=url, jobs=[], errors=errors)
    finally:
        if own_fetcher:
            await fetcher.close()


async def parse_urls(
    urls: Sequence[str],
    *,
    global_concurrency: int = 10,
    per_domain_concurrency: int = 3,
    enable_js_render: bool = True,
    enable_llm_fallback: bool = True,
    enable_detail_enrichment: bool = True,
) -> list[PageResult]:
    fetcher = AsyncFetcher(
        global_limit=global_concurrency,
        per_domain_limit=per_domain_concurrency,
    )

    semaphore = asyncio.Semaphore(global_concurrency)

    async def _worker(index: int, source_url: str) -> tuple[int, PageResult]:
        async with semaphore:
            result = await parse_url(
                source_url,
                fetcher=fetcher,
                enable_js_render=enable_js_render,
                enable_llm_fallback=enable_llm_fallback,
                enable_detail_enrichment=enable_detail_enrichment,
            )
            return index, result

    try:
        tasks = [
            asyncio.create_task(_worker(index, source_url))
            for index, source_url in enumerate(urls)
        ]

        ordered: list[PageResult | None] = [None] * len(tasks)
        for task in asyncio.as_completed(tasks):
            index, result = await task
            ordered[index] = result

        return [result for result in ordered if result is not None]
    finally:
        await fetcher.close()
