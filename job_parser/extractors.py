from __future__ import annotations

import asyncio
import html
import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Iterable, Optional
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

from .models import Job, JobTime

EMPLOYMENT_TYPE_RE = re.compile(
    r"\b(full[ -]?time|part[ -]?time|permanent|contract|intern(?:ship)?|temporary|freelance)\b",
    re.IGNORECASE,
)

LOCATION_LABEL_RE = re.compile(
    r"\b(?:location|based in|office|remote|hybrid)\b[:\s-]*(.+)?",
    re.IGNORECASE,
)

RESP_REQ_RE = re.compile(
    r"\b(responsibilities?|requirements?|qualifications?|what you'll do|what you will do)\b",
    re.IGNORECASE,
)

APPLY_RE = re.compile(
    r"\b(apply|application|send (?:your )?resume|submit(?: your)? cv|email us)\b",
    re.IGNORECASE,
)

BIOGRAPHY_RE = re.compile(
    r"\b(linkedin|biography|biographies|our team|founder|co-founder|partner|board member|advisor)\b",
    re.IGNORECASE,
)

REJECT_HEADING_RE = re.compile(
    r"^(careers?|join us|about us|our team|contact|benefits|culture|mission|values|"
    r"internship program|life at|company|open positions)$",
    re.IGNORECASE,
)

OPENINGS_SECTION_RE = re.compile(
    r"\b(job openings?|vacanc(?:y|ies)|open positions?)\b",
    re.IGNORECASE,
)

DATE_PATTERNS = (
    re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b"),
    re.compile(r"\b(\d{1,2}/\d{1,2}/20\d{2})\b"),
    re.compile(r"\b(\d{1,2}-\d{1,2}-20\d{2})\b"),
    re.compile(
        r"\b((?:Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|"
        r"Aug|August|Sep|September|Oct|October|Nov|November|Dec|December)"
        r"\s+\d{1,2},\s+20\d{2})\b",
        re.IGNORECASE,
    ),
)

ATS_SIGNATURES: dict[str, tuple[str, ...]] = {
    "lever": ("jobs.lever.co", "lever.co"),
    "greenhouse": ("boards.greenhouse.io", "greenhouse.io"),
    "workday": ("myworkdayjobs.com", "workday"),
    "smartrecruiters": ("smartrecruiters.com", "smartrecruiters"),
}

JOB_LINK_HINTS = (
    "/job",
    "/jobs",
    "/position",
    "/positions",
    "/openings",
    "/careers",
)


@dataclass
class CandidateSegment:
    title: str
    text: str
    links: list[tuple[str, str]]
    source: str
    confidence: float = 0.0


def _clean_text(value: str) -> str:
    value = html.unescape(value or "")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _strip_html(value: str) -> str:
    soup = BeautifulSoup(value or "", "lxml")
    return _clean_text(soup.get_text(" ", strip=True))


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _absolute_url(base_url: str, href: Optional[str]) -> Optional[str]:
    if not href:
        return None
    href = href.strip()
    if not href or href.startswith("javascript:") or href.startswith("#"):
        return None
    return urljoin(base_url, href)


def _normalize_job_key(job: Job) -> tuple[str, str]:
    title = re.sub(r"\s+", " ", job.title.lower()).strip()
    url = (job.job_url or "").strip().lower()
    return title, url


def dedupe_jobs(jobs: Iterable[Job]) -> list[Job]:
    best: dict[tuple[str, str], Job] = {}
    for job in jobs:
        key = _normalize_job_key(job)
        current = best.get(key)
        if current is None:
            best[key] = job
            continue

        # Keep the entry with stronger signal.
        current_score = (current.confidence, len(current.description))
        new_score = (job.confidence, len(job.description))
        if new_score > current_score:
            best[key] = job

    return list(best.values())


def _try_parse_date(value: str) -> Optional[str]:
    value = value.strip()
    for fmt in (
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%d/%m/%Y",
        "%m-%d-%Y",
        "%d-%m-%Y",
        "%B %d, %Y",
        "%b %d, %Y",
    ):
        try:
            dt = datetime.strptime(value, fmt)
            return dt.date().isoformat()
        except ValueError:
            continue

    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.date().isoformat()
    except ValueError:
        return None


def _extract_posted_date(text: str) -> Optional[str]:
    lowered = text.lower()
    if "posted" not in lowered and "date" not in lowered:
        return None

    for pattern in DATE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        parsed = _try_parse_date(match.group(1))
        if parsed:
            return parsed

    return None


def _extract_employment_type(text: str) -> Optional[str]:
    match = EMPLOYMENT_TYPE_RE.search(text)
    if not match:
        return None
    value = match.group(1).strip().replace("-", " ")
    return value.title()


def _extract_location(text: str) -> Optional[str]:
    # First prefer explicit labels.
    for line in re.split(r"[\n\r]|\s{2,}", text):
        line = line.strip()
        if not line:
            continue
        label_match = LOCATION_LABEL_RE.search(line)
        if label_match:
            tail = (label_match.group(1) or "").strip(" :-")
            if tail:
                return _clean_text(tail)
            if "remote" in line.lower():
                return "Remote"

    # Then try simple city/state patterns.
    city_state = re.search(r"\b([A-Z][a-zA-Z]+,\s*[A-Z]{2})\b", text)
    if city_state:
        return city_state.group(1)

    if re.search(r"\bremote\b", text, re.IGNORECASE):
        return "Remote"

    return None


def _looks_like_job_title(value: str) -> bool:
    value = _clean_text(value)
    if not value:
        return False
    if len(value) < 3 or len(value) > 140:
        return False

    lowered = value.lower()
    if lowered in {
        "apply",
        "learn more",
        "details",
        "view",
        "read more",
        "job openings",
        "open positions",
    }:
        return False

    tokens = lowered.split()
    if len(tokens) == 1 and tokens[0] in {"career", "jobs", "vacancies", "role"}:
        return False

    return True


def _choose_job_link(links: list[tuple[str, str]], base_url: str) -> Optional[str]:
    for text, href in links:
        absolute = _absolute_url(base_url, href)
        if not absolute:
            continue
        t = text.lower()
        h = absolute.lower()
        if (
            re.search(r"\b(apply|details?|view job|position)\b", t)
            or any(hint in h for hint in JOB_LINK_HINTS)
        ):
            return absolute

    if links:
        absolute = _absolute_url(base_url, links[0][1])
        if absolute and any(hint in absolute.lower() for hint in JOB_LINK_HINTS):
            return absolute

    return None


def _extract_links(tag: Tag, base_url: str) -> list[tuple[str, str]]:
    links: list[tuple[str, str]] = []
    for anchor in tag.find_all("a", href=True):
        text = _clean_text(anchor.get_text(" ", strip=True))
        href = anchor.get("href", "")
        absolute = _absolute_url(base_url, href)
        if absolute:
            links.append((text, absolute))
    return links


def _iter_json_objects(node: Any) -> Iterable[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        for key in ("@graph", "mainEntity", "itemListElement"):
            child = node.get(key)
            if child is not None:
                yield from _iter_json_objects(child)
        return

    if isinstance(node, list):
        for item in node:
            yield from _iter_json_objects(item)


def _iter_nested_dicts(node: Any) -> Iterable[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _iter_nested_dicts(value)
        return
    if isinstance(node, list):
        for item in node:
            yield from _iter_nested_dicts(item)


def _extract_balanced_json(text: str, start_idx: int) -> Optional[str]:
    if start_idx >= len(text):
        return None

    opening = text[start_idx]
    if opening not in "{[":
        return None
    closing = "}" if opening == "{" else "]"

    depth = 0
    in_string = False
    quote_char = ""
    escaped = False

    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == quote_char:
                in_string = False
            continue

        if ch in ('"', "'"):
            in_string = True
            quote_char = ch
            continue
        if ch == opening:
            depth += 1
        elif ch == closing:
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]

    return None


def _extract_script_json_payloads(script_text: str) -> list[Any]:
    payloads: list[Any] = []
    raw = script_text.strip()
    if not raw:
        return payloads

    for candidate in (raw, raw.rstrip(";")):
        try:
            decoded = json.loads(candidate)
            payloads.append(decoded)
            break
        except json.JSONDecodeError:
            continue

    markers = (
        "__INITIAL_STATE__",
        "__NEXT_DATA__",
        "__NUXT__",
        "window.__INITIAL_STATE__",
        "window.__NEXT_DATA__",
        "window.__NUXT__",
    )

    for marker in markers:
        start = raw.find(marker)
        while start != -1:
            equals_idx = raw.find("=", start)
            if equals_idx == -1:
                break
            json_start = equals_idx + 1
            while json_start < len(raw) and raw[json_start] in " \t\r\n":
                json_start += 1
            if json_start < len(raw) and raw[json_start] in "{[":
                chunk = _extract_balanced_json(raw, json_start)
                if chunk:
                    try:
                        payloads.append(json.loads(chunk))
                    except json.JSONDecodeError:
                        pass
            start = raw.find(marker, start + len(marker))

    return payloads


def _flatten_text_values(value: Any, *, max_items: int = 8) -> str:
    parts: list[str] = []

    def _visit(node: Any) -> None:
        if len(parts) >= max_items or node is None:
            return
        if isinstance(node, str):
            cleaned = _clean_text(node)
            if cleaned:
                parts.append(cleaned)
            return
        if isinstance(node, (int, float, bool)):
            parts.append(str(node))
            return
        if isinstance(node, list):
            for item in node:
                _visit(item)
                if len(parts) >= max_items:
                    break
            return
        if isinstance(node, dict):
            priority_keys = (
                "name",
                "title",
                "text",
                "value",
                "label",
                "city",
                "addressLocality",
                "addressRegion",
                "addressCountry",
            )
            for key in priority_keys:
                if key in node:
                    _visit(node.get(key))
                    if len(parts) >= max_items:
                        return
            for item in node.values():
                _visit(item)
                if len(parts) >= max_items:
                    return

    _visit(value)
    if not parts:
        return ""
    return "; ".join(dict.fromkeys(parts))


def _extract_node_field(node: dict[str, Any], keys: tuple[str, ...]) -> Optional[str]:
    for key in keys:
        if key not in node:
            continue
        text = _flatten_text_values(node.get(key))
        if text:
            return text
    return None


def _extract_jobs_from_ats_payload(payload: Any, base_url: str) -> list[Job]:
    jobs: list[Job] = []
    for node in _iter_nested_dicts(payload):
        title = _extract_node_field(
            node,
            ("title", "jobTitle", "positionTitle", "name"),
        )
        if not title:
            continue
        title = _clean_text(title)
        if not _looks_like_job_title(title):
            continue
        if REJECT_HEADING_RE.match(title):
            continue

        description = _extract_node_field(
            node,
            ("description", "jobDescription", "content", "details", "summary"),
        )
        description = _strip_html(description) if description else ""

        job_url_raw = _extract_node_field(
            node,
            ("absolute_url", "url", "jobUrl", "applyUrl", "hostedUrl", "externalPath"),
        )
        job_url = _absolute_url(base_url, job_url_raw) if job_url_raw else None

        posted_raw = _extract_node_field(
            node,
            ("datePosted", "postedAt", "posted_at", "createdAt", "created_at", "updatedAt", "updated_at"),
        )
        posted_date = _try_parse_date(posted_raw) if posted_raw else None

        employment_type = _extract_node_field(
            node,
            ("employmentType", "jobType", "workType", "commitment", "type"),
        )
        if employment_type and len(employment_type.split()) > 5:
            employment_type = _extract_employment_type(employment_type)

        raw_location = _extract_node_field(
            node,
            ("location", "jobLocation", "primaryLocation", "offices", "city", "region", "country"),
        )
        location = _extract_location(raw_location) if raw_location else None
        if not location and raw_location:
            location = _clean_text(raw_location)[:180]

        node_type = (_extract_node_field(node, ("@type", "type")) or "").lower()
        url_hint = bool(job_url and any(hint in job_url.lower() for hint in JOB_LINK_HINTS))
        node_keys = set(node.keys())
        key_hint = bool(
            node_keys
            & {
                "jobTitle",
                "positionTitle",
                "jobDescription",
                "employmentType",
                "applyUrl",
                "jobUrl",
                "datePosted",
                "postedAt",
            }
        )
        type_hint = "job" in node_type or "position" in node_type
        if not (url_hint or key_hint or type_hint):
            continue

        if len(description.split()) < 6:
            pieces = [title]
            for value in (employment_type, location, _extract_node_field(node, ("department", "team", "office"))):
                if value:
                    pieces.append(value)
            description = _clean_text(" | ".join(pieces))

        if len(description.split()) < 3 and not job_url:
            continue

        confidence = 0.80
        if len(description.split()) >= 25:
            confidence += 0.05
        if posted_date:
            confidence += 0.03
        if employment_type:
            confidence += 0.02
        if not job_url:
            confidence -= 0.06

        try:
            jobs.append(
                Job(
                    title=title,
                    time=JobTime(
                        posted_date=posted_date,
                        employment_type=employment_type,
                    ),
                    description=description,
                    job_url=job_url,
                    location=location,
                    confidence=_clamp(confidence),
                )
            )
        except Exception:
            continue

    return jobs


def _is_job_posting_type(raw_type: Any) -> bool:
    if isinstance(raw_type, str):
        return "jobposting" in raw_type.lower()
    if isinstance(raw_type, list):
        return any(isinstance(t, str) and "jobposting" in t.lower() for t in raw_type)
    return False


def _extract_ld_location(node: dict[str, Any]) -> Optional[str]:
    loc = node.get("jobLocation") or node.get("applicantLocationRequirements")
    if not loc:
        if str(node.get("jobLocationType", "")).upper() == "TELECOMMUTE":
            return "Remote"
        return None

    locations = loc if isinstance(loc, list) else [loc]
    values: list[str] = []

    for item in locations:
        if not isinstance(item, dict):
            continue
        address = item.get("address")
        if isinstance(address, str):
            cleaned = _clean_text(address)
            if cleaned:
                values.append(cleaned)
            continue
        if not isinstance(address, dict):
            continue

        parts = [
            _clean_text(str(address.get("addressLocality", ""))),
            _clean_text(str(address.get("addressRegion", ""))),
            _clean_text(str(address.get("addressCountry", ""))),
        ]
        joined = ", ".join([p for p in parts if p])
        if joined:
            values.append(joined)

    if values:
        return "; ".join(dict.fromkeys(values))
    return None


def extract_json_ld_jobs(html_text: str, base_url: str) -> list[Job]:
    soup = BeautifulSoup(html_text, "lxml")
    jobs: list[Job] = []

    for script in soup.find_all("script", attrs={"type": re.compile("ld\\+json", re.IGNORECASE)}):
        raw = script.string or script.get_text() or ""
        raw = raw.strip()
        if not raw:
            continue

        payload: Any = None
        for candidate in (raw, raw.rstrip(";")):
            try:
                payload = json.loads(candidate)
                break
            except json.JSONDecodeError:
                continue

        if payload is None:
            continue

        for obj in _iter_json_objects(payload):
            if not _is_job_posting_type(obj.get("@type")):
                continue

            title = _clean_text(str(obj.get("title", "")))
            description = _strip_html(str(obj.get("description", "")))
            if not title or not description:
                continue

            date_posted = obj.get("datePosted")
            posted_date = _try_parse_date(str(date_posted)) if date_posted else None

            employment = obj.get("employmentType")
            if isinstance(employment, list):
                employment_type = ", ".join(_clean_text(str(e)) for e in employment if str(e).strip())
            else:
                employment_type = _clean_text(str(employment)) if employment else None

            job_url = _absolute_url(base_url, str(obj.get("url", "")))
            location = _extract_ld_location(obj)

            jobs.append(
                Job(
                    title=title,
                    time=JobTime(
                        posted_date=posted_date,
                        employment_type=employment_type or None,
                    ),
                    description=description,
                    job_url=job_url,
                    location=location,
                    confidence=0.95,
                )
            )

    return dedupe_jobs(jobs)


def detect_ats_provider(html_text: str) -> Optional[str]:
    lowered = html_text.lower()
    for provider, signatures in ATS_SIGNATURES.items():
        if any(sig in lowered for sig in signatures):
            return provider
    return None


def extract_ats_jobs(html_text: str, base_url: str, provider_hint: Optional[str] = None) -> list[Job]:
    soup = BeautifulSoup(html_text, "lxml")
    provider = provider_hint or detect_ats_provider(html_text)

    jobs: list[Job] = []
    seen_payloads: set[str] = set()

    # Try embedded JSON payloads first (e.g., window.__INITIAL_STATE__).
    for script in soup.find_all("script"):
        if script.get("src"):
            continue
        raw = script.string or script.get_text() or ""
        raw = raw.strip()
        if not raw or len(raw) > 2_000_000:
            continue

        for payload in _extract_script_json_payloads(raw):
            try:
                key = json.dumps(payload, sort_keys=True, ensure_ascii=False)[:4000]
            except Exception:
                key = str(type(payload))
            if key in seen_payloads:
                continue
            seen_payloads.add(key)
            jobs.extend(_extract_jobs_from_ats_payload(payload, base_url))

    # Also parse anchor-based boards and embedded links as a fallback.
    for anchor in soup.find_all("a", href=True):
        title = _clean_text(anchor.get_text(" ", strip=True))
        if not _looks_like_job_title(title):
            continue

        job_url = _absolute_url(base_url, anchor.get("href"))
        if not job_url:
            continue

        lowered = job_url.lower()
        matches_provider = False
        if provider is not None:
            matches_provider = any(sig in lowered for sig in ATS_SIGNATURES[provider])

        is_jobish_url = any(hint in lowered for hint in JOB_LINK_HINTS)
        if not (matches_provider or is_jobish_url):
            continue

        container = anchor.find_parent(["li", "article", "div", "tr"]) or anchor
        context = _clean_text(container.get_text(" ", strip=True))

        if len(context.split()) < 4:
            continue

        jobs.append(
            Job(
                title=title,
                time=JobTime(
                    posted_date=_extract_posted_date(context),
                    employment_type=_extract_employment_type(context),
                ),
                description=context,
                job_url=job_url,
                location=_extract_location(context),
                confidence=0.78,
            )
        )

    return dedupe_jobs(jobs)


def _main_content_soup(html_text: str) -> BeautifulSoup:
    try:
        from readability import Document

        doc = Document(html_text)
        summary_html = doc.summary(html_partial=True)
        if summary_html:
            return BeautifulSoup(summary_html, "lxml")
    except Exception:
        pass

    return BeautifulSoup(html_text, "lxml")


def _build_heading_segments(main_soup: BeautifulSoup, base_url: str) -> list[CandidateSegment]:
    segments: list[CandidateSegment] = []

    for heading in main_soup.find_all(re.compile(r"^h[2-4]$", re.IGNORECASE)):
        title = _clean_text(heading.get_text(" ", strip=True))
        if not _looks_like_job_title(title):
            continue
        if REJECT_HEADING_RE.match(title):
            continue

        level = int(heading.name[1])
        texts = [title]
        links = _extract_links(heading, base_url)

        for sibling in heading.next_siblings:
            if isinstance(sibling, Tag):
                if re.match(r"^h[1-6]$", sibling.name, re.IGNORECASE):
                    next_level = int(sibling.name[1])
                    if next_level <= level:
                        break

                snippet = _clean_text(sibling.get_text(" ", strip=True))
                if snippet:
                    texts.append(snippet)
                links.extend(_extract_links(sibling, base_url))
            elif isinstance(sibling, NavigableString):
                snippet = _clean_text(str(sibling))
                if snippet:
                    texts.append(snippet)

        combined = _clean_text("\n".join(texts))
        if len(combined.split()) < 10:
            continue

        segments.append(
            CandidateSegment(
                title=title,
                text=combined,
                links=links,
                source="heading",
            )
        )

    return segments


def _build_card_segments(main_soup: BeautifulSoup, base_url: str) -> list[CandidateSegment]:
    segments: list[CandidateSegment] = []
    keys = ("job", "career", "vacanc", "opening", "position", "role")

    for tag in main_soup.find_all(["article", "li", "div", "section"]):
        class_blob = " ".join(tag.get("class", []))
        id_blob = tag.get("id", "")
        attr_blob = f"{class_blob} {id_blob}".lower()
        if not any(k in attr_blob for k in keys):
            continue

        text = _clean_text(tag.get_text(" ", strip=True))
        if len(text.split()) < 12 or len(text.split()) > 450:
            continue

        heading = tag.find(re.compile(r"^h[1-6]$", re.IGNORECASE))
        title = _clean_text(heading.get_text(" ", strip=True)) if heading else ""

        if not title:
            anchor = tag.find("a", href=True)
            if anchor:
                title = _clean_text(anchor.get_text(" ", strip=True))

        if not _looks_like_job_title(title):
            continue

        segments.append(
            CandidateSegment(
                title=title,
                text=text,
                links=_extract_links(tag, base_url),
                source="card",
            )
        )

    return segments


def _build_openings_list_segments(main_soup: BeautifulSoup, base_url: str) -> list[CandidateSegment]:
    segments: list[CandidateSegment] = []
    for section in main_soup.find_all(["section", "div"]):
        heading = section.find(re.compile(r"^h[1-4]$", re.IGNORECASE))
        if not heading:
            continue
        heading_text = _clean_text(heading.get_text(" ", strip=True))
        if not OPENINGS_SECTION_RE.search(heading_text):
            continue

        for item in section.find_all("li"):
            text = _clean_text(item.get_text(" ", strip=True))
            if len(text.split()) < 8 or len(text.split()) > 350:
                continue

            anchor = item.find("a", href=True)
            title = _clean_text(anchor.get_text(" ", strip=True)) if anchor else ""
            if not title:
                title = _clean_text(text.split("|")[0])[:120]
            if not _looks_like_job_title(title):
                continue

            segments.append(
                CandidateSegment(
                    title=title,
                    text=text,
                    links=_extract_links(item, base_url),
                    source="openings_list",
                )
            )

    return segments


def _score_segment(segment: CandidateSegment) -> float:
    text = segment.text
    lowered = text.lower()

    score = 0.40
    if RESP_REQ_RE.search(text):
        score += 0.20
    if APPLY_RE.search(text):
        score += 0.20
    if EMPLOYMENT_TYPE_RE.search(text):
        score += 0.10
    if _extract_location(text):
        score += 0.10
    if BIOGRAPHY_RE.search(lowered):
        score -= 0.30
    if len(text.split()) < 40:
        score -= 0.20

    if segment.links and _choose_job_link(segment.links, ""):
        score += 0.05

    segment.confidence = _clamp(score)
    return segment.confidence


def _clean_description(text: str) -> str:
    lines = []
    noise_re = re.compile(
        r"\b(privacy policy|cookie|all rights reserved|follow us|terms of use|"
        r"subscribe|newsletter)\b",
        re.IGNORECASE,
    )

    for part in re.split(r"[\n\r]+", text):
        part = _clean_text(part)
        if not part:
            continue
        if noise_re.search(part):
            continue
        lines.append(part)

    return _clean_text("\n".join(lines))


def _segment_to_job(segment: CandidateSegment, base_url: str) -> Optional[Job]:
    title = segment.title if _looks_like_job_title(segment.title) else ""
    if not title:
        first_sentence = _clean_text(segment.text.split(".", maxsplit=1)[0])
        title = first_sentence[:120]

    description = _clean_description(segment.text)
    if not title or len(description.split()) < 12:
        return None

    return Job(
        title=title,
        time=JobTime(
            posted_date=_extract_posted_date(description),
            employment_type=_extract_employment_type(description),
        ),
        description=description,
        job_url=_choose_job_link(segment.links, base_url),
        location=_extract_location(description),
        confidence=segment.confidence,
    )


def extract_generic_jobs(
    html_text: str,
    base_url: str,
    *,
    min_confidence: float = 0.55,
) -> tuple[list[Job], list[CandidateSegment], bool]:
    main_soup = _main_content_soup(html_text)

    segments = _build_heading_segments(main_soup, base_url)
    segments.extend(_build_card_segments(main_soup, base_url))
    segments.extend(_build_openings_list_segments(main_soup, base_url))

    unique: dict[tuple[str, str], CandidateSegment] = {}
    for segment in segments:
        key = (
            re.sub(r"\s+", " ", segment.title.lower()).strip(),
            re.sub(r"\s+", " ", segment.text.lower()).strip()[:300],
        )
        if key not in unique:
            unique[key] = segment

    deduped_segments = list(unique.values())

    jobs: list[Job] = []
    for segment in deduped_segments:
        score = _score_segment(segment)
        if score < min_confidence:
            continue
        job = _segment_to_job(segment, base_url)
        if job:
            jobs.append(job)

    jobs = dedupe_jobs(jobs)

    low_signal = sum(1 for s in deduped_segments if s.confidence < min_confidence)
    mixed_content = bool(
        deduped_segments
        and low_signal > len(deduped_segments) * 0.6
        and re.search(r"\b(about us|our team|company)\b", main_soup.get_text(" ", strip=True), re.IGNORECASE)
    )

    deduped_segments.sort(key=lambda s: s.confidence, reverse=True)

    return jobs, deduped_segments, mixed_content


def candidate_segments_for_llm(
    segments: list[CandidateSegment],
    *,
    max_segments: int = 12,
    max_chars: int = 2200,
) -> list[dict[str, str]]:
    payload: list[dict[str, str]] = []
    for index, segment in enumerate(segments[:max_segments], start=1):
        payload.append(
            {
                "id": f"c{index}",
                "hint_title": segment.title,
                "text": segment.text[:max_chars],
                "source": segment.source,
                "confidence": f"{segment.confidence:.2f}",
                "links": ", ".join(link for _, link in segment.links[:5]),
            }
        )
    return payload


def _title_similarity(left: str, right: str) -> float:
    left_tokens = {t for t in re.findall(r"[a-z0-9]+", left.lower()) if len(t) > 2}
    right_tokens = {t for t in re.findall(r"[a-z0-9]+", right.lower()) if len(t) > 2}
    if not left_tokens or not right_tokens:
        return 0.0

    overlap = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return overlap / union


def _same_site(source_url: str, target_url: str) -> bool:
    source_host = urlparse(source_url).netloc.lower()
    target_host = urlparse(target_url).netloc.lower()
    if not source_host or not target_host:
        return False
    return (
        source_host == target_host
        or target_host.endswith(f".{source_host}")
        or source_host.endswith(f".{target_host}")
    )


async def enrich_jobs_with_detail_pages(
    jobs: list[Job],
    source_url: str,
    fetch_html: Callable[..., Awaitable[Any]],
    *,
    max_follow: int = 20,
) -> tuple[list[Job], list[str]]:
    errors: list[str] = []

    follow_targets: list[tuple[int, str]] = []
    for idx, job in enumerate(jobs):
        if not job.job_url:
            continue
        if not _same_site(source_url, job.job_url):
            continue
        follow_targets.append((idx, job.job_url))

    follow_targets = follow_targets[:max_follow]
    if not follow_targets:
        return jobs, errors

    async def _fetch_detail(job_index: int, url: str) -> tuple[int, str, Optional[Any]]:
        try:
            result = await fetch_html(url, allow_js_render=False)
            return job_index, url, result
        except Exception as exc:
            errors.append(f"Detail fetch failed for {url}: {exc}")
            return job_index, url, None

    detail_results = await asyncio.gather(
        *[_fetch_detail(job_index, url) for job_index, url in follow_targets],
        return_exceptions=False,
    )

    updated_jobs = list(jobs)

    for job_index, url, result in detail_results:
        if result is None:
            continue

        html_text = getattr(result, "html", "")
        final_url = getattr(result, "final_url", url)
        error = getattr(result, "error", None)
        if error:
            errors.append(f"Detail fetch warning for {url}: {error}")

        if not html_text:
            continue

        detail_jobs = extract_json_ld_jobs(html_text, final_url)
        if not detail_jobs:
            detail_jobs, _, _ = extract_generic_jobs(html_text, final_url, min_confidence=0.50)

        if not detail_jobs:
            continue

        original = updated_jobs[job_index]
        detail_jobs.sort(
            key=lambda j: (
                _title_similarity(original.title, j.title),
                j.confidence,
                len(j.description),
            ),
            reverse=True,
        )
        best = detail_jobs[0]

        merged = original.model_copy(deep=True)

        if len(best.description) > len(original.description) and best.confidence >= original.confidence - 0.15:
            merged.description = best.description
            merged.confidence = max(original.confidence, min(0.95, best.confidence))

        if not merged.time.posted_date and best.time.posted_date:
            merged.time.posted_date = best.time.posted_date
        if not merged.time.employment_type and best.time.employment_type:
            merged.time.employment_type = best.time.employment_type
        if not merged.location and best.location:
            merged.location = best.location

        if not merged.job_url and best.job_url:
            merged.job_url = best.job_url

        updated_jobs[job_index] = merged

    return dedupe_jobs(updated_jobs), errors
