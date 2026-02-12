from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Iterable

from job_parser.pipeline import parse_urls


def _load_urls(input_file: Path | None, urls: list[str]) -> list[str]:
    loaded: list[str] = []

    if input_file:
        raw = input_file.read_text(encoding="utf-8").strip()
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    loaded.extend(str(item).strip() for item in parsed if str(item).strip())
                else:
                    raise ValueError("JSON input must be a list of URLs")
            except json.JSONDecodeError:
                loaded.extend(
                    line.strip()
                    for line in raw.splitlines()
                    if line.strip() and not line.strip().startswith("#")
                )

    loaded.extend(u.strip() for u in urls if u.strip())

    # Preserve order and remove duplicates.
    seen: set[str] = set()
    deduped: list[str] = []
    for url in loaded:
        if url in seen:
            continue
        seen.add(url)
        deduped.append(url)

    return deduped


def _dump_json(data: Iterable[object], output_file: Path | None) -> None:
    payload = json.dumps(list(data), ensure_ascii=False, indent=2)
    if output_file:
        output_file.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


async def _run(args: argparse.Namespace) -> int:
    urls = _load_urls(args.input, args.urls)
    if not urls:
        raise SystemExit("No URLs provided. Use --input file or pass URLs as arguments.")

    results = await parse_urls(
        urls,
        global_concurrency=args.global_limit,
        per_domain_concurrency=args.per_domain_limit,
        enable_js_render=not args.no_js,
        enable_llm_fallback=not args.no_llm,
        enable_detail_enrichment=not args.no_detail,
    )

    _dump_json([result.model_dump(mode="json") for result in results], args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse company career pages into normalized jobs JSON.",
    )
    parser.add_argument("urls", nargs="*", help="Career page URLs")
    parser.add_argument(
        "--input",
        type=Path,
        help="Input file containing URLs (newline-separated or JSON list)",
    )
    parser.add_argument("--output", type=Path, help="Output JSON file")
    parser.add_argument("--global-limit", type=int, default=10)
    parser.add_argument("--per-domain-limit", type=int, default=3)
    parser.add_argument("--no-js", action="store_true", help="Disable Playwright JS render fallback")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM fallback")
    parser.add_argument("--no-detail", action="store_true", help="Disable detail-page enrichment")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
