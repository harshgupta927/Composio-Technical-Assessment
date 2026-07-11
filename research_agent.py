

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import random
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from openai import APIError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel, ConfigDict, HttpUrl, ValidationError


AccessType = Literal[
    "Self-Serve (Free)",
    "Self-Serve (Trial)",
    "Paid Plan Required",
    "Partner/Sales Gated",
]

BuildabilityVerdict = Literal["Ready for Toolkit", "Blocked"]


class SearchResult(BaseModel):
    title: str = ""
    url: str = ""
    snippet: str = ""


class AppTarget(BaseModel):
    app_name: str
    category_hint: str = ""
    website_hint: str = ""


class ResearchResult(BaseModel):
    """Strict structured output schema for each researched app."""

    model_config = ConfigDict(extra="forbid")

    app_name: str
    category: str
    one_liner: str
    auth_methods: list[str]
    access_type: AccessType
    api_surface: str
    mcp_status: str
    buildability_verdict: BuildabilityVerdict
    main_blocker: str
    evidence_url: HttpUrl


class FailedResearchResult(BaseModel):
    """Optional failure row written when an app cannot be researched."""

    model_config = ConfigDict(extra="forbid")

    app_name: str
    error: str
    failed_at: str


_LLM_RATE_LIMIT_LOCK = asyncio.Lock()
_NEXT_LLM_REQUEST_AT = 0.0


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_apps(args: argparse.Namespace) -> list[AppTarget]:
    if args.apps_file:
        path = Path(args.apps_file)
        raw = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".csv":
            rows = csv.DictReader(raw.splitlines())
            return [
                AppTarget(
                    app_name=(row.get("app_name") or row.get("name") or "").strip(),
                    category_hint=(row.get("category_hint") or row.get("category") or "").strip(),
                    website_hint=(row.get("website_hint") or row.get("website") or "").strip(),
                )
                for row in rows
                if (row.get("app_name") or row.get("name") or "").strip()
            ]
        return [AppTarget(app_name=line.strip()) for line in raw.splitlines() if line.strip()]
    if args.apps:
        return [AppTarget(app_name=app.strip()) for app in args.apps.split(",") if app.strip()]

    default_path = Path("apps_100.csv")
    if default_path.exists():
        args.apps_file = str(default_path)
        return load_apps(args)

    return [AppTarget(app_name=app) for app in ["Salesforce", "Zendesk", "Asana", "HubSpot", "Notion"]]


def load_completed_apps(path: Path) -> set[str]:
    if not path.exists():
        return set()

    completed = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" not in row and row.get("app_name"):
            completed.add(str(row["app_name"]).strip().lower())
    return completed


async def search_tavily(
    client: httpx.AsyncClient,
    query: str,
    max_results: int,
) -> list[SearchResult]:
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is required when SEARCH_PROVIDER=tavily")

    response = await client.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "search_depth": "advanced",
            "include_answer": False,
            "include_raw_content": False,
            "max_results": max_results,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()

    return [
        SearchResult(
            title=item.get("title", ""),
            url=item.get("url", ""),
            snippet=item.get("content", ""),
        )
        for item in payload.get("results", [])
    ]


async def search_serper(
    client: httpx.AsyncClient,
    query: str,
    max_results: int,
) -> list[SearchResult]:
    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key:
        raise RuntimeError("SERPER_API_KEY is required when SEARCH_PROVIDER=serper")

    response = await client.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": query, "num": max_results},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()

    organic = payload.get("organic", [])[:max_results]
    return [
        SearchResult(
            title=item.get("title", ""),
            url=item.get("link", ""),
            snippet=item.get("snippet", ""),
        )
        for item in organic
    ]


def strip_html(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<.*?>", "", unescape(value))).strip()


async def search_duckduckgo(
    client: httpx.AsyncClient,
    query: str,
    max_results: int,
) -> list[SearchResult]:
    """No-key fallback search provider using DuckDuckGo's HTML endpoint."""
    response = await client.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
            )
        },
        timeout=30,
    )
    response.raise_for_status()
    html_text = response.text
    result_blocks = re.findall(
        r'<div class="result(?: results_links_deep)?[^"]*".*?</div>\s*</div>',
        html_text,
        flags=re.DOTALL,
    )

    results: list[SearchResult] = []
    for block in result_blocks:
        link_match = re.search(
            r'<a rel="nofollow" class="result__a" href="([^"]+)">(.*?)</a>',
            block,
            flags=re.DOTALL,
        )
        snippet_match = re.search(
            r'<a class="result__snippet"[^>]*>(.*?)</a>',
            block,
            flags=re.DOTALL,
        )
        if not link_match:
            continue
        results.append(
            SearchResult(
                title=strip_html(link_match.group(2)),
                url=unescape(link_match.group(1)),
                snippet=strip_html(snippet_match.group(1)) if snippet_match else "",
            )
        )
        if len(results) >= max_results:
            break
    return results


async def web_search(
    client: httpx.AsyncClient,
    app: AppTarget,
    max_results: int,
) -> list[SearchResult]:
    query_parts = [
        app.app_name,
        app.website_hint,
        app.category_hint,
        "developer API documentation authentication pricing setup MCP server",
    ]
    query = " ".join(part for part in query_parts if part)
    provider = os.environ.get("SEARCH_PROVIDER", "tavily").strip().lower()

    if provider == "tavily":
        return await search_tavily(client, query, max_results)
    if provider == "serper":
        return await search_serper(client, query, max_results)
    if provider == "duckduckgo":
        return await search_duckduckgo(client, query, max_results)
    raise ValueError("SEARCH_PROVIDER must be tavily, serper, or duckduckgo")


def format_search_context(results: list[SearchResult]) -> str:
    if not results:
        return "No search results returned."

    blocks = []
    for index, result in enumerate(results, start=1):
        blocks.append(
            "\n".join(
                [
                    f"Result {index}",
                    f"Title: {result.title}",
                    f"URL: {result.url}",
                    f"Snippet: {result.snippet}",
                ]
            )
        )
    return "\n\n".join(blocks)


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating fenced markdown around model output."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    return json.loads(stripped)


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def csv_env(name: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


def retry_after_seconds(exc: APIError) -> float | None:
    response = getattr(exc, "response", None)
    if not response:
        return None

    value = response.headers.get("retry-after")
    if not value:
        return None

    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            return max(0.0, retry_at.timestamp() - datetime.now(timezone.utc).timestamp())
        except (TypeError, ValueError):
            return None


async def wait_for_llm_slot() -> None:
    """Reserve one LLM request slot across all concurrent app workers."""
    global _NEXT_LLM_REQUEST_AT

    requests_per_minute = env_float("LLM_REQUESTS_PER_MINUTE", 6.0)
    interval = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0

    async with _LLM_RATE_LIMIT_LOCK:
        wait_for = max(0.0, _NEXT_LLM_REQUEST_AT - time.monotonic())
        if wait_for > 0:
            logging.info("Waiting %.0f seconds for LLM request slot.", wait_for)
            await asyncio.sleep(wait_for)
        _NEXT_LLM_REQUEST_AT = time.monotonic() + interval

async def extend_llm_cooldown(seconds: float) -> None:
    global _NEXT_LLM_REQUEST_AT

    async with _LLM_RATE_LIMIT_LOCK:
        _NEXT_LLM_REQUEST_AT = max(_NEXT_LLM_REQUEST_AT, time.monotonic() + seconds)


def create_llm_client() -> AsyncOpenAI:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY or OPENROUTER_API_KEY is required")

    client_kwargs: dict[str, Any] = {
        "api_key": api_key,
        "max_retries": env_int("OPENAI_SDK_MAX_RETRIES", 0),
        "timeout": env_float("OPENAI_TIMEOUT_SECONDS", 90.0),
    }

    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        client_kwargs["base_url"] = base_url

    default_headers = {}
    site_url = os.getenv("OPENROUTER_SITE_URL")
    app_name = os.getenv("OPENROUTER_APP_NAME")
    if site_url:
        default_headers["HTTP-Referer"] = site_url
    if app_name:
        default_headers["X-Title"] = app_name
    if default_headers:
        client_kwargs["default_headers"] = default_headers

    return AsyncOpenAI(**client_kwargs)


async def analyze_with_llm(
    llm: AsyncOpenAI,
    app: AppTarget,
    search_results: list[SearchResult],
) -> ResearchResult:
    schema = ResearchResult.model_json_schema()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    prompt = f"""
You are a careful Product Operations research analyst.

Research target app: {app.app_name}
Category hint from assignment: {app.category_hint or "None"}
Website/docs hint from assignment: {app.website_hint or "None"}

Use only the supplied web search evidence. Prefer official developer,
API, auth, app marketplace, or pricing docs. The evidence_url must be the
best official developer/API documentation URL, not the marketing homepage.

Classify access_type as exactly one of:
- Self-Serve (Free)
- Self-Serve (Trial)
- Paid Plan Required
- Partner/Sales Gated

Classify buildability_verdict as exactly one of:
- Ready for Toolkit
- Blocked

Return exactly one valid JSON object matching this JSON schema:
{json.dumps(schema, indent=2)}

Search evidence:
{format_search_context(search_results)}
""".strip()

    request_kwargs: dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "max_tokens": env_int("LLM_MAX_TOKENS", 900),
        "messages": [
            {
                "role": "system",
                "content": (
                    "Return only valid JSON. Do not include markdown, comments, "
                    "citations outside fields, or explanatory prose."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    if os.getenv("LLM_JSON_MODE", "true").strip().lower() != "false":
        request_kwargs["response_format"] = {"type": "json_object"}

    fallback_models = csv_env("OPENAI_FALLBACK_MODELS")
    if fallback_models and "openrouter.ai" in os.getenv("OPENAI_BASE_URL", ""):
        model_chain = list(dict.fromkeys([model, *fallback_models]))[:3]
        if len([model, *fallback_models]) > 3:
            logging.warning(
                "OpenRouter supports at most 3 fallback models per request; using: %s",
                ", ".join(model_chain),
            )
        request_kwargs["extra_body"] = {
            "models": model_chain,
            "provider": {"allow_fallbacks": True},
        }

    max_attempts = env_int("LLM_MAX_ATTEMPTS", 6)
    retry_delay = env_float("LLM_RETRY_DELAY_SECONDS", 30.0)
    max_retry_delay = env_float("LLM_MAX_RETRY_DELAY_SECONDS", 300.0)

    for attempt in range(1, max_attempts + 1):
        try:
            await wait_for_llm_slot()
            response = await llm.chat.completions.create(**request_kwargs)
            content = response.choices[0].message.content or ""
            parsed = extract_json_object(content)
            return ResearchResult.model_validate(parsed)
        except RateLimitError as exc:
            if attempt == max_attempts:
                raise
            jitter = random.uniform(0, min(5.0, retry_delay))
            retry_after = retry_after_seconds(exc)
            backoff = min(max_retry_delay, retry_delay * (2 ** (attempt - 1)) + jitter)
            sleep_for = max(backoff, retry_after or 0.0)
            await extend_llm_cooldown(sleep_for)
            logging.warning(
                "Rate limited while analyzing %s. Retrying in %.0f seconds (%s/%s, retry_after=%s): %s",
                app.app_name,
                sleep_for,
                attempt,
                max_attempts,
                retry_after,
                exc,
            )
            await asyncio.sleep(sleep_for)

    raise RuntimeError(f"LLM did not return a response for {app.app_name}")


def append_jsonl(path: Path, row: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(row.model_dump_json() + "\n")
        file.flush()


async def process_app(
    app: AppTarget,
    llm: AsyncOpenAI,
    http_client: httpx.AsyncClient,
    output_path: Path,
    max_search_results: int,
    write_failures: bool,
) -> None:
    try:
        logging.info("Researching %s", app.app_name)
        search_results = await web_search(http_client, app, max_search_results)
        result = await analyze_with_llm(llm, app, search_results)
        append_jsonl(output_path, result)
        logging.info("Saved result for %s", app.app_name)
    except (APIError, httpx.HTTPError, ValidationError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
        logging.exception("Failed to process %s: %s", app.app_name, exc)
        if write_failures:
            append_jsonl(
                output_path,
                FailedResearchResult(
                    app_name=app.app_name,
                    error=str(exc),
                    failed_at=datetime.now(timezone.utc).isoformat(),
                ),
            )


async def run_pipeline(apps: list[AppTarget], args: argparse.Namespace) -> None:
    output_path = Path(os.getenv("RAW_RESULTS_PATH") or args.output)
    max_search_results = int(os.getenv("SEARCH_RESULTS_PER_APP") or args.search_results)
    concurrency = int(os.getenv("CONCURRENCY") or args.concurrency)

    if args.resume:
        completed = load_completed_apps(output_path)
        original_count = len(apps)
        apps = [app for app in apps if app.app_name.strip().lower() not in completed]
        logging.info("Resume mode skipped %s completed apps", original_count - len(apps))

    llm = create_llm_client()
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient() as http_client:
        async def guarded_process(app: AppTarget) -> None:
            async with semaphore:
                await process_app(
                    app=app,
                    llm=llm,
                    http_client=http_client,
                    output_path=output_path,
                    max_search_results=max_search_results,
                    write_failures=args.write_failures,
                )

        await asyncio.gather(*(guarded_process(app) for app in apps))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Research apps for AI toolkit buildability.")
    parser.add_argument("--apps", help="Comma-separated app names.")
    parser.add_argument("--apps-file", help="CSV with app_name/category_hint/website_hint, or a text file with one app per line. Defaults to apps_100.csv when present.")
    parser.add_argument("--output", default="raw_results.json", help="Append-only JSONL output path.")
    parser.add_argument("--search-results", type=int, default=6, help="Search results to inject per app.")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent app research tasks.")
    parser.add_argument("--resume", action="store_true", help="Skip app names already present in the output file.")
    parser.add_argument(
        "--write-failures",
        action="store_true",
        help="Append failure rows to the output file instead of only logging them.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    configure_logging()
    args = parse_args()
    apps = load_apps(args)

    asyncio.run(run_pipeline(apps, args))


if __name__ == "__main__":
    main()
