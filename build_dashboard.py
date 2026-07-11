
from __future__ import annotations

import argparse
import html
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_json_rows(path: Path, required: bool = True) -> list[dict[str, Any]]:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Input file not found: {path}")
        return []

    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [row for row in parsed if isinstance(row, dict)]
        if isinstance(parsed, dict):
            return [parsed]
    except json.JSONDecodeError:
        pass

    rows = []
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if isinstance(row, dict):
            rows.append(row)
    return rows


def esc(value: Any) -> str:
    if isinstance(value, list):
        return html.escape(", ".join(str(item) for item in value))
    return html.escape(str(value or ""))


def pct(part: int, total: int) -> str:
    if total == 0:
        return "0%"
    return f"{(part / total) * 100:.0f}%"


def is_mcp_present(value: Any) -> bool:
    normalized = str(value or "").strip().lower()
    return normalized not in {"", "none", "no", "not found", "unknown"}


def load_completed_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if "error" not in row and row.get("app_name")]


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    auth_counter: Counter[str] = Counter()
    access_counter: Counter[str] = Counter()
    verdict_counter: Counter[str] = Counter()
    category_counter: Counter[str] = Counter()
    blocker_counter: Counter[str] = Counter()
    ready_by_category: defaultdict[str, int] = defaultdict(int)
    total_by_category: defaultdict[str, int] = defaultdict(int)

    for row in rows:
        category = str(row.get("category") or "Unknown")
        total_by_category[category] += 1
        category_counter[category] += 1

        verdict = str(row.get("buildability_verdict") or "Unknown")
        verdict_counter[verdict] += 1
        if verdict == "Ready for Toolkit":
            ready_by_category[category] += 1

        for method in row.get("auth_methods", []) or []:
            auth_counter[str(method)] += 1

        access_counter[str(row.get("access_type") or "Unknown")] += 1
        blocker = str(row.get("main_blocker") or "None").strip()
        if blocker.lower() not in {"none", "n/a", ""}:
            blocker_counter[blocker] += 1

    total = len(rows)
    return {
        "total": total,
        "auth_counter": auth_counter,
        "access_counter": access_counter,
        "verdict_counter": verdict_counter,
        "category_counter": category_counter,
        "blocker_counter": blocker_counter,
        "ready": verdict_counter["Ready for Toolkit"],
        "blocked": verdict_counter["Blocked"],
        "mcp_count": sum(1 for row in rows if is_mcp_present(row.get("mcp_status"))),
        "ready_by_category": ready_by_category,
        "total_by_category": total_by_category,
    }


def top_name(counter: Counter[str], fallback: str = "Not enough data") -> str:
    return counter.most_common(1)[0][0] if counter else fallback


def category_ready_rates(metrics: dict[str, Any]) -> list[tuple[str, int, int, float]]:
    rows = []
    for category, total in metrics["total_by_category"].items():
        ready = metrics["ready_by_category"][category]
        rows.append((category, ready, total, ready / total if total else 0))
    return sorted(rows, key=lambda item: (-item[3], -item[2], item[0]))


def easy_wins(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    self_serve = {"Self-Serve (Free)", "Self-Serve (Trial)"}
    return [
        row
        for row in rows
        if row.get("buildability_verdict") == "Ready for Toolkit"
        and row.get("access_type") in self_serve
    ][:12]


def outreach_queue(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("access_type") == "Partner/Sales Gated"
        or row.get("buildability_verdict") == "Blocked"
    ][:12]


def metric_card(title: str, value: str, note: str, accent: str) -> str:
    return f"""
      <section class="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <div class="h-1 w-14 rounded-full {accent}"></div>
        <p class="mt-4 text-sm font-medium text-slate-500">{esc(title)}</p>
        <p class="mt-2 text-3xl font-semibold text-slate-950">{esc(value)}</p>
        <p class="mt-1 text-sm text-slate-500">{esc(note)}</p>
      </section>
    """


def bar_list(counter: Counter[str], total: int, empty_label: str) -> str:
    if not counter:
        return f'<p class="text-sm text-slate-500">No {esc(empty_label)} data yet.</p>'

    parts = []
    for name, count in counter.most_common(8):
        width = pct(count, total)
        parts.append(
            f"""
            <div>
              <div class="mb-1 flex items-center justify-between gap-4 text-sm">
                <span class="font-medium text-slate-700">{esc(name)}</span>
                <span class="text-slate-500">{count} / {width}</span>
              </div>
              <div class="h-2 overflow-hidden rounded-full bg-slate-100">
                <div class="h-full rounded-full bg-teal-500" style="width: {width}"></div>
              </div>
            </div>
            """
        )
    return "\n".join(parts)


def render_category_matrix(metrics: dict[str, Any]) -> str:
    rows = []
    for category, ready, total, rate in category_ready_rates(metrics):
        rows.append(
            f"""
            <tr class="border-b border-slate-100">
              <td class="px-4 py-3 font-medium text-slate-900">{esc(category)}</td>
              <td class="px-4 py-3 text-slate-600">{ready}/{total}</td>
              <td class="px-4 py-3">
                <div class="flex items-center gap-3">
                  <div class="h-2 w-32 overflow-hidden rounded-full bg-slate-100">
                    <div class="h-full rounded-full bg-emerald-500" style="width: {rate * 100:.0f}%"></div>
                  </div>
                  <span class="text-slate-600">{rate * 100:.0f}%</span>
                </div>
              </td>
            </tr>
            """
        )
    if not rows:
        return '<tr><td colspan="3" class="px-4 py-8 text-center text-slate-500">No rows yet.</td></tr>'
    return "\n".join(rows)


def render_small_rows(rows: list[dict[str, Any]], empty: str) -> str:
    if not rows:
        return f'<p class="text-sm text-slate-500">{esc(empty)}</p>'
    return "\n".join(
        f"""
        <div class="border-b border-slate-100 py-3 last:border-0">
          <div class="flex items-start justify-between gap-3">
            <p class="font-medium text-slate-900">{esc(row.get("app_name"))}</p>
            <span class="rounded-md bg-slate-100 px-2 py-1 text-xs text-slate-600">{esc(row.get("access_type"))}</span>
          </div>
          <p class="mt-1 text-sm text-slate-600">{esc(row.get("main_blocker") or row.get("api_surface"))}</p>
        </div>
        """
        for row in rows
    )


def render_verification(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return """
        <div class="rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          No verification_results.json file was found. For final submission, sample 10-15 apps, manually check the evidence URLs, record pass/fail/corrections, then rebuild this page.
        </div>
        """

    status_counter = Counter(str(row.get("status") or "Unknown") for row in rows)
    checked = len(rows)
    passed = status_counter["pass"] + status_counter["correct"]
    needs_fix = checked - passed
    detail_rows = "\n".join(
        f"""
        <tr class="border-b border-slate-100">
          <td class="px-4 py-3 font-medium text-slate-900">{esc(row.get("app_name"))}</td>
          <td class="px-4 py-3 text-slate-700">{esc(row.get("status"))}</td>
          <td class="px-4 py-3 text-slate-600">{esc(row.get("notes"))}</td>
        </tr>
        """
        for row in rows
    )
    return f"""
      <div class="grid gap-4 sm:grid-cols-3">
        {metric_card("Manual sample", str(checked), "Apps cross-checked against docs", "bg-indigo-500")}
        {metric_card("Verified correct", pct(passed, checked), f"{passed} sample rows passed", "bg-emerald-500")}
        {metric_card("Corrections needed", str(needs_fix), "Honest misses from the loop", "bg-amber-500")}
      </div>
      <div class="mt-4 overflow-x-auto rounded-lg border border-slate-200">
        <table class="min-w-full text-left text-sm">
          <thead class="bg-slate-100 text-xs font-semibold uppercase text-slate-600">
            <tr><th class="px-4 py-3">App</th><th class="px-4 py-3">Status</th><th class="px-4 py-3">Notes</th></tr>
          </thead>
          <tbody>{detail_rows}</tbody>
        </table>
      </div>
    """


def render_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return '<tr><td colspan="10" class="px-4 py-10 text-center text-slate-500">No completed app rows found.</td></tr>'

    body = []
    for row in rows:
        verdict = str(row.get("buildability_verdict") or "")
        badge_class = (
            "bg-emerald-50 text-emerald-700 ring-emerald-600/20"
            if verdict == "Ready for Toolkit"
            else "bg-rose-50 text-rose-700 ring-rose-600/20"
        )
        evidence_url = esc(row.get("evidence_url", ""))
        body.append(
            f"""
            <tr data-row class="border-b border-slate-100 hover:bg-slate-50">
              <td class="whitespace-nowrap px-4 py-4 font-semibold text-slate-950">{esc(row.get("app_name"))}</td>
              <td class="px-4 py-4 text-slate-700">{esc(row.get("category"))}</td>
              <td class="min-w-[260px] px-4 py-4 text-slate-600">{esc(row.get("one_liner"))}</td>
              <td class="px-4 py-4 text-slate-700">{esc(row.get("auth_methods"))}</td>
              <td class="px-4 py-4 text-slate-700">{esc(row.get("access_type"))}</td>
              <td class="min-w-[240px] px-4 py-4 text-slate-600">{esc(row.get("api_surface"))}</td>
              <td class="px-4 py-4 text-slate-700">{esc(row.get("mcp_status"))}</td>
              <td class="px-4 py-4">
                <span class="inline-flex rounded-md px-2 py-1 text-xs font-semibold ring-1 ring-inset {badge_class}">{esc(verdict)}</span>
              </td>
              <td class="min-w-[220px] px-4 py-4 text-slate-600">{esc(row.get("main_blocker"))}</td>
              <td class="px-4 py-4">
                <a class="font-medium text-teal-700 hover:text-teal-900" href="{evidence_url}" target="_blank" rel="noreferrer">Docs</a>
              </td>
            </tr>
            """
        )
    return "\n".join(body)


def build_html(rows: list[dict[str, Any]], verification_rows: list[dict[str, Any]]) -> str:
    metrics = compute_metrics(rows)
    total = metrics["total"]
    oauth_count = sum(count for name, count in metrics["auth_counter"].items() if "oauth" in name.lower())
    api_key_count = sum(count for name, count in metrics["auth_counter"].items() if "api key" in name.lower())
    best_category = category_ready_rates(metrics)[0][0] if metrics["total_by_category"] else "Not enough data"
    common_blocker = top_name(metrics["blocker_counter"])

    headline = (
        f"{pct(metrics['ready'], total)} of researched apps are ready for an agent toolkit; "
        f"{top_name(metrics['auth_counter'])} is the most common auth pattern, and "
        f"{common_blocker} is the blocker to watch."
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI Toolkit Buildability Case Study</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script>
    function filterRows() {{
      const q = document.getElementById('search').value.toLowerCase();
      document.querySelectorAll('[data-row]').forEach((row) => {{
        row.classList.toggle('hidden', !row.textContent.toLowerCase().includes(q));
      }});
    }}
  </script>
</head>
<body class="bg-slate-50 text-slate-900">
  <main class="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
    <header class="mb-8">
      <p class="text-sm font-semibold uppercase tracking-wide text-teal-700">Composio Product Operations take-home</p>
      <div class="mt-3 flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 class="max-w-4xl text-3xl font-semibold text-slate-950 sm:text-5xl">AI agent toolkit buildability across 100 requested apps</h1>
          <p class="mt-4 max-w-3xl text-lg text-slate-600">{esc(headline)}</p>
        </div>
        <div class="rounded-lg border border-slate-200 bg-white p-4 text-sm text-slate-600 shadow-sm">
          <p class="font-semibold text-slate-950">Proof of work</p>
          <p class="mt-1">Agent: <code>research_agent.py</code></p>
          <p>Input: <code>apps_100.csv</code></p>
          <p>Output: <code>raw_results.json</code></p>
        </div>
      </div>
    </header>

    <section class="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
      {metric_card("Apps researched", str(total), "Validated structured rows", "bg-teal-500")}
      {metric_card("Ready today", pct(metrics["ready"], total), f"{metrics['ready']} apps ready for toolkit build", "bg-emerald-500")}
      {metric_card("OAuth2 coverage", pct(oauth_count, total), f"{oauth_count} apps mention OAuth2", "bg-indigo-500")}
      {metric_card("Existing MCP signal", pct(metrics["mcp_count"], total), f"{metrics['mcp_count']} apps mention MCP", "bg-amber-500")}
    </section>

    <section class="mt-8 grid gap-6 lg:grid-cols-3">
      <div class="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 class="text-base font-semibold text-slate-950">Headline Patterns</h2>
        <div class="mt-4 space-y-3 text-sm text-slate-600">
          <p><span class="font-semibold text-slate-950">Dominant auth:</span> {esc(top_name(metrics["auth_counter"]))}</p>
          <p><span class="font-semibold text-slate-950">Best category:</span> {esc(best_category)}</p>
          <p><span class="font-semibold text-slate-950">Main blocker:</span> {esc(common_blocker)}</p>
          <p><span class="font-semibold text-slate-950">Easy-win rule:</span> ready verdict plus self-serve free/trial credentials.</p>
        </div>
      </div>
      <div class="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 class="text-base font-semibold text-slate-950">Authentication Mix</h2>
        <div class="mt-4 space-y-4">{bar_list(metrics["auth_counter"], total, "authentication")}</div>
      </div>
      <div class="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 class="text-base font-semibold text-slate-950">Access Mix</h2>
        <div class="mt-4 space-y-4">{bar_list(metrics["access_counter"], total, "access")}</div>
      </div>
    </section>

    <section class="mt-8 grid gap-6 lg:grid-cols-2">
      <div class="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 class="text-base font-semibold text-slate-950">Category Matrix</h2>
        <div class="mt-4 overflow-x-auto">
          <table class="min-w-full text-left text-sm">
            <thead class="bg-slate-100 text-xs font-semibold uppercase text-slate-600">
              <tr><th class="px-4 py-3">Category</th><th class="px-4 py-3">Ready</th><th class="px-4 py-3">Rate</th></tr>
            </thead>
            <tbody>{render_category_matrix(metrics)}</tbody>
          </table>
        </div>
      </div>
      <div class="grid gap-6">
        <div class="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
          <h2 class="text-base font-semibold text-slate-950">Easy Wins</h2>
          <div class="mt-2">{render_small_rows(easy_wins(rows), "No easy wins identified yet.")}</div>
        </div>
        <div class="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
          <h2 class="text-base font-semibold text-slate-950">Outreach Queue</h2>
          <div class="mt-2">{render_small_rows(outreach_queue(rows), "No outreach queue identified yet.")}</div>
        </div>
      </div>
    </section>

    <section class="mt-8 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
      <h2 class="text-lg font-semibold text-slate-950">Agent Workflow</h2>
      <div class="mt-4 grid gap-4 md:grid-cols-4">
        <div class="rounded-lg bg-slate-50 p-4"><p class="font-semibold">1. Search</p><p class="mt-1 text-sm text-slate-600">Builds a docs-focused query for each app using name, category, and URL hint.</p></div>
        <div class="rounded-lg bg-slate-50 p-4"><p class="font-semibold">2. Analyze</p><p class="mt-1 text-sm text-slate-600">Injects top snippets into an LLM prompt and asks for one strict JSON object.</p></div>
        <div class="rounded-lg bg-slate-50 p-4"><p class="font-semibold">3. Validate</p><p class="mt-1 text-sm text-slate-600">Pydantic v2 rejects missing fields, extra fields, and invalid verdict/access labels.</p></div>
        <div class="rounded-lg bg-slate-50 p-4"><p class="font-semibold">4. Persist</p><p class="mt-1 text-sm text-slate-600">Writes every completed app immediately to append-only raw_results.json.</p></div>
      </div>
      <pre class="mt-5 overflow-x-auto rounded-lg bg-slate-950 p-4 text-sm text-slate-100"><code>python research_agent.py --apps-file apps_100.csv --output raw_results.json --resume
python build_dashboard.py --input raw_results.json --output index.html</code></pre>
    </section>

    <section class="mt-8 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
      <h2 class="text-lg font-semibold text-slate-950">Verification</h2>
      <p class="mt-2 max-w-3xl text-sm text-slate-600">The final submission should include a manual sample audit. Each sampled app should be checked against its evidence URL for auth, access, API surface, MCP status, and verdict. Misses should be recorded honestly and corrected before rebuilding this page.</p>
      <div class="mt-5">{render_verification(verification_rows)}</div>
    </section>

    <section class="mt-8 overflow-hidden rounded-lg border border-slate-200 bg-white shadow-sm">
      <div class="flex flex-col gap-3 border-b border-slate-200 px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
        <h2 class="text-lg font-semibold text-slate-950">Full Research Table</h2>
        <input id="search" oninput="filterRows()" class="w-full rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm outline-none focus:border-teal-500 focus:ring-2 focus:ring-teal-500/20 sm:w-80" placeholder="Search apps, auth, blockers...">
      </div>
      <div class="overflow-x-auto">
        <table class="min-w-full text-left text-sm">
          <thead class="bg-slate-100 text-xs font-semibold uppercase text-slate-600">
            <tr>
              <th class="px-4 py-3">App</th>
              <th class="px-4 py-3">Category</th>
              <th class="px-4 py-3">One-liner</th>
              <th class="px-4 py-3">Auth</th>
              <th class="px-4 py-3">Access</th>
              <th class="px-4 py-3">API Surface</th>
              <th class="px-4 py-3">MCP</th>
              <th class="px-4 py-3">Verdict</th>
              <th class="px-4 py-3">Main Blocker</th>
              <th class="px-4 py-3">Evidence</th>
            </tr>
          </thead>
          <tbody>{render_table(rows)}</tbody>
        </table>
      </div>
    </section>
  </main>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a case-study dashboard from research results.")
    parser.add_argument("--input", default="raw_results.json")
    parser.add_argument("--output", default="index.html")
    parser.add_argument("--verification", default="verification_results.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_rows = load_json_rows(Path(args.input))
    rows = load_completed_rows(all_rows)
    verification_rows = load_json_rows(Path(args.verification), required=False)
    html_doc = build_html(rows, verification_rows)
    Path(args.output).write_text(html_doc, encoding="utf-8")
    print(f"Wrote {args.output} with {len(rows)} app rows and {len(verification_rows)} verification rows.")


if __name__ == "__main__":
    main()
