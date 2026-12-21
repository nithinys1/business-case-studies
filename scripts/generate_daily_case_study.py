#!/usr/bin/env python3
"""Generate one dated AI/ML interview case study using the Gemini API."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

MODEL = "gemini-3.5-flash-lite"
API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL}:generateContent"
)
ROOT = Path(__file__).resolve().parents[1]
RUN_SLOTS = ("09", "12", "15", "18", "21")
TOPICS = (
    "ML demand forecasting",
    "recommendation systems",
    "fraud detection",
    "RAG for enterprise knowledge",
    "LLM evaluation and observability",
    "customer-support AI agents",
    "document intelligence and extraction",
    "inference cost and latency optimization",
)
REQUIRED_HEADINGS = (
    "## Scenario",
    "## Business objective and constraints",
    "## Clarifying questions",
    "## Recommended approach",
    "## Data and modeling",
    "## Evaluation",
    "## Deployment, monitoring, and guardrails",
    "## Trade-offs and failure modes",
    "## Interview-ready answer",
    "## Follow-up questions",
)
SAFE_IMPORTS = {
    "__future__",
    "collections",
    "dataclasses",
    "datetime",
    "decimal",
    "itertools",
    "json",
    "math",
    "random",
    "re",
    "statistics",
    "typing",
}
BLOCKED_CALLS = {
    "__import__",
    "breakpoint",
    "compile",
    "eval",
    "exec",
    "input",
    "open",
}


def topic_for_run(case_date: date, slot: str) -> str:
    """Choose a repeatable topic for a date and scheduled run slot."""
    if slot not in RUN_SLOTS:
        raise ValueError(f"Unknown run slot: {slot}")
    index = (case_date.toordinal() * len(RUN_SLOTS) + RUN_SLOTS.index(slot)) % len(
        TOPICS
    )
    return TOPICS[index]


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")


def build_prompt(case_date: date, topic: str) -> str:
    return f"""Create a practical, solved interview case study for an AI/ML engineer
preparing for an applied AI, ML, GenAI, or LLM role.

Focus area: {topic}
Practice date: {case_date.isoformat()}

Write an original, plausible scenario and solve it as a strong candidate would
in a system-design or machine-learning case interview. Make the scenario
fictional. Do not claim that a real company achieved an outcome, invent sources,
or present made-up results as facts. Clearly label any example numbers as
illustrative assumptions. Explain the reasoning, alternatives, and trade-offs;
do not just list tools.

Return Markdown only, using exactly these section headings:
## Scenario
## Business objective and constraints
## Clarifying questions
## Recommended approach
## Data and modeling
## Evaluation
## Deployment, monitoring, and guardrails
## Trade-offs and failure modes
## Interview-ready answer
## Follow-up questions

Keep it useful for a 30-minute interview discussion. Include a worked example
of how success would be measured, distinguish offline from online evaluation
where relevant, and address privacy, safety, and operational risks where
appropriate. End the article with a brief note that the scenario and any
numbers are illustrative and should not be treated as verified business
results. Do not include external citations unless you can provide a real,
relevant source URL with confidence."""


def build_code_prompt(case_date: date, topic: str, article: str) -> str:
    return f"""Create a small, runnable Python 3.12 demonstration of the core
technical approach in this fictional AI/ML interview case study.

Practice date: {case_date.isoformat()}
Focus area: {topic}

Use only Python's standard library and deterministic synthetic data. The demo
must illustrate one concrete part of the solution and print a concise result.
Do not use network access, external services, environment variables, secrets,
filesystem access or writes, shell/process execution, or third-party packages.
Do not use eval, exec, compile, __import__, input, or open. Put runnable work
inside a main() function and call it under a __main__ guard.

Return exactly one fenced Python code block and no other text. Keep the script
concise. The repository will syntax-check it but will not execute generated
code automatically.

Case study:
{article}"""


def request_case_study(
    prompt: str, api_key: str, max_output_tokens: int = 2200
) -> str:
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": max_output_tokens,
        },
    }
    request = Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(
            f"Gemini API request failed with HTTP {error.code}; "
            "check the API key and free-tier quota."
        ) from error
    except URLError as error:
        raise RuntimeError(f"Could not reach the Gemini API: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("Gemini API returned invalid JSON.") from error

    candidates = result.get("candidates", [])
    if not candidates:
        raise RuntimeError(
            "Gemini returned no content; check whether the request was blocked."
        )

    parts = candidates[0].get("content", {}).get("parts", [])
    text = "\n".join(
        part["text"] for part in parts if isinstance(part.get("text"), str)
    ).strip()
    if not text:
        raise RuntimeError("Gemini returned an empty case study.")
    return text


def missing_headings(text: str) -> list[str]:
    present = {line.strip().casefold() for line in text.splitlines()}
    return [
        heading
        for heading in REQUIRED_HEADINGS
        if heading.casefold() not in present
    ]


def extract_python_code(response: str) -> str:
    blocks = re.findall(
        r"```(?:python|py)\s*\r?\n(.*?)```",
        response,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if len(blocks) != 1:
        raise RuntimeError("Generated demo must contain exactly one Python code block.")

    code = blocks[0].strip()
    validate_demo_code(code)
    return (
        "# AI-generated illustrative interview demo. Review before running.\n"
        f"{code}\n"
    )


def validate_demo_code(code: str) -> None:
    if not code.strip():
        raise RuntimeError("Generated Python demo is empty.")
    if len(code) > 15_000:
        raise RuntimeError("Generated Python demo is unexpectedly large.")

    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        raise RuntimeError(
            f"Generated Python demo has invalid syntax: {error}"
        ) from error

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [(node.module or "").split(".")[0]]
        else:
            modules = []

        forbidden = [module for module in modules if module not in SAFE_IMPORTS]
        if forbidden:
            raise RuntimeError(
                "Generated Python demo imports unsupported module(s): "
                + ", ".join(forbidden)
            )

        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in BLOCKED_CALLS
        ):
            raise RuntimeError(
                f"Generated Python demo uses blocked function: {node.func.id}"
            )


def validate_case_study(text: str) -> None:
    missing = missing_headings(text)
    if missing:
        raise RuntimeError(
            "Generated case study is missing required sections: "
            + ", ".join(missing)
        )
    if len(text) > 30_000:
        raise RuntimeError("Generated case study is unexpectedly large.")


def complete_case_study(
    article: str, case_date: date, topic: str, api_key: str
) -> str:
    missing = missing_headings(article)
    if missing:
        print(
            "The first draft omitted required sections; requesting one repair: "
            + ", ".join(missing)
        )
        missing_sections = "\n".join(missing)
        prompt = f"""The draft below is missing these required sections:
{missing_sections}

Return only the missing Markdown sections, using each heading exactly as shown.
Make the content specific to the interview scenario and solution in the draft.
Keep it concise, do not repeat existing sections, invent sources, or present
illustrative metrics as real results.

Practice date: {case_date.isoformat()}
Focus area: {topic}

Draft:
{article}"""
        repair = request_case_study(prompt, api_key)
        article = f"{article.rstrip()}\n\n{repair.strip()}"

    validate_case_study(article)
    return article


def generate_daily_case_study(
    case_date: date, slot: str, output_dir: Path, api_key: str | None
) -> tuple[Path, Path] | None:
    if slot not in RUN_SLOTS:
        raise ValueError(f"Unknown run slot: {slot}")

    output_dir.mkdir(parents=True, exist_ok=True)
    file_prefix = f"{case_date.isoformat()}-{slot}-"
    markdown_exists = next(output_dir.glob(f"{file_prefix}*.md"), None)
    code_exists = next(output_dir.glob(f"{file_prefix}*.py"), None)
    if markdown_exists and code_exists:
        print(
            f"A case study for {case_date.isoformat()} slot {slot} already exists; "
            "skipping."
        )
        return None
    if markdown_exists or code_exists:
        raise RuntimeError(
            f"Only one output for {case_date.isoformat()} slot {slot} exists; "
            "resolve the partial output before retrying."
        )

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it as a GitHub Actions repository secret."
        )

    topic = topic_for_run(case_date, slot)
    article = request_case_study(build_prompt(case_date, topic), api_key)
    article = complete_case_study(article, case_date, topic, api_key)
    code_response = request_case_study(
        build_code_prompt(case_date, topic, article),
        api_key,
        max_output_tokens=1800,
    )
    code = extract_python_code(code_response)

    content = (
        f"# AI-Generated Daily Case Study: {topic}\n\n"
        f"**Practice date:** {case_date.isoformat()}  \n"
        f"**Run slot:** {slot}:00 India Standard Time  \n"
        "**Disclosure:** AI-generated interview practice; scenario and "
        "example metrics are illustrative.\n\n"
        f"{article.rstrip()}\n"
    )
    output_stem = f"{case_date.isoformat()}-{slot}-{slugify(topic)}"
    markdown_path = output_dir / f"{output_stem}.md"
    code_path = output_dir / f"{output_stem}.py"
    created_paths: list[Path] = []
    try:
        for path, file_content in (
            (markdown_path, content),
            (code_path, code),
        ):
            with path.open("x", encoding="utf-8") as file:
                created_paths.append(path)
                file.write(file_content)
    except FileExistsError:
        for path in created_paths:
            path.unlink(missing_ok=True)
        print(f"Outputs for {case_date.isoformat()} slot {slot} already exist; skipping.")
        return None
    except OSError:
        for path in created_paths:
            path.unlink(missing_ok=True)
        raise

    print(f"Generated {markdown_path.name} and {code_path.name}")
    return markdown_path, code_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date",
        help="Practice date in YYYY-MM-DD format (defaults to today's India date).",
    )
    parser.add_argument(
        "--slot",
        choices=RUN_SLOTS,
        default=os.environ.get("CASE_SLOT", "09"),
        help="India-time run slot: 09, 12, 15, 18, or 21.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "case-studies",
        help="Output directory (default: case-studies/ in the repository).",
    )
    args = parser.parse_args()

    try:
        case_date = (
            date.fromisoformat(args.date)
            if args.date
            else datetime.now(ZoneInfo("Asia/Kolkata")).date()
        )
        output_dir = (
            args.output_dir
            if args.output_dir.is_absolute()
            else ROOT / args.output_dir
        )
        generate_daily_case_study(
            case_date, args.slot, output_dir, os.environ.get("GEMINI_API_KEY")
        )
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
