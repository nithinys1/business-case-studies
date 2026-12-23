#!/usr/bin/env python3
"""Generate one dated AI/ML interview case study using the Gemini API."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
from datetime import date, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

MODEL = "gemini-3.5-flash-lite"
MAX_API_ATTEMPTS = 3
RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL}:generateContent"
)
ROOT = Path(__file__).resolve().parents[1]
RUN_SLOTS = ("09", "12", "15", "18", "21")
TOPICS = (
    "Classical ML: demand forecasting, seasonality, and temporal validation",
    "Classical ML: imbalanced fraud classification and threshold selection",
    "ML systems: recommendation and ranking with online experimentation",
    "ML systems: anomaly detection and production drift",
    "NLP: entity extraction and document understanding",
    "NLP: semantic search, embeddings, and reranking",
    "GenAI: RAG for enterprise knowledge with grounded answers",
    "GenAI: customer-support assistants with safe escalation",
    "LLM systems: evaluation harnesses and judge calibration",
    "LLM systems: tool-using agents versus deterministic workflows",
    "LLM safety: prompt injection and defense in depth",
    "LLM adaptation: fine-tuning versus prompting versus RAG",
    "Multimodal AI: extracting information from documents and images",
    "AI Scientist: experiment design, ablations, and statistical significance",
    "AI Scientist: causal inference and uplift modeling",
    "AI Scientist: hypothesis-driven research and reproducibility",
    "Hybrid AI: combining predictive ML with LLM reasoning",
    "AI infrastructure: inference latency, throughput, and cost",
    "Ranking systems: offline-online metric alignment",
    "Forecasting: uncertainty, calibration, and cold-start behavior",
    "MLOps: reproducible training, feature stores, and safe model rollback",
)
REQUIRED_HEADINGS = (
    "## Role focus and learning goals",
    "## Interview scenario",
    "## Problem diagnosis and root cause",
    "## Requirements, constraints, and assumptions",
    "## Assumptions, limits, and facts to verify",
    "## Clarifying questions to ask",
    "## Problem framing: ML, GenAI, or hybrid?",
    "## Recommended solution and architecture",
    "## Why these tools and techniques?",
    "## Step-by-step implementation",
    "## Worked example",
    "## Evaluation plan and success metrics",
    "## Deployment, monitoring, and safety",
    "## Trade-offs and failure modes",
    "## 90-second interview answer",
    "## Likely follow-up questions and answer outlines",
    "## Study checklist",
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
    return f"""Create a detailed, solved interview preparation guide for a candidate
targeting GenAI Engineer, LLM Engineer, Hybrid AI/ML Engineer, ML Engineer,
NLP Engineer, or AI Scientist roles.

Role/topic focus: {topic}
Practice date: {case_date.isoformat()}

Create an original, fictional business scenario that could credibly appear in a
technical interview. Teach the reader how to reason through it, not just what
tools to name. Never imply that a real company achieved the illustrative
outcomes. Label assumptions and example numbers as hypothetical; do not invent
citations, benchmarks, product capabilities, or pricing.

Return detailed Markdown using every heading below exactly once:
## Role focus and learning goals
## Interview scenario
## Problem diagnosis and root cause
## Requirements, constraints, and assumptions
## Assumptions, limits, and facts to verify
## Clarifying questions to ask
## Problem framing: ML, GenAI, or hybrid?
## Recommended solution and architecture
## Why these tools and techniques?
## Step-by-step implementation
## Worked example
## Evaluation plan and success metrics
## Deployment, monitoring, and safety
## Trade-offs and failure modes
## 90-second interview answer
## Likely follow-up questions and answer outlines
## Study checklist

Make the guide useful for a real interview:
- State the business context, user, symptom, impact, and precise problem to solve.
- Explain root-cause hypotheses and what evidence would confirm or reject them.
- Include realistic constraints, assumptions, and high-value questions a candidate
  should ask before proposing a solution.
- Separate fictional scenario inputs and target metrics from general engineering
  guidance. In the facts-to-verify section, list product, licensing, model,
  privacy, and performance claims that a candidate must confirm from current
  primary documentation before citing them in an interview.
- Avoid absolute claims such as "guarantees accuracy", "eliminates hallucinations",
  or "always scales". Explain residual uncertainty, failure cases, and required
  validation. Do not invent vendor capabilities or imply a tool meets a business
  requirement without evidence.
- Compare a conventional ML approach, an LLM/GenAI approach, and a hybrid
  approach when relevant. Explain why the recommended formulation fits.
- Show a text architecture/data-flow diagram and trace one request or example
  through the system end to end.
- For each important tool or technique, explain what it does, why it fits this
  case, what it costs or risks, and when a simpler alternative would be better.
  Define specialist terms on first use.
- Give an ordered implementation plan, including data preparation, baseline,
  model/prompt/retrieval choices, failure handling, and rollout.
- Work through a small example with explicitly hypothetical inputs and outputs.
- Specify measurable offline and online evaluation where appropriate. Define
  metrics, give formulas or calculation steps, and state how to avoid leakage
  or misleading comparisons. For AI Scientist cases, cover hypotheses,
  controls, ablations, uncertainty, and reproducibility.
- Cover privacy, security, safety, observability, latency, cost, and human
  escalation where relevant.
- Include a polished 90-second spoken answer and likely interviewer follow-ups
  with concise answer outlines.
- End with actionable revision points, not a generic conclusion.

Do not make the reader memorize vendor names. Prefer tool categories and explain
the selection criteria. No external citations are required; if a source URL or
fact is uncertain, omit it and explicitly mark what the candidate should verify.
Finish with a note that the case and all sample data/results are illustrative
interview practice, not verified business outcomes."""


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
    prompt: str,
    api_key: str,
    max_output_tokens: int = 2200,
    temperature: float = 0.7,
) -> str:
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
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

    for attempt in range(1, MAX_API_ATTEMPTS + 1):
        try:
            with urlopen(request, timeout=90) as response:
                result = json.load(response)
            break
        except HTTPError as error:
            if error.code not in RETRYABLE_HTTP_CODES or attempt == MAX_API_ATTEMPTS:
                if error.code == 429:
                    detail = (
                        f"rate limit or quota was reached after {attempt} attempts "
                        "(HTTP 429)"
                    )
                elif error.code in RETRYABLE_HTTP_CODES:
                    detail = (
                        f"remained unavailable after {attempt} attempts "
                        f"(HTTP {error.code})"
                    )
                else:
                    detail = (
                        f"request failed with HTTP {error.code}; "
                        "verify the API key and request"
                    )
                error.close()
                raise RuntimeError(f"Gemini API {detail}.") from error

            retry_after = error.headers.get("Retry-After") if error.headers else None
            try:
                delay = int(retry_after) if retry_after else 2 ** (attempt - 1)
            except ValueError:
                delay = 2 ** (attempt - 1)
            delay = min(max(delay, 0), 30)
            error.close()
            print(
                f"Gemini API returned HTTP {error.code}; "
                f"retrying in {delay} seconds "
                f"({attempt + 1}/{MAX_API_ATTEMPTS}).",
                file=sys.stderr,
            )
            time.sleep(delay)
        except URLError as error:
            raise RuntimeError(
                f"Could not reach the Gemini API: {error.reason}"
            ) from error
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


def build_code_readme(topic: str, case_date: date, slot: str) -> str:
    return f"""# Python demo

**Topic:** {topic}

**Practice run:** {case_date.isoformat()} at {slot}:00 India Standard Time
**Related guide:** [Read the case study](../README.md)

This AI-generated demo uses synthetic data and Python's standard library. It is
for interview practice, not production use, and does not connect to a real model
or external service.

Run it from this directory with Python 3.12:

```bash
python main.py
```

Review the source before running it."""


def generate_python_demo(
    case_date: date, topic: str, article: str, api_key: str
) -> str:
    prompt = build_code_prompt(case_date, topic, article)
    response = request_case_study(
        prompt, api_key, max_output_tokens=1800, temperature=0.2
    )
    last_error: RuntimeError | None = None
    try:
        return extract_python_code(response)
    except RuntimeError as error:
        last_error = error

    max_repairs = 2
    for repair_number in range(1, max_repairs + 1):
        print(
            f"Python demo failed validation; requesting repair "
            f"{repair_number}/{max_repairs}: {last_error}"
        )
        repair_prompt = f"""Rewrite this rejected Python demo as valid, concise
Python 3.12 for the interview topic "{topic}".

Use only the standard library and deterministic synthetic data. Do not use
network access, external services, environment variables, secrets, filesystem
access or writes, shell/process execution, third-party packages, eval, exec,
compile, __import__, input, or open. Put runnable work inside main() and call it
under a __main__ guard. Return exactly one fenced Python code block, with no
prose or other code blocks.

The previous demo failed static validation with this error:
{last_error}

Correct this previous response:
{response}"""
        repaired_response = request_case_study(
            repair_prompt,
            api_key,
            max_output_tokens=1800,
            temperature=0.2,
        )
        try:
            return extract_python_code(repaired_response)
        except RuntimeError as error:
            last_error = error
            response = repaired_response

    raise RuntimeError(
        f"Generated Python demo failed validation after {max_repairs} repairs: "
        f"{last_error}"
    ) from last_error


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
        repair = request_case_study(prompt, api_key, max_output_tokens=3500)
        article = f"{article.rstrip()}\n\n{repair.strip()}"

    validate_case_study(article)
    return article


def generate_daily_case_study(
    case_date: date, slot: str, output_dir: Path, api_key: str | None
) -> tuple[Path, Path] | None:
    if slot not in RUN_SLOTS:
        raise ValueError(f"Unknown run slot: {slot}")

    output_dir.mkdir(parents=True, exist_ok=True)
    topic = topic_for_run(case_date, slot)
    topic_directory = output_dir / slugify(topic)
    run_directory = topic_directory / f"{case_date.isoformat()}-{slot}"
    markdown_path = run_directory / "README.md"
    code_directory = run_directory / "code"
    code_path = code_directory / "main.py"
    code_readme_path = code_directory / "README.md"
    expected_outputs = (markdown_path, code_path, code_readme_path)
    existing_outputs = [path.is_file() for path in expected_outputs]
    if all(existing_outputs):
        print(
            f"A case study for {topic} on {case_date.isoformat()} slot {slot} "
            "already exists; skipping."
        )
        return None
    if any(existing_outputs):
        raise RuntimeError(
            f"Some outputs for {topic} on {case_date.isoformat()} slot {slot} "
            "already exist; "
            "resolve the partial output before retrying."
        )

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it as a GitHub Actions repository secret."
        )

    article = request_case_study(
        build_prompt(case_date, topic), api_key, max_output_tokens=5200
    )
    article = complete_case_study(article, case_date, topic, api_key)
    code = generate_python_demo(case_date, topic, article, api_key)

    content = (
        f"# AI-Generated Daily Case Study: {topic}\n\n"
        f"**Practice date:** {case_date.isoformat()}  \n"
        f"**Run slot:** {slot}:00 India Standard Time  \n"
        "**Disclosure:** AI-generated interview practice; scenario and "
        "example metrics are illustrative.\n\n"
        f"{article.rstrip()}\n"
    )
    code_readme = build_code_readme(topic, case_date, slot)
    created_paths: list[Path] = []
    try:
        code_directory.mkdir(parents=True, exist_ok=True)
        for path, file_content in (
            (markdown_path, content),
            (code_path, code),
            (code_readme_path, code_readme),
        ):
            with path.open("x", encoding="utf-8") as file:
                created_paths.append(path)
                file.write(file_content)
    except FileExistsError:
        for path in created_paths:
            path.unlink(missing_ok=True)
        print(
            f"Outputs for {case_date.isoformat()} slot {slot} already exist; "
            "skipping."
        )
        return None
    except OSError:
        for path in created_paths:
            path.unlink(missing_ok=True)
        raise

    print(f"Generated {topic_directory.name}/{run_directory.name}")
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
