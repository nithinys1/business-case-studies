#!/usr/bin/env python3
"""Send portfolio reminders and post-merge case-study notifications."""

from __future__ import annotations

import argparse
import html
import os
import re
import smtplib
import ssl
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Mapping
from urllib.parse import urlencode
from urllib.request import Request, urlopen

PORTFOLIO_URL = "https://github.com/nithinys1/ai-engineering-case-studies"
ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_QUERY = "cat:cs.AI OR cat:cs.CL OR cat:cs.LG"
ARXIV_MAX_AGE = timedelta(days=14)
SUBJECT = "Weekly reminder: prepare an AI/ML case study"
BODY = f"""This is your weekly reminder to prepare one carefully reviewed
AI/ML case study for your portfolio:

{PORTFOLIO_URL}

Choose a question grounded in reliable public sources, separate verified facts
from assumptions, build and test a small reproducible demo, and review the
claims before you push manually. This reminder does not generate or publish
anything for you.
"""
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465
ATOM_NAMESPACE = {"atom": "http://www.w3.org/2005/Atom"}


@dataclass(frozen=True)
class ResearchLead:
    title: str
    abstract: str
    url: str
    published: datetime


def fetch_weekly_research_lead(
    now: datetime | None = None,
) -> ResearchLead:
    """Fetch the newest recent paper from arXiv AI/ML categories."""
    reference_time = now or datetime.now(timezone.utc)
    if reference_time.tzinfo is None:
        raise ValueError("now must be timezone-aware")

    query = urlencode(
        {
            "search_query": ARXIV_QUERY,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": "20",
        }
    )
    request = Request(
        f"{ARXIV_API_URL}?{query}",
        headers={"User-Agent": "business-case-studies-weekly-reminder/1.0"},
    )
    with urlopen(request, timeout=30) as response:
        feed = ET.fromstring(response.read())

    recent_leads: list[ResearchLead] = []
    for entry in feed.findall("atom:entry", ATOM_NAMESPACE):
        title = (entry.findtext("atom:title", default="", namespaces=ATOM_NAMESPACE)).strip()
        abstract = (
            entry.findtext("atom:summary", default="", namespaces=ATOM_NAMESPACE)
        ).strip()
        published_text = entry.findtext(
            "atom:published", default="", namespaces=ATOM_NAMESPACE
        ).strip()
        link_element = entry.find(
            "atom:link[@rel='alternate']", ATOM_NAMESPACE
        )
        if not title or not abstract or not published_text or link_element is None:
            continue
        published = datetime.fromisoformat(published_text.replace("Z", "+00:00"))
        age = reference_time - published
        if timedelta(0) <= age <= ARXIV_MAX_AGE:
            recent_leads.append(
                ResearchLead(
                    title=title,
                    abstract=abstract,
                    url=link_element.attrib["href"],
                    published=published,
                )
            )

    if not recent_leads:
        raise RuntimeError("arXiv returned no recent AI/ML research leads")
    return max(recent_leads, key=lambda lead: lead.published)


def build_weekly_reminder(lead: ResearchLead) -> tuple[str, str]:
    excerpt = " ".join(lead.abstract.split())
    if len(excerpt) > 420:
        excerpt = excerpt[:417].rsplit(" ", 1)[0] + "..."
    subject_title = lead.title
    if len(subject_title) > 90:
        subject_title = subject_title[:87].rstrip() + "..."
    subject = f"Weekly AI case-study idea: {subject_title}"
    body = f"""Your weekly reminder: choose and publish one carefully reviewed
AI/ML case study manually in your portfolio:

{PORTFOLIO_URL}

This week's current research lead (a paper, not a verified production incident):
{lead.title}
Published: {lead.published.date().isoformat()}
Source: {lead.url}

Abstract excerpt:
{excerpt}

Case-study prompt:
- Identify the problem and evidence described in the source.
- Propose a practical solution and a baseline to compare against.
- Build a small reproducible demo with public or synthetic data.
- Evaluate trade-offs and limitations; verify claims before publishing.

The email is a research hint only. It does not generate or publish a case study.
"""
    return subject, body


def _required_secret(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Required Actions secret {name} is missing")
    return value


def _required_value(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Required workflow value {name} is missing")
    return value


def _html_text(text: str) -> str:
    parts: list[str] = []
    cursor = 0
    for match in re.finditer(r"https?://[^\s<>]+", text):
        url = match.group()
        clean_url = url.rstrip(".,;:!?)]}")
        if not clean_url:
            continue
        end = match.start() + len(clean_url)
        parts.append(html.escape(text[cursor : match.start()]))
        escaped_url = html.escape(clean_url, quote=True)
        parts.append(
            f'<a href="{escaped_url}" style="color:#2563eb;'
            f'text-decoration:underline">{html.escape(clean_url)}</a>'
        )
        parts.append(html.escape(text[end : match.end()]))
        cursor = match.end()
    parts.append(html.escape(text[cursor:]))
    return "".join(parts).replace("\n", "<br>\n")


def format_email_html(body: str) -> str:
    """Render the existing plain-text body as a styled, escaped HTML alternative."""
    sections: list[tuple[str | None, str]] = []
    title: str | None = None
    content: list[str] = []
    for line in body.splitlines():
        marker = re.fullmatch(r"=+\s*(.+?)\s*=+", line)
        if marker:
            sections.append((title, "\n".join(content).strip()))
            title = marker.group(1)
            content = []
        else:
            content.append(line)
    sections.append((title, "\n".join(content).strip()))

    colors = ("#0f766e", "#6d28d9", "#1d4ed8", "#c2410c")
    cards: list[str] = []
    for index, (section_title, section_body) in enumerate(sections):
        if not section_title and not section_body:
            continue
        color = colors[index % len(colors)]
        is_code = section_title == "PYTHON DEMO SOURCE"
        body_background = "#111827" if is_code else "#ffffff"
        body_color = "#e5e7eb" if is_code else "#1f2937"
        font_family = (
            "Menlo,Consolas,monospace"
            if is_code
            else "Arial,Helvetica,sans-serif"
        )
        heading = ""
        if section_title:
            heading = (
                f'<tr><td bgcolor="{color}" style="padding:12px 16px;'
                f'color:#ffffff;font-family:Arial,Helvetica,sans-serif;'
                f'font-size:15px;font-weight:bold;letter-spacing:.3px">'
                f"{html.escape(section_title)}</td></tr>"
            )
        cards.append(
            f'<table role="presentation" width="100%" cellpadding="0" '
            f'cellspacing="0" border="0" style="margin:0 0 16px;'
            f'border:1px solid #dbe3ee;border-radius:8px;'
            f'border-collapse:separate">'
            f"{heading}"
            f'<tr><td bgcolor="{body_background}" style="padding:16px;'
            f'color:{body_color};font-family:{font_family};font-size:14px;'
            f'line-height:1.65;overflow-wrap:anywhere">'
            f"{_html_text(section_body)}</td></tr></table>"
        )

    return (
        '<!doctype html><html><body style="margin:0;padding:24px 12px;'
        'background-color:#eef2f7">'
        '<table role="presentation" width="100%" cellpadding="0" '
        'cellspacing="0" border="0"><tr><td align="center">'
        '<table role="presentation" width="720" cellpadding="0" '
        'cellspacing="0" border="0" style="width:100%;max-width:720px">'
        '<tr><td style="padding:0 4px">'
        f'{"".join(cards)}'
        "</td></tr></table></td></tr></table></body></html>"
    )


def build_message(
    sender: str,
    recipient: str,
    subject: str = SUBJECT,
    body: str = BODY,
) -> EmailMessage:
    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)
    message.add_alternative(format_email_html(body), subtype="html")
    return message


def send_email(
    subject: str,
    body: str,
    environment: Mapping[str, str] | None = None,
) -> None:
    values = os.environ if environment is None else environment
    sender = _required_secret(values, "REMINDER_GMAIL_USERNAME")
    recipient = _required_secret(values, "REMINDER_TO_EMAIL")
    app_password = "".join(
        _required_secret(values, "REMINDER_GMAIL_APP_PASSWORD").split()
    )
    message = build_message(sender, recipient, subject, body)

    with smtplib.SMTP_SSL(
        SMTP_HOST,
        SMTP_PORT,
        context=ssl.create_default_context(),
        timeout=30,
    ) as server:
        server.login(sender, app_password)
        server.send_message(message)

    print("Portfolio email sent.")


def send_reminder(environment: Mapping[str, str] | None = None) -> None:
    lead = fetch_weekly_research_lead()
    subject, body = build_weekly_reminder(lead)
    send_email(subject, body, environment)


def readable_markdown(markdown: str) -> str:
    lines: list[str] = []
    for original_line in markdown.splitlines():
        line = original_line
        if line.strip().startswith("```"):
            continue
        line = re.sub(r"^\s*#{1,6}\s+", "", line)
        line = re.sub(
            r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 - \2", line
        )
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
        line = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", line)
        line = re.sub(r"`([^`]+)`", r"\1", line)
        if line.strip().startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):
                continue
            line = " | ".join(cells)
        lines.append(line)
    return "\n".join(lines).strip()


def send_published_notification(
    environment: Mapping[str, str] | None = None,
) -> None:
    values = os.environ if environment is None else environment
    title = _required_value(values, "CASE_STUDY_TITLE")
    case_study_dir = _required_value(values, "CASE_STUDY_DIR")
    case_study_url = values.get("CASE_STUDY_URL", "").strip()
    pull_request_url = values.get("PULL_REQUEST_URL", "").strip()
    if not title or not case_study_url or not pull_request_url:
        raise RuntimeError(
            "CASE_STUDY_TITLE, CASE_STUDY_URL, and PULL_REQUEST_URL are required"
        )

    case_directory = Path(case_study_dir)
    article = (case_directory / "README.md").read_text(encoding="utf-8")
    code_readme = (case_directory / "code" / "README.md").read_text(
        encoding="utf-8"
    )
    python_source = (case_directory / "code" / "main.py").read_text(
        encoding="utf-8"
    )
    topic_line = next(
        (
            line.removeprefix("**Topic:**").strip()
            for line in code_readme.splitlines()
            if line.startswith("**Topic:**")
        ),
        title,
    )
    subject_topic = topic_line if len(topic_line) <= 90 else topic_line[:87] + "..."
    subject = f"Daily case study complete: {subject_topic}"
    body = f"""Today's AI/ML case study has been merged into the learning repository.

Topic: {topic_line}
Generated folder: {case_directory.name}

Read the case study: {case_study_url}
Pull request: {pull_request_url}

================ CASE STUDY GUIDE ================
{readable_markdown(article)}

================ DEMO README ================
{readable_markdown(code_readme)}

================ PYTHON DEMO SOURCE ================
{python_source.rstrip()}
"""
    send_email(subject, body, values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--published",
        action="store_true",
        help="Send a notification for a merged case study instead of the daily reminder",
    )
    arguments = parser.parse_args()
    if arguments.published:
        send_published_notification()
    else:
        send_reminder()
