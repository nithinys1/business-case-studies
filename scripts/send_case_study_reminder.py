#!/usr/bin/env python3
"""Send a daily email reminder to prepare a case study for the portfolio."""

from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage
from typing import Mapping

PORTFOLIO_URL = "https://github.com/nithinys1/ai-engineering-case-studies"
SUBJECT = "Reminder: prepare this week's AI/ML case study"
BODY = f"""This is your daily reminder to make progress on one carefully reviewed
AI/ML case study for your portfolio:

{PORTFOLIO_URL}

Choose a question grounded in reliable public sources, separate verified facts
from assumptions, build and test a small reproducible demo, and review the
claims before you push manually. This reminder does not generate or publish
anything for you.
"""
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465


def _required_secret(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Required Actions secret {name} is missing")
    return value


def build_message(sender: str, recipient: str) -> EmailMessage:
    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = SUBJECT
    message.set_content(BODY)
    return message


def send_reminder(environment: Mapping[str, str] | None = None) -> None:
    values = os.environ if environment is None else environment
    sender = _required_secret(values, "REMINDER_GMAIL_USERNAME")
    recipient = _required_secret(values, "REMINDER_TO_EMAIL")
    app_password = "".join(
        _required_secret(values, "REMINDER_GMAIL_APP_PASSWORD").split()
    )
    message = build_message(sender, recipient)

    with smtplib.SMTP_SSL(
        SMTP_HOST,
        SMTP_PORT,
        context=ssl.create_default_context(),
        timeout=30,
    ) as server:
        server.login(sender, app_password)
        server.send_message(message)

    print("Portfolio reminder email sent.")


if __name__ == "__main__":
    send_reminder()
