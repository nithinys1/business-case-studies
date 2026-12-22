from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.send_case_study_reminder import (
    PORTFOLIO_URL,
    ResearchLead,
    build_message,
    build_weekly_reminder,
    fetch_weekly_research_lead,
    readable_markdown,
    send_published_notification,
    send_reminder,
)


class CaseStudyReminderTests(unittest.TestCase):
    def test_message_keeps_plain_text_and_adds_safe_colorful_html(self) -> None:
        body = (
            "Today's case study.\n\n"
            "================ CASE STUDY GUIDE ================\n"
            "Topic: <Forecasting & calibration>\n"
            "Read more: https://example.com/case"
        )
        message = build_message("sender@example.com", "reader@example.com", body=body)
        plain_part = message.get_body(preferencelist=("plain",))
        html_part = message.get_body(preferencelist=("html",))

        self.assertIsNotNone(plain_part)
        self.assertIsNotNone(html_part)
        self.assertEqual(plain_part.get_content().strip(), body)
        self.assertEqual(message.get_content_type(), "multipart/alternative")
        html_body = html_part.get_content()
        self.assertIn("background-color:#eef2f7", html_body)
        self.assertIn("CASE STUDY GUIDE", html_body)
        self.assertIn("&lt;Forecasting &amp; calibration&gt;", html_body)
        self.assertIn('href="https://example.com/case"', html_body)

    def test_message_points_to_manual_portfolio_work(self) -> None:
        message = build_message("sender@example.com", "reader@example.com")
        plain_part = message.get_body(preferencelist=("plain",))

        self.assertEqual(message["To"], "reader@example.com")
        self.assertIn(PORTFOLIO_URL, plain_part.get_content())
        self.assertIn("push manually", plain_part.get_content())
        self.assertIn("does not generate or publish", plain_part.get_content())

    def test_weekly_prompt_uses_recent_research_lead(self) -> None:
        lead = ResearchLead(
            title="Cost-aware agentic RAG",
            abstract="Agents need to balance answer quality and serving cost.",
            url="https://arxiv.org/abs/2612.34804",
            published=datetime(2026, 12, 21, tzinfo=timezone.utc),
        )

        subject, body = build_weekly_reminder(lead)

        self.assertIn("Weekly AI case-study idea", subject)
        self.assertIn(lead.title, body)
        self.assertIn(lead.url, body)
        self.assertIn("baseline", body)
        self.assertIn(PORTFOLIO_URL, body)

    def test_arxiv_reader_selects_latest_recent_paper(self) -> None:
        feed = b"""<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <title>Older AI paper</title>
            <published>2026-12-01T10:00:00Z</published>
            <summary>Old abstract.</summary>
            <link rel="alternate" href="https://arxiv.org/abs/2612.00001"/>
          </entry>
          <entry>
            <title>Current AI paper</title>
            <published>2026-12-21T10:00:00Z</published>
            <summary>Current abstract.</summary>
            <link rel="alternate" href="https://arxiv.org/abs/2612.00002"/>
          </entry>
        </feed>
        """

        with patch(
            "scripts.send_case_study_reminder.urlopen",
            return_value=BytesIO(feed),
        ):
            lead = fetch_weekly_research_lead(
                datetime(2026, 12, 22, tzinfo=timezone.utc)
            )

        self.assertEqual(lead.title, "Current AI paper")
        self.assertEqual(lead.url, "https://arxiv.org/abs/2612.00002")

    def test_readable_markdown_keeps_link_targets_and_removes_markup(self) -> None:
        result = readable_markdown("# Title\n\n**Bold** [paper](https://example.com)")

        self.assertEqual(result, "Title\n\nBold paper - https://example.com")

    def test_published_notification_includes_title_and_direct_links(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            case_directory = Path(temporary_directory)
            code_directory = case_directory / "code"
            code_directory.mkdir()
            (case_directory / "README.md").write_text(
                "# Daily case study\n\n## Problem\n**Synthetic article content.**\n",
                encoding="utf-8",
            )
            (code_directory / "README.md").write_text(
                "# Demo\n\n**Topic:** RAG evaluation with limited labels\n",
                encoding="utf-8",
            )
            (code_directory / "main.py").write_text(
                "print('full demo source')\n", encoding="utf-8"
            )
            environment = {
                "REMINDER_TO_EMAIL": "reader@example.com",
                "REMINDER_GMAIL_USERNAME": "sender@example.com",
                "REMINDER_GMAIL_APP_PASSWORD": "app-password",
                "CASE_STUDY_TITLE": "Daily case study",
                "CASE_STUDY_DIR": temporary_directory,
                "CASE_STUDY_URL": "https://github.com/example/repo/blob/main/case.md",
                "PULL_REQUEST_URL": "https://github.com/example/repo/pull/42",
            }

            with patch(
                "scripts.send_case_study_reminder.smtplib.SMTP_SSL"
            ) as smtp_ssl:
                server = smtp_ssl.return_value.__enter__.return_value
                send_published_notification(environment)

            message = server.send_message.call_args.args[0]
            self.assertEqual(
                message["Subject"],
                "Daily case study complete: RAG evaluation with limited labels",
            )
            content = message.get_body(preferencelist=("plain",)).get_content()
            self.assertIn(environment["CASE_STUDY_URL"], content)
            self.assertIn(environment["PULL_REQUEST_URL"], content)
            self.assertIn("Synthetic article content.", content)
            self.assertIn("print('full demo source')", content)

    def test_published_notification_requires_case_metadata(self) -> None:
        environment = {
            "REMINDER_TO_EMAIL": "reader@example.com",
            "REMINDER_GMAIL_USERNAME": "sender@example.com",
            "REMINDER_GMAIL_APP_PASSWORD": "app-password",
        }

        with patch("scripts.send_case_study_reminder.smtplib.SMTP_SSL") as smtp:
            with self.assertRaisesRegex(RuntimeError, "CASE_STUDY_TITLE"):
                send_published_notification(environment)

        smtp.assert_not_called()

    def test_missing_secret_fails_before_connecting(self) -> None:
        with patch("scripts.send_case_study_reminder.smtplib.SMTP_SSL") as smtp:
            with self.assertRaisesRegex(RuntimeError, "REMINDER_TO_EMAIL"):
                send_reminder(
                    {
                        "REMINDER_GMAIL_USERNAME": "sender@example.com",
                        "REMINDER_GMAIL_APP_PASSWORD": "app-password",
                    }
                )

        smtp.assert_not_called()

    def test_sends_using_gmail_ssl_and_app_password(self) -> None:
        environment = {
            "REMINDER_TO_EMAIL": "reader@example.com",
            "REMINDER_GMAIL_USERNAME": "sender@example.com",
            "REMINDER_GMAIL_APP_PASSWORD": "abcd efgh ijkl mnop",
        }
        lead = ResearchLead(
            title="Test research topic",
            abstract="Test abstract.",
            url="https://arxiv.org/abs/2612.00000",
            published=datetime(2026, 12, 21, tzinfo=timezone.utc),
        )

        with (
            patch(
                "scripts.send_case_study_reminder.fetch_weekly_research_lead",
                return_value=lead,
            ),
            patch(
                "scripts.send_case_study_reminder.smtplib.SMTP_SSL"
            ) as smtp_ssl,
        ):
            server = smtp_ssl.return_value.__enter__.return_value
            send_reminder(environment)

        smtp_ssl.assert_called_once()
        server.login.assert_called_once_with("sender@example.com", "abcdefghijklmnop")
        server.send_message.assert_called_once()


if __name__ == "__main__":
    unittest.main()
