import unittest
from unittest.mock import patch

from scripts.send_case_study_reminder import (
    PORTFOLIO_URL,
    build_message,
    send_reminder,
)


class CaseStudyReminderTests(unittest.TestCase):
    def test_message_points_to_manual_portfolio_work(self) -> None:
        message = build_message("sender@example.com", "reader@example.com")

        self.assertEqual(message["To"], "reader@example.com")
        self.assertIn(PORTFOLIO_URL, message.get_content())
        self.assertIn("push manually", message.get_content())
        self.assertIn("does not generate or publish", message.get_content())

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

        with patch("scripts.send_case_study_reminder.smtplib.SMTP_SSL") as smtp_ssl:
            server = smtp_ssl.return_value.__enter__.return_value
            send_reminder(environment)

        smtp_ssl.assert_called_once()
        server.login.assert_called_once_with("sender@example.com", "abcdefghijklmnop")
        server.send_message.assert_called_once()


if __name__ == "__main__":
    unittest.main()
