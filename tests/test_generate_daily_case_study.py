from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.generate_daily_case_study import (
    REQUIRED_HEADINGS,
    complete_case_study,
    generate_daily_case_study,
    topic_for_day,
    validate_case_study,
)


class DailyCaseStudyTests(unittest.TestCase):
    def test_topics_rotate_deterministically(self) -> None:
        start = date(2026, 1, 1)
        self.assertEqual(topic_for_day(start), topic_for_day(start))
        self.assertNotEqual(topic_for_day(start), topic_for_day(date(2026, 1, 2)))

    def test_validation_requires_all_interview_sections(self) -> None:
        complete = "\n\n".join(REQUIRED_HEADINGS)
        validate_case_study(complete)
        validate_case_study(
            complete.replace("## Follow-up questions", "## Follow-Up Questions")
        )

        with self.assertRaisesRegex(RuntimeError, "missing required sections"):
            validate_case_study("## Scenario")

    def test_missing_section_is_repaired_once(self) -> None:
        missing_heading = "## Follow-up questions"
        draft = "\n\n".join(
            heading for heading in REQUIRED_HEADINGS if heading != missing_heading
        )
        repair = f"{missing_heading}\n- What would you monitor after launch?"

        with patch(
            "scripts.generate_daily_case_study.request_case_study",
            return_value=repair,
        ) as request:
            result = complete_case_study(
                draft, date(2026, 1, 1), "RAG for enterprise knowledge", "test-key"
            )

        self.assertIn(repair, result)
        request.assert_called_once()

    def test_existing_date_skips_without_api_key(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            existing = output_dir / "2026-01-01-existing-case.md"
            existing.write_text("already generated", encoding="utf-8")

            result = generate_daily_case_study(
                date(2026, 1, 1), output_dir, api_key=None
            )

            self.assertIsNone(result)
            self.assertEqual(existing.read_text(encoding="utf-8"), "already generated")

    def test_missing_api_key_fails_clearly(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY is not set"):
                generate_daily_case_study(
                    date(2026, 1, 1), Path(temporary_directory), api_key=None
                )


if __name__ == "__main__":
    unittest.main()
