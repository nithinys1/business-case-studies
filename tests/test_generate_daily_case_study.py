from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
import unittest
from unittest.mock import patch

from scripts.generate_daily_case_study import (
    MAX_API_ATTEMPTS,
    REQUIRED_HEADINGS,
    RUN_SLOTS,
    complete_case_study,
    extract_python_code,
    generate_python_demo,
    generate_daily_case_study,
    request_case_study,
    slugify,
    topic_for_run,
    validate_demo_code,
    validate_case_study,
)


class DailyCaseStudyTests(unittest.TestCase):
    def test_transient_api_error_is_retried_and_then_succeeds(self) -> None:
        unavailable = HTTPError(
            "https://example.test",
            503,
            "Unavailable",
            {"Retry-After": "0"},
            BytesIO(),
        )
        response = BytesIO(
            b'{"candidates":[{"content":{"parts":[{"text":"generated"}]}}]}'
        )

        with (
            patch(
                "scripts.generate_daily_case_study.urlopen",
                side_effect=[unavailable, response],
            ) as urlopen,
            patch("scripts.generate_daily_case_study.time.sleep") as sleep,
        ):
            result = request_case_study("prompt", "test-key")

        self.assertEqual(result, "generated")
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(0)

    def test_retryable_api_error_stops_after_bounded_attempts(self) -> None:
        failures = [
            HTTPError("https://example.test", 503, "Unavailable", {}, BytesIO())
            for _ in range(MAX_API_ATTEMPTS)
        ]

        with (
            patch(
                "scripts.generate_daily_case_study.urlopen", side_effect=failures
            ) as urlopen,
            patch("scripts.generate_daily_case_study.time.sleep"),
        ):
            with self.assertRaisesRegex(RuntimeError, "unavailable after 3 attempts"):
                request_case_study("prompt", "test-key")

        self.assertEqual(urlopen.call_count, MAX_API_ATTEMPTS)

    def test_non_retryable_api_error_fails_without_retrying(self) -> None:
        unauthorized = HTTPError(
            "https://example.test", 403, "Forbidden", {}, BytesIO()
        )

        with patch(
            "scripts.generate_daily_case_study.urlopen", side_effect=unauthorized
        ) as urlopen:
            with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
                request_case_study("prompt", "test-key")

        urlopen.assert_called_once()

    def test_each_daily_slot_gets_a_deterministic_topic(self) -> None:
        case_date = date(2026, 1, 1)
        topics = [topic_for_run(case_date, slot) for slot in RUN_SLOTS]

        self.assertEqual(topics, [topic_for_run(case_date, slot) for slot in RUN_SLOTS])
        self.assertEqual(len(set(topics)), len(RUN_SLOTS))

    def test_validation_requires_all_interview_sections(self) -> None:
        complete = "\n\n".join(REQUIRED_HEADINGS)
        validate_case_study(complete)
        validate_case_study(
            complete.replace("## Follow-up questions", "## Follow-Up Questions")
        )

        with self.assertRaisesRegex(RuntimeError, "missing required sections"):
            validate_case_study("## Scenario")

    def test_python_demo_is_extracted_and_statically_checked(self) -> None:
        code = "def main():\n    print('demo')\n\nif __name__ == '__main__':\n    main()"
        result = extract_python_code(f"```python\n{code}\n```")

        self.assertIn("AI-generated illustrative interview demo", result)
        with self.assertRaisesRegex(RuntimeError, "unsupported module"):
            validate_demo_code("import subprocess")
        with self.assertRaisesRegex(RuntimeError, "blocked function"):
            validate_demo_code("open('private.txt')")

    def test_invalid_python_demo_gets_one_repair(self) -> None:
        rejected = "```python\nThis is not valid Python\n```"
        repaired = "```python\nprint('valid demo')\n```"

        with patch(
            "scripts.generate_daily_case_study.request_case_study",
            side_effect=[rejected, repaired],
        ) as request:
            result = generate_python_demo(
                date(2026, 1, 1),
                "GenAI: RAG",
                "A fictional retrieval case.",
                "test-key",
            )

        self.assertIn("print('valid demo')", result)
        self.assertEqual(request.call_count, 2)

    def test_invalid_repair_gets_a_second_repair(self) -> None:
        rejected = "```python\nThis is not valid Python\n```"
        second_rejected = "```python\nStill not valid Python\n```"
        repaired = "```python\nprint('valid after another repair')\n```"

        with patch(
            "scripts.generate_daily_case_study.request_case_study",
            side_effect=[rejected, second_rejected, repaired],
        ) as request:
            result = generate_python_demo(
                date(2026, 1, 1),
                "GenAI: RAG",
                "A fictional retrieval case.",
                "test-key",
            )

        self.assertIn("print('valid after another repair')", result)
        self.assertEqual(request.call_count, 3)

    def test_generation_writes_markdown_and_python_pair(self) -> None:
        article = "\n\n".join(REQUIRED_HEADINGS)
        code = "```python\nprint('synthetic demo')\n```"

        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            with patch(
                "scripts.generate_daily_case_study.request_case_study",
                side_effect=[article, code],
            ) as request:
                outputs = generate_daily_case_study(
                    date(2026, 1, 1), "09", output_dir, api_key="test-key"
                )

            self.assertIsNotNone(outputs)
            markdown_path, code_path = outputs
            self.assertTrue(markdown_path.is_file())
            self.assertTrue(code_path.is_file())
            self.assertEqual(markdown_path.name, "README.md")
            self.assertEqual(code_path.parent.name, "code")
            self.assertTrue((code_path.parent / "README.md").is_file())
            self.assertEqual(
                markdown_path.parent.parent.name,
                slugify(topic_for_run(date(2026, 1, 1), "09")),
            )
            self.assertIn("AI-Generated Daily Case Study", markdown_path.read_text())
            self.assertIn("AI-generated illustrative interview demo", code_path.read_text())
            self.assertIn(
                "../README.md",
                (code_path.parent / "README.md").read_text(encoding="utf-8"),
            )
            self.assertEqual(request.call_count, 2)

    def test_missing_section_is_repaired_once(self) -> None:
        missing_heading = "## Likely follow-up questions and answer outlines"
        draft = "\n\n".join(
            heading for heading in REQUIRED_HEADINGS if heading != missing_heading
        )
        repair = f"{missing_heading}\n- How would you monitor this after launch?"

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
            topic_directory = output_dir / slugify(
                topic_for_run(date(2026, 1, 1), "09")
            )
            run_directory = topic_directory / "2026-01-01-09"
            code_directory = run_directory / "code"
            code_directory.mkdir(parents=True)
            markdown = run_directory / "README.md"
            code = code_directory / "main.py"
            code_readme = code_directory / "README.md"
            markdown.write_text("already generated", encoding="utf-8")
            code.write_text("print('already generated')", encoding="utf-8")
            code_readme.write_text("run instructions", encoding="utf-8")

            result = generate_daily_case_study(
                date(2026, 1, 1), "09", output_dir, api_key=None
            )

            self.assertIsNone(result)
            self.assertEqual(markdown.read_text(encoding="utf-8"), "already generated")

    def test_missing_api_key_fails_clearly(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY is not set"):
                generate_daily_case_study(
                    date(2026, 1, 1), "09", Path(temporary_directory), api_key=None
                )


if __name__ == "__main__":
    unittest.main()
