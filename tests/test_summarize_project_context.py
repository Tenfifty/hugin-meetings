"""The summarizer gets the verified project's start page as context, and only then."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hugin_meetings import context as meeting_context
from hugin_meetings import pipeline, summarize
from hugin_meetings.config import MeetingsConfig, load_config
from hugin_meetings.context import MeetingContext

TS = "20261127-140122"
PAGE_TEXT = "# Exempel Care: nuläge\n\nAnna Andersson är vd. Kommunen vill testa appen.\n"
TRANSCRIPT = "mic: SPEAKER_0: Vi pratade om fältappen.\n"


class ProjectPageContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.projects = base / "projects"
        self.state = base / "state"
        self.summaries = base / "summaries"
        self.projects.mkdir()
        self.note = self.projects / "Exempel Care.md"
        self.note.write_text("# Exempel Care\n", encoding="utf-8")
        self.page = self.projects / "Exempel Care" / "Exempel Care - nuläge.md"

        cfg = load_config()
        for patcher in (
            patch.object(pipeline, "CUSTOMERS_DIR", self.projects),
            patch.object(pipeline, "TRANSCRIPT_JSON_DIR", self.state),
            patch.object(pipeline, "SUMMARY_DIR", self.summaries),
            patch.object(cfg, "language", "sv"),
            patch.object(cfg, "user_name", "David"),
            patch.object(cfg, "summarize_prompt_path", None),
            patch.object(cfg, "summary_project_context", True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_page(self, text: str = PAGE_TEXT, path: Path | None = None) -> Path:
        path = path or self.page
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def save_context(self, *, verified: bool = True, state: pipeline.CustomerState | None = None) -> None:
        if state is None:
            state = pipeline.manual_customer_state(customer_name="Exempel Care", customer_path=self.note)
        meeting_context.save_context(
            MeetingContext(
                session_id=TS,
                customer=pipeline.serialize_customer_state(state),
                verified=verified,
            )
        )

    # --- which page, if any ---------------------------------------------------

    def test_a_verified_project_with_a_start_page_gets_it(self) -> None:
        self.write_page()
        self.save_context()
        self.assertEqual(summarize.verified_project_page(TS), self.page)

    def test_no_start_page_means_no_context(self) -> None:
        self.save_context()
        self.assertIsNone(summarize.verified_project_page(TS))

    def test_an_empty_start_page_means_no_context(self) -> None:
        self.write_page("  \n")
        self.save_context()
        self.assertIsNone(summarize.verified_project_page(TS))

    def test_an_unverified_session_gets_no_context(self) -> None:
        """The customer block says verified, but the session was never confirmed."""
        self.write_page()
        self.save_context(verified=False)
        self.assertIsNone(summarize.verified_project_page(TS))

    def test_a_guessed_customer_gets_no_context(self) -> None:
        self.write_page()
        state = pipeline.manual_customer_state(customer_name="Exempel Care", customer_path=self.note)
        state.verified = False
        self.save_context(state=state)
        self.assertIsNone(summarize.verified_project_page(TS))

    def test_a_session_without_a_project_gets_no_context(self) -> None:
        self.write_page()
        state = pipeline.CustomerState(action="no_match", confidence="high", rationale="", model="manual", verified=True)
        self.save_context(state=state)
        self.assertIsNone(summarize.verified_project_page(TS))

    def test_a_session_without_a_context_gets_no_context(self) -> None:
        self.write_page()
        self.assertIsNone(summarize.verified_project_page(TS))

    def test_the_switch_turns_it_off(self) -> None:
        self.write_page()
        self.save_context()
        with patch.object(load_config(), "summary_project_context", False):
            self.assertIsNone(summarize.verified_project_page(TS))

    def test_an_inactive_project_has_its_page_beside_it(self) -> None:
        note = self.projects / "inaktiva" / "Gammalt Projekt.md"
        note.parent.mkdir()
        note.write_text("# Gammalt Projekt\n", encoding="utf-8")
        page = self.write_page(path=self.projects / "inaktiva" / "Gammalt Projekt" / "Gammalt Projekt - nuläge.md")
        self.save_context(state=pipeline.manual_customer_state(customer_name="Gammalt Projekt", customer_path=note))
        self.assertEqual(summarize.verified_project_page(TS), page)

    def test_the_page_name_follows_the_language(self) -> None:
        self.write_page()
        page = self.write_page(path=self.projects / "Exempel Care" / "Exempel Care - current state.md")
        self.save_context()
        with patch.object(load_config(), "language", "en"):
            self.assertEqual(summarize.verified_project_page(TS), page)

    # --- the prompt -------------------------------------------------------------

    def test_without_a_page_the_prompt_is_unchanged(self) -> None:
        expected = f"{summarize._load_prompt()}\n\nTranscript:\n\n{TRANSCRIPT}"
        self.assertEqual(summarize.build_prompt(TRANSCRIPT), expected)

    def test_with_a_page_the_block_sits_between_prompt_and_transcript(self) -> None:
        page = self.write_page()
        prompt = summarize.build_prompt(TRANSCRIPT, page)

        self.assertTrue(prompt.startswith(summarize._load_prompt()))
        self.assertTrue(prompt.endswith(f"Transcript:\n\n{TRANSCRIPT}"))
        block = prompt.index("## Projektkontext")
        rule = prompt.index("Skriv ingenting som bara står på projektsidan.")
        page_at = prompt.index("Anna Andersson är vd.")
        self.assertLess(len(summarize._load_prompt()), block)
        self.assertLess(block, rule)
        self.assertLess(rule, page_at)
        self.assertLess(page_at, prompt.index("</projektsida>"))
        self.assertLess(prompt.index("</projektsida>"), prompt.index("Transcript:"))
        self.assertNotIn("{{project_page}}", prompt)

    def test_the_english_block_is_used_for_english(self) -> None:
        page = self.write_page()
        with patch.object(load_config(), "language", "en"):
            prompt = summarize.build_prompt(TRANSCRIPT, page)
        self.assertIn("## Project context", prompt)
        self.assertIn("Write nothing that is only on the project page.", prompt)
        self.assertIn("<project_page>\n# Exempel Care: nuläge", prompt)
        self.assertNotIn("## Projektkontext", prompt)

    # --- the stage ----------------------------------------------------------------

    def test_the_stage_sends_the_page_and_records_it(self) -> None:
        self.write_page()
        self.save_context()
        transcript = Path(self.tmp.name) / f"transcript-{TS}.md"
        transcript.write_text(TRANSCRIPT, encoding="utf-8")

        with patch.object(summarize, "run_prompt", return_value="## Mötessammanfattning\n\nKort.") as run:
            summarize.process_transcript("default", transcript)

        sent = run.call_args.args[2]
        self.assertIn("Anna Andersson är vd.", sent)
        self.assertTrue(pipeline.summary_md_path(TS).read_text().startswith("## Mötessammanfattning"))
        applied = meeting_context.load_context(TS).applied
        self.assertEqual(applied["summary_project_page"], str(self.page))

    def test_the_stage_without_a_page_sends_todays_prompt(self) -> None:
        self.save_context(verified=False)
        self.write_page()
        transcript = Path(self.tmp.name) / f"transcript-{TS}.md"
        transcript.write_text(TRANSCRIPT, encoding="utf-8")

        with patch.object(summarize, "run_prompt", return_value="## Mötessammanfattning\n\nKort.") as run:
            summarize.process_transcript("default", transcript)

        self.assertEqual(run.call_args.args[2], f"{summarize._load_prompt()}\n\nTranscript:\n\n{TRANSCRIPT}")
        self.assertEqual(meeting_context.load_context(TS).applied["summary_project_page"], "")


class SwitchConfigTests(unittest.TestCase):
    def test_on_unless_turned_off(self) -> None:
        self.assertTrue(MeetingsConfig.from_merged({}).summary_project_context)
        off = MeetingsConfig.from_merged({"meetings": {"summary_project_context": False}})
        self.assertFalse(off.summary_project_context)


if __name__ == "__main__":
    unittest.main()
