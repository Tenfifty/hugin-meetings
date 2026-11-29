"""What the user took on in a meeting is offered in the inbox of the GTD file."""

from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hugin import inbox as hugin_inbox

from hugin_meetings import context as meeting_context
from hugin_meetings import inbox, pipeline, summarize
from hugin_meetings.config import load_config
from hugin_meetings.context import MeetingContext

TS = "20261123-140353"
HEADER = "### För David"
SUMMARY = """\
## Mötessammanfattning

Designfrysningen flyttas till den 10 december.

### Om mötet

Avstämning i Mölndal.

### För David

- Lägga fram förslaget om högre bemanning fram till 10 december.
  Förslaget behöver ta hänsyn till demon.
- Fråga Erik om hans portabla skärm går att använda som reservskärm.

### Osäkerheter

Talaretiketterna är osäkra.
"""
GTD = """\
# Todo
## Soon
- [ ] Kontakta Robin
- [x] Redan gjord
## Tillägg
- [ ] Kleer `{every_n_days_from: [2026-05-29, 7]}`
"""
JOURNAL = """\
# Journal 2026

## <2026-11-23 Mon>
### Agenda
- [x] Kolla Erik skärm
- [ ] Bestäm svar till Joel
## <2026-11-22 Sun>
### Agenda
- [x] Klipp naglar
"""


class InboxTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.state = base / "state"
        self.gtd = base / "gtd.md"
        self.gtd.write_text(GTD, encoding="utf-8")
        self.journal = base / "journal.md"
        self.journal.write_text(JOURNAL, encoding="utf-8")
        self.summaries = base / "summaries"
        self.summary = self.summaries / "2026" / f"summary-{TS}.md"
        self.summary.parent.mkdir(parents=True)
        self.summary.write_text(SUMMARY, encoding="utf-8")

        cfg = load_config()
        self.raw = {"gtd_path": str(self.gtd), "inbox": {"state_dir": str(base / "hugin-state")}}
        section_re = re.compile(
            rf"^{re.escape(HEADER)}\s*$.*?(?=^### |\Z)", re.MULTILINE | re.DOTALL
        )
        for patcher in (
            patch.object(pipeline, "PERSONAL_SECTION_RE", section_re),
            patch.object(pipeline, "TRANSCRIPT_JSON_DIR", self.state),
            patch.object(pipeline, "SUMMARY_DIR", self.summaries),
            patch.object(cfg, "raw", self.raw),
            patch.object(cfg, "language", "sv"),
            patch.object(cfg, "user_name", "David"),
            patch.object(cfg, "journal_path", self.journal),
            patch.object(cfg, "summary_header", "## Mötessammanfattning"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        meeting_context.save_context(MeetingContext(session_id=TS))

    def model(self, answer: str | Exception):
        """Patch the model call; the mock records the prompt it was given."""
        side = {"side_effect": answer} if isinstance(answer, Exception) else {"return_value": answer}
        patcher = patch.object(inbox, "run_prompt", **side)
        mock = patcher.start()
        self.addCleanup(patcher.stop)
        return mock

    def inbox_lines(self) -> list[str]:
        text = self.gtd.read_text(encoding="utf-8")
        if "## Inkorg\n" not in text:
            return []
        return text.split("## Inkorg\n")[1].split("## Soon")[0].splitlines()

    def applied(self) -> str:
        return (meeting_context.load_context(TS).applied or {}).get("inbox", "")


class PersonalItemsTests(InboxTestCase):
    def test_bullets_with_their_continuation_lines(self) -> None:
        items = inbox.personal_items(pipeline.summary_body(self.summary))
        self.assertEqual(
            items,
            [
                "Lägga fram förslaget om högre bemanning fram till 10 december. "
                "Förslaget behöver ta hänsyn till demon.",
                "Fråga Erik om hans portabla skärm går att använda som reservskärm.",
            ],
        )

    def test_a_section_written_as_a_sentence_is_one_item(self) -> None:
        body = "Lead.\n\n### För David\n\nDavid tog på sig att gå igenom\nextrafunktionerna.\n\n### Osäkerheter\n\nx\n"
        self.assertEqual(
            inbox.personal_items(body), ["David tog på sig att gå igenom extrafunktionerna."]
        )

    def test_no_section_no_items(self) -> None:
        self.assertEqual(inbox.personal_items("Lead.\n\n### Osäkerheter\n\nx\n"), [])


class ReadingTheUsersOwnLinesTests(InboxTestCase):
    def test_open_lines_are_the_unticked_checkboxes(self) -> None:
        self.assertEqual(
            inbox.open_lines(self.gtd),
            ["- [ ] Kontakta Robin", "- [ ] Kleer `{every_n_days_from: [2026-05-29, 7]}`"],
        )

    def test_latest_journal_day_stops_at_the_next_day(self) -> None:
        day = inbox.latest_journal_day(self.journal)
        self.assertTrue(day.startswith("## <2026-11-23 Mon>"))
        self.assertIn("- [x] Kolla Erik skärm", day)
        self.assertNotIn("Klipp naglar", day)

    def test_parse_covered(self) -> None:
        self.assertEqual(inbox.parse_covered('```json\n{"covered": [2]}\n```', 2), {1})
        self.assertEqual(inbox.parse_covered('{"covered": []}', 2), set())
        for bad in ("ingen", '{"covered": "2"}', '{"covered": [3]}', '{"covered": [0]}', '{"täckta": [1]}'):
            with self.assertRaises(ValueError, msg=bad):
                inbox.parse_covered(bad, 2)


class SuggestFromSummaryTests(InboxTestCase):
    def test_uncovered_items_are_written_with_a_link_to_the_summary(self) -> None:
        model = self.model('{"covered": [2]}')
        report = inbox.suggest_from_summary(TS, self.summary)

        self.assertEqual(report, "1 to the inbox, 1 already covered")
        self.assertEqual(
            self.inbox_lines(),
            [
                "- [ ] Lägga fram förslaget om högre bemanning fram till 10 december. "
                f"[[summary-{TS}|möte 23/11]]"
            ],
        )
        prompt = model.call_args.args[2]
        self.assertIn("2. Fråga Erik om hans portabla skärm", prompt)
        self.assertIn("- [ ] Kontakta Robin", prompt)
        self.assertIn("- [x] Kolla Erik skärm", prompt)
        self.assertNotIn("Redan gjord", prompt)
        self.assertNotIn("{{", prompt)
        self.assertIn("David", prompt)

    def test_a_covered_item_does_not_come_back_on_a_second_run(self) -> None:
        self.model('{"covered": [2]}')
        inbox.suggest_from_summary(TS, self.summary)
        before = self.gtd.read_text(encoding="utf-8")

        second = self.model('{"covered": []}')
        report = inbox.suggest_from_summary(TS, self.summary)

        self.assertEqual(report, "nothing new for the inbox")
        second.assert_not_called()
        self.assertEqual(self.gtd.read_text(encoding="utf-8"), before)
        ledger = Path(self.raw["inbox"]["state_dir"]) / hugin_inbox.LEDGER_NAME
        rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(
            sorted((r["key"], r["status"]) for r in rows),
            [(f"meeting:{TS}:0", "written"), (f"meeting:{TS}:1", "covered")],
        )

    def test_a_failed_check_writes_everything_and_says_so(self) -> None:
        self.model(RuntimeError("codex timed out"))
        err = io.StringIO()
        with redirect_stderr(err):
            report = inbox.suggest_from_summary(TS, self.summary)

        self.assertEqual(len(self.inbox_lines()), 2)
        self.assertIn("check against own lines failed (RuntimeError: codex timed out)", report)
        self.assertIn("writing all 2", err.getvalue())
        self.assertIn("codex timed out", err.getvalue())

    def test_an_unreadable_answer_counts_as_a_failed_check(self) -> None:
        self.model("Punkt två är nog täckt.")
        with redirect_stderr(io.StringIO()) as err:
            report = inbox.suggest_from_summary(TS, self.summary)
        self.assertEqual(len(self.inbox_lines()), 2)
        self.assertIn("check against own lines failed", report)
        self.assertIn("ValueError", err.getvalue())

    def test_no_model_call_without_any_lines_to_compare_with(self) -> None:
        self.gtd.write_text("# Todo\n## Soon\n", encoding="utf-8")
        self.journal.unlink()
        model = self.model('{"covered": [1, 2]}')
        inbox.suggest_from_summary(TS, self.summary)
        model.assert_not_called()
        self.assertEqual(len(self.inbox_lines()), 2)

    def test_off_without_a_configured_gtd_file(self) -> None:
        self.raw.pop("gtd_path")
        model = self.model('{"covered": []}')
        self.assertIsNone(inbox.suggest_from_summary(TS, self.summary))
        model.assert_not_called()
        self.assertEqual(self.gtd.read_text(encoding="utf-8"), GTD)

    def test_summary_without_the_section_writes_nothing(self) -> None:
        self.summary.write_text("## Mötessammanfattning\n\nLead.\n\n### Osäkerheter\n\nx\n", encoding="utf-8")
        model = self.model('{"covered": []}')
        self.assertEqual(inbox.suggest_from_summary(TS, self.summary), "nothing new for the inbox")
        model.assert_not_called()
        self.assertEqual(self.gtd.read_text(encoding="utf-8"), GTD)


class SuggestSafelyTests(InboxTestCase):
    def test_the_result_is_kept_in_the_session_context(self) -> None:
        self.model('{"covered": []}')
        with redirect_stdout(io.StringIO()) as out:
            inbox.suggest_safely(TS, self.summary)
        self.assertEqual(self.applied(), "2 to the inbox, 0 already covered")
        self.assertIn("Inbox: 2 to the inbox", out.getvalue())

    def test_a_missing_gtd_file_is_reported_and_does_not_raise(self) -> None:
        self.gtd.unlink()
        self.model('{"covered": []}')
        with redirect_stderr(io.StringIO()) as err:
            inbox.suggest_safely(TS, self.summary)
        self.assertIn("Inbox step failed", err.getvalue())
        self.assertIn("FileNotFoundError", err.getvalue())
        self.assertTrue(self.applied().startswith("failed: FileNotFoundError"))

    def test_off_leaves_no_trace(self) -> None:
        self.raw.pop("gtd_path")
        with redirect_stdout(io.StringIO()) as out:
            inbox.suggest_safely(TS, self.summary)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(self.applied(), "")


class SummarizeHookTests(InboxTestCase):
    def test_summarizing_a_transcript_fills_the_inbox(self) -> None:
        self.summary.unlink()
        transcript = Path(self.tmp.name) / f"transcript-{TS}.md"
        transcript.write_text("mic: David: Jag frågar Erik om skärmen.\n", encoding="utf-8")
        self.model('{"covered": []}')
        with (
            patch.object(summarize, "summarize_remote", return_value=SUMMARY.strip()),
            patch.object(summarize, "verified_project_page", return_value=None),
            redirect_stdout(io.StringIO()),
        ):
            summarize.process_transcript("default", transcript)
        self.assertTrue(pipeline.summary_md_path(TS).exists())
        self.assertEqual(len(self.inbox_lines()), 2)
        self.assertEqual(self.applied(), "2 to the inbox, 0 already covered")

    def test_an_inbox_failure_leaves_the_summary_in_place(self) -> None:
        self.summary.unlink()
        self.gtd.unlink()
        transcript = Path(self.tmp.name) / f"transcript-{TS}.md"
        transcript.write_text("mic: David: Hej.\n", encoding="utf-8")
        with (
            patch.object(summarize, "summarize_remote", return_value=SUMMARY.strip()),
            patch.object(summarize, "verified_project_page", return_value=None),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as err,
        ):
            summarize.process_transcript("default", transcript)
        self.assertEqual(pipeline.summary_md_path(TS).read_text(encoding="utf-8"), SUMMARY)
        self.assertIn("Inbox step failed", err.getvalue())


if __name__ == "__main__":
    unittest.main()


def test_task_text_is_the_first_sentence():
    from hugin_meetings.inbox import task_text

    assert task_text("Fråga Erik om skärmen. Bakgrunden var att den behövs.") == "Fråga Erik om skärmen."
    assert task_text("Boka kl. 15 med Dick") == "Boka kl. 15 med Dick"
    assert task_text("Lägg förslaget till 10 december. Det ska också täcka demon.") == "Lägg förslaget till 10 december."
