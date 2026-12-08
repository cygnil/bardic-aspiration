"""Speaker turns, the quote check and the campaign context that summarize.py uses."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import campaign_context  # noqa: E402
from quote_check import check_quotes  # noqa: E402
from transcript_text import merge_turns  # noqa: E402

REGISTRY = {"players": [
    {"player_name": "Kit", "type": "Dungeon Master", "keywords": ["Dungeon Master", "DM"]},
    {"player_name": "Morgan", "type": "Player Character", "character_full_name": "Laurus Bouganvillia Butler",
     "character_short_name": "Laurus", "keywords": ["Laurus", "Labubu"]},
    {"player_name": "Jess", "type": "Player Character", "character_full_name": "Rosalin", "character_short_name": "Rosalin"},
]}
IDENTITIES = {"SPEAKER_00": "Kit", "SPEAKER_01": "Morgan", "SPEAKER_02": "Jess"}


def segment(speaker, text, start, end=None):
    return {"speaker": speaker, "text": text,
            "transcription_metrics": {"start": start, "end": start + 2 if end is None else end}}


TRANSCRIPT = [
    segment("SPEAKER_00", "The dragon lands in front of you.", 100),
    segment("SPEAKER_02", "To protect your holy balls.", 1722.4),
    segment("SPEAKER_01", "Uh, we're all leaving here with", 2000),
    segment("SPEAKER_01", "our legs.", 2002),
    segment("SPEAKER_00", "Fuck yes!", 3000),
    segment("SPEAKER_02", "Fuck yes!", 6696.2),
    segment("SPEAKER_00", "Adventure buds forever!", 7000),
    segment("SPEAKER_05", "Numbers when you add them get bigger.", 8000),
]


class TurnTests(unittest.TestCase):
    def test_same_speaker_lines_join_until_a_pause_or_a_minute(self):
        turns = merge_turns([
            segment("A", "One.", 0, 1), segment("A", "Two.", 2, 3), segment("A", " ", 3, 4),
            segment("A", "After a pause.", 10, 11), segment("B", "Other.", 11, 12),
            segment("B", "Long", 12, 70), segment("B", "too long.", 71, 73),
        ])
        self.assertEqual([(turn["speaker"], turn["text"], turn["start"], turn["end"]) for turn in turns], [
            ("A", "One. Two.", 0.0, 3.0), ("A", "After a pause.", 10.0, 11.0),
            ("B", "Other. Long", 11.0, 70.0), ("B", "too long.", 71.0, 73.0),
        ])


class QuoteCheckTests(unittest.TestCase):
    def check(self, markdown):
        return check_quotes(markdown, TRANSCRIPT, IDENTITIES, REGISTRY)

    def test_correct_quotes_are_kept_and_wrong_times_fixed(self):
        text, report = self.check('> “To protect your holy balls.” - Rosalin (0:28:42)\n'
                                  '- "We’re all leaving here with our legs." - Laurus (0:40:00)')
        self.assertEqual(text, '> “To protect your holy balls.” - Rosalin (0:28:42)\n'
                               '- "We’re all leaving here with our legs." - Laurus (0:33:20)')
        self.assertEqual([entry["status"] for entry in report], ["ok", "retimed"])

    def test_speakers_follow_the_transcript(self):
        text, report = self.check('"To protect your holy balls." - Laurus (0:28:42)\n'
                                  '"Adventure buds forever!" - Ayo (1:56:40)\n'
                                  '"The dragon lands in front of you." - Rosalin (0:01:40)\n'
                                  '"Numbers when you add them get bigger." - Static (2:13:20)')
        self.assertEqual(text.splitlines(), [
            '"To protect your holy balls." - Rosalin (0:28:42)',            # wrong player character
            '"Adventure buds forever!" - Ayo (1:56:40)',                    # the DM voicing an NPC
            '"The dragon lands in front of you." - Kit (DM) (0:01:40)',    # the DM, not a player
            '"Numbers when you add them get bigger." - Static (2:13:20)',  # unidentified speaker
        ])
        self.assertEqual([entry["status"] for entry in report], ["reattributed", "ok", "reattributed", "ok"])

    def test_repeated_phrases_match_the_nearest_time(self):
        text, _ = self.check('"Fuck yes!" - Rosalin (1:51:30)')
        self.assertEqual(text, '"Fuck yes!" - Rosalin (1:51:36)')
        text, _ = self.check('"Fuck yes!" - Ayo (0:50:10)')
        self.assertEqual(text, '"Fuck yes!" - Ayo (0:50:00)')

    def test_quotes_not_in_the_transcript_are_removed(self):
        text, report = self.check('## 1. Quotes\n\n> "I am a purr-maid!" - Rosalin (0:10:00)\n\n'
                                  '> "Fuck yes!" - Rosalin (1:51:36)\n\n## 2. Session Summary')
        self.assertEqual(text, '## 1. Quotes\n\n> "Fuck yes!" - Rosalin (1:51:36)\n\n## 2. Session Summary')
        self.assertEqual(report[0]["status"], "removed")

    def test_other_lines_are_untouched(self):
        markdown = '## 3. Key Session Beats\n- (0:28:42) Rosalin says "to protect your holy balls".\n- [ ] Find the key'
        self.assertEqual(self.check(markdown), (markdown, []))


class CampaignContextTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        cwd = os.getcwd()
        os.chdir(self.directory.name)
        self.addCleanup(os.chdir, cwd)

    def write(self, path, text, age=0):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        stamp = time.time() - age
        os.utime(path, (stamp, stamp))

    def test_wiki_names_latest_session_first_without_events(self):
        wiki = "campaigns/demo/wiki"
        self.write(f"{wiki}/other/moorbounders.md", "# Moorbounders\n---\n- Session 9: Rented.\n", age=10)
        self.write(f"{wiki}/npcs/ayo.md", "# Ayo Jabe\n- Session 4: Met.\n- Session 14: Allied.\n", age=100)
        self.write(f"{wiki}/locations/ready_room.md", "no heading\n", age=50)
        self.write(f"{wiki}/items/golden_key.md", "# Golden Key\n", age=20)
        self.write(f"{wiki}/events/feast_before_the_descent.md", "# Feast Before The Descent\n- Session 15: Ate.\n")
        self.write(f"{wiki}/index.json", json.dumps({"entities": {}}))
        self.assertEqual(campaign_context.wiki_names("demo"), ["Ayo Jabe", "Moorbounders", "Golden Key", "Ready Room"])
        self.assertEqual(campaign_context.wiki_names("missing"), [])

    def test_previous_summary_keeps_the_narrative_and_open_items(self):
        sessions = "campaigns/demo/sessions"
        self.write(f"{sessions}/005/summary.md", "# Old\n\n## 2. Session Summary\nOlder.")
        self.write(f"{sessions}/006/summary.md",
                   "# Title\n\n## 1. Epic & Funny Quotes\n> \"Hi\" - [Rosalin](../../wiki/rosalin.md)\n\n"
                   "## 2. Session Summary\n[Laurus](../../wiki/characters/laurus.md) opened the vault.\n\n"
                   "## 5. Open Items & Quest Hooks\n- [ ] Return the key\n\n## 6. Next Session Narrative Recap\nRead aloud.")
        os.makedirs(f"{sessions}/007")
        number, text = campaign_context.previous_summary("demo", 8)
        self.assertEqual(number, 6)
        self.assertEqual(text, "## 2. Session Summary\nLaurus opened the vault.\n\n"
                               "## 5. Open Items & Quest Hooks\n- [ ] Return the key")
        self.assertEqual(campaign_context.previous_summary("demo", 6)[0], 5)
        self.assertEqual(campaign_context.previous_summary("demo", 5), (None, ""))
        self.assertEqual(campaign_context.previous_summary("missing", 2), (None, ""))


if __name__ == "__main__":
    unittest.main()
