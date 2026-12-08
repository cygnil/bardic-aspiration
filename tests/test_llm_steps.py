"""Speaker names and timestamps in the text the LLM steps read, the Scribe's merge with existing
speaker identities, run_pipeline's model flags, and add_to_wiki's context windows."""
import ast
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "bin"
sys.path.insert(0, str(BIN_DIR))
import transcript_text as tt  # noqa: E402

REGISTRY = {"players": [
    {"player_name": "Kit", "type": "Dungeon Master", "player_pronouns": "he/they"},
    {"player_name": "Morgan", "type": "Player Character", "character_full_name": "Laurus Bouganvillia Butler",
     "character_short_name": "Laurus", "character_pronouns": "he/him"},
    {"player_name": "Saph", "type": "Player Character", "character_full_name": "Static in the Silent Grove",
     "character_short_name": "Static"},
], "entities": [{"character_short_name": "Nugget", "type": "NPC"}]}


def segment(speaker, text, start, end=None):
    return {"speaker": speaker, "text": text,
            "transcription_metrics": {"start": start, "end": start + 2 if end is None else end}}


class FakeClient:
    """Records each chat request and answers with `reply`."""

    def __init__(self, reply="{}"):
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.reply = reply

    def _create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


def import_step(name, client):
    """Imports bin/<name>.py with a stub utils module whose API client is `client`."""
    stub = ModuleType("utils")
    stub.get_api_client = lambda *args, **kwargs: client
    stub.animate_spinner = lambda stop_event, message: stop_event.wait()
    stub.get_wsl_host_ip = lambda: "127.0.0.1"
    with mock.patch.dict(sys.modules, {"utils": stub}):
        sys.modules.pop(name, None)
        return importlib.import_module(name)


class TranscriptTextTests(unittest.TestCase):
    def test_timestamps_and_segment_times(self):
        self.assertEqual(tt.format_timestamp(3723.9), "1:02:03")
        self.assertEqual(tt.format_timestamp(59.99), "0:00:59")
        self.assertEqual(tt.format_timestamp(None), "0:00:00")
        self.assertEqual(tt.segment_times(segment("SPEAKER_00", "hi", 12.5, 14)), (12.5, 14.0))
        self.assertEqual(tt.segment_times({"start": 3, "end": 4}), (3.0, 4.0))

    def test_speaker_labels(self):
        label = tt.speaker_labeler({"SPEAKER_00": "Kit", "SPEAKER_01": "Laurus", "SPEAKER_02": "Unknown",
                                    "SPEAKER_03": "Roasty"}, REGISTRY)
        self.assertEqual(label("SPEAKER_00"), "Kit (DM)")
        self.assertEqual(label("SPEAKER_01"), "Morgan (Laurus)")  # mapped to a character name
        self.assertEqual(label("SPEAKER_02"), "SPEAKER_02")
        self.assertEqual(label("SPEAKER_03"), "Roasty")           # not in the registry
        self.assertEqual(label("SPEAKER_09"), "SPEAKER_09")
        self.assertEqual(label("SAPH"), "Saph (Static)")          # multi-track file name
        self.assertEqual(label(None), "UNKNOWN_SPEAKER")

    def test_cast_list(self):
        self.assertEqual(tt.cast_list(REGISTRY).splitlines(), [
            "- Kit (he/they) is the Dungeon Master, narrating and voicing the NPCs",
            "- Morgan plays Laurus Bouganvillia Butler, called Laurus (he/him)",
            "- Saph plays Static in the Silent Grove, called Static",
        ])

    def test_merge_keeps_existing_matches(self):
        existing = {"SPEAKER_00": "Kit", "SPEAKER_01": "SPEAKER_01", "SPEAKER_02": "Unknown"}
        proposed = {"SPEAKER_00": "Saph", "SPEAKER_01": "Laurus", "SPEAKER_02": "Nugget", "SPEAKER_03": "unknown"}
        merged, filled = tt.merge_speaker_names(existing, proposed, REGISTRY)
        self.assertEqual(merged, {"SPEAKER_00": "Kit", "SPEAKER_01": "Morgan", "SPEAKER_02": "Unknown"})
        self.assertEqual(filled, ["SPEAKER_01"])
        merged, _ = tt.merge_speaker_names({}, {"SPEAKER_00": "Guest"}, {})
        self.assertEqual(merged, {"SPEAKER_00": "Guest"})


class StepTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.session = Path(self.directory.name, "campaigns", "demo", "sessions", "001")
        self.session.mkdir(parents=True)
        Path(self.directory.name, "campaigns", "demo", "campaign_registry.json").write_text(json.dumps(REGISTRY))
        shutil_prompts = Path(self.directory.name, "prompts")
        shutil_prompts.mkdir()
        for prompt in ("scribe.txt", "chronicler.txt", "researcher.txt"):
            (shutil_prompts / prompt).write_text((ROOT / "prompts" / prompt).read_text(encoding="utf-8"), encoding="utf-8")
        cwd = os.getcwd()
        os.chdir(self.directory.name)
        self.addCleanup(os.chdir, cwd)

    def write_transcript(self, identities, lines):
        manifest = {"session_file": "/audio/session.mp3", "session_number": 1, "speaker_identities": identities,
                    "campaign_metadata": {"campaign_name": "Demo", "players": REGISTRY["players"],
                                          "reference_lexicon": REGISTRY["entities"]},
                    "transcript": lines}
        (self.session / "transcript.json").write_text(json.dumps(manifest))
        return manifest

    def test_scribe_fills_unmapped_speakers_without_overwriting_voice_matches(self):
        manifest = self.write_transcript({"SPEAKER_00": "Kit"}, [
            segment("SPEAKER_00", "Roll initiative.", 0),
            segment("SPEAKER_01", "Laurus draws his rapier.", 3),
            segment("SPEAKER_02", "Static hums.", 6),
        ])
        client = FakeClient('{"SPEAKER_00": "Saph", "SPEAKER_01": "Morgan", "SPEAKER_02": "Unknown"}')
        diarize = import_step("diarize", client)
        diarize.run_diarization("demo", 1)
        written = json.loads((self.session / "transcript.json").read_text())
        self.assertEqual(written["speaker_identities"], {"SPEAKER_00": "Kit", "SPEAKER_01": "Morgan"})
        for key in ("session_file", "session_number", "campaign_metadata", "transcript"):
            self.assertEqual(written[key], manifest[key])
        payload = client.requests[0]["messages"][1]["content"]
        self.assertIn("Kit (DM): Roll initiative.", payload)
        self.assertIn("SPEAKER_01, SPEAKER_02", payload)
        self.assertIn("Laurus Bouganvillia Butler", payload)
        self.assertNotIn("Nugget", payload)

        client.requests.clear()
        client.reply = "not json"
        diarize.run_diarization("demo", 1)   # a failed request keeps what was found
        written = json.loads((self.session / "transcript.json").read_text())
        self.assertEqual(written["speaker_identities"], {"SPEAKER_00": "Kit", "SPEAKER_01": "Morgan"})

        self.write_transcript({"SPEAKER_00": "Kit", "SPEAKER_01": "Morgan"}, manifest["transcript"][:2])
        client.requests.clear()
        diarize.run_diarization("demo", 1)
        self.assertEqual(client.requests, [])

    def test_summary_lines_name_speakers_and_use_clock_times(self):
        self.write_transcript({"SPEAKER_00": "Kit", "SPEAKER_01": "Morgan"}, [])
        client = FakeClient("# Summary")
        summarize = import_step("summarize", client)
        line = summarize.transcript_line(dict(segment("SPEAKER_01", "To protect your holy balls.", 1722.4),
                                              meta_metrics={"humor": 0.9, "surprisal": 7.1}),
                                         tt.speaker_labeler({"SPEAKER_01": "Morgan"}, REGISTRY))
        self.assertEqual(line, "[0:28:42] Morgan (Laurus): To protect your holy balls.")
        summarize.args = SimpleNamespace(api_url="https://api.example.com/v1")
        data = {"speaker_identities": {"SPEAKER_00": "Kit"}, "campaign_metadata": {"reference_lexicon": []},
                "transcript": [segment("SPEAKER_00", "You enter the vault.", 3725, 3727),
                               segment("SPEAKER_00", "It is dark.", 3728, 3730),
                               segment("SPEAKER_01", "I light a torch.", 3731)]}
        previous = (6, "## 2. Session Summary\nThe party reached the vault door.")
        result = summarize.run_analysis_agent(data, {"title": "Demo"}, client, registry=REGISTRY,
                                              names=["Moorbounders", "Gloomstone"], previous=previous)
        self.assertEqual(result, "# Summary")
        payload = client.requests[0]["messages"][1]["content"]
        self.assertIn("[1:02:05] Kit (DM): You enter the vault. It is dark.\n[1:02:11] SPEAKER_01: I light a torch.", payload)
        self.assertIn("- Morgan plays Laurus Bouganvillia Butler, called Laurus", payload)
        self.assertIn("Names from the campaign wiki (the transcript may misspell them):\nMoorbounders, Gloomstone", payload)
        self.assertIn("Previously, in session 6", payload)
        self.assertIn("The party reached the vault door.", payload)

    def test_add_to_wiki_sends_only_the_lines_around_each_mention(self):
        lines = [segment("SPEAKER_00", f"Filler line {index}.", index * 10) for index in range(30)]
        lines[15] = segment("SPEAKER_01", "The Gloomstone hums.", 150)
        self.write_transcript({"SPEAKER_01": "Morgan"}, lines)
        client = FakeClient("# Gloomstone")
        add_to_wiki = import_step("add_to_wiki", client)
        add_to_wiki.add_to_wiki("demo", "Gloomstone", window=15)
        prompt = client.requests[0]["messages"][1]["content"]
        self.assertIn("[0:02:15 - 0:02:47]", prompt)
        self.assertIn("Morgan (Laurus): The Gloomstone hums.", prompt)
        self.assertIn("SPEAKER_00: Filler line 14.", prompt)
        self.assertNotIn("Filler line 12.", prompt)
        self.assertNotIn("Filler line 0.", prompt)


class PipelineFlagTests(unittest.TestCase):
    def setUp(self):
        source = BIN_DIR / "run_pipeline.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "step_llm_flags"]
        self.namespace = {}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), self.namespace)
        self.flags = self.namespace["step_llm_flags"]

    def args(self, **values):
        return SimpleNamespace(**{"local": False, "api_url": "https://api.openai.com/v1", "api_key": None,
                                  "model": "gpt-5-mini", **values})

    def test_steps_keep_their_own_defaults(self):
        own = {"--api-url": "https://api.openai.com/v1", "--model": "gpt-5.6-terra"}
        self.assertEqual(self.flags(self.args(), set(), own, "qwen2.5"), [])
        self.assertEqual(self.flags(self.args(), set(), {}, "qwen2.5"),
                         ["-u", "https://api.openai.com/v1", "-m", "gpt-5-mini"])

    def test_typed_flags_override_every_step(self):
        own = {"--api-url": "https://api.openai.com/v1", "--model": "gpt-5.6-terra"}
        self.assertEqual(self.flags(self.args(model="gpt-6.1-terra"), {"-m"}, own, "qwen2.5"), ["-m", "gpt-6.1-terra"])
        self.assertEqual(self.flags(self.args(api_key="secret"), {"--api-key"}, own, "qwen2.5"), ["-k", "secret"])

    def test_local_uses_the_local_model(self):
        local = self.args(local=True, api_url=None)
        self.assertEqual(self.flags(local, {"--local"}, {"--model": "gpt-5.6-terra"}, "qwen2.5"),
                         ["--local", "-m", "qwen2.5"])
        self.assertEqual(self.flags(self.args(local=True, model="llama3.1"), {"--local", "-m"}, {}, "qwen2.5"),
                         ["--local", "-m", "llama3.1"])


if __name__ == "__main__":
    unittest.main()
