"""annotate.py's laughter scores and highlight pass, recap.py's clip choice, visualize.py's rolling
averages, and llm_json's requests."""
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bin"))
import llm_json  # noqa: E402


def segment(speaker, text, start, end=None, laughter=None):
    seg = {"speaker": speaker, "text": text, "transcription_metrics": {"start": start, "end": start + 2 if end is None else end}}
    if laughter is not None:
        seg["meta_metrics"] = {"laughter": laughter}
    return seg


def write_wav(path, samples, rate):
    """A mono 16-bit WAV of `samples`."""
    with wave.open(path, "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(rate)
        recording.writeframes(samples.tobytes())


def import_with_stub_utils(name):
    stub = ModuleType("utils")
    stub.get_api_client = lambda *args, **kwargs: None
    with mock.patch.dict(sys.modules, {"utils": stub}):
        sys.modules.pop(name, None)
        return importlib.import_module(name)


class FakeClient:
    def __init__(self, replies, base_url="https://api.openai.com/v1", fail_reasoning=False):
        self.replies, self.base_url, self.fail_reasoning, self.requests = list(replies), base_url, fail_reasoning, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        if self.fail_reasoning and "reasoning_effort" in request:
            raise ValueError("Unsupported parameter: 'reasoning_effort'")
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.replies.pop(0)))], usage=usage)


class LlmJsonTests(unittest.TestCase):
    def test_parse_json_ignores_fences(self):
        self.assertEqual(llm_json.parse_json('```json\n{"ranked": [2, 0]}\n```'), {"ranked": [2, 0]})
        with self.assertRaises(ValueError):
            llm_json.parse_json("no idea")

    def test_output_format_by_host(self):
        schema = {"type": "object"}
        self.assertEqual(llm_json.output_format("https://api.openai.com/v1", schema, "x")["type"], "json_schema")
        self.assertEqual(llm_json.output_format("http://172.20.0.1:11434/v1", schema, "x"), {"type": "json_object"})
        self.assertEqual(llm_json.output_format("http://localhost:1234/v1", None, "x"), {"type": "json_object"})
        self.assertIsNone(llm_json.output_format("https://openrouter.ai/api/v1", schema, "x"))

    def test_retries_without_reasoning_effort(self):
        client = FakeClient(['{"a": 1}'], fail_reasoning=True)
        reply, usage = llm_json.chat_json(client, "m", "sys", "user", schema={"type": "object"}, reasoning_effort="low")
        self.assertEqual(reply, {"a": 1})
        self.assertEqual(usage.prompt_tokens, 100)
        self.assertEqual(len(client.requests), 2)
        self.assertNotIn("reasoning_effort", client.requests[1])


class AnnotateTests(unittest.TestCase):
    def setUp(self):
        self.annotate = import_with_stub_utils("annotate")

    def test_line_laughter_looks_three_seconds_past_the_line(self):
        timeline = np.zeros(20)
        timeline[9] = 0.4
        lines = [segment("A", "setup", 2, 4), segment("A", "punchline", 5, 6.5), segment("B", "later", 12, 13)]
        self.assertEqual(self.annotate.line_laughter(lines, timeline), [0.0, 0.4, 0.0])

    def test_windows_overlap_and_cover_every_line(self):
        lines = [segment("A", f"line {i}", i * 10.0) for i in range(40)]   # 0 to 390 s
        windows = self.annotate.transcript_windows(lines)
        self.assertEqual(windows[0], (0, 14))
        self.assertEqual(windows[1], (12, 26))
        self.assertEqual(windows[-1][1], 39)
        covered = set().union(*(range(first, last + 1) for first, last in windows))
        self.assertEqual(covered, set(range(40)))

    def test_window_text_numbers_lines_and_marks_laughter(self):
        lines = [segment("SPEAKER_00", "Roll initiative.", 61), segment("SPEAKER_01", "Nat one!", 64)]
        text = self.annotate.window_text(lines, 0, 1, lambda speaker: {"SPEAKER_00": "Kit (DM)"}.get(speaker, speaker), {1})
        self.assertEqual(text, "[0] 0:01:01 Kit (DM): Roll initiative.\n[1] 0:01:04 SPEAKER_01: Nat one! (table laughs)")

    def test_clean_reply_keeps_spans_inside_the_window(self):
        lines = [segment("A", f"line {i}", i * 5.0, i * 5.0 + 4) for i in range(30)]
        reply = {"highlights": [
            {"first_line": 8, "last_line": 12, "kind": "funny", "score": 14, "reason": " Laurus quips. "},
            {"first_line": 2, "last_line": 3, "kind": "funny", "score": 5, "reason": "outside"},
            {"first_line": 11, "last_line": 11, "kind": "boring", "score": 5, "reason": "bad kind"},
            {"first_line": "x", "last_line": 11, "kind": "funny", "score": 5, "reason": "bad line"},
            {"first_line": 15, "last_line": 29, "kind": "dramatic", "score": 6, "reason": "too long"}],
            "mode": "combat"}
        highlights, mode = self.annotate.clean_reply(reply, 5, 25, lines)
        self.assertEqual(mode, "combat")
        self.assertEqual([(h["first_line"], h["last_line"], h["score"]) for h in highlights], [(8, 12, 10), (15, 22, 6)])
        self.assertEqual(highlights[0]["start"], 40.0)
        self.assertEqual(highlights[0]["end"], 64.0)
        self.assertEqual(highlights[0]["reason"], "Laurus quips.")
        self.assertLessEqual(highlights[1]["end"] - highlights[1]["start"], 40.0)

    def test_saved_laughter_is_reused_for_the_same_recording(self):
        import os
        with tempfile.TemporaryDirectory() as folder:
            audio, reactions = os.path.join(folder, "session.mp3"), os.path.join(folder, "reactions.json")
            Path(audio).write_bytes(b"0" * 100)
            self.assertIsNone(self.annotate.saved_laughter(reactions, audio))
            saved = {"model": self.annotate.REACTION_MODEL, "source": self.annotate.recording_stamp(audio), "laughter": [0.1, 0.4]}
            Path(reactions).write_text(json.dumps(saved))
            np.testing.assert_allclose(self.annotate.saved_laughter(reactions, audio), [0.1, 0.4])
            Path(audio).write_bytes(b"0" * 101)   # a different recording
            self.assertIsNone(self.annotate.saved_laughter(reactions, audio))
            Path(reactions).write_text(json.dumps(dict(saved, source=None)))   # from before stamps were saved
            self.assertIsNone(self.annotate.saved_laughter(reactions, audio))

    def test_overlapping_highlights_keep_the_best(self):
        found = [{"first_line": 10, "last_line": 12, "score": 6}, {"first_line": 11, "last_line": 13, "score": 8},
                 {"first_line": 20, "last_line": 20, "score": 3}]
        merged = self.annotate.merge_highlights(found)
        self.assertEqual([(h["first_line"], h["score"]) for h in merged], [(11, 8), (20, 3)])

    def test_scenes_join_windows_of_the_same_mode(self):
        lines = [segment("A", "x", i * 10.0, i * 10.0 + 5) for i in range(40)]
        windows = [(0, 14), (12, 26), (24, 38), (36, 39)]
        scenes = self.annotate.scene_spans(windows, ["combat", "combat", None, "planning"], lines)
        self.assertEqual(scenes, [{"start": 0.0, "end": 265.0, "mode": "combat"},
                                  {"start": 360.0, "end": 395.0, "mode": "planning"}])

    def test_find_highlights_sends_each_window_and_survives_failures(self):
        lines = [segment("A", f"line {i}", i * 10.0) for i in range(40)]
        calls = []

        def chat(client, model, system, user, **kwargs):
            calls.append(user)
            self.assertTrue(system.endswith("- Morgan (they/them) plays Laurus\n"))
            first = int(user.split("]")[0][1:])
            if first == 12:
                raise RuntimeError("timeout")
            return {"highlights": [{"first_line": first + 1, "last_line": first + 2, "kind": "funny", "score": 5,
                                    "reason": "joke"}], "mode": "roleplay"}, SimpleNamespace(prompt_tokens=50, completion_tokens=5)

        highlights, scenes, usage = self.annotate.find_highlights(None, "m", lines, str, set(), workers=1, chat=chat,
                                                                  cast="- Morgan (they/them) plays Laurus")
        self.assertEqual(len(calls), 4)
        self.assertEqual([h["first_line"] for h in highlights], [1, 25, 37])
        self.assertEqual(usage, {"prompt_tokens": 150, "completion_tokens": 15})
        self.assertEqual([scene["mode"] for scene in scenes], ["roleplay"])   # a failed window doesn't split a scene


class RecapTests(unittest.TestCase):
    def setUp(self):
        self.recap = import_with_stub_utils("recap")
        self.lines = [segment("A", f"line number {i} here", i * 10.0, i * 10.0 + 4, laughter=0.01 + i / 1000) for i in range(40)]
        self.lines[21]["meta_metrics"]["laughter"] = 0.3

    def test_quotes_are_found_in_the_transcript(self):
        self.lines[5]["text"] = "To protect your holy balls."
        summary = '> "To protect your holy balls." - Morgan (0:00:50)\n> "Never said at all." - Kit (0:09:00)'
        self.assertEqual(self.recap.quote_spans(summary, self.lines), [(5, 5)])

    def test_candidates_merge_pad_and_keep_laughter(self):
        highlights = [{"first_line": 20, "last_line": 21, "kind": "funny", "score": 8, "reason": "joke"}]
        clips = self.recap.build_candidates(self.lines, highlights, [(21, 22), (30, 30)])
        self.assertEqual([(c["first_line"], c["last_line"], c["kind"], c["quoted"]) for c in clips],
                         [(20, 22, "funny", True), (30, 30, "quote", True)])
        self.assertEqual(clips[0]["start"], 199.8)
        self.assertEqual(clips[0]["end"], round(224 + 0.2 + 1.5, 2))   # laughter after line 21
        self.assertEqual(clips[1]["end"], 304.2)

    def test_long_candidates_are_trimmed(self):
        clips = self.recap.build_candidates(self.lines, [{"first_line": 0, "last_line": 9, "score": 5}], [])
        self.assertLessEqual(clips[0]["duration"], self.recap.MAX_CLIP)
        self.assertEqual(clips[0]["last_line"], 2)

    def test_shortlist_keeps_quotes_then_the_best(self):
        clips = [{"start": i, "quoted": i == 4, "score": score, "laughter": laughter}
                 for i, (score, laughter) in enumerate([(9, 0.1), (7, 0.2), (7, 0.5), (8, 0.0), (5, 0.0)])]
        self.assertEqual([c["start"] for c in self.recap.shortlist(clips, limit=3)], [0, 3, 4])
        self.assertEqual([c["start"] for c in self.recap.shortlist(clips, limit=4)], [0, 2, 3, 4])
        self.assertIs(self.recap.shortlist(clips, limit=5), clips)

    def test_fill_takes_rank_order_and_plays_in_time_order(self):
        clips = [{"start": s, "duration": d} for s, d in ((10, 20), (100, 30), (200, 25), (300, 40), (400, 10))]
        self.assertEqual(self.recap.fill([3, 1, 2, 0, 4], clips, 90), [1, 2, 3])
        self.assertEqual(self.recap.fill([3, 1, 0, 4], clips, 90), [0, 1, 3])
        self.assertEqual(self.recap.fill([], clips, 90), [])

    def test_fill_spreads_clips_through_the_session(self):
        clips = [{"start": s, "duration": 20} for s in (0, 60, 120, 3000, 6000, 6100)]
        self.assertEqual(self.recap.fill([0, 1, 2, 5, 4, 3], clips, 60), [0, 1, 2])
        gap = self.recap.spacing(clips, 60, 7200)
        self.assertEqual(gap, 1200)
        self.assertEqual(self.recap.fill([0, 1, 2, 5, 4, 3], clips, 60, gap), [0, 3, 5])
        self.assertEqual(self.recap.fill([0, 1, 2, 5], clips, 60, gap), [0, 1, 5])   # then fills from what's left

    def test_director_ranking_then_score(self):
        clips = self.recap.build_candidates(self.lines, [
            {"first_line": 2, "last_line": 2, "score": 9, "kind": "funny", "reason": "a"},
            {"first_line": 10, "last_line": 10, "score": 4, "kind": "dramatic", "reason": "b"},
            {"first_line": 30, "last_line": 30, "score": 7, "kind": "roleplay", "reason": "c"}], [])
        client = FakeClient(['{"ranked": [1, 7, 1]}'])
        order = self.recap.rank_clips(client, "m", clips, self.lines, str, "summary", "", 90)
        self.assertEqual(order, [1, 0, 2])
        request = client.requests[0]
        self.assertIn("90-second", request["messages"][0]["content"])
        self.assertIn('"why": "b"', request["messages"][1]["content"])
        self.assertEqual(request["response_format"]["type"], "json_schema")
        client = FakeClient(["not json"])
        self.assertEqual(self.recap.rank_clips(client, "m", clips, self.lines, str, "", "", 90), [0, 2, 1])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_splice_cuts_each_clip_from_the_recording(self):
        rate = 8000
        samples = (np.arange(rate * 6) // 2 - 12000).astype("<i2")   # a ramp: every position is recognisable
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "session.wav")
            write_wav(path, samples, rate)
            self.assertEqual(self.recap.recording_format(path), (rate, 1))
            clip = self.recap.load_clip(path, 2.0, 3.5, rate, 1)
            self.assertEqual(len(clip), 1500)
            np.testing.assert_array_equal(np.frombuffer(clip.raw_data, "<i2"), samples[2 * rate:int(3.5 * rate)])
            mix = self.recap.splice(path, [(4.0, 5.0), (1.0, 2.0)])   # in the order given, 50 ms crossfade
            self.assertEqual(len(mix), 1950)
            mixed = np.frombuffer(mix.raw_data, "<i2")
            np.testing.assert_array_equal(mixed[:int(0.9 * rate)], samples[4 * rate:int(4.9 * rate)])
            np.testing.assert_array_equal(mixed[-int(0.9 * rate):], samples[int(1.1 * rate):2 * rate])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_mp3_clips_match_a_full_decode(self):
        rate, ffmpeg = 8000, ["ffmpeg", "-nostdin", "-v", "error", "-y"]
        noise = np.random.default_rng(1).normal(0, 4000, rate * 20).astype("<i2")   # any shift shows
        with tempfile.TemporaryDirectory() as folder:
            wav, mp3 = str(Path(folder) / "session.wav"), str(Path(folder) / "session.mp3")
            write_wav(wav, noise, rate)
            for bitrate in (["-b:a", "64k"], ["-q:a", "4"]):   # constant, then variable
                subprocess.run(ffmpeg + ["-i", wav] + bitrate + [mp3], check=True)
                whole = np.frombuffer(subprocess.run(ffmpeg + ["-i", mp3, "-f", "s16le", "-"],
                                                     capture_output=True, check=True).stdout, "<i2")
                for start, end in ((2.0, 3.5), (12.3, 14.0)):
                    clip = self.recap.load_clip(mp3, start, end, rate, 1)
                    np.testing.assert_array_equal(np.frombuffer(clip.raw_data, "<i2"),
                                                  whole[round(start * rate):round(end * rate)])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_unreadable_recordings_say_why(self):
        with tempfile.TemporaryDirectory() as folder:
            garbage, picture = str(Path(folder) / "session.mp3"), str(Path(folder) / "cover.png")
            Path(garbage).write_bytes(b"not audio " * 100)
            for tool, read in (("ffprobe", lambda: self.recap.recording_format(garbage)),
                               ("ffmpeg", lambda: self.recap.load_clip(garbage, 1.0, 2.0, 8000, 1))):
                with self.assertRaises(RuntimeError) as failure:
                    read()
                self.assertTrue(str(failure.exception).startswith(f"{tool}: "))
                self.assertIn(garbage, str(failure.exception))   # the tool's own message, naming the file
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=size=16x16",
                            "-frames:v", "1", picture], check=True)
            with self.assertRaisesRegex(RuntimeError, "no audio stream"):
                self.recap.recording_format(picture)

    def test_fallback_offers_laughed_at_lines(self):
        clips = self.recap.fallback_candidates(self.lines, count=1)
        self.assertEqual([c["first_line"] for c in clips], [21])


class VisualizeTests(unittest.TestCase):
    def test_rolling_mean_skips_gaps(self):
        visualize = import_with_stub_utils("visualize")
        values = np.array([1.0, np.nan, 3.0, np.nan, np.nan])
        np.testing.assert_allclose(visualize.rolling_mean(values, width=3), [1.0, 2.0, 3.0, 3.0, np.nan])

    def test_words_per_minute_spreads_words_over_each_line(self):
        visualize = import_with_stub_utils("visualize")
        rate = visualize.words_per_minute([segment("A", "one two three four", 100, 102)], 300)
        self.assertAlmostEqual(np.nansum(rate / 60), 4.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
