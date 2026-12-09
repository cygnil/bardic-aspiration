import ast
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import weakref

import numpy as np


class TranscriptionTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "bin" / "transcribe.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        self.whisperx = Mock()
        self.namespace = {
            "gc": gc, "hashlib": hashlib, "json": json, "math": math,
            "os": os, "subprocess": Mock(), "np": np, "whisperx": self.whisperx,
            "torch": SimpleNamespace(cuda=SimpleNamespace(
                is_available=lambda: False,
                OutOfMemoryError=type("OutOfMemoryError", (RuntimeError,), {}),
            )),
        }
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), self.namespace)

    def test_batch_retry_and_unrelated_errors(self):
        model = Mock()
        model.transcribe.side_effect = [RuntimeError("CUDA out of memory"), RuntimeError("CUDA out of memory"), {"segments": []}]
        result = self.namespace["transcribe_with_retry"](model, np.zeros(1), 4)
        self.assertEqual(result, {"segments": []})
        self.assertEqual([call.kwargs["batch_size"] for call in model.transcribe.call_args_list], [4, 2, 1])
        model.transcribe.side_effect = RuntimeError("invalid audio")
        with self.assertRaisesRegex(RuntimeError, "invalid audio"):
            self.namespace["transcribe_with_retry"](model, np.zeros(1), 4)

    def test_overlap_ownership_and_offsets(self):
        segment = {"start": 1, "end": 4, "text": "old new", "words": [
            {"word": "old", "start": 1, "end": 2},
            {"word": "new", "start": 3, "end": 4},
        ]}
        left = self.namespace["merge_window_segments"]([segment], 298, 0, 300, np.zeros(80000))
        right = self.namespace["merge_window_segments"]([segment], 298, 300, 600, np.zeros(80000))
        self.assertEqual([left[0]["text"], right[0]["text"]], ["old", "new"])
        self.assertEqual(right[0]["start"], 301)
        self.assertEqual(right[0]["words"][0]["end"], 302)
        self.assertEqual(segment["words"][0]["start"], 1)

    def test_two_pass_lifetime_and_resume(self):
        self.namespace["subprocess"].run.return_value.stdout = json.dumps({"format": {"duration": "601"}})
        self.namespace["load_audio_window"] = Mock(return_value=(np.zeros(16000), np.zeros(16000)))
        references = []

        def load_model(*args, **kwargs):
            model = Mock()
            model.transcribe.return_value = {"segments": [{"start": 2, "end": 3, "text": "hello"}]}
            references.append(weakref.ref(model))
            return model

        def load_alignment(**kwargs):
            self.assertTrue(all(reference() is None for reference in references))
            return Mock(), {}

        self.whisperx.load_model.side_effect = load_model
        self.whisperx.load_align_model.side_effect = load_alignment
        self.whisperx.align.side_effect = lambda transcript, *args, **kwargs: {"segments": transcript}
        with tempfile.TemporaryDirectory() as directory:
            with tempfile.NamedTemporaryFile(dir=directory) as source:
                options = dict(audio_path=source.name, device="cuda", compute_type="int8_float16", checkpoint_dir=directory)
                segments, duration = self.namespace["transcribe_and_align"](**options)
                self.assertEqual(duration, 601)
                self.assertEqual([segment["start"] for segment in segments], [2, 300, 600])
                self.assertEqual(self.whisperx.align.call_count, 3)
                self.whisperx.reset_mock()
                resumed, _ = self.namespace["transcribe_and_align"](**options, resume=True)
                self.assertEqual(resumed, segments)
                self.whisperx.load_model.assert_not_called()
                self.whisperx.load_align_model.assert_not_called()

    def test_cpu_fallback_and_partial_resume(self):
        self.namespace["subprocess"].run.return_value.stdout = json.dumps({"format": {"duration": "10"}})
        self.namespace["load_audio_window"] = Mock(return_value=(np.zeros(16000), np.zeros(16000)))
        gpu_model, cpu_model = Mock(), Mock()
        gpu_model.transcribe.side_effect = RuntimeError("CUDA out of memory")
        cpu_model.transcribe.return_value = {"segments": [{"start": 0, "end": 1, "text": "hello"}]}
        self.whisperx.load_model.side_effect = [gpu_model, cpu_model]
        self.whisperx.load_align_model.return_value = (Mock(), {})
        self.whisperx.align.side_effect = RuntimeError("alignment interrupted")
        with tempfile.TemporaryDirectory() as directory:
            with tempfile.NamedTemporaryFile(dir=directory) as source:
                options = dict(audio_path=source.name, device="cuda", compute_type="int8_float16", checkpoint_dir=directory)
                with self.assertRaisesRegex(RuntimeError, "alignment interrupted"):
                    self.namespace["transcribe_and_align"](**options)
                self.assertEqual(self.whisperx.load_model.call_args_list[-1].args[1], "cpu")
                self.whisperx.reset_mock()
                self.whisperx.align.side_effect = lambda transcript, *args, **kwargs: {"segments": transcript}
                segments, _ = self.namespace["transcribe_and_align"](**options, resume=True)
                self.whisperx.load_model.assert_not_called()
                self.assertEqual(segments[0]["text"], "hello")

    def test_alignment_cpu_fallback(self):
        self.namespace["subprocess"].run.return_value.stdout = json.dumps({"format": {"duration": "10"}})
        self.namespace["load_audio_window"] = Mock(return_value=(np.zeros(16000), np.zeros(16000)))
        self.whisperx.load_model.return_value.transcribe.return_value = {
            "segments": [{"start": 0, "end": 1, "text": "hello"}],
        }
        alignment_model = Mock()
        self.whisperx.load_align_model.return_value = (alignment_model, {})
        self.whisperx.align.side_effect = [RuntimeError("CUDA out of memory"), {
            "segments": [{"start": 0, "end": 1, "text": "hello"}],
        }]
        with tempfile.TemporaryDirectory() as directory:
            with tempfile.NamedTemporaryFile(dir=directory) as source:
                segments, _ = self.namespace["transcribe_and_align"](
                    source.name, "cuda", "int8_float16", directory,
                )
                alignment_model.to.assert_called_once_with("cpu")
                self.assertEqual(self.whisperx.align.call_args.args[4], "cpu")
                self.assertEqual(len(segments), 1)

    def test_model_loading_cpu_fallback(self):
        self.whisperx.load_model.side_effect = [RuntimeError("CUDA out of memory"), Mock()]
        _, device, precision = self.namespace["load_transcription_model"]("large-v3", "cuda", "int8_float16", "names")
        self.assertEqual((device, precision), ("cpu", "int8"))

    def test_ffmpeg_window_decode_and_gating(self):
        self.namespace["subprocess"] = subprocess
        with tempfile.TemporaryDirectory() as directory:
            audio_path = os.path.join(directory, "tone.wav")
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                "sine=frequency=440:duration=3", audio_path,
            ], check=True)
            audio, db = self.namespace["load_audio_window"](audio_path, 1, 1, None)
            self.assertEqual(len(audio), 16000)
            self.assertGreater(float(np.max(audio)), 0)
            gated, _ = self.namespace["load_audio_window"](audio_path, 1, 1, 0)
            self.assertTrue(np.all(gated == 0))
            self.assertEqual(len(db), len(audio))
            kept, _ = self.namespace["load_audio_window"](audio_path, 1, 1, -45)
            np.testing.assert_array_equal(kept, audio)

    def test_whisper_prompt_puts_players_first_and_fits_the_budget(self):
        registry = {
            "players": [{"player_name": "Kit", "keywords": ["DM"]},
                        {"player_name": "Morgan", "character_full_name": "Laurus Butler",
                         "character_short_name": "Laurus", "keywords": ["Laurus", "Labubu"]}],
            "entities": [{"keywords": ["Nugget", "Betrayer's Rise", "the river"]}],
        }
        wiki = ["Moorbounders", "Betrayers Rise", "Aloysia", "Consortium Of The Vermilion Dream"]
        prompt = self.namespace["whisper_prompt"](registry, wiki)
        self.assertEqual(prompt, "Kit, DM, Morgan, Laurus Butler, Labubu, Moorbounders, Betrayer's Rise, "
                                 "Aloysia, Consortium Of The Vermilion Dream, Nugget")
        short = self.namespace["whisper_prompt"](registry, wiki, budget=60)
        self.assertLessEqual(len(short), 60)
        self.assertTrue(short.startswith("Kit, DM, Morgan, Laurus Butler"))
        self.assertNotIn("Consortium", short)
        self.assertNotIn("hehehe", prompt)

    def test_gate_keeps_speech_whole_and_silences_quiet_stretches(self):
        gate = self.namespace["gate_quiet_frames"]
        rate = 16000
        time = np.arange(rate) / rate
        tone = (0.1 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)   # about -23 dBFS RMS
        hiss = (0.0005 * np.sin(2 * np.pi * 3000 * time)).astype(np.float32)  # about -69 dBFS RMS
        audio = np.concatenate([hiss, tone, hiss, np.zeros(100, dtype=np.float32)])
        original = audio.copy()
        gated = gate(audio, -45.0)
        self.assertIs(gated, audio)
        # Every sample of the tone survives, including the near-zero ones around each crossing,
        # which a sample-by-sample gate would silence.
        np.testing.assert_array_equal(gated[rate:2 * rate], original[rate:2 * rate])
        self.assertGreater(int(np.sum((np.abs(original[rate:2 * rate]) < 0.0056) & (original[rate:2 * rate] != 0))), 0)
        # The quiet stretches are silenced, apart from the 200 ms either side of the tone.
        margin = 10 * 320
        self.assertTrue(np.all(gated[:rate - margin] == 0))
        np.testing.assert_array_equal(gated[rate - margin:rate], original[rate - margin:rate])
        np.testing.assert_array_equal(gated[2 * rate:2 * rate + margin], original[2 * rate:2 * rate + margin])
        self.assertTrue(np.all(gated[2 * rate + margin:] == 0))
        self.assertEqual(len(gate(np.ones(100, dtype=np.float32), -45.0)), 100)

    def test_speaker_limits_default_to_the_registry_players(self):
        limits = self.namespace["speaker_limits"]
        registry = {"players": [{"player_name": name} for name in ("Kit", "Saph", "Morgan")] + [{}]}
        self.assertEqual(limits(registry), (None, 3))
        self.assertEqual(limits(registry, max_speakers=5), (None, 5))       # guests
        self.assertEqual(limits(registry, min_speakers=4), (4, 4))
        self.assertEqual(limits({"entities": []}), (None, None))
        with self.assertRaises(ValueError):
            limits(registry, min_speakers=4, max_speakers=2)

    def test_lines_split_where_the_speaker_changes(self):
        split = self.namespace["split_by_speaker"]

        def word(text, start, speaker=None):
            entry = {"word": text, "start": start, "end": round(start + 0.3, 2)}
            if speaker:
                entry["speaker"] = speaker
            return entry

        segment = {"start": 10.0, "end": 13.2, "text": "Roll for initiative. Wait, what? Me too?", "speaker": "A",
                   "db": -20.0, "clarity": 12.0,
                   "words": [word("Roll", 10.0, "A"), word("for", 10.4, "A"), word("initiative.", 10.8, "A"),
                             word("Wait,", 11.6, "B"), word("what?", 12.0, "B"), {"word": "2"},
                             word("Me", 12.5, "B"), word("too?", 12.9, "B")]}
        first, second = split(segment)
        self.assertEqual((first["speaker"], first["text"], first["start"], first["end"]), ("A", "Roll for initiative.", 10.0, 11.1))
        self.assertEqual((second["speaker"], second["text"], second["start"], second["end"]), ("B", "Wait, what? 2 Me too?", 11.6, 13.2))
        self.assertEqual((second["db"], second["clarity"]), (-20.0, 12.0))     # the line's, kept on each piece

        # A word or two at a turn boundary is diarization jitter: it stays with the line.
        jitter = dict(segment, words=[word("So", 10.0, "B")] + [word(w, 10.4 + i * 0.4, "A") for i, w in enumerate("you open the door".split())])
        (whole,) = split(jitter)
        self.assertEqual((whole["speaker"], whole["text"]), ("A", segment["text"]))
        self.assertEqual(split({"text": "no words", "speaker": "A"}), [{"text": "no words", "speaker": "A"}])


if __name__ == "__main__":
    unittest.main()