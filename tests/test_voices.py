"""Voice samples and voice matching (bin/voices.py), used by extract_samples.py and match_speakers.py."""
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import voices  # noqa: E402

# match_speakers.py imports pyannote at load time; these tests never call the real model
sys.modules.setdefault("pyannote", types.ModuleType("pyannote"))
_pyannote_audio = types.ModuleType("pyannote.audio")
_pyannote_audio.Model = _pyannote_audio.Inference = object
with mock.patch.dict(sys.modules, {"pyannote.audio": _pyannote_audio}):
    import match_speakers  # noqa: E402


def line(speaker, start, end, confidence=0.9):
    return {"speaker": speaker, "text": "...",
            "transcription_metrics": {"start": start, "end": end, "confidence": confidence}}


class ClipTests(unittest.TestCase):
    def test_clean_clips_hold_one_clear_voice(self):
        transcript = [
            line("A", 0.0, 5.0),                    # clean
            line("A", 5.1, 9.0, confidence=0.95),   # clean: the line before is the same speaker
            line("B", 20.0, 24.0),                  # crowded: C starts 0.1 s after it ends
            line("C", 24.1, 25.0),                  # too short
            line("B", 30.0, 33.0, confidence=0.5),  # unsure alignment
            line("B", 40.0, 50.0),                  # too long
            line("A", 60.0, 70.0),                  # long line from A...
            line("B", 62.0, 64.0),                  # ...over which B speaks: crowded
            line("UNKNOWN_SPEAKER", 80.0, 84.0),
        ]
        clips = voices.clean_clips(transcript)
        self.assertEqual(clips, {"A": [(5.1, 9.0), (0.0, 5.0)]})    # most confident first

    def test_voice_clips_fill_the_target_and_fall_back_to_long_lines(self):
        transcript = [line("A", start, start + 4.0) for start in range(0, 100, 10)]
        transcript += [line("B", 200.0, 230.0, confidence=0.4), line("B", 240.0, 241.5, confidence=0.4)]
        clips = voices.voice_clips(transcript, total_seconds=10.0)
        self.assertEqual(len(clips["A"]), 3)                          # 3 x 4 s reaches 10 s
        self.assertEqual(clips["A"], sorted(clips["A"]))
        self.assertEqual(clips["B"], [(200.0, 208.0), (240.0, 241.5)])  # no clean clips: longest lines, cut to 8 s

    def test_speech_seconds(self):
        self.assertEqual(voices.speech_seconds([line("A", 0, 2), line("A", 5, 6), line("B", 1, 4)]), {"A": 3.0, "B": 3.0})


class MatchTests(unittest.TestCase):
    def test_a_match_must_be_close_and_clearly_ahead(self):
        known = {"Kit": [1.0, 0.0, 0.0], "Saph": [0.0, 1.0, 0.0], "Morgan": [0.6, 0.8, 0.0]}
        name, scores = voices.match_voice([2.0, 0.1, 0.0], known)
        self.assertEqual(name, "Kit")
        self.assertEqual([candidate for _, candidate in scores], ["Kit", "Morgan", "Saph"])
        self.assertIsNone(voices.match_voice([0.0, 0.0, 1.0], known)[0])                # nobody close
        self.assertIsNone(voices.match_voice([0.3, 0.95, 0.0], known)[0])              # Saph or Morgan?
        self.assertEqual(voices.match_voice([0.3, 0.95, 0.0], known, margin=0.0)[0], "Saph")
        self.assertIsNone(voices.match_voice(None, known)[0])

    def test_centroid_weighs_directions_not_loudness(self):
        np.testing.assert_allclose(voices.centroid([[10.0, 0.0], [0.0, 1.0]]), [2 ** -0.5, 2 ** -0.5])
        np.testing.assert_allclose(voices.centroid([[1.0, 0.0], [0.0, 1.0]], [3.0, 0.0]), [1.0, 0.0])
        self.assertIsNone(voices.centroid([[0.0, 0.0], None]))


class LearnedVoiceTests(unittest.TestCase):
    def test_confirmed_sessions_join_the_reference_voices(self):
        with tempfile.TemporaryDirectory() as campaign_dir:
            identities = {"SPEAKER_00": "Kit", "SPEAKER_01": "Kit", "SPEAKER_02": "Saph", "SPEAKER_03": "SPEAKER_03"}
            session = {"SPEAKER_00": [1.0, 0.0], "SPEAKER_01": [0.0, 1.0], "SPEAKER_02": [0.0, 1.0], "SPEAKER_03": [1.0, 1.0]}
            seconds = {"SPEAKER_00": 300.0, "SPEAKER_01": 1.0, "SPEAKER_02": 100.0}
            self.assertEqual(voices.learn_voices(campaign_dir, 7, session, identities, seconds), ["Kit", "Saph"])
            learned = voices.load_learned_voices(campaign_dir)
            self.assertEqual(sorted(learned), ["Kit", "Saph"])
            self.assertGreater(learned["Kit"]["7"][0], 0.99)          # weighted by speech: mostly SPEAKER_00
            # Confirming the session again replaces its voices rather than adding more
            voices.learn_voices(campaign_dir, 7, session, {"SPEAKER_02": "Saph"}, seconds)
            self.assertEqual(list(voices.load_learned_voices(campaign_dir)["Saph"]), ["7"])

            known = voices.known_voices({"Kit": [0.0, 1.0], "Roasty": [1.0, 1.0]}, voices.load_learned_voices(campaign_dir))
            self.assertEqual(sorted(known), ["Kit", "Roasty", "Saph"])
            np.testing.assert_allclose(known["Kit"], voices.centroid([[0.0, 1.0], learned["Kit"]["7"]]))

            # Voices from a different embedding model can't be compared, so they are ignored
            with open(voices.learned_voices_path(campaign_dir), "w", encoding="utf-8") as handle:
                json.dump({"model": "another/model", "voices": {"Kit": {"1": [1.0, 0.0]}}}, handle)
            self.assertEqual(voices.load_learned_voices(campaign_dir), {})


class MatchSpeakersTests(unittest.TestCase):
    def test_session_voices_prefer_diarization_then_clips(self):
        with tempfile.TemporaryDirectory() as target_dir:
            audio_path = os.path.join(target_dir, "source.mp3")
            Path(audio_path).touch()
            manifest = {"session_file": audio_path,
                        "transcript": [line("A", 1.0, 4.0), line("B", 10.0, 13.0), line("A", 20.0, 23.0)]}
            rate = match_speakers.SAMPLE_RATE
            audio = np.zeros(30 * rate, dtype=np.float32)
            audio[:15 * rate] = 1.0                       # A's first line and B's line sound alike...
            audio[15 * rate:] = 2.0                       # ...A's second differs
            inference = mock.Mock(side_effect=lambda clip: np.array([1.0, float(clip["waveform"].mean())]))
            with mock.patch.object(match_speakers, "load_audio", return_value=audio) as load:
                found, source = match_speakers.session_voices(inference, target_dir, manifest)
            self.assertEqual(source, "clips")
            load.assert_called_once_with(audio_path)       # decoded once for every clip
            self.assertEqual(inference.call_count, 3)
            np.testing.assert_allclose(found["A"], voices.centroid([[1.0, 1.0], [1.0, 2.0]]))
            np.testing.assert_allclose(found["B"], voices.unit([1.0, 1.0]))

            with open(os.path.join(target_dir, "speaker_embeddings.json"), "w", encoding="utf-8") as handle:
                json.dump({"model": voices.EMBEDDING_MODEL, "embeddings": {"SPEAKER_00": [0.5, 0.5]}}, handle)
            found, source = match_speakers.session_voices(inference, target_dir, manifest)
            self.assertEqual((source, list(found)), ("diarization", ["SPEAKER_00"]))

    def test_saving_identities_keeps_the_annotations(self):
        with tempfile.TemporaryDirectory() as target_dir:
            annotated_path = os.path.join(target_dir, "transcript_annotated.json")
            with open(annotated_path, "w", encoding="utf-8") as handle:
                json.dump({"speaker_identities": {}, "transcript": [{"text": "hi", "annotations": {"humor": 0.9}}]}, handle)
            manifest = {"speaker_identities": {}, "transcript": [{"text": "hi"}]}
            match_speakers.save_identities(target_dir, manifest, {"SPEAKER_00": "Kit"})
            with open(annotated_path, encoding="utf-8") as handle:
                annotated = json.load(handle)
            self.assertEqual(annotated["speaker_identities"], {"SPEAKER_00": "Kit"})
            self.assertEqual(annotated["transcript"][0]["annotations"], {"humor": 0.9})
            with open(os.path.join(target_dir, "transcript.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["speaker_identities"], {"SPEAKER_00": "Kit"})


if __name__ == "__main__":
    unittest.main()
