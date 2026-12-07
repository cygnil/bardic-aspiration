import ast
import math
from pathlib import Path
import unittest


class WordTimingTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "bin" / "transcribe.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "word_timings"]
        self.namespace = {"math": math}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), self.namespace)

    def test_words_leave_the_transcript_in_order(self):
        transcript = [
            {"speaker": "SPEAKER_01", "text": "I mean, 20", "_words": [
                {"word": " I", "start": 1.23456, "end": 1.3, "score": 0.8964},
                {"word": "mean,", "start": 1.4, "end": 1.6, "score": 0.5, "speaker": "SPEAKER_02"},
                {"word": "20", "score": float("nan")},
            ]},
            {"speaker": "SPEAKER_00", "text": "no words"},
            {"text": "Okay.", "_words": [{"word": "Okay.", "start": 3, "end": 3.5}]},
        ]
        words = self.namespace["word_timings"](transcript)
        self.assertEqual(words, [
            {"word": "I", "start": 1.235, "end": 1.3, "score": 0.896, "speaker": "SPEAKER_01"},
            {"word": "mean,", "start": 1.4, "end": 1.6, "score": 0.5, "speaker": "SPEAKER_02"},
            {"word": "20", "speaker": "SPEAKER_01"},
            {"word": "Okay.", "start": 3.0, "end": 3.5},
        ])
        self.assertFalse(any("_words" in segment for segment in transcript))


if __name__ == "__main__":
    unittest.main()
