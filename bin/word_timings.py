"""Word timings from a WhisperX alignment, for transcript_words.json (see transcribe.py and
align_words.py)."""
import math


def word_timings(segments):
    """Removes each segment's "_words" and returns them as one list, in transcript order, for
    transcript_words.json. Times come from the WhisperX alignment; a word it could not align
    (a number or symbol, say) has no start or end."""
    words = []
    for segment in segments:
        for word in segment.pop("_words", None) or []:
            entry = {"word": str(word.get("word", "")).strip()}
            for key in ("start", "end", "score"):
                if isinstance(word.get(key), (int, float)) and math.isfinite(word[key]):
                    entry[key] = round(float(word[key]), 3)
            speaker = word.get("speaker", segment.get("speaker"))
            if speaker is not None:
                entry["speaker"] = speaker
            words.append(entry)
    return words
