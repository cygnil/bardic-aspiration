#!/usr/bin/env python3
"""Word timings for a session transcribed before transcribe.py saved them.

    python bin/align_words.py CAMPAIGN SESSION [--device cuda|cpu] [--force]

Re-runs only WhisperX's alignment step, not transcription, on each line of the
session's transcript.json against its original audio, and writes
transcript_words.json beside it in the same form transcribe.py now writes. The
transcript itself is not changed. Takes a few minutes on a GPU.
"""
import argparse
import json
import os
import sys
import time

import torch
import whisperx
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from word_timings import word_timings

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def align_lines(transcript, audio, device):
    """One alignment per transcript line, so each word keeps its line's speaker."""
    model, metadata = whisperx.load_align_model(language_code="en", device=device)
    segments, failed = [], 0
    for line in tqdm(transcript, desc="Aligning lines", unit="line"):
        # A line's times are on the line itself since the 2026-12-08 format, in transcription_metrics before
        times = line.get("transcription_metrics", {})
        piece = {"start": line.get("start", times.get("start", 0.0)), "end": line.get("end", times.get("end", 0.0)),
                 "text": line.get("text", "")}
        words = []
        if piece["text"].strip() and piece["end"] > piece["start"]:
            try:
                result = whisperx.align([piece], model, metadata, audio, device, return_char_alignments=False)
                words = [word for segment in result["segments"] for word in segment.get("words", [])]
            except Exception as error:      # one bad line shouldn't lose the session
                failed += 1
                tqdm.write(f"Could not align the line at {piece['start']:.2f} s: {error}")
        segments.append({"speaker": line.get("speaker"), "_words": words})
    return word_timings(segments), failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("campaign", help="Name of the campaign (e.g. 'netherdeep')")
    parser.add_argument("session", type=int, help="Session number (e.g. 1)")
    parser.add_argument("--device", choices=("cuda", "cpu"), help="Default: cuda if available")
    parser.add_argument("--force", action="store_true", help="Replace an existing transcript_words.json")
    args = parser.parse_args()

    session_dir = os.path.join(BASE_DIR, "campaigns", args.campaign, "sessions", str(args.session).zfill(3))
    transcript_path = os.path.join(session_dir, "transcript.json")
    words_path = os.path.join(session_dir, "transcript_words.json")
    if not os.path.isfile(transcript_path):
        sys.exit(f"No transcript at {transcript_path}")
    if os.path.exists(words_path) and not args.force:
        sys.exit(f"{words_path} already exists; use --force to replace it.")
    with open(transcript_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    audio_path = manifest.get("session_file")
    info_path = os.path.join(session_dir, "session_info.json")
    if (not audio_path or not os.path.isfile(audio_path)) and os.path.isfile(info_path):
        with open(info_path, "r", encoding="utf-8") as f:
            audio_path = json.load(f).get("original_audio_path")
    if not audio_path or not os.path.isfile(audio_path):
        sys.exit(f"Can't find the session's audio (tried transcript.json and session_info.json): {audio_path}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()
    print(f"Loading {audio_path}")
    audio = whisperx.load_audio(audio_path)
    words, failed = align_lines(manifest.get("transcript", []), audio, device)
    with open(words_path, "w", encoding="utf-8") as f:
        json.dump({"session_file": os.path.abspath(audio_path), "words": words}, f, ensure_ascii=False)
    timed = sum("start" in word for word in words)
    print(f"Wrote {words_path}: {len(words)} words, {timed} with times"
          f"{f', {failed} lines failed' if failed else ''} ({time.time() - started:.0f} s on {device})")


if __name__ == "__main__":
    main()
